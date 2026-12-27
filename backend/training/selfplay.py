"""Teach a network to judge Flood-It positions by playing itself.

    uv run --group train python -m backend.training.selfplay --out runs/v1

Each round plays a few thousand games side by side. Every position is then
scored by what the look-ahead thought of it, blended with how the game really
went from there (a TD(lambda) return), and the network learns those scores.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from backend.boards import COLORS, HUMAN, Boards, deal
from backend.search import PATIENCE, count_tiles, features, score_moves
from backend.training.match import head_to_head

MAX_PLIES = 60
TRACE = 0.8  # How far to trust how the game went over what the look-ahead thought.


class Residual(nn.Module):
  def __init__(self, width: int) -> None:
    super().__init__()
    self.body = nn.Sequential(
      nn.Conv2d(width, width, 3, padding=1, bias=False),
      nn.BatchNorm2d(width),
      nn.ReLU(),
      nn.Conv2d(width, width, 3, padding=1, bias=False),
      nn.BatchNorm2d(width),
    )

  def forward(self, x):
    return torch.relu(x + self.body(x))


class ValueNet(nn.Module):
  def __init__(self, width: int = 32, blocks: int = 3) -> None:
    super().__init__()
    self.net = nn.Sequential(
      nn.Conv2d(8, width, 3, padding=1, bias=False),
      nn.BatchNorm2d(width),
      nn.ReLU(),
      *[Residual(width) for _ in range(blocks)],
      nn.Conv2d(width, 8, 1),
      nn.ReLU(),
      nn.Flatten(),
      nn.Linear(8 * 56, 64),
      nn.ReLU(),
      nn.Linear(64, 1),
      nn.Tanh(),
    )

  def forward(self, x):
    return self.net(x)[:, 0]


def judge_with(model: nn.Module, device: str):
  @torch.inference_mode()
  def judge(boards: Boards) -> np.ndarray:
    return model(torch.from_numpy(features(boards)).to(device)).cpu().numpy()

  return judge


def play_round(judge, games: int, explore: float, rng: np.random.Generator):
  """Self-play `games` games; return the positions met and what each was worth."""
  boards = Boards.from_grids(deal(games, rng), HUMAN)
  live = np.arange(games)
  plies = []
  for _ in range(MAX_PLIES):
    scores = score_moves(boards, 1, judge)
    dice = np.where(np.isfinite(scores), rng.random(scores.shape), -1)
    strayed = rng.random(len(boards)) < explore
    move = np.where(strayed, dice.argmax(axis=1), scores.argmax(axis=1))
    plies.append((boards, live, scores.max(axis=1), scores[np.arange(len(move)), move], strayed))
    boards = boards.play(move)
    _, over = boards.settle()
    boards, live = boards[~over], live[~over]
    if len(live) == 0:
      break

  # Walk back from the end, carrying each game's result to its earlier positions.
  worth = np.full(games, np.nan, dtype=np.float32)
  seen, targets = [], []
  for boards, live, best, chosen, strayed in reversed(plies):
    later = -PATIENCE * worth[live]
    went = np.where(np.isnan(later), chosen, later)
    # A random move says nothing about how good the position was.
    value = np.where(strayed, best, (1 - TRACE) * best + TRACE * went)
    worth[live] = value
    others = rng.random((len(boards), COLORS)).astype(np.float32)
    seen.append(features(boards, others))
    targets.append(value.astype(np.float32))
  return np.concatenate(seen), np.concatenate(targets)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--rounds", type=int, default=600)
  parser.add_argument("--games", type=int, default=2048)
  parser.add_argument("--width", type=int, default=32)
  parser.add_argument("--blocks", type=int, default=3)
  parser.add_argument("--seed", type=int, default=0)
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)

  rng = np.random.default_rng(args.seed)
  torch.manual_seed(args.seed)
  device = (
    "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
  )
  model = ValueNet(args.width, args.blocks).to(device)
  # Play and evaluate with a running average of the weights, which is steadier.
  steady = copy.deepcopy(model).eval()
  optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
  schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.rounds, 1e-4)
  recent: list[tuple[np.ndarray, np.ndarray]] = []
  started = time.time()

  for round_ in range(1, args.rounds + 1):
    judge = count_tiles if round_ == 1 else judge_with(steady, device)
    recent = [*recent[-3:], play_round(judge, args.games, 0.15, rng)]
    x = np.concatenate([r[0] for r in recent])
    y = np.concatenate([r[1] for r in recent])

    model.train()
    losses = []
    for pick in np.array_split(rng.permutation(len(y))[:60_000], 60):
      guess = model(torch.from_numpy(x[pick]).to(device))
      loss = nn.functional.mse_loss(guess, torch.from_numpy(y[pick]).to(device))
      optimizer.zero_grad()
      loss.backward()
      optimizer.step()
      losses.append(loss.detach())
      with torch.no_grad():
        for kept, new in zip(steady.state_dict().values(), model.state_dict().values(), strict=True):
          if kept.is_floating_point():
            kept.lerp_(new, 0.02 if round_ > 3 else 0.2)
          else:
            kept.copy_(new)
    schedule.step()

    if round_ % 25 == 0 or round_ == 1:
      judge = judge_with(steady, device)
      rival = np.random.default_rng(1)
      record = {
        "round": round_,
        "seconds": round(time.time() - started),
        "plies": round(len(recent[-1][1]) / args.games, 1),
        "loss": round(float(torch.stack(losses).mean()), 4),
        "vs_greedy": head_to_head((judge, 1), (count_tiles, 1), 200, rival),
        "vs_greedy_4_deep": head_to_head((judge, 1), (count_tiles, 4), 200, rival),
      }
      print(json.dumps(record), flush=True)
      torch.save(steady.state_dict(), args.out / f"round{round_:04d}.pt")


if __name__ == "__main__":
  main()
