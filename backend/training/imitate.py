"""Teach a network to pick the colours people picked in recorded games.

    uv run --group train python -m backend.training.imitate \\
        --games games.jsonl --start runs/v1/round0450.pt --out runs/people.pt

Recorded games are too few to learn the game from, so this starts from the
self-play network and only shifts its choices towards what people did. Each
line of the games file holds a starting `board` and its `moves`, as
[["you", 3], ["ai", 0], ...].
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from backend.boards import COLORS, HUMAN, Boards
from backend.search import SHARPNESS, count_tiles, features, score_moves
from backend.training.selfplay import ValueNet

ROUNDS = 3  # Past this it memorises the games and agrees less with ones it hasn't seen.
SHUFFLES = 4  # Colours are interchangeable, so each example can be shown recoloured.


def choices(games: list[dict], rng: np.random.Generator, shuffles: int = 1):
  """Each turn a person took while the game was still open: the options, and their pick."""
  options, allowed, picked, greedy = [], [], [], []
  for game in games:
    grid = np.array(game["board"])[None]
    boards = Boards.from_grids(grid, HUMAN)
    for side, color in game["moves"]:
      if boards.settle()[1][0]:
        break
      if side == "you":
        after, _, colors = boards.next_positions()
        for _ in range(shuffles):
          others = np.tile(rng.random(COLORS), (len(after), 1)).astype(np.float32)
          seen = np.zeros((COLORS, 8, 8, 7), dtype=np.float32)
          seen[colors] = features(after, others)
          options.append(seen)
          allowed.append(boards.legal()[0])
          picked.append(color)
          greedy.append(score_moves(boards, 1, count_tiles)[0].argmax())
      boards = boards.play(np.array([color]))
  return tuple(np.array(part) for part in (options, allowed, picked, greedy))


def preferences(model: nn.Module, options: np.ndarray, allowed: np.ndarray) -> torch.Tensor:
  """How much the network likes each colour. A good position for them is a bad pick for me."""
  n = len(options)
  values = model(torch.from_numpy(options.reshape(n * COLORS, 8, 8, 7))).reshape(n, COLORS)
  return (-SHARPNESS * values).masked_fill(~torch.from_numpy(allowed), -1e9)


def report(name: str, model: nn.Module, data) -> None:
  options, allowed, picked, greedy = data
  with torch.inference_mode():
    liked = preferences(model, options, allowed)
    surprise = nn.functional.cross_entropy(liked, torch.from_numpy(picked))
  same = (liked.argmax(1).numpy() == picked).mean()
  print(
    f"{name}: agrees with people on {same:.3f} of {len(picked)} turns"
    f" (greedy {np.mean(greedy == picked):.3f}), surprise {surprise:.3f}"
    f" (guessing {np.log(allowed.sum(1)).mean():.3f})",
    flush=True,
  )


def fit(start: Path, train, held_out, seed: int = 0) -> nn.Module:
  torch.manual_seed(seed)
  rng = np.random.default_rng(seed)
  model = ValueNet()
  model.load_state_dict(torch.load(start, map_location="cpu"))
  # Batch statistics stay as self-play left them: these batches are too small to replace them.
  model.eval()
  if held_out:
    report("before", model, held_out)
  optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-2)
  options, allowed, picked, _ = train
  for round_ in range(ROUNDS):
    for pick in np.array_split(rng.permutation(len(picked)), len(picked) // 128):
      liked = preferences(model, options[pick], allowed[pick])
      loss = nn.functional.cross_entropy(liked, torch.from_numpy(picked[pick]))
      optimizer.zero_grad()
      loss.backward()
      optimizer.step()
    if held_out:
      report(f"round {round_ + 1}", model, held_out)
  return model


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--games", type=Path, required=True)
  parser.add_argument("--start", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--check", action="store_true", help="hold back a fifth of the games and report agreement")
  args = parser.parse_args()

  rng = np.random.default_rng(0)
  games = [json.loads(line) for line in args.games.read_text().splitlines()]
  games = [games[i] for i in rng.permutation(len(games))]
  held_out = None
  if args.check:
    split = len(games) // 5
    held_out, games = choices(games[:split], rng), games[split:]
  model = fit(args.start, choices(games, rng, SHUFFLES), held_out)
  torch.save(model.state_dict(), args.out)


if __name__ == "__main__":
  main()
