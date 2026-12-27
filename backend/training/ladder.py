"""Rate every agent by playing them all against each other.

    uv run --group train python -m backend.training.ladder --run runs/v1/round0600.pt --people runs/people.pt

Each pair meets on the same boards from both corners, so neither gets the
better deal. Ratings are Elo, with the original DQN fixed at 1000: 200 points
apart means the stronger one takes about three points in four.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from backend.boards import COLORS, HUMAN, Boards, deal, unpack
from backend.search import best, count_tiles, like_people, score_moves
from backend.training.match import play_out, points
from backend.training.selfplay import ValueNet, judge_with

DQN = Path(__file__).resolve().parent.parent / "models" / "floodit_dqn.onnx"
ANCHOR = "dqn"


def looking_ahead(judge, depth: int):
  return lambda boards: best(score_moves(boards, depth, judge))


def original_dqn():
  """The first model, which only ever learned to play from the top-left."""
  session = ort.InferenceSession(str(DQN), providers=["CPUExecutionProvider"])

  def choose(boards: Boards) -> np.ndarray:
    planes = unpack(boards.tiles).astype(np.float32)
    if boards.to_move == HUMAN:
      planes = planes[:, :, ::-1, ::-1]
    values = session.run(None, {"obs": planes.transpose(0, 2, 3, 1)})[0]
    return np.where(boards.legal(), values, -np.inf).argmax(axis=1)

  return choose


def at_random(rng: np.random.Generator):
  return lambda boards: np.where(boards.legal(), rng.random((len(boards), COLORS)), -1).argmax(axis=1)


def load(path: Path, device: str):
  model = ValueNet()
  model.load_state_dict(torch.load(path, map_location="cpu"))
  return judge_with(model.to(device).eval(), device)


def rate(names: list[str], won: np.ndarray, games: np.ndarray) -> dict[str, int]:
  """Elo ratings that best explain the results (Bradley-Terry, fitted by gradient ascent)."""
  elo = np.zeros(len(names))
  for _ in range(4000):
    expected = games / (1 + 10 ** ((elo[None, :] - elo[:, None]) / 400))
    elo += 200 * (won - expected).sum(axis=1) / games.sum(axis=1)
  elo += 1000 - elo[names.index(ANCHOR)]
  return {name: round(float(e)) for name, e in zip(names, elo, strict=True)}


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--run", type=Path, required=True)
  parser.add_argument("--people", type=Path)
  parser.add_argument("--depths", type=int, nargs="+", default=[1, 2, 4])
  parser.add_argument("--pairs", type=int, default=200)
  parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
  parser.add_argument("--out", type=Path)
  args = parser.parse_args()

  rng = np.random.default_rng(2026)
  trained = load(args.run, args.device)
  agents = {
    "random": at_random(rng),
    ANCHOR: original_dqn(),
    "greedy": looking_ahead(count_tiles, 1),
    "greedy_4": looking_ahead(count_tiles, 4),
    **{f"trained_{d}": looking_ahead(trained, d) for d in args.depths},
  }
  if args.people:
    people = load(args.people, args.device)
    agents["people"] = lambda boards: like_people(score_moves(boards, 1, people), rng)

  names = list(agents)
  won = np.zeros((len(names), len(names)))
  first = []
  for i, j in itertools.combinations(range(len(names)), 2):
    grids = deal(args.pairs, rng)
    a, b = agents[names[i]], agents[names[j]]
    top_left, bottom_right = points(play_out(grids, (a, b))), points(-play_out(grids, (b, a)))
    won[i, j] = top_left.sum() + bottom_right.sum()
    won[j, i] = 2 * args.pairs - won[i, j]
    first += [1 - top_left.mean(), bottom_right.mean()]
    print(f"{names[i]:>10} {won[i, j] / 2 / args.pairs:.3f} {names[j]}", flush=True)
  games = 2 * args.pairs * (1 - np.eye(len(names)))
  ratings = dict(sorted(rate(names, won, games).items(), key=lambda kv: kv[1]))
  print(json.dumps(ratings, indent=2), f"\nwhoever moves first takes {np.mean(first):.3f}")
  if args.out:
    args.out.write_text(json.dumps(ratings, indent=2) + "\n")


if __name__ == "__main__":
  main()
