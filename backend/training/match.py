"""Play agents against each other on the same boards from both corners."""

from __future__ import annotations

import numpy as np

from backend.boards import HUMAN, Boards, deal
from backend.search import score_moves

MAX_PLIES = 100


def play_out(grids: np.ndarray, choosers) -> np.ndarray:
  """Each board's final tile lead for the top-left player. `choosers` go (top-left, bottom-right)."""
  boards = Boards.from_grids(grids, HUMAN)
  live = np.arange(len(grids))
  lead = np.zeros(len(grids), dtype=np.int64)
  for _ in range(MAX_PLIES):
    boards = boards.play(choosers[boards.to_move](boards))
    held, over = boards.settle()
    tiles = np.bitwise_count(held).astype(np.int64)
    lead[live] = tiles[:, 0] - tiles[:, 1]
    boards, live = boards[~over], live[~over]
    if len(live) == 0:
      break
  return lead


def points(lead: np.ndarray) -> np.ndarray:
  return (np.sign(lead) + 1) / 2


def head_to_head(first, second, pairs: int, rng: np.random.Generator) -> float:
  """The share of points `first` takes, a tie counting half, over `pairs` boards played twice."""
  grids = deal(pairs, rng)
  a, b = (lambda boards, p=p: score_moves(boards, p[1], p[0]).argmax(axis=1) for p in (first, second))
  mine = points(play_out(grids, (a, b))) + points(-play_out(grids, (b, a)))
  return round(float(mine.mean() / 2), 3)
