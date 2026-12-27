"""Look-ahead: try every line of play a few moves deep and judge where each ends up."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from backend.boards import ALL, COLORS, HUMAN, TILES, Boards, unpack

# Says how good each position is for the player to move, from -1 to 1.
Judge = Callable[[Boards], np.ndarray]

PATIENCE = 0.99  # A win next turn beats the same win later, so nobody drags out a won game.

# How decisively a gap in score turns into a choice. The network that copies people is
# trained at this setting, so changing one means redoing the other.
SHARPNESS = 8.0


def outcome(held: np.ndarray, player: int) -> np.ndarray:
  """A finished game's worth to `player`: mostly the win, partly the margin."""
  lead = np.bitwise_count(held[:, player]).astype(np.float32)
  lead -= np.bitwise_count(held[:, 1 - player])
  return 0.8 * np.sign(lead) + 0.2 * lead / TILES


def score_moves(boards: Boards, depth: int, judge: Judge) -> np.ndarray:
  """(n, 6) the worth of each colour to the player to move; -inf where not allowed."""
  after, parent, color = boards.next_positions()
  held, over = after.settle()
  theirs = outcome(held, after.to_move)
  if not over.all():
    open_ = after[~over]
    theirs[~over] = (
      judge(open_) if depth == 1 else score_moves(open_, depth - 1, judge).max(axis=1)
    )
  scores = np.full((len(boards), COLORS), -np.inf, dtype=np.float32)
  scores[parent, color] = -PATIENCE * theirs
  return scores


def best(scores: np.ndarray) -> np.ndarray:
  return scores.argmax(axis=1)


def like_people(scores: np.ndarray, rng: np.random.Generator) -> np.ndarray:
  """Pick as people do: usually a good colour, sometimes not. Close calls vary most."""
  # Adding Gumbel noise before taking the best draws from the softmax of the scores.
  return (SHARPNESS * scores + rng.gumbel(size=scores.shape)).argmax(axis=1)


def count_tiles(boards: Boards) -> np.ndarray:
  """The untrained judge: whoever holds more right now is ahead."""
  return outcome(boards.turf, boards.to_move)


def features(boards: Boards, others: np.ndarray | None = None) -> np.ndarray:
  """(n, 8, 8, 7) planes seen from the mover's corner.

  Mine, theirs, then the free tiles of my colour, their colour and the other
  four. Which colour is which never matters, so training passes `others` to
  shuffle those last four.
  """
  n, me = np.arange(len(boards)), boards.to_move
  mine, theirs = boards.hue[:, me], boards.hue[:, 1 - me]
  if others is None:
    others = np.broadcast_to(np.arange(COLORS, dtype=np.float32), (len(boards), COLORS))
  order = others.copy()
  order[n, theirs] = -1
  order[n, mine] = -2
  free = ALL & ~(boards.turf[:, 0] | boards.turf[:, 1])
  by_color = np.take_along_axis(boards.tiles, order.argsort(axis=1), axis=1)
  sets = np.concatenate(
    [boards.turf[:, [me, 1 - me]], by_color & free[:, None]], axis=1
  )
  planes = unpack(sets).astype(np.float32)
  return planes[..., ::-1, ::-1].copy() if me == HUMAN else planes
