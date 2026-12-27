"""Flood-It rules for many boards at once.

A set of tiles is one 64-bit integer: a byte per row, a bit per column. The
eighth column is never set, so shifting a set sideways can't wrap onto the next
row. Training plays thousands of games side by side with this, and the agents
use it to look several moves ahead in one go.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HEIGHT, WIDTH, COLORS = 8, 7, 6
TILES = HEIGHT * WIDTH

AI, HUMAN = 0, 1  # The AI holds the top-left corner, the human the bottom-right.
CORNERS = np.array([1, 1 << (8 * (HEIGHT - 1) + WIDTH - 1)], dtype=np.uint64)
ALL = np.uint64(sum(((1 << WIDTH) - 1) << (8 * row) for row in range(HEIGHT)))
ONE, EIGHT = np.uint64(1), np.uint64(8)
NO_COLOR = -1


def touching(tiles: np.ndarray) -> np.ndarray:
  return (tiles << ONE) | (tiles >> ONE) | (tiles << EIGHT) | (tiles >> EIGHT)


def flood(start: np.ndarray, within: np.ndarray) -> np.ndarray:
  """Everything in `within` that connects to `start`."""
  while True:
    grown = (start | touching(start)) & within
    if np.array_equal(grown, start):
      return start
    start = grown


def pack(grids: np.ndarray) -> np.ndarray:
  """(n, 8, 7) colours to (n, 6) tile sets, one per colour."""
  hits = grids[:, None] == np.arange(COLORS)[None, :, None, None]
  rows = np.packbits(hits, axis=-1, bitorder="little")
  return np.ascontiguousarray(rows[..., 0]).view("<u8")[..., 0].astype(np.uint64)


def unpack(tiles: np.ndarray) -> np.ndarray:
  """(...,) tile sets to (..., 8, 7) zeros and ones."""
  rows = np.ascontiguousarray(tiles).astype("<u8")[..., None].view(np.uint8)
  return np.unpackbits(rows[..., None], axis=-1, bitorder="little")[..., :WIDTH]


@dataclass(frozen=True)
class Boards:
  """A batch of positions, all with the same player to move."""

  tiles: np.ndarray  # (n, 6) where each colour is
  turf: np.ndarray  # (n, 2) what each player holds
  hue: np.ndarray  # (n, 2) each player's colour
  banned: np.ndarray  # (n,) the colour the other player just played
  to_move: int

  @classmethod
  def from_grids(cls, grids: np.ndarray, to_move: int, banned: np.ndarray | None = None):
    tiles = pack(grids)
    n = np.arange(len(grids))
    hue = np.stack([grids[:, 0, 0], grids[:, -1, -1]], axis=1).astype(np.int64)
    turf = np.stack(
      [flood(np.full(len(grids), CORNERS[p]), tiles[n, hue[:, p]]) for p in (AI, HUMAN)],
      axis=1,
    )
    if banned is None:
      banned = np.full(len(grids), NO_COLOR)
    return cls(tiles, turf, hue, banned, to_move)

  def __len__(self) -> int:
    return len(self.banned)

  def __getitem__(self, keep) -> Boards:
    return Boards(
      self.tiles[keep], self.turf[keep], self.hue[keep], self.banned[keep], self.to_move
    )

  def legal(self) -> np.ndarray:
    """(n, 6) which colours the player to move may pick."""
    colors = np.arange(COLORS)
    return (colors != self.hue[:, self.to_move, None]) & (colors != self.banned[:, None])

  def play(self, colors: np.ndarray) -> Boards:
    n, me = np.arange(len(self)), self.to_move
    tiles, turf, hue = self.tiles.copy(), self.turf.copy(), self.hue.copy()
    tiles[n, hue[:, me]] &= ~turf[:, me]
    tiles[n, colors] |= turf[:, me]
    turf[:, me] = flood(turf[:, me], tiles[n, colors])
    hue[:, me] = colors
    return Boards(tiles, turf, hue, np.asarray(colors), 1 - me)

  def next_positions(self) -> tuple[Boards, np.ndarray, np.ndarray]:
    """Every position one move away, with the board and colour that led to each."""
    parent, color = np.nonzero(self.legal())
    return self[parent].play(color), parent, color

  def settle(self) -> tuple[np.ndarray, np.ndarray]:
    """What each player ends up with, and whether anything is still contested.

    A tile only one player can reach is theirs whatever happens next, so the
    game is over once no tile is within reach of both.
    """
    free = ALL & ~(self.turf[:, AI] | self.turf[:, HUMAN])
    reach = [flood(self.turf[:, p], self.turf[:, p] | free) for p in (AI, HUMAN)]
    contested = reach[AI] & reach[HUMAN]
    held = np.stack([reach[AI] & ~contested, reach[HUMAN] & ~contested], axis=1)
    return held, contested == 0


def biggest_gain(boards: Boards, player: int) -> tuple[Boards, np.ndarray]:
  """Let `player` take their best colour, ignoring the opponent."""
  alone = Boards(
    boards.tiles, boards.turf, boards.hue, np.full(len(boards), NO_COLOR), player
  )
  options, parent, color = alone.next_positions()
  held = np.full((len(boards), COLORS), -1)
  held[parent, color] = np.bitwise_count(options.turf[:, player])
  best = held.argmax(axis=1)
  return alone.play(best), held.max(axis=1)


def scatter(n: int, rng: np.random.Generator) -> np.ndarray:
  """Random grids where no more than two neighbouring tiles share a colour.

  The corners share with nobody, so both players start on a single tile.
  """
  grids = np.full((n, HEIGHT + 1, WIDTH + 1), NO_COLOR)  # Row and column 0 are padding.
  full = np.zeros(grids.shape, dtype=bool)  # Tiles that can't take another neighbour.
  each = np.arange(n)
  for row in range(1, HEIGHT + 1):
    for col in range(1, WIDTH + 1):
      corner = (row, col) in ((1, 1), (HEIGHT, WIDTH))
      up, left = grids[:, row - 1, col], grids[:, row, col - 1]
      score = np.pad(rng.random((n, COLORS)), ((0, 0), (0, 1)))
      score[each, np.where(full[:, row - 1, col] | (up == left) | corner, up, -1)] = -1
      score[each, np.where(full[:, row, col - 1] | corner, left, -1)] = -1
      if (row, col) == (HEIGHT, WIDTH):
        score[each, grids[:, 1, 1]] = -1
      color = score[:, :COLORS].argmax(axis=1)
      grids[:, row, col] = color
      full[:, row, col] = corner | (color == up) | (color == left)
      full[:, row - 1, col] |= color == up
      full[:, row, col - 1] |= color == left
  return grids[:, 1:, 1:]


def is_even(grids: np.ndarray, turns: int = 4) -> np.ndarray:
  """Whether both corners open equally well, to within a tile, turn by turn."""
  boards = Boards.from_grids(grids, HUMAN)
  even = np.ones(len(grids), dtype=bool)
  ai, human = boards, boards
  for _ in range(turns):
    ai, ai_held = biggest_gain(ai, AI)
    human, human_held = biggest_gain(human, HUMAN)
    even &= np.abs(ai_held - human_held) <= 1
  return even


def deal(n: int, rng: np.random.Generator) -> np.ndarray:
  """(n, 8, 7) starting grids with no easy clumps and no lucky corner."""
  dealt = np.empty((0, HEIGHT, WIDTH), dtype=np.int64)
  while len(dealt) < n:
    grids = scatter(max(32, 6 * (n - len(dealt))), rng)
    dealt = np.concatenate([dealt, grids[is_even(grids)]])
  return dealt[:n]
