import numpy as np

from backend.boards import AI, HUMAN, Boards, deal, is_even
from backend.core_game import FloodItGame
from backend.search import count_tiles, features, score_moves


def grid(*rows):
  return np.array([[int(c) for c in row] for row in rows])


def test_batched_rules_match_the_game():
  rng = np.random.default_rng(0)
  for seed in range(30):
    game = FloodItGame(seed)
    boards = Boards.from_grids(game.board[None], HUMAN)
    for _ in range(40):
      human = boards.to_move == HUMAN
      allowed = [game.test_move_score(c, is_player_1=not human) is not None for c in range(6)]
      assert boards.legal()[0].tolist() == allowed
      color = int(rng.choice(np.flatnonzero(allowed)))
      game.play_move(color, is_player_1=not human)
      boards = boards.play(np.array([color]))
      assert np.bitwise_count(boards.turf[0]).tolist() == [int(s) for s in game.get_score()]


def test_deals_have_no_clumps_and_no_lucky_corner():
  grids = deal(300, np.random.default_rng(0))
  assert is_even(grids).all()
  for board in grids:
    game = FloodItGame(0)
    game.board = board
    assert game.get_score() == (1, 1)
    clumps = [game.get_owner_mask(x, y).sum() for y in range(8) for x in range(7)]
    assert max(clumps) <= 2


def test_same_seed_deals_the_same_board():
  assert np.array_equal(FloodItGame(7).board, FloodItGame(7).board)


def test_game_ends_when_nothing_is_contested():
  game = FloodItGame(0)
  # A wall of 0s and 1s splits the board. The 2 and 3 are each sealed on one side.
  game.board = grid(
    "0000000", "0200000", "0000000", "0000000",
    "1111111", "1111111", "1111131", "1111111",
  )
  assert game.is_game_over()
  game.settle()
  assert game.get_score() == (28, 28)


def test_game_goes_on_while_a_tile_is_within_reach_of_both():
  game = FloodItGame(0)
  game.board = grid(
    "0000000", "0000000", "0000000", "0000002",
    "1111111", "1111111", "1111111", "1111111",
  )
  assert not game.is_game_over()


def test_look_ahead_takes_a_winning_move_and_skips_banned_colours():
  board = grid(
    "0000000", "0000000", "0000000", "2222222",
    "1111111", "1111111", "1111111", "1111111",
  )
  boards = Boards.from_grids(board[None], AI, banned=np.array([1]))
  scores = score_moves(boards, 3, count_tiles)[0]
  assert scores.argmax() == 2
  assert np.isneginf(scores[[0, 1]]).all()


def test_network_sees_the_same_thing_from_either_corner():
  board = deal(1, np.random.default_rng(3))
  as_ai = features(Boards.from_grids(board, AI))
  as_human = features(Boards.from_grids(board[:, ::-1, ::-1], HUMAN))
  assert np.array_equal(as_ai, as_human)
