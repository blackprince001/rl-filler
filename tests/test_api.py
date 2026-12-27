import sqlite3

import pytest
from fastapi.testclient import TestClient

from backend import api
from backend.telemetry import Telemetry


@pytest.fixture
def client(tmp_path, monkeypatch):
  monkeypatch.setattr(api, "DB_PATH", tmp_path / "games.db")
  with TestClient(api.app) as client:
    yield client


def play_to_the_end(socket, state):
  while state["type"] != "GAME_OVER":
    corner = state["board"][-1][-1]
    # Working through the colours in turn reaches every tile sooner or later.
    ahead = [(corner + step) % 6 for step in range(1, 6)]
    color = next(c for c in ahead if c != state["last_ai_move"])
    socket.send_json({"type": "MOVE", "color": color})
    state = socket.receive_json()
  return state


def test_levels_are_listed_weakest_first(client):
  levels = client.get("/levels").json()
  ratings = [level["rating"] for level in levels["items"]]
  assert ratings == sorted(ratings)
  assert levels["default"] in [level["level"] for level in levels["items"]]


@pytest.mark.parametrize("level", ["easy", "medium", "hard", "expert"])
def test_a_game_at_each_level_finishes_and_is_recorded(tmp_path, monkeypatch, level):
  path = tmp_path / "games.db"
  monkeypatch.setattr(api, "DB_PATH", path)
  # Moves are written in the background, and closing the app waits for the last of them.
  with TestClient(api.app) as client, client.websocket_connect(f"/ws/game?level={level}") as socket:
    state = socket.receive_json()
    assert state["level"] == level
    end = play_to_the_end(socket, state)
  assert sum(end["scores"]) == 56
  replay = api.fetch_game(path, game_id=end["game_id"], scope_hash=None)
  assert replay["level"] == level
  assert replay["final_scores"] == end["scores"]
  assert replay["moves"][-1]["board_after"] == end["board"]


def test_changing_level_starts_a_new_game_against_it(client):
  with client.websocket_connect("/ws/game?level=easy") as socket:
    first = socket.receive_json()
    socket.send_json({"type": "RESET", "level": "hard"})
    second = socket.receive_json()
  assert (second["level"], second["game_id"] != first["game_id"]) == ("hard", True)


def test_an_unknown_level_falls_back_to_the_default(client):
  with client.websocket_connect("/ws/game?level=nope") as socket:
    assert socket.receive_json()["level"] == "medium"


def test_games_from_before_levels_count_as_easy(tmp_path):
  path = tmp_path / "old.db"
  old = sqlite3.connect(path)
  old.execute(
    "CREATE TABLE games (game_id TEXT PRIMARY KEY, created_at INTEGER NOT NULL, ended_at INTEGER,"
    " client_id_hash TEXT, initial_board_json TEXT NOT NULL, winner TEXT, final_score_you INTEGER,"
    " final_score_ai INTEGER, total_plies INTEGER, schema_version INTEGER NOT NULL DEFAULT 1)"
  )
  old.execute("INSERT INTO games VALUES ('g', 1, 2, 'x', '[[0]]', 'human', 30, 26, 20, 1)")
  old.commit()
  old.close()
  Telemetry(path)
  Telemetry(path)  # Starting twice must not try to add the column again.
  assert api.fetch_games(path, scope_hash=None, page=1, page_size=9)["items"][0]["level"] == "easy"
  assert api.fetch_stats(path, scope_hash=None)["by_level"] == [
    {"level": "easy", "games": 1, "you_wins": 1, "ai_wins": 0, "ties": 0}
  ]
