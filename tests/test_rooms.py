import random
import time

import pytest
from fastapi.testclient import TestClient

from backend import api, rooms
from backend.rooms import FIRST, SECOND, Rooms, RoomsFull
from tests.test_api import play_to_the_end

ANA, BEN, CAM = "ana-" + "a" * 20, "ben-" + "b" * 20, "cam-" + "c" * 20


@pytest.fixture
def client(tmp_path, monkeypatch):
  monkeypatch.setattr(api, "DB_PATH", tmp_path / "games.db")
  with TestClient(api.app) as client:
    yield client


def join(socket, key, watch=False):
  socket.send_json({"type": "JOIN", "key": key, "watch": watch})
  return socket.receive_json()


def a_color(shot, seat):
  board, them = shot["board"], SECOND if seat == FIRST else FIRST
  mine = board[-1][-1] if seat == FIRST else board[0][0]
  return random.choice([c for c in range(6) if c not in (mine, shot["last"][them])])


def finish(sockets, shot):
  while shot["winner"] is None:
    seat = shot["turn"]
    sockets[seat].send_json({"type": "MOVE", "color": a_color(shot, seat)})
    shots = {s: socket.receive_json() for s, socket in sockets.items()}
    shot = shots[FIRST]
  return shots


def test_two_people_play_a_whole_game_and_a_rematch_swaps_who_starts(client):
  code = client.post("/rooms").json()["code"]
  with client.websocket_connect(f"/ws/room/{code}") as ana, client.websocket_connect(f"/ws/room/{code}") as ben:
    waiting = join(ana, ANA)
    assert (waiting["you"], waiting["turn"], waiting["seated"]) == (FIRST, None, {FIRST: True, SECOND: False})
    assert join(ben, BEN)["you"] == SECOND
    started = ana.receive_json()
    assert started["turn"] == FIRST

    shots = finish({FIRST: ana, SECOND: ben}, started)
    assert sum(shots[FIRST]["scores"].values()) == 56
    assert shots[SECOND]["you"] == SECOND

    ana.send_json({"type": "REMATCH"})
    assert ana.receive_json()["rematch"] == [FIRST]
    ben.receive_json()
    ben.send_json({"type": "REMATCH"})
    again = {"ana": ana.receive_json(), "ben": ben.receive_json()}
    assert (again["ana"]["you"], again["ben"]["you"]) == (SECOND, FIRST)
    assert again["ana"]["game_id"] != started["game_id"]
    ben.send_json({"type": "MOVE", "color": a_color(again["ben"], FIRST)})
    assert ben.receive_json()["turn"] == SECOND


def test_out_of_turn_and_illegal_moves_change_nothing(client):
  code = client.post("/rooms").json()["code"]
  with client.websocket_connect(f"/ws/room/{code}") as ana, client.websocket_connect(f"/ws/room/{code}") as ben:
    join(ana, ANA)
    join(ben, BEN)
    shot = ana.receive_json()
    ben.send_json({"type": "MOVE", "color": a_color(shot, SECOND)})
    for color in (shot["board"][-1][-1], 9, "red", None):
      ana.send_json({"type": "MOVE", "color": color})
    ana.send_json({"type": "CLAIM"})
    ana.send_json({"type": "MOVE", "color": a_color(shot, FIRST)})
    # The first thing anyone hears is the one good move.
    assert ana.receive_json()["plies"] == 1


def test_a_third_person_watches_and_cannot_play(client):
  code = client.post("/rooms").json()["code"]
  room = f"/ws/room/{code}"
  with client.websocket_connect(room) as ana, client.websocket_connect(room) as ben:
    join(ana, ANA)
    join(ben, BEN)
    shot = ana.receive_json()
    with client.websocket_connect(room) as cam:
      seen = join(cam, CAM)
      assert (seen["you"], seen["watchers"]) == (None, 1)
      cam.send_json({"type": "MOVE", "color": a_color(shot, FIRST)})
      cam.send_json({"type": "PUBLIC", "public": True})
      ana.receive_json(), ben.receive_json()
      ana.send_json({"type": "MOVE", "color": a_color(shot, FIRST)})
      seen = cam.receive_json()
      assert (seen["plies"], seen["public"]) == (1, False)


def test_a_refresh_gets_the_same_seat_back(client):
  code = client.post("/rooms").json()["code"]
  room = f"/ws/room/{code}"
  with client.websocket_connect(room) as ana:
    join(ana, ANA)
    with client.websocket_connect(room) as ben:
      join(ben, BEN)
      ana.receive_json()
    gone = ana.receive_json()
    assert gone["here"] == {FIRST: True, SECOND: False}
    assert 0 < gone["claim_ms"] <= 60_000
    with client.websocket_connect(room) as ben:
      back = join(ben, BEN)
      assert (back["you"], back["here"][SECOND]) == (SECOND, True)


def test_watching_from_the_list_never_takes_a_free_seat(client):
  code = client.post("/rooms").json()["code"]
  with client.websocket_connect(f"/ws/room/{code}") as cam:
    seen = join(cam, CAM, watch=True)
  assert (seen["you"], seen["seated"]) == (None, {FIRST: False, SECOND: False})


def test_only_public_games_are_listed(client):
  code = client.post("/rooms").json()["code"]
  with client.websocket_connect(f"/ws/room/{code}") as ana, client.websocket_connect(f"/ws/room/{code}") as ben:
    join(ana, ANA)
    join(ben, BEN)
    shot = ana.receive_json()
    ana.send_json({"type": "MOVE", "color": a_color(shot, FIRST)})
    ana.receive_json()
    assert client.get("/rooms").json()["items"] == []
    ana.send_json({"type": "PUBLIC", "public": True})
    ana.receive_json()
    listed = client.get("/rooms").json()["items"]
    assert [(r["code"], r["level"]) for r in listed] == [(code, None)]


def test_games_against_the_ai_can_be_watched(client):
  with client.websocket_connect("/ws/game?level=hard") as player:
    state = player.receive_json()
    corner = state["board"][-1][-1]
    player.send_json({"type": "MOVE", "color": (corner + 1) % 6})
    state = player.receive_json()
    listed = client.get("/rooms").json()["items"]
    assert [r["level"] for r in listed] == ["hard"]
    with client.websocket_connect(f"/ws/room/{listed[0]['code']}") as cam:
      assert join(cam, CAM)["you"] is None
      end = play_to_the_end(player, state)
      seen = cam.receive_json()
      while seen["winner"] is None:
        seen = cam.receive_json()
      assert seen["board"] == end["board"]
  assert client.get("/rooms").json()["items"] == []


def test_an_unknown_room_says_so(client):
  with client.websocket_connect("/ws/room/nope") as socket:
    assert socket.receive_json() == {"type": "GONE"}


def test_history_shows_a_friend_game_from_each_side_and_stats_leave_it_out(tmp_path, monkeypatch):
  path = tmp_path / "games.db"
  monkeypatch.setattr(api, "DB_PATH", path)
  hashes = {name: api._hash_client(name) for name in ("ana", "ben", "cam")}
  with TestClient(api.app) as client:
    code = client.post("/rooms").json()["code"]
    cookies = {name: {"cookie": f"{api.CLIENT_COOKIE}={name}"} for name in hashes}
    with (
      client.websocket_connect(f"/ws/room/{code}", headers=cookies["ana"]) as ana,
      client.websocket_connect(f"/ws/room/{code}", headers=cookies["ben"]) as ben,
    ):
      join(ana, ANA)
      join(ben, BEN)
      end = finish({FIRST: ana, SECOND: ben}, ana.receive_json())[FIRST]
  seen = {
    name: api.fetch_games(path, scope_hash=h, viewer_hash=h, page=1, page_size=9)["items"]
    for name, h in hashes.items()
  }
  assert [g["viewer"] for g in seen["ana"] + seen["ben"]] == [FIRST, SECOND]
  assert seen["cam"] == []
  replay = api.fetch_game(path, game_id=end["game_id"], scope_hash=None, viewer_hash=hashes["ben"])
  assert (replay["level"], replay["viewer"], len(replay["moves"])) == ("friend", SECOND, end["plies"])
  assert api.fetch_stats(path, scope_hash=None)["totals"]["games"] == 0


def test_the_win_can_be_claimed_only_after_the_wait(monkeypatch):
  now = [1000.0]
  monkeypatch.setattr(time, "monotonic", lambda: now[0])
  table = Rooms().open_for_two()
  ana, ben = object(), object()
  table.enter(ana, table.sit(ANA, None))
  table.enter(ben, table.sit(BEN, None))
  table.start("g")
  assert table.claim_wait(SECOND) == rooms.IDLE_SECONDS  # It's the first player's turn.
  assert table.claim_wait(FIRST) is None
  table.leave(ben)
  now[0] += rooms.AWAY_SECONDS - 1
  assert not table.claim(FIRST)
  now[0] += 1
  assert table.claim(FIRST)
  assert (table.winner, table.claimed, table.running) == (FIRST, True, False)


def test_full_rooms_drop_the_emptiest_and_never_one_in_use(monkeypatch):
  monkeypatch.setattr(rooms, "MAX_ROOMS", 2)
  lobby = Rooms()
  busy = lobby.open_for_two()
  busy.enter(object(), FIRST)
  idle = lobby.open_for_two()
  newer = lobby.open_for_two()
  assert (lobby.get(busy.code), lobby.get(idle.code)) == (busy, None)
  newer.enter(object(), FIRST)
  with pytest.raises(RoomsFull):
    lobby.open_for_two()



@pytest.mark.parametrize("public", [False, True])
def test_everyones_history_only_has_friend_games_that_were_listed(tmp_path, monkeypatch, public):
  path = tmp_path / "games.db"
  monkeypatch.setattr(api, "DB_PATH", path)
  with TestClient(api.app) as client:
    code = client.post("/rooms").json()["code"]
    with client.websocket_connect(f"/ws/room/{code}") as ana, client.websocket_connect(f"/ws/room/{code}") as ben:
      join(ana, ANA)
      join(ben, BEN)
      shot = ana.receive_json()
      ana.send_json({"type": "PUBLIC", "public": public})
      ana.receive_json(), ben.receive_json()
      finish({FIRST: ana, SECOND: ben}, shot)
  everyone = api.fetch_games(path, scope_hash=None, viewer_hash=None, page=1, page_size=9)
  assert everyone["total"] == len(everyone["items"]) == int(public)
