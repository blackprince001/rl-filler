import asyncio
import hashlib
import os
import secrets
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import (
  Cookie,
  FastAPI,
  HTTPException,
  Response,
  WebSocket,
  WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
  sys.path.insert(0, project_root)

from backend.agents import DEFAULT_LEVEL, Agent, load_agents
from backend.boards import AI, Boards
from backend.core_game import FloodItGame
from backend.rooms import FIRST, GONE, SECOND, Room, Rooms, RoomsFull
from backend.telemetry import FRIEND, Telemetry, fetch_game, fetch_games, fetch_stats

CLIENT_COOKIE = "rlfiller_client"
CLIENT_SALT = os.environ.get("RL_FILLER_CLIENT_SALT", "dev-salt-not-for-prod")
DB_PATH = Path(os.environ.get("RL_FILLER_DB", "backend/data/telemetry.db"))

# Cross-site cookies (Vercel frontend ↔ Railway API) need SameSite=None + Secure.
COOKIE_SAMESITE = os.environ.get("RL_FILLER_COOKIE_SAMESITE", "none").lower()
COOKIE_SECURE = os.environ.get("RL_FILLER_COOKIE_SECURE", "1") == "1"
COOKIE_MAX_AGE = 60 * 60 * 24 * 365  # 1 year

_RAW_ORIGINS = os.environ.get("ALLOWED_ORIGINS", "*")
ALLOWED_ORIGINS = [o.strip() for o in _RAW_ORIGINS.split(",") if o.strip()] or ["*"]


def _hash_client(cookie: str | None) -> str | None:
  if cookie is None:
    return None
  return hashlib.sha256(f"{cookie}{CLIENT_SALT}".encode()).hexdigest()[:16]


def _new_client_token() -> str:
  return secrets.token_urlsafe(16)


def _new_game_id() -> str:
  return f"g_{secrets.token_urlsafe(9)}"


@asynccontextmanager
async def lifespan(app: FastAPI):
  app.state.telemetry = Telemetry(DB_PATH)
  await app.state.telemetry.start()
  app.state.rooms = Rooms()
  try:
    yield
  finally:
    await app.state.telemetry.stop()


app = FastAPI(lifespan=lifespan)
app.add_middleware(
  CORSMiddleware,
  allow_origins=ALLOWED_ORIGINS,
  allow_credentials=True,
  allow_methods=["*"],
  allow_headers=["*"],
)


agents = load_agents()


# ── HTTP endpoints ────────────────────────────────────────────────────────
@app.get("/healthz")
async def healthz():
  return {"ok": True}


@app.get("/levels")
async def levels():
  """The opponents on offer, weakest first, with ratings from playing each other."""
  return {
    "default": DEFAULT_LEVEL,
    "items": [
      {"level": a.level, "name": a.name, "about": a.about, "rating": a.rating}
      for a in agents.values()
    ],
  }


def _set_client_cookie(response: Response) -> str:
  token = _new_client_token()
  response.set_cookie(
    CLIENT_COOKIE,
    token,
    max_age=COOKIE_MAX_AGE,
    samesite=COOKIE_SAMESITE,  # type: ignore[arg-type]
    secure=COOKIE_SECURE,
    httponly=False,
    path="/",
  )
  return token


@app.post("/session")
async def session(
  response: Response,
  rlfiller_client: str | None = Cookie(default=None),
):
  """Ensure the browser carries a client cookie before opening the WS."""
  if rlfiller_client is None:
    _set_client_cookie(response)
    return {"created": True}
  return {"created": False}


@app.get("/games")
async def games_list(
  scope: str = "mine",
  page: int = 1,
  page_size: int = 24,
  rlfiller_client: str | None = Cookie(default=None),
):
  viewer = _hash_client(rlfiller_client)
  if scope == "mine" and viewer is None:
    return {"total": 0, "page": page, "page_size": page_size, "items": []}
  return fetch_games(
    DB_PATH,
    scope_hash=viewer if scope == "mine" else None,
    viewer_hash=viewer,
    page=page,
    page_size=page_size,
  )


@app.get("/games/{game_id}")
async def game_detail(
  game_id: str,
  response: Response,
  scope: str = "mine",
  rlfiller_client: str | None = Cookie(default=None),
):
  viewer = _hash_client(rlfiller_client)
  if scope != "all" and viewer is None:
    response.status_code = 404
    return {"error": "not_found"}
  g = fetch_game(
    DB_PATH,
    game_id=game_id,
    scope_hash=None if scope == "all" else viewer,
    viewer_hash=viewer,
  )
  if g is None:
    response.status_code = 404
    return {"error": "not_found"}
  return g


@app.get("/stats")
async def stats(
  scope: str = "mine",
  rlfiller_client: str | None = Cookie(default=None),
):
  if scope == "mine":
    h = _hash_client(rlfiller_client)
    if h is None:
      return {"totals": {"games": 0}, "recent": []}
    return fetch_stats(DB_PATH, scope_hash=h)
  return fetch_stats(DB_PATH, scope_hash=None)


# ── Game session helpers ──────────────────────────────────────────────────
def build_state(game: FloodItGame, msg_type: str, game_id: str, level: str, ai_decision_info=None):
  ai_score, you_score = game.get_score()
  ai_mask, you_mask = game.get_territory_masks()
  payload = {
    "type": msg_type,
    "game_id": game_id,
    "level": level,
    "board": game.board.tolist(),
    "scores": [int(you_score), int(ai_score)],
    "you_territory": you_mask.tolist(),
    "ai_territory": ai_mask.tolist(),
    "last_you_move": game.last_p2_move,
    "last_ai_move": game.last_p1_move,
  }
  if ai_decision_info is not None:
    payload["ai_decision"] = ai_decision_info
  return payload


def pick_ai_move(game: FloodItGame, agent: Agent):
  boards = Boards.from_grids(game.board[None], AI, banned=np.array([game.last_p2_move]))
  color, scores = agent.choose(boards)
  return color, {
    "q_values": scores,
    "chosen_action": color,
    "valid_actions": [c for c in range(6) if scores[c] is not None],
  }


@app.websocket("/ws/game")
async def game_endpoint(websocket: WebSocket, level: str = DEFAULT_LEVEL):
  await websocket.accept()
  telemetry: Telemetry = app.state.telemetry
  client_hash = _hash_client(websocket.cookies.get(CLIENT_COOKIE))

  agent = agents.get(level, agents[DEFAULT_LEVEL])
  game = FloodItGame()
  game_id = _new_game_id()
  ply = 0
  ended = False
  rooms: Rooms = app.state.rooms
  room = rooms.open_against_ai(game, agent.level)

  def start_new_game(initial_board: list[list[int]]):
    nonlocal game_id, ply, ended
    game_id = _new_game_id()
    ply = 0
    ended = False
    telemetry.record_game_start(
      game_id=game_id,
      client_id_hash=client_hash,
      initial_board=initial_board,
      level=agent.level,
    )
    room.level = agent.level
    room.start(game_id)

  def log_move(side: str, color: int, q_values: list[float] | None):
    nonlocal ply
    ply += 1
    ai_score, you_score = game.get_score()
    telemetry.record_move(
      game_id=game_id,
      ply=ply,
      side=side,
      color=color,
      board_after=game.board.tolist(),
      score_you=int(you_score),
      score_ai=int(ai_score),
      q_values=q_values,
    )

  def finalize(winner_scores):
    nonlocal ended
    if ended:
      return
    ended = True
    you, ai = int(winner_scores[0]), int(winner_scores[1])
    winner = "human" if you > ai else "ai" if ai > you else "tie"
    telemetry.record_game_end(
      game_id=game_id,
      winner=winner,
      final_score_you=you,
      final_score_ai=ai,
      total_plies=ply,
    )

  try:
    start_new_game(game.board.tolist())
    await websocket.send_json(build_state(game, "INIT", game_id, agent.level))

    while True:
      data = await websocket.receive_json()

      if data.get("type") == "RESET":
        # If a game was in progress and not finalized, leave its row open;
        # the client explicitly abandoned it. Start fresh.
        agent = agents.get(data.get("level"), agent)
        game.reset()
        start_new_game(game.board.tolist())
        await room.tell_everyone()
        await websocket.send_json(build_state(game, "INIT", game_id, agent.level))
        continue

      if data.get("type") != "MOVE":
        continue

      user_color = int(data["color"])
      if ended or not game.play_move(user_color, is_player_1=False):
        continue
      room.played(FIRST)
      if game.is_game_over():
        log_move("you", user_color, None)
        finalize(game.get_score()[::-1])  # get_score = (ai, you); we want (you, ai)
        await websocket.send_json(build_state(game, "GAME_OVER", game_id, agent.level))
        await room.tell_everyone()
        continue
      log_move("you", user_color, None)
      await room.tell_everyone()

      # Looking ahead takes long enough to hold up everyone else's game.
      ai_color, decision = await asyncio.to_thread(pick_ai_move, game, agent)
      game.play_move(ai_color, is_player_1=True)
      room.played(SECOND)
      over = game.is_game_over()
      log_move("ai", ai_color, decision["q_values"])
      if over:
        finalize(game.get_score()[::-1])
      await websocket.send_json(
        build_state(game, "GAME_OVER" if over else "UPDATE", game_id, agent.level, decision)
      )
      await room.tell_everyone()

  except WebSocketDisconnect:
    return
  finally:
    rooms.close(room)
    rooms.say(room.send_everyone_home())


# ── Games between two people, and watching ────────────────────────────────
@app.post("/rooms")
async def open_room():
  try:
    return {"code": app.state.rooms.open_for_two().code}
  except RoomsFull:
    raise HTTPException(503, "Too many games are open right now.") from None


@app.get("/rooms")
async def rooms_to_watch():
  return {
    "items": [
      {key: shot[key] for key in ("code", "level", "board", "scores", "plies", "watchers")}
      for shot in (room.snapshot(None) for room in app.state.rooms.to_watch()[:24])
    ]
  }


def start_between_two(room: Room, telemetry: Telemetry) -> None:
  room.start(_new_game_id())
  telemetry.record_game_start(
    game_id=room.game_id,
    client_id_hash=room.clients[FIRST],
    opponent_id_hash=room.clients[SECOND],
    initial_board=room.game.board.tolist(),
    level=FRIEND,
  )


def record_end_between_two(room: Room, telemetry: Telemetry) -> None:
  second, first = room.game.get_score()
  telemetry.record_game_end(
    game_id=room.game_id,
    winner={FIRST: "human", SECOND: "ai", "tie": "tie"}[room.winner],
    final_score_you=int(first),
    final_score_ai=int(second),
    total_plies=room.plies,
    end_reason="claimed" if room.claimed else "played",
    listed=room.public,
  )


def act(room: Room, seat: str, data: dict, telemetry: Telemetry) -> bool:
  """Do what a seated player asked. Returns whether anything changed."""
  match data.get("type"):
    case "MOVE":
      color = data.get("color")
      if color not in range(6) or not room.play(seat, color):
        return False
      second, first = room.game.get_score()
      telemetry.record_move(
        game_id=room.game_id,
        ply=room.plies,
        side="you" if seat == FIRST else "ai",
        color=color,
        board_after=room.game.board.tolist(),
        score_you=int(first),
        score_ai=int(second),
        q_values=None,
      )
      if room.winner:
        record_end_between_two(room, telemetry)
    case "CLAIM":
      if not room.claim(seat):
        return False
      record_end_between_two(room, telemetry)
    case "REMATCH":
      if room.winner is None:
        return False
      room.rematch.add(seat)
      if len(room.rematch) == 2:
        room.swap_seats()
        room.game.reset()
        start_between_two(room, telemetry)
    case "PUBLIC":
      room.public = data.get("public") is True
    case _:
      return False
  return True


@app.websocket("/ws/room/{code}")
async def room_endpoint(websocket: WebSocket, code: str):
  """The first message is {"type": "JOIN", "key": ..., "watch": bool}.

  The key is a secret the browser made up. It gets the same seat back after a
  refresh, and works where the browser blocks our cookie.
  """
  await websocket.accept()
  telemetry: Telemetry = app.state.telemetry
  room = app.state.rooms.get(code)
  if room is None:
    await websocket.send_json(GONE)
    await websocket.close()
    return

  try:
    join = await websocket.receive_json()
    key = join.get("key")
    seat = None
    if room.level is None and isinstance(key, str) and 16 <= len(key) <= 64:
      client = _hash_client(websocket.cookies.get(CLIENT_COOKIE))
      seat = room.seat_of(key) if join.get("watch") else room.sit(key, client)
    room.enter(websocket, seat)
    if room.level is None and room.game_id is None and len(room.keys) == 2:
      start_between_two(room, telemetry)
    await room.tell_everyone()

    while True:
      data = await websocket.receive_json()
      # Seats swap for a rematch, so look this up each time.
      seat = room.sockets.get(websocket)
      if seat and act(room, seat, data, telemetry):
        await room.tell_everyone()
  except WebSocketDisconnect:
    return
  finally:
    room.leave(websocket)
    app.state.rooms.say(room.tell_everyone())
