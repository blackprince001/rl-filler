"""Games that more than one browser can see: two people playing, or anyone watching."""

from __future__ import annotations

import asyncio
import secrets
import time
from collections.abc import Coroutine
from dataclasses import dataclass, field

from fastapi import WebSocket

from backend.core_game import FloodItGame

FIRST, SECOND = "first", "second"  # First holds the bottom-right corner and opens.
AWAY_SECONDS = 60  # How long someone can be gone before the other may claim the win.
IDLE_SECONDS = 300  # The same, for someone still here who won't move.
KEEP_SECONDS = 3600  # An empty room waits this long for its players to come back.
MAX_ROOMS = 500
SEND_SECONDS = 2
GONE = {"type": "GONE"}


def other(seat: str) -> str:
  return SECOND if seat == FIRST else FIRST


class RoomsFull(Exception):
  pass


@dataclass
class Room:
  code: str
  game: FloodItGame
  public: bool = False
  level: str | None = None  # Who the AI is, or None between two people.
  game_id: str | None = None
  # Each seat belongs to whoever holds its key, so a refresh doesn't lose it.
  keys: dict[str, str] = field(default_factory=dict)
  clients: dict[str, str | None] = field(default_factory=dict)
  sockets: dict[WebSocket, str | None] = field(default_factory=dict)
  turn: str = FIRST
  plies: int = 0
  winner: str | None = None
  claimed: bool = False
  rematch: set[str] = field(default_factory=set)
  turn_since: float = field(default_factory=time.monotonic)
  away_since: dict[str, float] = field(default_factory=dict)
  empty_since: float | None = field(default_factory=time.monotonic)

  @property
  def running(self) -> bool:
    return self.game_id is not None and self.winner is None

  @property
  def watchers(self) -> int:
    return sum(seat is None for seat in self.sockets.values())

  def seat_of(self, key: str) -> str | None:
    return next((seat for seat, held in self.keys.items() if held == key), None)

  def sit(self, key: str, client: str | None) -> str | None:
    """The seat this key holds, or a free one, or None if the game is full."""
    if seat := self.seat_of(key):
      return seat
    seat = next((s for s in (FIRST, SECOND) if s not in self.keys), None)
    if seat:
      self.keys[seat] = key
      self.clients[seat] = client
    return seat

  def enter(self, socket: WebSocket, seat: str | None) -> None:
    self.sockets[socket] = seat
    self.empty_since = None
    if seat:
      self.away_since.pop(seat, None)

  def leave(self, socket: WebSocket) -> None:
    seat = self.sockets.pop(socket, None)
    if seat and seat not in self.sockets.values():
      self.away_since[seat] = time.monotonic()
    if not self.sockets:
      self.empty_since = time.monotonic()

  def start(self, game_id: str) -> None:
    self.game_id = game_id
    self.turn = FIRST
    self.plies = 0
    self.winner = None
    self.claimed = False
    self.rematch.clear()
    self.turn_since = time.monotonic()

  def swap_seats(self) -> None:
    """Going first is an edge, so it changes hands for a rematch."""
    self.keys = {other(seat): key for seat, key in self.keys.items()}
    self.clients = {other(seat): client for seat, client in self.clients.items()}
    self.away_since = {other(seat): since for seat, since in self.away_since.items()}
    self.sockets = {s: seat and other(seat) for s, seat in self.sockets.items()}

  def play(self, seat: str, color: int) -> bool:
    if not self.running or self.turn != seat:
      return False
    if not self.game.play_move(color, is_player_1=seat == SECOND):
      return False
    self.played(seat)
    return True

  def played(self, seat: str) -> None:
    """Move things along after `seat` has moved, ending the game if that settled it."""
    self.plies += 1
    self.turn = other(seat)
    self.turn_since = time.monotonic()
    if self.game.is_game_over():
      self.game.settle()
      second, first = self.game.get_score()
      self.winner = FIRST if first > second else SECOND if second > first else "tie"

  def claim_wait(self, seat: str) -> float | None:
    """Seconds until `seat` may claim the win, or None if the other player is keeping up."""
    if not self.running:
      return None
    them, now = other(seat), time.monotonic()
    waits = []
    if them in self.away_since:
      waits.append(self.away_since[them] + AWAY_SECONDS - now)
    if self.turn == them:
      waits.append(self.turn_since + IDLE_SECONDS - now)
    return max(0.0, min(waits)) if waits else None

  def claim(self, seat: str) -> bool:
    if self.claim_wait(seat) != 0:
      return False
    self.winner = seat
    self.claimed = True
    return True

  def snapshot(self, seat: str | None) -> dict:
    second, first = self.game.get_score()
    wait = self.claim_wait(seat) if seat and not self.level else None
    return {
      "type": "ROOM",
      "code": self.code,
      "public": self.public,
      "level": self.level,
      "game_id": self.game_id,
      "you": seat,
      "board": self.game.board.tolist(),
      "scores": {FIRST: int(first), SECOND: int(second)},
      "turn": self.turn if self.running else None,
      "last": {FIRST: self.game.last_p2_move, SECOND: self.game.last_p1_move},
      "plies": self.plies,
      "seated": {s: s in self.keys for s in (FIRST, SECOND)},
      "here": {s: s in self.keys and s not in self.away_since for s in (FIRST, SECOND)},
      "watchers": self.watchers,
      "winner": self.winner,
      "claimed": self.claimed,
      "claim_ms": None if wait is None else round(wait * 1000),
      "rematch": sorted(self.rematch),
    }

  async def tell_everyone(self) -> None:
    async def tell(socket: WebSocket, seat: str | None) -> None:
      try:
        await asyncio.wait_for(socket.send_json(self.snapshot(seat)), SEND_SECONDS)
      except Exception:
        # Gone or stuck. Its own handler notices the disconnect and tidies up.
        self.leave(socket)

    await asyncio.gather(*(tell(s, seat) for s, seat in list(self.sockets.items())))

  async def send_everyone_home(self) -> None:
    for socket in list(self.sockets):
      try:
        await asyncio.wait_for(socket.send_json(GONE), SEND_SECONDS)
        await socket.close()
      except Exception:
        self.leave(socket)


class Rooms:
  def __init__(self) -> None:
    self._rooms: dict[str, Room] = {}
    self._farewells: set[asyncio.Task] = set()

  def get(self, code: str) -> Room | None:
    return self._rooms.get(code)

  def open_against_ai(self, game: FloodItGame, level: str) -> Room:
    """A window onto someone's game against the AI. It lasts as long as their connection."""
    return self._add(Room(secrets.token_urlsafe(8), game, public=True, level=level))

  def open_for_two(self) -> Room:
    self._make_space()
    return self._add(Room(secrets.token_urlsafe(8), FloodItGame()))

  def close(self, room: Room) -> None:
    self._rooms.pop(room.code, None)

  def to_watch(self) -> list[Room]:
    """Public games under way, the most watched first."""
    live = [r for r in self._rooms.values() if r.public and r.running and r.plies]
    return sorted(live, key=lambda r: (-r.watchers, -r.plies))

  def say(self, farewell: Coroutine) -> None:
    """Send news of a departure. The leaver's own handler may be cancelled before it's sent."""
    task = asyncio.create_task(farewell)
    self._farewells.add(task)
    task.add_done_callback(self._farewells.discard)

  def _add(self, room: Room) -> Room:
    self._rooms[room.code] = room
    return room

  def _make_space(self) -> None:
    now = time.monotonic()
    for_two = [r for r in self._rooms.values() if r.level is None]
    empty = sorted((r for r in for_two if r.empty_since is not None), key=lambda r: r.empty_since)
    room_count = len(for_two)
    for room in empty:
      if room_count >= MAX_ROOMS or now - room.empty_since > KEEP_SECONDS:
        self.close(room)
        room_count -= 1
    if room_count >= MAX_ROOMS:
      raise RoomsFull
