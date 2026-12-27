import { useEffect, useRef, useState } from "react";
import { ensureSession } from "../lib/api";
import { loseChime, thock, tick, tieChime, winChime } from "../lib/audio";
import { ROOM_WS_URL } from "../lib/config";
import { flood, handOut, turned } from "../lib/flood";
import { playerKey } from "../lib/player";
import { LAST_MOVE_MS } from "./useFloodGame";

const RECONNECT_MS = 2000;

/**
 * A shared game. Whoever is looking sees their own corner at the bottom right,
 * so for the second player the board is turned around.
 */
export function useRoom(code, watch) {
  const [room, setRoom] = useState(null);
  const [conn, setConn] = useState("connecting");
  const socket = useRef(null);

  useEffect(() => {
    let left = false;
    let reconnect;
    let before = null;
    let reveal;

    function receive(event) {
      const msg = JSON.parse(event.data);
      if (msg.type === "GONE") {
        left = true;
        setConn("gone");
        return;
      }
      clearTimeout(reveal);
      setConn("open");
      const handedOut = justHandedOut(before, msg);
      if (handedOut) {
        const sealed = { ...msg, board: handedOut.board, winner: null, turn: null };
        playSounds(before, sealed);
        show(sealed, handedOut);
        reveal = setTimeout(() => {
          playSounds(sealed, msg);
          show(msg, handedOut);
        }, LAST_MOVE_MS);
      } else {
        playSounds(before, msg);
        show(msg);
      }
      before = msg;
    }

    function show(msg, handedOut) {
      const flipped = msg.you === "second";
      setRoom((r) => ({
        ...msg,
        claimAt: msg.claim_ms === null ? null : Date.now() + msg.claim_ms,
        board: flipped ? turned(msg.board) : msg.board,
        // Later news, such as someone leaving, shouldn't take the explanation away.
        handedOut: handedOut
          ? flipped
            ? { you: handedOut.ai, ai: handedOut.you }
            : handedOut
          : r?.game_id === msg.game_id && msg.winner
            ? r.handedOut
            : null,
      }));
    }

    function connect() {
      const ws = new WebSocket(`${ROOM_WS_URL}/${encodeURIComponent(code)}`);
      socket.current = ws;
      ws.onopen = () => ws.send(JSON.stringify({ type: "JOIN", key: playerKey(), watch }));
      ws.onmessage = receive;
      ws.onclose = () => {
        if (left) return;
        setConn("closed");
        reconnect = setTimeout(connect, RECONNECT_MS);
      };
    }

    // The cookie puts the game in your history. Your seat doesn't depend on it.
    ensureSession().then(() => !left && connect());
    return () => {
      left = true;
      clearTimeout(reconnect);
      clearTimeout(reveal);
      socket.current?.close();
    };
  }, [code, watch]);

  const send = (payload) => socket.current.send(JSON.stringify(payload));

  const play = (color) => {
    tick();
    // Show your own move straight away. The server's copy follows.
    setRoom((r) => ({ ...r, board: flood(r.board, "you", color), turn: r.you === "first" ? "second" : "first" }));
    send({ type: "MOVE", color });
  };

  return {
    room,
    conn,
    play,
    claim: () => send({ type: "CLAIM" }),
    rematch: () => send({ type: "REMATCH" }),
    setPublic: (value) => send({ type: "PUBLIC", public: value }),
  };
}

/** What the move that just ended the game handed out, seen from the first player's side. */
function justHandedOut(before, now) {
  if (!now.winner || now.claimed || before?.game_id !== now.game_id || before.plies !== now.plies - 1) return null;
  const mover = before.turn;
  return handOut(before.board, mover === "first" ? "you" : "ai", now.last[mover], now.board);
}

function playSounds(before, now) {
  if (!before || before.game_id !== now.game_id) return;
  const mover = now.plies % 2 ? "first" : "second";
  if (now.plies > before.plies && mover !== now.you) thock();
  if (!now.winner || before.winner) return;
  if (now.winner === "tie" || !now.you) tieChime();
  else if (now.winner === now.you) winChime();
  else loseChime();
}
