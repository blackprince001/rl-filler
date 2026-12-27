import { useEffect, useRef, useState } from "react";
import { ensureSession } from "../lib/api";
import { loseChime, thock, tick, tieChime, winChime } from "../lib/audio";
import { ROOM_WS_URL } from "../lib/config";
import { flood, turned } from "../lib/flood";
import { playerKey } from "../lib/player";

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

    function receive(event) {
      const msg = JSON.parse(event.data);
      if (msg.type === "GONE") {
        left = true;
        setConn("gone");
        return;
      }
      playSounds(before, msg);
      before = msg;
      setConn("open");
      setRoom({
        ...msg,
        claimAt: msg.claim_ms === null ? null : Date.now() + msg.claim_ms,
        board: msg.you === "second" ? turned(msg.board) : msg.board,
      });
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

function playSounds(before, now) {
  if (!before || before.game_id !== now.game_id) return;
  const mover = now.plies % 2 ? "first" : "second";
  if (now.plies > before.plies && mover !== now.you) thock();
  if (!now.winner || before.winner) return;
  if (now.winner === "tie" || !now.you) tieChime();
  else if (now.winner === now.you) winChime();
  else loseChime();
}
