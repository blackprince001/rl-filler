import { useCallback, useEffect, useRef, useState } from "react";
import { ensureSession } from "../lib/api";
import { WS_URL } from "../lib/config";
import { flood, handOut, territoryOf, tilesIn } from "../lib/flood";
import { loseChime, thock, tick, tieChime, winChime } from "../lib/audio";

const RECONNECT_MS = 3000;
// The server answers with both moves at once. Holding the reply back lets your flood land first.
const YOUR_MOVE_MS = 650;
// Long enough to see the last move before the walled-off tiles are handed out.
export const LAST_MOVE_MS = 1600;

const EMPTY = { id: null, level: null, board: null, lastAiMove: null, log: [], handedOut: null, over: false };

/** `level` is who the next game is against. The one on the board keeps the opponent it started with. */
export function useFloodGame(level) {
  const [conn, setConn] = useState("connecting");
  const [game, setGame] = useState(EMPTY);
  const [thinking, setThinking] = useState(false);
  const socket = useRef(null);
  const movedAt = useRef(0);
  const lastPlayed = useRef(null);
  const nextLevel = useRef(level);

  useEffect(() => {
    nextLevel.current = level;
  }, [level]);

  useEffect(() => {
    let left = false;
    let reconnect;
    let reveal;
    let shown = null;

    function receive(msg) {
      setThinking(false);
      if (msg.type === "INIT") {
        shown = msg.board;
        setGame({ ...EMPTY, id: msg.game_id, level: msg.level, board: msg.board });
        return;
      }
      const decision = msg.ai_decision;
      const over = msg.type === "GAME_OVER";
      const yours = flood(shown, "you", lastPlayed.current);
      const handedOut =
        over &&
        (decision
          ? handOut(yours, "ai", decision.chosen_action, msg.board)
          : handOut(shown, "you", lastPlayed.current, msg.board));
      shown = msg.board;
      setGame((g) => ({
        ...g,
        board: handedOut ? handedOut.board : msg.board,
        lastAiMove: msg.last_ai_move,
        handedOut: handedOut || null,
        over: over && !handedOut,
        log: decision
          ? [
              ...g.log,
              {
                turn: g.log.length + 1,
                move: decision.chosen_action,
                qValues: decision.q_values,
                valid: decision.valid_actions,
              },
            ]
          : g.log,
      }));
      if (decision) thock();
      if (handedOut) reveal = setTimeout(finish, LAST_MOVE_MS, msg);
      else if (over) finish(msg);
    }

    function finish({ board, scores: [you, ai] }) {
      setGame((g) => ({ ...g, board, over: true }));
      if (you > ai) winChime();
      else if (you < ai) loseChime();
      else tieChime();
    }

    function connect() {
      const ws = new WebSocket(nextLevel.current ? `${WS_URL}?level=${nextLevel.current}` : WS_URL);
      socket.current = ws;
      ws.onopen = () => setConn("open");
      ws.onclose = () => {
        clearTimeout(reveal);
        setConn("closed");
        reconnect = setTimeout(connect, RECONNECT_MS);
      };
      ws.onmessage = (event) => {
        const msg = JSON.parse(event.data);
        clearTimeout(reveal);
        reveal = setTimeout(receive, Math.max(0, movedAt.current + YOUR_MOVE_MS - Date.now()), msg);
      };
    }

    // The cookie has to exist first, or the server can't tell whose game this is.
    ensureSession().then(() => !left && connect());
    return () => {
      left = true;
      clearTimeout(reconnect);
      clearTimeout(reveal);
      // Leaving the page must not trigger the reconnect, which would start a game nobody plays.
      if (socket.current) socket.current.onclose = null;
      socket.current?.close();
    };
  }, []);

  const send = useCallback((payload) => socket.current.send(JSON.stringify(payload)), []);

  const play = (color) => {
    tick();
    movedAt.current = Date.now();
    lastPlayed.current = color;
    setThinking(true);
    setGame((g) => ({ ...g, board: flood(g.board, "you", color) }));
    send({ type: "MOVE", color });
  };

  const restart = (against = level) => {
    movedAt.current = 0;
    send({ type: "RESET", level: against });
  };

  return { ...game, conn, thinking, play, restart, winner: game.over ? winnerOf(game.board) : null };
}

function winnerOf(board) {
  const lead = tilesIn(territoryOf(board, "you")) - tilesIn(territoryOf(board, "ai"));
  return lead > 0 ? "human" : lead < 0 ? "ai" : "tie";
}
