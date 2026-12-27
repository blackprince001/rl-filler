import { useEffect, useState } from "react";
import AiThinking from "../components/AiThinking";
import { IconButton } from "../components/Button";
import Notice from "../components/Notice";
import ScoredBoard from "../components/ScoredBoard";
import Select from "../components/Select";
import Shell from "../components/Shell";
import Slider from "../components/Slider";
import { useFetched } from "../hooks/useFetched";
import { fetchGame } from "../lib/api";
import { handOut, turned } from "../lib/flood";
import { COLOR_NAMES } from "../lib/colors";
import { againstAi, handOutLabel, seenBy } from "../lib/labels";

const SPEEDS = [
  { value: 1500, label: "0.5×" },
  { value: 1000, label: "0.75×" },
  { value: 700, label: "1×" },
  { value: 400, label: "1.75×" },
  { value: 200, label: "3×" },
];

export default function ReplayPage({ matchId, scope }) {
  const game = useFetched(`${matchId}-${scope}`, () => fetchGame(matchId, { scope }));

  return (
    <Shell page="history">
      {game === undefined && <Notice>Loading…</Notice>}
      {game === null && (
        <Notice>
          Couldn't find that game.{" "}
          <a href={`#/history?scope=${scope}`} className="font-semibold text-ink underline underline-offset-4">
            Back to history
          </a>
        </Notice>
      )}
      {game && <Replay key={matchId} game={game} />}
    </Shell>
  );
}

function Replay({ game }) {
  const { moves } = game;
  const last = moves.at(-1);
  const handedOut =
    last && handOut(moves.at(-2)?.board_after ?? game.initial_board, last.side, last.color, last.board_after);
  // Handing out the walled-off tiles is a step of its own, after the last move.
  const steps = moves.length + (handedOut ? 1 : 0);
  const [ply, setPly] = useState(0);
  const [running, setRunning] = useState(false);
  const [speed, setSpeed] = useState(700);
  const playing = running && ply < steps;

  useEffect(() => {
    if (!playing) return;
    const timer = setTimeout(() => setPly(ply + 1), speed);
    return () => clearTimeout(timer);
  }, [playing, ply, speed]);

  const jumpTo = (next) => {
    setRunning(false);
    setPly(Math.max(0, Math.min(steps, next)));
  };

  const togglePlay = () => {
    if (ply === steps) setPly(0);
    setRunning(!playing);
  };

  const ended = ply === steps;
  const move = moves[ply - 1];
  const sealed = handedOut && ply === moves.length;
  const board = ply === 0 ? game.initial_board : sealed ? handedOut.board : (move ?? last).board_after;
  const friends = game.level === "friend";
  const flipped = game.viewer === "second";
  const { result } = seenBy(game);
  const names = (friends
    ? game.viewer
      ? { you: "You", ai: "Friend" }
      : { you: "Player 1", ai: "Player 2" }
    : game.level && againstAi(game.level)) || { you: "You", ai: "AI" };
  const mover = move && (friends ? names[flipped === (move.side === "you") ? "ai" : "you"] : move.side === "you" ? "You" : "AI");
  const decisions = moves
    .slice(0, ply)
    .filter((m) => m.side === "ai")
    .map((m, i) => ({ turn: i + 1, move: m.color, qValues: m.q_values }))
    .filter((e) => e.qValues);

  return (
    <div className="grid items-start gap-8 lg:grid-cols-[minmax(0,1fr)_22rem]">
      <div className="flex flex-col gap-5">
        <ScoredBoard
          board={flipped ? turned(board) : board}
          active={move && (flipped ? { you: "ai", ai: "you" }[move.side] : move.side)}
          names={names}
          status={ended ? result : sealed ? "All walled off" : ""}
          note={
            handedOut &&
            (sealed || ended) &&
            handOutLabel(flipped ? { you: handedOut.ai, ai: handedOut.you } : handedOut, names)
          }
        />
        <section className="flex flex-col gap-2 rounded-3xl bg-tile p-4 sm:p-5">
          <div className="flex justify-between gap-4">
            <span className="font-semibold">
              {move
                ? `${mover} played ${COLOR_NAMES[move.color].toLowerCase()}`
                : ply === 0
                  ? "Start of the game"
                  : "Walled-off tiles handed out"}
            </span>
            <span className="tabular-nums text-muted">
              {ply} of {steps}
            </span>
          </div>
          <Slider
            label="Position in the game"
            max={steps}
            value={ply}
            onChange={jumpTo}
            valueText={`Step ${ply} of ${steps}`}
          />
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center">
              <IconButton icon="start" label="Go to start" onClick={() => jumpTo(0)} />
              <IconButton icon="back" label="Step back" onClick={() => jumpTo(ply - 1)} />
              <IconButton
                icon={playing ? "pause" : "play"}
                label={playing ? "Pause" : "Play"}
                look="primary"
                onClick={togglePlay}
              />
              <IconButton icon="forward" label="Step forward" onClick={() => jumpTo(ply + 1)} />
              <IconButton icon="end" label="Go to end" onClick={() => jumpTo(steps)} />
            </div>
            <Select label="Speed" options={SPEEDS} value={speed} onChange={setSpeed} />
          </div>
        </section>
      </div>
      {!friends && <AiThinking entries={decisions} />}
    </div>
  );
}
