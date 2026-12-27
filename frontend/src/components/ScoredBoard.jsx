import { tilesIn, territoryOf } from "../lib/flood";
import Board from "./Board";
import RollingNumber from "./RollingNumber";

/** Each score sits beside the corner its player floods from. */
export default function ScoredBoard({ board, active, status, names, note }) {
  return (
    <div className="mx-auto flex w-full max-w-[400px] flex-col gap-3">
      <div className="flex items-end justify-between gap-4">
        <Score name={names?.ai ?? "AI"} tiles={tilesIn(territoryOf(board, "ai"))} active={active === "ai"} />
      </div>
      <Board board={board} names={names} />
      <div className="flex items-center justify-between gap-4">
        <p aria-live="polite" className="text-xl font-semibold">
          {status}
        </p>
        <Score name={names?.you ?? "You"} tiles={tilesIn(territoryOf(board, "you"))} active={active === "you"} />
      </div>
      {note && <p className="text-center text-muted">{note}</p>}
    </div>
  );
}

function Score({ name, tiles, active }) {
  return (
    <div className="flex items-center gap-3">
      <span className={`text-lg font-semibold transition-colors ${active ? "text-ink" : "text-muted"}`}>{name}</span>
      <span className="font-display text-5xl font-medium">
        <RollingNumber value={tiles} />
      </span>
    </div>
  );
}
