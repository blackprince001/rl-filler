import { useState } from "react";
import { COLORS, COLOR_NAMES } from "../lib/colors";

/** What the network scored each colour, for the latest turn or any earlier one. */
export default function AiThinking({ entries }) {
  const [picked, setPicked] = useState(null);
  const shown = entries.find((e) => e.turn === picked) ?? entries.at(-1);

  if (!shown) {
    return (
      <section className="rounded-3xl bg-tile p-6">
        <h2 className="text-lg font-semibold">How the AI decides</h2>
        <p className="mt-1 text-muted">It scores all six colours before each move. The scores show up here.</p>
      </section>
    );
  }

  return (
    <section className="flex flex-col gap-5 rounded-3xl bg-tile p-6">
      <div>
        <h2 className="text-lg font-semibold">
          Turn {shown.turn}: AI played {COLOR_NAMES[shown.move].toLowerCase()}
        </h2>
        <p className="text-muted">The taller the bar, the better it rated that colour.{shown.valid && " The rest weren't allowed."}</p>
      </div>
      <Scores entry={shown} />
      {entries.length > 1 && (
        <ol aria-label="AI turns" className="flex flex-wrap gap-1.5">
          {entries.map((e) => (
            <li key={e.turn}>
              <button
                type="button"
                onClick={() => setPicked(e.turn === entries.at(-1).turn ? null : e.turn)}
                aria-current={e === shown ? "true" : undefined}
                aria-label={`Turn ${e.turn}, ${COLOR_NAMES[e.move].toLowerCase()}`}
                className={`flex h-9 w-9 items-center justify-center rounded-xl transition-colors ${
                  e === shown ? "bg-raised shadow-raised" : "hover:bg-press"
                }`}
              >
                <span className="h-5 w-5 rounded-md" style={{ backgroundColor: COLORS[e.move] }} />
              </button>
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}

function Scores({ entry }) {
  // Newer games leave out the score of a colour that wasn't allowed.
  const scored = entry.qValues.filter((q) => q !== null);
  const low = Math.min(...scored);
  const range = Math.max(...scored) - low || 1;
  return (
    <ol className="grid grid-cols-6 gap-2">
      {entry.qValues.map((q, i) => {
        const chosen = i === entry.move;
        const playable = q !== null && (!entry.valid || entry.valid.includes(i));
        return (
          <li key={i} className="flex flex-col items-center gap-2">
            <div className="flex h-28 w-full items-end">
              <span
                className={`w-full rounded-xl transition-[height,opacity] duration-300 ${chosen ? "" : "opacity-35"}`}
                style={{ height: q === null ? 0 : `${14 + ((q - low) / range) * 86}%`, backgroundColor: COLORS[i] }}
              />
            </div>
            <span
              title={playable ? undefined : "Not allowed that turn"}
              className={`text-sm tabular-nums ${chosen ? "font-semibold" : "text-muted"} ${playable || q === null ? "" : "line-through"}`}
            >
              {q === null ? "–" : q.toFixed(1)}
            </span>
          </li>
        );
      })}
    </ol>
  );
}
