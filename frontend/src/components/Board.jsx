import { COLORS, ON_COLORS } from "../lib/colors";
import { cornerOf, territoryOf } from "../lib/flood";

const CELL = 60;
const RIPPLE_MS = 28;

/**
 * The human floods from the bottom-right corner, the AI from the top-left.
 * A white line marks the edge of each territory.
 */
export default function Board({ board, thumbnail = false }) {
  const rows = board.length;
  const cols = board[0].length;
  const territories = { ai: territoryOf(board, "ai"), you: territoryOf(board, "you") };

  return (
    <svg
      viewBox={`0 0 ${cols * CELL} ${rows * CELL}`}
      role={thumbnail ? undefined : "img"}
      aria-label={thumbnail ? undefined : "Board. The AI holds the top left, you hold the bottom right."}
      aria-hidden={thumbnail || undefined}
      className={`block h-auto w-full ${thumbnail ? "rounded-xl" : "rounded-3xl"}`}
    >
      {board.map((row, r) =>
        row.map((color, c) => {
          const step = Math.max(territories.ai[r][c], territories.you[r][c], 0);
          return (
            <rect
              key={`${r}-${c}`}
              className="cell"
              x={c * CELL}
              y={r * CELL}
              width={CELL}
              height={CELL}
              fill={COLORS[color]}
              style={{ transitionDelay: `${step * RIPPLE_MS}ms` }}
            />
          );
        }),
      )}
      {Object.entries(territories).map(([player, territory]) => {
        const path = coastline(territory);
        const [r, c] = cornerOf(board, player);
        return (
          <g key={player}>
            <path key={path} className="coast" d={path} stroke="#fff" strokeWidth={thumbnail ? 7 : 5} />
            {!thumbnail && (
              <text
                x={(c + 0.5) * CELL}
                y={(r + 0.5) * CELL + 1}
                textAnchor="middle"
                dominantBaseline="central"
                fontSize={19}
                fill={ON_COLORS[board[r][c]]}
                className="font-display font-medium"
              >
                {player === "ai" ? "AI" : "You"}
              </text>
            )}
          </g>
        );
      })}
    </svg>
  );
}

/** Every edge where a territory meets a tile it doesn't hold. The board's own rim is left out. */
function coastline(territory) {
  const lines = [];
  territory.forEach((row, r) =>
    row.forEach((step, c) => {
      const held = step >= 0;
      const right = row[c + 1];
      const below = territory[r + 1]?.[c];
      if (right !== undefined && right >= 0 !== held) lines.push(`M${(c + 1) * CELL} ${r * CELL}v${CELL}`);
      if (below !== undefined && below >= 0 !== held) lines.push(`M${c * CELL} ${(r + 1) * CELL}h${CELL}`);
    }),
  );
  return lines.join("");
}
