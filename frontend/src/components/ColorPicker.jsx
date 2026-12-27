import { COLORS, COLOR_NAMES } from "../lib/colors";

/** Colours that can't be played shrink away instead of being crossed out. */
export default function ColorPicker({ blocked, waiting, faded = false, onPick }) {
  return (
    <div role="group" aria-label="Pick a colour" className={`mx-auto grid w-full max-w-[400px] grid-cols-6 gap-2 transition-opacity duration-200 ${faded ? "opacity-35" : ""}`}>
      {COLORS.map((color, i) => {
        const reason = blocked[i];
        return (
          <button
            key={color}
            type="button"
            onClick={() => onPick(i)}
            disabled={waiting || Boolean(reason)}
            aria-label={reason ? `${COLOR_NAMES[i]}, ${reason}` : COLOR_NAMES[i]}
            title={reason ? `${COLOR_NAMES[i]}: ${reason}` : COLOR_NAMES[i]}
            className="group flex aspect-square items-center justify-center rounded-2xl"
          >
            <span
              className={`h-full w-full rounded-2xl transition-transform duration-200 ease-out ${
                reason ? "scale-[0.36]" : "group-enabled:group-hover:scale-105 group-enabled:group-active:scale-95"
              }`}
              style={{ backgroundColor: color }}
            />
          </button>
        );
      })}
    </div>
  );
}
