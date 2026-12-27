import Segmented from "./Segmented";

/** How strong an opponent to play. Ratings come from the agents playing each other. */
export default function LevelPicker({ levels, value, onChange, disabled, note }) {
  const shown = levels.find((l) => l.level === value) ?? levels[0];
  return (
    <section aria-label="Difficulty" className="mx-auto flex w-full max-w-[400px] flex-col gap-2 text-center">
      <Segmented
        label="Difficulty"
        options={levels.map((l) => ({ value: l.level, label: l.name }))}
        value={shown.level}
        onChange={onChange}
        disabled={disabled}
      />
      <p aria-live="polite" className="text-pretty text-[15px] text-muted">
        {note || `${shown.about} Rated ${shown.rating}.`}
      </p>
    </section>
  );
}
