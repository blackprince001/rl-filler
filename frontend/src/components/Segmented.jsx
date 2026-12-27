export default function Segmented({ label, options, value, onChange, disabled }) {
  const index = options.findIndex((o) => o.value === value);
  return (
    <div
      role="group"
      aria-label={label}
      className="relative inline-grid auto-cols-fr grid-flow-col rounded-2xl bg-press p-1"
    >
      {index >= 0 && (
        <span
          aria-hidden="true"
          className="absolute inset-y-1 left-1 rounded-xl bg-raised shadow-raised transition-transform duration-200 ease-out"
          style={{
            width: `calc((100% - 0.5rem) / ${options.length})`,
            transform: `translateX(${index * 100}%)`,
          }}
        />
      )}
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          disabled={disabled}
          aria-pressed={o.value === value}
          onClick={() => onChange(o.value)}
          className={`relative min-h-9 whitespace-nowrap rounded-xl px-3.5 text-[15px] font-semibold transition-colors ${
            o.value === value ? "text-ink" : "text-muted hover:text-ink"
          }`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}
