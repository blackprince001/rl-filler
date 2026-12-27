const DIGITS = "0123456789".split("");

export default function RollingNumber({ value }) {
  const digits = String(value).split("");
  return (
    <span className="inline-flex h-[1em] overflow-hidden leading-none">
      <span className="sr-only">{value}</span>
      {digits.map((d, i) => (
        <span
          // Keyed from the right, so the units column stays put when 9 becomes 10.
          key={digits.length - i}
          aria-hidden="true"
          className="relative"
        >
          {/* The hidden digit sets the width, since DynaPuff's numerals vary. */}
          <span className="invisible">{d}</span>
          <span
            className="absolute inset-x-0 top-0 flex flex-col items-center transition-transform duration-500 ease-[cubic-bezier(0.2,0.8,0.2,1)]"
            style={{ transform: `translateY(-${d}em)` }}
          >
            {DIGITS.map((n) => (
              <span key={n} className="h-[1em]">
                {n}
              </span>
            ))}
          </span>
        </span>
      ))}
    </span>
  );
}
