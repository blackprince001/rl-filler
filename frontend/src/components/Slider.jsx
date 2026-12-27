import { Slider as Base } from "@base-ui/react/slider";

export default function Slider({ label, max, value, onChange, valueText }) {
  return (
    <Base.Root value={value} min={0} max={max} onValueChange={onChange} thumbAlignment="edge">
      <Base.Control className="flex h-11 w-full touch-none select-none items-center">
        <Base.Track className="h-3 w-full rounded-full bg-press">
          <Base.Indicator className="rounded-full bg-ink" />
          <Base.Thumb
            aria-label={label}
            getAriaValueText={() => valueText}
            className="h-7 w-7 rounded-full bg-white shadow-[0_1px_3px_rgb(0_0_0/0.3),0_3px_10px_rgb(0_0_0/0.16)] transition-[scale] duration-150 has-[:focus-visible]:outline has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-ink data-[dragging]:scale-110"
          />
        </Base.Track>
      </Base.Control>
    </Base.Root>
  );
}
