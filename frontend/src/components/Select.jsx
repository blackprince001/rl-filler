import { Select as Base } from "@base-ui/react/select";
import Icon from "./Icon";

export default function Select({ label, options, value, onChange, className = "" }) {
  return (
    <Base.Root items={options} value={value} onValueChange={onChange}>
      <div className={`flex items-center gap-3 ${className}`}>
        <Base.Label className="text-sm text-muted">{label}</Base.Label>
        <Base.Trigger className="flex min-h-11 min-w-28 items-center gap-2 rounded-2xl bg-raised pl-4 pr-3 text-left font-semibold shadow-raised transition-colors hover:bg-press">
          <Base.Value className="flex-1 truncate" />
          <Base.Icon className="text-muted transition-transform duration-150 data-[popup-open]:rotate-180">
            <Icon name="chevron" />
          </Base.Icon>
        </Base.Trigger>
      </div>
      <Base.Portal>
        <Base.Positioner className="z-50 outline-none" sideOffset={8} align="end" alignItemWithTrigger={false}>
          <Base.Popup className="max-h-[var(--available-height)] min-w-[var(--anchor-width)] origin-[var(--transform-origin)] overflow-y-auto rounded-3xl bg-raised p-2 shadow-pop outline-none transition-[transform,opacity] duration-150 ease-out data-[ending-style]:scale-[0.97] data-[starting-style]:scale-[0.97] data-[ending-style]:opacity-0 data-[starting-style]:opacity-0">
            <Base.List>
              {options.map((o) => (
                <Base.Item
                  key={o.value}
                  value={o.value}
                  className="flex min-h-11 cursor-default items-center justify-between gap-4 rounded-2xl px-3 font-semibold outline-none data-[highlighted]:bg-press"
                >
                  <Base.ItemText>{o.label}</Base.ItemText>
                  <span className="w-5">
                    <Base.ItemIndicator>
                      <Icon name="check" />
                    </Base.ItemIndicator>
                  </span>
                </Base.Item>
              ))}
            </Base.List>
          </Base.Popup>
        </Base.Positioner>
      </Base.Portal>
    </Base.Root>
  );
}
