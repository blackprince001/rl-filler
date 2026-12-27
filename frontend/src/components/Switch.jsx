import { Switch as Base } from "@base-ui/react/switch";

export default function Switch({ label, about, checked, onChange }) {
  return (
    <label className="flex min-h-11 cursor-pointer items-center justify-between gap-4">
      <span>
        <span className="block font-semibold">{label}</span>
        <span className="block text-[15px] text-muted">{about}</span>
      </span>
      <Base.Root
        checked={checked}
        onCheckedChange={onChange}
        className="h-8 w-[52px] shrink-0 rounded-full bg-soft p-1 transition-colors duration-200 data-[checked]:bg-ink"
      >
        <Base.Thumb className="block h-6 w-6 rounded-full bg-raised shadow-raised transition-transform duration-200 ease-out data-[checked]:translate-x-5" />
      </Base.Root>
    </label>
  );
}
