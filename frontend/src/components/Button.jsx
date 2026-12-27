import Icon from "./Icon";

const BASE =
  "inline-flex min-h-11 items-center justify-center gap-2 rounded-2xl font-semibold transition-[transform,background-color,opacity] duration-150 active:scale-[0.97] disabled:pointer-events-none disabled:opacity-40";

const LOOKS = {
  primary: "bg-ink px-6 text-page hover:opacity-90",
  soft: "bg-raised px-5 text-ink shadow-raised hover:bg-press",
  quiet: "px-4 text-muted hover:bg-press hover:text-ink",
};

export function Button({ look = "soft", className = "", ...rest }) {
  return <button type="button" className={`${BASE} ${LOOKS[look]} ${className}`} {...rest} />;
}

export function IconButton({ icon, label, look = "quiet", ...rest }) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      className={`${BASE} ${LOOKS[look]} w-11 !px-0`}
      {...rest}
    >
      <Icon name={icon} />
    </button>
  );
}
