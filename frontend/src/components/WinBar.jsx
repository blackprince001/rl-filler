export default function WinBar({ wins, draws, losses }) {
  return (
    <div className="flex h-3 w-full gap-1 overflow-hidden rounded-full">
      <Share of={wins} className="bg-[#a89368]" />
      <Share of={draws} className="bg-soft" />
      <Share of={losses} className="bg-[#7b8794]" />
    </div>
  );
}

function Share({ of, className }) {
  return of > 0 ? <div className={`rounded-full ${className}`} style={{ flexGrow: of, flexBasis: 0 }} /> : null;
}
