export function resultLabel(winner) {
  return { human: "You won", ai: "You lost", tie: "Tie" }[winner];
}

export function levelName(level) {
  return level[0].toUpperCase() + level.slice(1);
}

export function percent(part, whole) {
  return whole ? `${Math.round((part / whole) * 100)}%` : "–";
}

export function plural(count, noun) {
  return `${count} ${noun}${count === 1 ? "" : "s"}`;
}

export function timeAgo(ms) {
  if (!ms) return "–";
  const s = Math.floor((Date.now() - ms) / 1000);
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)}m ago`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
  return `${Math.floor(s / 86400)}d ago`;
}
