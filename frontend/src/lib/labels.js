export function resultLabel(winner) {
  return { human: "You won", ai: "You lost", tie: "Tie" }[winner];
}

/** A saved game as the person looking at it saw it. Friend games are stored from the first player's side. */
export function seenBy({ level, viewer, winner, final_scores: [first, second] }) {
  if (level !== "friend") return { result: resultLabel(winner), scores: [first, second], against: level && levelName(level) };
  const flipped = viewer === "second";
  const swapped = { human: "ai", ai: "human", tie: "tie" }[winner];
  return {
    result: viewer ? resultLabel(flipped ? swapped : winner) : { human: "Player 1 won", ai: "Player 2 won", tie: "Tie" }[winner],
    scores: flipped ? [second, first] : [first, second],
    against: "a friend",
  };
}

export const againstAi = (level) => ({ ai: `${levelName(level)} AI`, you: "You" });

/** Why the board filled up at once at the end. */
export function handOutLabel({ you, ai }, names) {
  return `No tile is left that both can reach, so each side keeps what it walled off: ${names.ai} +${ai}, ${names.you} +${you}.`;
}

export function levelName(level) {
  return level[0].toUpperCase() + level.slice(1);
}

export function percent(part, whole) {
  return whole ? `${Math.round((part / whole) * 100)}%` : "–";
}

export function plural(count, noun, many = `${noun}s`) {
  return `${count} ${count === 1 ? noun : many}`;
}

export function timeAgo(ms) {
  if (!ms) return "–";
  const s = Math.floor((Date.now() - ms) / 1000);
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)}m ago`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
  return `${Math.floor(s / 86400)}d ago`;
}
