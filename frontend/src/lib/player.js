const KEY = "floodit-player";

/** A secret this browser makes up once. It holds your seat in games with friends. */
export function playerKey() {
  let key = localStorage.getItem(KEY);
  if (!key) {
    key = Array.from(crypto.getRandomValues(new Uint8Array(24)), (b) => b.toString(16).padStart(2, "0")).join("");
    localStorage.setItem(KEY, key);
  }
  return key;
}
