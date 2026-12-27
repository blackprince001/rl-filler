import { useEffect, useState } from "react";
import { useTheme } from "../hooks/useTheme";
import { isMuted, primeAudio, setMuted, subscribeMuted } from "../lib/audio";
import { IconButton } from "./Button";
import Footer from "./Footer";

const PAGES = [
  { id: "play", label: "Play" },
  { id: "live", label: "Live" },
  { id: "history", label: "History" },
  { id: "stats", label: "Stats" },
];

export default function Shell({ page, title, children }) {
  const { dark, toggle } = useTheme();
  const [muted, setLocalMuted] = useState(isMuted());

  useEffect(() => subscribeMuted(setLocalMuted), []);

  // Browsers only allow sound after a gesture.
  useEffect(() => {
    window.addEventListener("pointerdown", primeAudio, { once: true });
    return () => window.removeEventListener("pointerdown", primeAudio);
  }, []);

  return (
    <div className="mx-auto flex min-h-screen w-full max-w-[960px] flex-col px-4 sm:px-6">
      <header className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 py-4">
        <a href="#/play" className="flex items-center gap-3 rounded-2xl font-display text-2xl font-semibold">
          <img src="/logo.png" alt="" className="h-11 w-11 rounded-2xl object-cover" />
          Flood-It
        </a>
        <nav aria-label="Pages" className="order-last flex w-full gap-1 sm:order-none sm:w-auto">
          {PAGES.map((p) => (
            <a
              key={p.id}
              href={`#/${p.id}`}
              aria-current={p.id === page ? "page" : undefined}
              className={`flex min-h-11 items-center rounded-2xl px-3.5 font-semibold transition-colors ${
                p.id === page ? "text-ink" : "text-muted hover:text-ink"
              }`}
            >
              {p.label}
            </a>
          ))}
        </nav>
        <div className="flex">
          <IconButton
            icon={muted ? "muted" : "sound"}
            label={muted ? "Turn sound on" : "Turn sound off"}
            onClick={() => setMuted(!muted)}
          />
          <IconButton
            icon={dark ? "sun" : "moon"}
            label={dark ? "Use light theme" : "Use dark theme"}
            onClick={toggle}
          />
        </div>
      </header>

      <main className="flex flex-1 flex-col gap-6 pt-2">
        {title && <h1 className="font-display text-3xl font-medium">{title}</h1>}
        {children}
      </main>
      <Footer />
    </div>
  );
}
