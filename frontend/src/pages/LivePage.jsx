import { useEffect, useState } from "react";
import Board from "../components/Board";
import Notice from "../components/Notice";
import PlayFriend from "../components/PlayFriend";
import Shell from "../components/Shell";
import { fetchRooms } from "../lib/api";
import { levelName, plural } from "../lib/labels";

const REFRESH_MS = 4000;

export default function LivePage() {
  const [games, setGames] = useState(undefined);

  useEffect(() => {
    let left = false;
    let timer;
    const load = async () => {
      const found = await fetchRooms().catch(() => null);
      if (left) return;
      setGames(found?.items ?? null);
      timer = setTimeout(load, REFRESH_MS);
    };
    load();
    return () => {
      left = true;
      clearTimeout(timer);
    };
  }, []);

  return (
    <Shell page="live" title="Live">
      {games === undefined && <Notice>Loading…</Notice>}
      {games === null && <Notice>Couldn't load the games. Trying again…</Notice>}
      {games?.length === 0 && (
        <div className="flex flex-col items-center gap-5 py-16 text-center">
          <p className="text-lg text-muted">Nobody is playing right now.</p>
          <PlayFriend look="primary" />
        </div>
      )}
      <div className="grid grid-cols-2 gap-4 md:grid-cols-3 lg:grid-cols-4">
        {games?.map((g) => (
          <a
            key={g.code}
            href={`#/room/${g.code}?watch=1`}
            className="flex flex-col gap-3 rounded-3xl bg-tile p-4 transition-[background-color,transform] duration-150 hover:bg-press active:scale-[0.99]"
          >
            <Board board={g.board} thumbnail />
            <div className="flex items-baseline justify-between gap-2">
              <span className="font-semibold">{g.level ? `vs ${levelName(g.level)}` : "Two players"}</span>
              <span className="font-display text-lg font-medium tabular-nums">
                {g.scores.first}–{g.scores.second}
              </span>
            </div>
            <div className="-mt-3 flex justify-between gap-2 text-[15px] text-muted">
              <span>{plural(g.plies, "move")}</span>
              {g.watchers > 0 && <span>{g.watchers} watching</span>}
            </div>
          </a>
        ))}
      </div>
    </Shell>
  );
}
