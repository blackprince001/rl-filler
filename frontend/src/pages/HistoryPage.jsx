import { useState } from "react";
import Board from "../components/Board";
import { Button } from "../components/Button";
import Notice from "../components/Notice";
import ScopeToggle from "../components/ScopeToggle";
import Segmented from "../components/Segmented";
import Shell from "../components/Shell";
import { useFetched } from "../hooks/useFetched";
import { fetchGames } from "../lib/api";
import { plural, seenBy, timeAgo } from "../lib/labels";
import { turned } from "../lib/flood";
import { navigate } from "../lib/router";

const OUTCOMES = [
  { value: "any", label: "All" },
  { value: "human", label: "Won" },
  { value: "ai", label: "Lost" },
  { value: "tie", label: "Tied" },
];

const outcomeFor = (g) =>
  g.viewer === "second" ? ({ human: "ai", ai: "human" }[g.winner] ?? g.winner) : g.winner;

export default function HistoryPage({ scope }) {
  const [outcome, setOutcome] = useState("any");
  const [{ page, pageScope }, setPaging] = useState({ page: 1, pageScope: scope });
  const current = pageScope === scope ? page : 1;
  const turnTo = (next) => setPaging({ page: next, pageScope: scope });

  const data = useFetched(`${scope}-${current}`, () => fetchGames({ scope, page: current }));
  const items = data?.items ?? [];
  const shown = items.filter((g) => outcome === "any" || outcomeFor(g) === outcome);
  const pages = data ? Math.ceil(data.total / data.page_size) : 0;

  return (
    <Shell page="history" title="History">
      <div className="flex flex-wrap items-center gap-3">
        <ScopeToggle scope={scope} onChange={(s) => navigate(`/history?scope=${s}`)} />
        <Segmented label="Result" options={OUTCOMES} value={outcome} onChange={setOutcome} />
        {data && (
          <span className="text-muted sm:ml-auto">
            {outcome === "any" ? plural(data.total, "game") : `${shown.length} of ${items.length} on this page`}
          </span>
        )}
      </div>

      {data === undefined && <Notice>Loading…</Notice>}
      {data === null && <Notice>Couldn't load the games. Reload to try again.</Notice>}
      {data && items.length === 0 && (
        <Notice>{scope === "mine" ? "Finish a game and it will show up here." : "Nobody has finished a game yet."}</Notice>
      )}
      {items.length > 0 && shown.length === 0 && <Notice>No games with that result on this page.</Notice>}

      <div className="grid grid-cols-2 gap-4 md:grid-cols-3 lg:grid-cols-4">
        {shown.map((g) => {
          const { result, scores, against } = seenBy(g);
          return (
          <a
            key={g.game_id}
            href={`#/replay?id=${g.game_id}&scope=${scope}`}
            className="flex flex-col gap-3 rounded-3xl bg-tile p-4 transition-[background-color,transform] duration-150 hover:bg-press active:scale-[0.99]"
          >
            <Board board={g.viewer === "second" ? turned(g.final_board) : g.final_board} thumbnail />
            <div className="flex items-baseline justify-between gap-2">
              <span className="font-semibold">{result}</span>
              <span className="font-display text-lg font-medium tabular-nums">
                {scores[0]}–{scores[1]}
              </span>
            </div>
            <div className="-mt-3 flex justify-between gap-2 text-[15px] text-muted">
              <span>{against ? `vs ${against}` : plural(g.plies, "move")}</span>
              <span>{timeAgo(g.ended_at || g.created_at)}</span>
            </div>
          </a>
          );
        })}
      </div>

      {pages > 1 && (
        <div className="flex items-center justify-center gap-4 pt-2">
          <Button disabled={current === 1} onClick={() => turnTo(current - 1)}>
            Newer
          </Button>
          <span className="tabular-nums text-muted">
            {current} of {pages}
          </span>
          <Button disabled={current >= pages} onClick={() => turnTo(current + 1)}>
            Older
          </Button>
        </div>
      )}
    </Shell>
  );
}
