import Notice from "../components/Notice";
import ScopeToggle from "../components/ScopeToggle";
import Shell from "../components/Shell";
import WinBar from "../components/WinBar";
import { useFetched } from "../hooks/useFetched";
import { fetchStats } from "../lib/api";
import { levelName, percent, plural, resultLabel, timeAgo } from "../lib/labels";
import { navigate } from "../lib/router";

export default function StatsPage({ scope }) {
  const stats = useFetched(scope, () => fetchStats({ scope }));

  return (
    <Shell page="stats" title="Stats">
      <div>
        <ScopeToggle scope={scope} onChange={(s) => navigate(`/stats?scope=${s}`)} />
      </div>
      {stats === undefined && <Notice>Loading…</Notice>}
      {stats === null && <Notice>Couldn't load the numbers. Reload to try again.</Notice>}
      {stats?.totals.games === 0 && (
        <Notice>
          {scope === "mine" ? "Finish a game and your numbers will show up here." : "Nobody has finished a game yet."}
        </Notice>
      )}
      {stats?.totals.games > 0 && <Numbers totals={stats.totals} recent={stats.recent} levels={stats.by_level ?? []} scope={scope} />}
    </Shell>
  );
}

const LEVELS = ["easy", "medium", "hard", "expert"];

function Numbers({ totals, recent, levels, scope }) {
  const { games, you_wins, ai_wins, ties, avg_plies, avg_you, avg_ai, unique_clients } = totals;
  return (
    <>
      <section className="flex flex-col gap-5 rounded-3xl bg-tile p-6">
        <div className="flex flex-wrap items-end justify-between gap-x-10 gap-y-4">
          <Figure big value={percent(you_wins, games)} label={scope === "mine" ? "You won" : "People won"} />
          <div className="flex flex-wrap gap-x-10 gap-y-4">
            <Figure value={games} label={games === 1 ? "game" : "games"} />
            <Figure value={avg_plies} label="moves a game" />
            <Figure value={`${avg_you}–${avg_ai}`} label="average score" />
            {scope === "all" && <Figure value={unique_clients} label="players" />}
          </div>
        </div>
        <WinBar wins={you_wins} draws={ties} losses={ai_wins} />
        <div className="flex justify-between gap-3 tabular-nums text-muted">
          <span>{you_wins} won</span>
          <span>{ties} tied</span>
          <span>{ai_wins} lost</span>
        </div>
      </section>

      {levels.length > 0 && (
        <>
          <h2 className="pt-4 text-xl font-semibold">By level</h2>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {LEVELS.map((name) => levels.find((l) => l.level === name))
              .filter(Boolean)
              .map((l) => (
                <section key={l.level} className="flex flex-col gap-4 rounded-3xl bg-tile p-5">
                  <div className="flex items-baseline justify-between gap-2">
                    <h3 className="font-semibold">{levelName(l.level)}</h3>
                    <span className="text-[15px] text-muted">{plural(l.games, "game")}</span>
                  </div>
                  <Figure value={percent(l.you_wins, l.games)} label={scope === "mine" ? "you won" : "people won"} />
                  <WinBar wins={l.you_wins} draws={l.ties} losses={l.ai_wins} />
                </section>
              ))}
          </div>
        </>
      )}

      <h2 className="pt-4 text-xl font-semibold">Recent games</h2>
      <ul className="rounded-3xl bg-tile p-3">
        {recent.map((g) => (
          <li key={g.game_id}>
            <a
              href={`#/replay?id=${g.game_id}&scope=${scope}`}
              className="flex min-h-12 items-center gap-4 rounded-2xl px-3 transition-colors hover:bg-press"
            >
              <span className="flex-1 font-semibold">{resultLabel(g.winner)}</span>
              <span className="hidden flex-1 text-muted sm:block">
                {g.level && `vs ${levelName(g.level)}, `}
                {plural(g.plies, "move")}
              </span>
              <span className="tabular-nums">
                {g.final_scores[0]}–{g.final_scores[1]}
              </span>
              <span className="w-20 text-right text-[15px] text-muted">{timeAgo(g.ended_at)}</span>
            </a>
          </li>
        ))}
      </ul>
    </>
  );
}

function Figure({ value, label, big }) {
  return (
    <div>
      <div className={`font-display font-medium leading-none tabular-nums ${big ? "text-7xl" : "text-3xl"}`}>
        {value}
      </div>
      <div className="mt-2 text-muted">{label}</div>
    </div>
  );
}
