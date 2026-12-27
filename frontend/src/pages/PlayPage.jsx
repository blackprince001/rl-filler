import AiThinking from "../components/AiThinking";
import { Button } from "../components/Button";
import ColorPicker from "../components/ColorPicker";
import Notice from "../components/Notice";
import ScoredBoard from "../components/ScoredBoard";
import Shell from "../components/Shell";
import { useFloodGame } from "../hooks/useFloodGame";
import { resultLabel } from "../lib/labels";
import { navigate } from "../lib/router";

export default function PlayPage() {
  const game = useFloodGame();
  const { board, conn, thinking, winner } = game;

  if (!board) {
    return (
      <Shell page="play">
        <Notice>{conn === "closed" ? "Can't reach the game server. Trying again…" : "Setting up a board…"}</Notice>
      </Shell>
    );
  }

  const blocked = {
    ...(game.lastAiMove !== null && { [game.lastAiMove]: "the AI just played it" }),
    [board.at(-1).at(-1)]: "it's already yours",
  };

  const status =
    conn !== "open" ? "Reconnecting…" : winner ? resultLabel(winner) : thinking ? "AI is thinking…" : "Your move";

  return (
    <Shell page="play">
      <div className="grid items-start gap-8 lg:grid-cols-[minmax(0,1fr)_22rem]">
        <div className="flex flex-col gap-5">
          <ScoredBoard board={board} active={winner ? null : thinking ? "ai" : "you"} status={status} />
          {winner ? (
            <div className="flex flex-wrap justify-center gap-3">
              <Button look="primary" onClick={game.restart}>
                Play again
              </Button>
              <Button onClick={() => navigate(`/replay?id=${game.id}&scope=all`)}>Watch replay</Button>
            </div>
          ) : (
            <>
              <ColorPicker blocked={blocked} waiting={thinking || conn !== "open"} onPick={game.play} />
              <Button look="quiet" className="self-center" disabled={thinking || conn !== "open"} onClick={game.restart}>
                Start over
              </Button>
            </>
          )}
        </div>

        <aside className="flex flex-col gap-4">
          <AiThinking key={game.id} entries={game.log} />
          <section className="rounded-3xl bg-tile p-6">
            <h2 className="text-lg font-semibold">How to play</h2>
            <p className="mt-1 leading-relaxed text-muted">
              Pick a colour and your corner turns into it, taking every tile of that colour it touches. You can't pick
              your own colour or the one the AI just played. When the board is full, whoever holds more tiles wins.
            </p>
          </section>
        </aside>
      </div>
    </Shell>
  );
}
