import { useState } from "react";
import AiThinking from "../components/AiThinking";
import { Button } from "../components/Button";
import ColorPicker from "../components/ColorPicker";
import HowToPlay from "../components/HowToPlay";
import Notice from "../components/Notice";
import LevelPicker from "../components/LevelPicker";
import PlayFriend from "../components/PlayFriend";
import ScoredBoard from "../components/ScoredBoard";
import Shell from "../components/Shell";
import { useFetched } from "../hooks/useFetched";
import { useFloodGame } from "../hooks/useFloodGame";
import { fetchLevels } from "../lib/api";
import { againstAi, handOutLabel, levelName, resultLabel } from "../lib/labels";
import { navigate } from "../lib/router";

const LEVEL_KEY = "floodit-level";

export default function PlayPage() {
  const levels = useFetched("levels", fetchLevels);
  const [chosen, setChosen] = useState(() => localStorage.getItem(LEVEL_KEY));
  const game = useFloodGame(chosen);
  const { board, conn, thinking, winner, handedOut } = game;

  if (!board) {
    return (
      <Shell page="play">
        <Notice>{conn === "closed" ? "Can't reach the game server. Trying again…" : "Setting up a board…"}</Notice>
      </Shell>
    );
  }

  const started = thinking || game.log.length > 0;
  const blocked = {
    ...(game.lastAiMove !== null && { [game.lastAiMove]: "the AI just played it" }),
    [board.at(-1).at(-1)]: "it's already yours",
  };

  const level = chosen ?? game.level;
  const chooseLevel = (next) => {
    localStorage.setItem(LEVEL_KEY, next);
    setChosen(next);
    // Don't throw away a game in progress because someone tapped a level.
    if (!started) game.restart(next);
  };

  const status =
    conn !== "open" ? "Reconnecting…" : winner ? resultLabel(winner) : handedOut ? "All walled off" : thinking ? "AI is thinking…" : "Your move";

  return (
    <Shell page="play">
      <div className="grid items-start gap-8 lg:grid-cols-[minmax(0,1fr)_22rem]">
        <div className="flex flex-col gap-5">
          <ScoredBoard
            board={board}
            active={winner || handedOut ? null : thinking ? "ai" : "you"}
            status={status}
            names={game.level && againstAi(game.level)}
            note={handedOut && handOutLabel(handedOut, againstAi(game.level))}
          />
          {winner ? (
            <div className="flex flex-wrap justify-center gap-3">
              <Button look="primary" onClick={() => game.restart()}>
                Play again
              </Button>
              <Button onClick={() => navigate(`/replay?id=${game.id}&scope=all`)}>Watch replay</Button>
            </div>
          ) : (
            <ColorPicker blocked={blocked} waiting={thinking || handedOut || conn !== "open"} onPick={game.play} />
          )}
          {levels && (
            <LevelPicker
              levels={levels.items}
              value={level}
              disabled={conn !== "open"}
              onChange={chooseLevel}
              note={started && !winner && level !== game.level && `${levelName(level)} starts with your next game.`}
            />
          )}
          <div className="flex flex-wrap justify-center gap-3">
            {started && !winner && (
              <Button look="quiet" disabled={thinking || conn !== "open"} onClick={() => game.restart()}>
                Start over
              </Button>
            )}
            <PlayFriend look="quiet" />
          </div>
        </div>

        <aside className="flex flex-col gap-4">
          <AiThinking key={game.id} entries={game.log} />
          <HowToPlay opponent="the AI" />
        </aside>
      </div>
    </Shell>
  );
}
