import { useEffect, useState } from "react";
import { Button } from "../components/Button";
import ColorPicker from "../components/ColorPicker";
import HowToPlay from "../components/HowToPlay";
import InviteLink from "../components/InviteLink";
import Notice from "../components/Notice";
import ScoredBoard from "../components/ScoredBoard";
import Shell from "../components/Shell";
import Switch from "../components/Switch";
import { useRoom } from "../hooks/useRoom";
import { handOutLabel, levelName, plural } from "../lib/labels";
import { navigate } from "../lib/router";

const other = (seat) => (seat === "first" ? "second" : "first");

export default function RoomPage({ code, watch }) {
  const game = useRoom(code, watch);
  const { room, conn } = game;

  if (conn === "gone" || !room) {
    return (
      <Shell page="live">
        <Notice>
          {conn === "gone" ? "This game is over, or the link isn't right." : "Finding the game…"}
        </Notice>
        {conn === "gone" && (
          <div className="flex justify-center">
            <Button look="primary" onClick={() => navigate("/play")}>
              Play a game
            </Button>
          </div>
        )}
      </Shell>
    );
  }

  const { you, turn, winner, board } = room;
  const bottom = you ?? "first";
  const waiting = !room.game_id;
  const online = conn === "open";
  const names = {
    you: you ? "You" : room.level ? "Player" : "Player 1",
    ai: room.level ? `${levelName(room.level)} AI` : you ? "Friend" : "Player 2",
  };

  return (
    <Shell page={you ? "play" : "live"}>
      <div className="grid items-start gap-8 lg:grid-cols-[minmax(0,1fr)_22rem]">
        <div className="flex flex-col gap-5">
          <ScoredBoard
            board={board}
            names={names}
            active={turn && (turn === bottom ? "you" : "ai")}
            status={statusOf(room, names, online)}
            note={room.handedOut && handOutLabel(room.handedOut, names)}
          />
          {you && !waiting && !winner && turn && (
            <ColorPicker
              blocked={{
                ...(room.last[other(you)] !== null && { [room.last[other(you)]]: "your friend just played it" }),
                [board.at(-1).at(-1)]: "it's already yours",
              }}
              waiting={turn !== you || !online}
              faded={turn !== you}
              onPick={game.play}
            />
          )}
          {you && room.claimAt !== null && <Claim key={room.claimAt} room={room} disabled={!online} onClaim={game.claim} />}
          {winner && (
            <div className="flex flex-wrap justify-center gap-3">
              {you && (
                <Button look="primary" disabled={!online || room.rematch.includes(you)} onClick={game.rematch}>
                  {room.rematch.includes(you) ? "Waiting for your friend" : "Play again"}
                </Button>
              )}
              <Button onClick={() => navigate(`/replay?id=${room.game_id}&scope=all`)}>Watch replay</Button>
            </div>
          )}
          {winner && you && room.rematch.includes(other(you)) && !room.rematch.includes(you) && (
            <p className="text-center text-muted">Your friend wants to play again.</p>
          )}
        </div>

        <aside className="flex flex-col gap-4">
          {!room.level && (
            <section className="flex flex-col gap-5 rounded-3xl bg-tile p-6">
              <div>
                <h2 className="text-lg font-semibold">{waiting && you ? "Invite a friend" : "Bring people in"}</h2>
                <p className="mt-1 leading-relaxed text-muted">
                  {waiting && you
                    ? "The first person to open your link plays you. Anyone after that watches. You go first."
                    : "Anyone who opens the link can watch."}
                </p>
              </div>
              <InviteLink code={code} look={waiting ? "primary" : "soft"}>{waiting && you ? "Send the link" : "Copy the link"}</InviteLink>
              {you && (
                <Switch
                  label="Let anyone watch"
                  about="Lists this game under Live."
                  checked={room.public}
                  onChange={game.setPublic}
                />
              )}
            </section>
          )}
          {room.watchers > 0 && (
            <p className="px-6 text-muted">{you ? plural(room.watchers, "person", "people") : "You"}{watchingText(room)}</p>
          )}
          <HowToPlay opponent={you ? "your friend" : "the other player"} />
        </aside>
      </div>
    </Shell>
  );
}

function watchingText({ you, watchers }) {
  if (you) return " watching";
  if (watchers === 1) return "'re the only one watching";
  return ` and ${plural(watchers - 1, "other")} are watching`;
}

function statusOf(room, names, online) {
  const { you, turn, winner, claimed } = room;
  if (!online) return "Reconnecting…";
  if (!room.game_id) return you ? "Waiting for your friend" : "Waiting for a second player";
  if (!winner && !turn) return "All walled off";
  if (winner === "tie") return "Tie";
  if (winner && you) {
    if (claimed) return winner === you ? "You won, your friend left" : "You lost, you were away";
    return winner === you ? "You won" : "You lost";
  }
  if (winner) return `${winner === "first" ? names.you : names.ai} won`;
  if (you && !room.here[other(you)]) return "Your friend dropped out";
  if (you) return turn === you ? "Your move" : "Friend's move";
  return `${turn === "first" ? names.you : names.ai} to move`;
}

/** Offered when the other player has gone or stopped moving. The server decides when it's allowed. */
function Claim({ room, disabled, onClaim }) {
  const [now, setNow] = useState(Date.now);
  const seconds = Math.ceil((room.claimAt - now) / 1000);

  useEffect(() => {
    if (seconds <= 0) return;
    const timer = setTimeout(() => setNow(Date.now()), 500);
    return () => clearTimeout(timer);
  }, [seconds, now]);

  const gone = !room.here[other(room.you)];
  // Someone thinking over their move shouldn't be hurried by a countdown.
  if (!gone && seconds > 0) return null;
  return (
    <div className="flex flex-col items-center gap-2 text-center">
      {seconds > 0 ? (
        <p className="tabular-nums text-muted">They can come back. You can claim the win in {seconds}s.</p>
      ) : (
        <Button disabled={disabled} onClick={onClaim}>
          Claim the win
        </Button>
      )}
    </div>
  );
}
