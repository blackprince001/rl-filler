export default function HowToPlay({ opponent }) {
  return (
    <section className="rounded-3xl bg-tile p-6">
      <h2 className="text-lg font-semibold">How to play</h2>
      <p className="mt-1 leading-relaxed text-muted">
        Pick a colour and your corner turns into it, taking every tile of that colour it touches. You can't pick your
        own colour or the one {opponent} just played.
      </p>
      <p className="mt-3 leading-relaxed text-muted">
        Wall off an area and it's yours: the game ends once no tile is within reach of both of you, and the walled-off
        ones are handed out. Whoever holds more wins.
      </p>
    </section>
  );
}
