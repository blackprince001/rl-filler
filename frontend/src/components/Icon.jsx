const PATHS = {
  play: <path d="M6.5 4.2v11.6c0 .6.7 1 1.2.7l9-5.8c.5-.3.5-1 0-1.3l-9-5.9c-.5-.3-1.2 0-1.2.7Z" />,
  pause: <path d="M6 4h2.6v12H6zM11.4 4H14v12h-2.6z" />,
  start: <path d="M4.5 4.5h2v11h-2zM16 5v10L8 10z" />,
  back: <path d="M14 4.5v11L6 10z" />,
  forward: <path d="M6 4.5v11l8-5.5z" />,
  end: <path d="M13.5 4.5h2v11h-2zM4 5v10l8-5z" />,
  sound: (
    <>
      <path d="M3 7.5v5h3l4 3.5V4L6 7.5z" />
      <path d="M13 7.2a4 4 0 0 1 0 5.6M15.3 5a7 7 0 0 1 0 10" className="line" />
    </>
  ),
  muted: (
    <>
      <path d="M3 7.5v5h3l4 3.5V4L6 7.5z" />
      <path d="m13 8 4 4m0-4-4 4" className="line" />
    </>
  ),
  sun: (
    <>
      <circle cx="10" cy="10" r="3.4" />
      <path
        d="M10 2.5v1.6M10 15.9v1.6M2.5 10h1.6M15.9 10h1.6M4.7 4.7l1.1 1.1M14.2 14.2l1.1 1.1M4.7 15.3l1.1-1.1M14.2 5.8l1.1-1.1"
        className="line"
      />
    </>
  ),
  moon: <path d="M16.5 12.2A7 7 0 0 1 7.8 3.5a7 7 0 1 0 8.7 8.7Z" />,
  chevron: <path d="m6 8 4 4 4-4" className="line" />,
  check: <path d="m4.5 10.5 3.5 3.5 7.5-8" className="line" />,
  close: <path d="m5.5 5.5 9 9m0-9-9 9" className="line" />,
};

export default function Icon({ name }) {
  return (
    <svg
      viewBox="0 0 20 20"
      aria-hidden="true"
      className="h-5 w-5 shrink-0 fill-current [&_.line]:fill-none [&_.line]:stroke-current [&_.line]:stroke-[1.8] [&_.line]:[stroke-linecap:round] [&_.line]:[stroke-linejoin:round]"
    >
      {PATHS[name]}
    </svg>
  );
}
