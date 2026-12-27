import { useState } from "react";
import { Button } from "./Button";

export default function InviteLink({ code, look = "primary", children }) {
  const [state, setState] = useState("idle");
  const link = `${window.location.origin}${window.location.pathname}#/room/${code}`;

  const send = async () => {
    try {
      // Phones have a proper share sheet. On a computer, copying is quicker.
      if (navigator.share && matchMedia("(pointer: coarse)").matches) {
        await navigator.share({ title: "Flood-It", url: link });
      } else {
        await navigator.clipboard.writeText(link);
        setState("copied");
        setTimeout(() => setState("idle"), 2000);
      }
    } catch (error) {
      // Closing the share sheet isn't a failure. Being refused the clipboard is, so show the link.
      if (error.name !== "AbortError") setState("shown");
    }
  };

  if (state === "shown") {
    return (
      <input
        readOnly
        autoFocus
        aria-label="Link to this game"
        value={link}
        onFocus={(e) => e.target.select()}
        className="min-h-11 w-full rounded-2xl bg-raised px-4 text-[15px] shadow-raised"
      />
    );
  }
  return (
    <Button look={look} onClick={send}>
      <span aria-live="polite">{state === "copied" ? "Link copied" : children}</span>
    </Button>
  );
}
