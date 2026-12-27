import { useState } from "react";
import { openRoom } from "../lib/api";
import { navigate } from "../lib/router";
import { Button } from "./Button";

export default function PlayFriend({ look }) {
  const [state, setState] = useState("idle");
  const open = async () => {
    setState("opening");
    try {
      const { code } = await openRoom();
      navigate(`/room/${code}`);
    } catch {
      setState("failed");
    }
  };
  return (
    <Button look={look} disabled={state === "opening"} onClick={open}>
      {state === "failed" ? "Couldn't start. Try again" : "Play a friend"}
    </Button>
  );
}
