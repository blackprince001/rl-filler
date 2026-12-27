import PlayPage from "./pages/PlayPage";
import StatsPage from "./pages/StatsPage";
import HistoryPage from "./pages/HistoryPage";
import ReplayPage from "./pages/ReplayPage";
import RoomPage from "./pages/RoomPage";
import LivePage from "./pages/LivePage";
import { useHashRoute } from "./lib/router";

export default function App() {
  const route = useHashRoute();

  switch (route.page) {
    case "stats":   return <StatsPage scope={route.params.scope || "mine"} />;
    case "history": return <HistoryPage scope={route.params.scope || "mine"} />;
    case "replay":  return <ReplayPage matchId={route.params.id} scope={route.params.scope || "mine"} />;
    case "live":    return <LivePage />;
    case "room": {
      const code = route.segments[1] || "";
      return <RoomPage key={code} code={code} watch={route.params.watch === "1"} />;
    }
    case "play":
    default:        return <PlayPage />;
  }
}
