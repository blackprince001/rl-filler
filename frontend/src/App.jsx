import PlayPage from "./pages/PlayPage";
import StatsPage from "./pages/StatsPage";
import HistoryPage from "./pages/HistoryPage";
import ReplayPage from "./pages/ReplayPage";
import { useHashRoute } from "./lib/router";

export default function App() {
  const route = useHashRoute();

  switch (route.page) {
    case "stats":   return <StatsPage scope={route.params.scope || "mine"} />;
    case "history": return <HistoryPage scope={route.params.scope || "mine"} />;
    case "replay":  return <ReplayPage matchId={route.params.id} scope={route.params.scope || "mine"} />;
    case "play":
    default:        return <PlayPage />;
  }
}
