"""The opponents people can play, weakest first."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from backend.boards import Boards, unpack
from backend.onnx_runner import QValueRunner
from backend.search import Judge, best, count_tiles, features, like_people, score_moves

MODELS = Path(__file__).resolve().parent / "models"
DEFAULT_LEVEL = "medium"


@dataclass(frozen=True)
class Agent:
  level: str
  name: str
  about: str
  rating: int
  # Scores all six colours for one position, -inf where not allowed.
  score: Callable[[Boards], np.ndarray]
  pick: Callable[[np.ndarray], np.ndarray] = best

  def choose(self, boards: Boards) -> tuple[int, list[float | None]]:
    scores = self.score(boards)
    color = int(self.pick(scores)[0])
    return color, [round(float(s), 1) if np.isfinite(s) else None for s in scores[0]]


def network(path: Path) -> Judge:
  options = ort.SessionOptions()
  options.intra_op_num_threads = 1  # The server is shared, and one core is quick enough.
  session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
  return lambda boards: session.run(None, {"planes": features(boards)})[0]


def looking_ahead(judge: Judge, depth: int):
  # Players see the scores, and 0 to 100 reads better than -1 to 1.
  return lambda boards: 50 * (1 + score_moves(boards, depth, judge))


def original_dqn():
  runner = QValueRunner(MODELS / "floodit_dqn.onnx")

  def score(boards: Boards) -> np.ndarray:
    grid = unpack(boards.tiles[0]).argmax(axis=0)
    return np.where(boards.legal(), runner.q_values(grid)[None], -np.inf)

  return score


def load_agents() -> dict[str, Agent]:
  ratings = json.loads((MODELS / "ratings.json").read_text())
  rng = np.random.default_rng()
  people = network(MODELS / "people.onnx")
  agents = [
    Agent("easy", "Easy", "The original AI this game shipped with.", ratings["dqn"], original_dqn()),
    Agent(
      "medium", "Medium", "Learned from recorded games to play the way people do.", ratings["people"],
      looking_ahead(people, 1),
      # Back to -1 to 1, the scale it learned to choose on.
      lambda scores: like_people(scores / 50 - 1, rng),
    ),
    Agent("hard", "Hard", "Grabs the most tiles it can, every turn.", ratings["greedy"], looking_ahead(count_tiles, 1)),
    Agent(
      "expert", "Expert", "Taught itself by self-play, and looks four moves ahead.", ratings["trained_4"],
      looking_ahead(network(MODELS / "selfplay.onnx"), 4),
    ),
  ]
  return {agent.level: agent for agent in agents}
