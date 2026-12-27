"""Export the self-play and people-like networks to ONNX for the server.

    uv run --group train python scripts/export_judges.py runs/v1/round0600.pt runs/people.pt
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.agents import MODELS, network
from backend.boards import HUMAN, Boards, deal
from backend.search import features
from backend.training.selfplay import ValueNet


def export(weights: str, out: Path) -> None:
  model = ValueNet()
  model.load_state_dict(torch.load(weights, map_location="cpu"))
  model.eval()
  torch.onnx.export(
    model,
    torch.zeros(1, 8, 8, 7),
    str(out),
    input_names=["planes"],
    output_names=["value"],
    dynamic_axes={"planes": {0: "n"}, "value": {0: "n"}},
    opset_version=17,
    dynamo=False,
  )
  boards = Boards.from_grids(deal(256, np.random.default_rng(0)), HUMAN)
  with torch.inference_mode():
    expected = model(torch.from_numpy(features(boards))).numpy()
  drift = np.abs(network(out)(boards) - expected).max()
  if drift > 1e-4:
    raise SystemExit(f"{out.name} drifted by {drift:.6f} in the export")
  print(f"{out.name}: {out.stat().st_size // 1024} KB, drift {drift:.1e}")


if __name__ == "__main__":
  export(sys.argv[1], MODELS / "selfplay.onnx")
  export(sys.argv[2], MODELS / "people.onnx")
