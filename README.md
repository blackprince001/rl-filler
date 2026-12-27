# Flood-It AI: Deep Reinforcement Learning Game

Two-player Flood-It on an 8 by 7 board. You start in the bottom-right corner, the AI in the top-left, and there are four opponents to pick from.

<img width="1596" height="927" alt="screenshot" src="https://github.com/user-attachments/assets/60747647-e15a-4008-b673-677178fa8185" />


## Setup Instructions

### Prerequisites

- Python 3.13+
- Node.js and npm

### Step 1: Install Python Dependencies

```bash
# Install dependencies from pyproject.toml
uv sync
```

### Step 2: Install Frontend Dependencies

```bash
cd frontend
bun run install
```

### Step 3: Start the Backend API

```bash
uv run uvicorn backend.api:app --reload
```

The API will be available at `http://localhost:8000`

### Step 4: Start the Frontend

In a new terminal:

```bash
cd frontend
bun run dev
```

The React app will be available at `http://localhost:5173` (or the port shown in the terminal)

The trained models are in the repo, so there's nothing to train before playing.

## The opponents

| Level | How it plays |
|---|---|
| Easy | The original DQN, trained against greedy and then random moves |
| Medium | Copies how people played in recorded games |
| Hard | Takes the most tiles it can each turn |
| Expert | Looks four moves ahead and judges the result with a network trained by self-play |

The ratings in the app come from a tournament where every agent plays every other, on the same boards from both corners. They're Elo, with the original DQN set to 1000.

## Playing a friend, and watching

"Play a friend" opens a game with its own link. The first person to open the link takes the other seat, and anyone after that watches. Each browser keeps a secret that holds its seat, so a refresh or a dropped connection doesn't lose the game. If a player is gone for a minute, or doesn't move for five, the other can claim the win.

Friend games are private to the link unless a player turns on "Let anyone watch". Private ones stay out of everyone else's history too. Games against the AI are always listed on the Live page while they're being played. Games in progress live in the server's memory, so restarting the server ends them.

Friend games are saved with their replays but left out of the stats.

## Boards and endings

No starting clump is bigger than two tiles, and both corners open equally well to within a tile over the first four turns. The game ends once no tile is within reach of both players. Tiles only one player can reach go to that player.

## Training

```bash
# Learn by self-play. About half an hour on an M3 Max.
uv run --group train python -m backend.training.selfplay --out runs/v1

# Shift that network towards how people play, from a file of recorded games.
uv run --group train python -m backend.training.imitate --games games.jsonl --start runs/v1/round0600.pt --out runs/people.pt

# Export both for the server, then rate everyone.
uv run --group train python scripts/export_judges.py runs/v1/round0600.pt runs/people.pt
uv run --group train python -m backend.training.ladder --run runs/v1/round0600.pt --people runs/people.pt --out backend/models/ratings.json
```

`backend/training/train.py` is the original DQN training script.

Run the tests with `uv run pytest`.

## Licence

You may use and change this, at work too. You may not offer other people a product that competes with it, even a free one. [LICENSE](LICENSE) has the full terms (PolyForm Perimeter 1.0.1).

If you pass on a copy, changed or not, keep the licence and its Required Notice line. If you're using it, or want to do something the licence doesn't allow, [open an issue](https://github.com/blackprince001/rl-filler/issues). I'd like to know.

The trained models are covered too.
