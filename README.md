# Truco Argentino — RL Agent

A Deep Reinforcement Learning agent trained to play **Truco Argentino** (Argentine card game) using [Stable Baselines3](https://github.com/DLR-RM/stable-baselines3) with Maskable PPO and a self-play training pipeline.

---

## Features

- **Complete game engine** (`truco_engine.py`) — headless, pure Python, no dependencies
- **Gymnasium environment** (`truco_env.py`) — RL-ready wrapper with action masking
- **220-dim observation vector** — hand, played cards, scores, envido signals, card probability inference, and privileged training reveal
- **Self-play training** with a historical checkpoint pool
- **10 heuristic opponent styles** — from Random to Trapping to EnvidoSpecialist
- **Interactive play mode** (`play.py`) — play against the trained AI in your terminal
- **Evaluation script** (`eval.py`) — benchmark any model against all opponent styles

---

## Observation Space (220 features)

| Range | Description |
|---|---|
| `0–39` | My current hand (one-hot) |
| `40–79` | Cards I've played (one-hot) |
| `80–119` | Cards opponent has played (one-hot) |
| `120–121` | Scores (normalized) |
| `122` | Am I mano? |
| `123–131` | Trick number / tricks won (one-hot) |
| `132–135` | Truco level (one-hot) |
| `136` | Envido available? |
| `137–139` | Opponent envido reveal (pair strength, single) |
| `140–179` | **P(opponent has card i)** — inferred from envido score + played cards |
| `180–219` | **Opponent's actual hand** — training only (50% dropout), always 0 in play |

---

## Training Pipeline

```
Phase 1 (2M steps)   → Shaped rewards vs HeuristicPolicy + reveal
Phase 2 (20M steps)  → Self-play + 10 heuristic styles + reveal
Phase 3 (20M steps)  → All heuristics, no reveal (consolidation)
```

### Commands

```bash
# Full training from scratch
python train.py --fresh --p1-steps 2000000 --p2-steps 20000000 --p3-steps 20000000

# Single phase
python train.py --phase 2 --timesteps 10000000

# Evaluate a model
python eval.py --model models/phase3_refined

# Evaluate all saved models and compare
python eval.py

# Play against the AI
python play.py models/phase3_refined
```

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### requirements.txt
```
gymnasium
stable-baselines3
sb3-contrib
numpy
```

---

## Results (best model so far)

| Opponent | Win Rate |
|---|---|
| Random | 85.2% |
| Heuristic | 63.8% |
| Aggressive | 53.6% |
| Timid | 98.6% |
| Erratic | 76.0% |
| ManoPriority | 64.0% |
| Positional | 64.0% |
| EnvidoSpec | 46.0% |
| Rational | 97.8% |
| Trapping | 73.6% |
| PredictEnvido | 65.4% |

---

## Project Structure

```
truco_engine.py      — Pure game logic (no dependencies)
truco_env.py         — Gymnasium wrapper + all opponent policies
train.py             — Training pipeline (Phase 1 / 2 / 3)
eval.py              — Evaluation script
play.py              — Interactive human vs AI terminal mode
demo_card_probs.py   — Examples of card probability inference
test_truco_engine.py — Unit tests for the game engine
test_truco_env.py    — Unit tests for the Gymnasium env
models/              — Saved model checkpoints
```
