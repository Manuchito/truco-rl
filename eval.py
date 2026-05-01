"""eval.py — Evaluate one or all saved models against every opponent style.

Usage examples:
  # Evaluate all .zip models found in models/
  python eval.py

  # Evaluate a specific model
  python eval.py --model models/selfplay_final

  # Change number of games
  python eval.py --games 500

  # Pit two trained models against each other
  python eval.py --model models/selfplay_final --vs models/phase3_refined
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks

from truco_env import (
    TrucoEnv,
    RandomPolicy, HeuristicPolicy, AggressivePolicy, TimidPolicy,
    ErraticPolicy, ManoPriorityPolicy, PositionalPolicy,
    EnvidoSpecialistPolicy, RationalPolicy, TrappingPolicy,
    PredictableEnvidoPolicy,
    build_obs, build_mask, AGENT, OPPONENT,
)
from truco_engine import TrucoEngine


# ─── opponent suite ──────────────────────────────────────────────────────────

OPPONENTS = [
    ("Random         ", RandomPolicy),
    ("Heuristic      ", HeuristicPolicy),
    ("Aggressive     ", AggressivePolicy),
    ("Timid          ", TimidPolicy),
    ("Erratic        ", ErraticPolicy),
    ("ManoPriority   ", ManoPriorityPolicy),
    ("Positional     ", PositionalPolicy),
    ("EnvidoSpec     ", EnvidoSpecialistPolicy),
    ("Rational       ", RationalPolicy),
    ("Trapping       ", TrappingPolicy),
    ("PredictEnvido  ", PredictableEnvidoPolicy),
]


# ─── helpers ─────────────────────────────────────────────────────────────────

class ModelOpponentPolicy:
    """Wraps a trained MaskablePPO model as an opponent policy."""

    def __init__(self, path: str):
        self._model = MaskablePPO.load(path)

    def select_action(self, engine: TrucoEngine, legal: list[int]) -> int:
        obs = build_obs(engine, OPPONENT)
        mask = build_mask(engine, OPPONENT)
        action, _ = self._model.predict(obs, action_masks=mask, deterministic=True)
        act = int(action)
        return act if act in legal else legal[0]


def run_eval(model: MaskablePPO, opponent_policy, n_games: int, label: str) -> float:
    env = TrucoEnv(opponent_policy=opponent_policy)
    wins = 0
    bar_width = 30
    for i in range(n_games):
        obs, _ = env.reset(seed=i)
        done = False
        reward = 0.0
        while not done:
            mask = get_action_masks(env)
            action, _ = model.predict(obs, action_masks=mask, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(int(action))
            done = terminated or truncated
        if reward > 0:
            wins += 1
        pct = (i + 1) / n_games
        filled = int(bar_width * pct)
        bar = "█" * filled + "░" * (bar_width - filled)
        wr = wins / (i + 1) * 100
        print(f"\r  vs {label} |{bar}| {i+1}/{n_games}  wr={wr:.1f}%",
              end="", flush=True)
    wr = wins / n_games
    print(f"  →  {wr*100:.1f}%")
    return wr


def eval_model(model_path: str, n_games: int, vs_path: str | None = None):
    name = Path(model_path).stem
    model = MaskablePPO.load(model_path)

    print(f"\n{'=' * 62}")
    print(f"  Modelo: {name}  ({n_games} partidas por rival)")
    print(f"{'=' * 62}")

    results: dict[str, float] = {}

    for label, cls in OPPONENTS:
        wr = run_eval(model, cls(), n_games, label)
        results[label.strip()] = wr

    if vs_path:
        vs_name = Path(vs_path).stem
        label = f"[modelo] {vs_name}"
        wr = run_eval(model, ModelOpponentPolicy(vs_path), n_games, f"{label:<15}")
        results[label] = wr

    # ── summary table ────────────────────────────────────────────────────
    print()
    print(f"  {'Rival':<20} {'WR':>6}  {'Bar':^20}")
    print(f"  {'-'*20} {'-'*6}  {'-'*20}")
    total = 0.0
    for label, wr in results.items():
        bar = "█" * int(wr * 20) + "░" * (20 - int(wr * 20))
        total += wr
        flag = " ✅" if wr >= 0.55 else (" ⚠️ " if wr < 0.45 else "")
        print(f"  {label:<20} {wr*100:>5.1f}%  {bar}{flag}")
    avg = total / len(results)
    print(f"  {'─'*20} {'─'*6}  {'─'*20}")
    print(f"  {'PROMEDIO':<20} {avg*100:>5.1f}%")
    print()

    return results


# ─── main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Truco AI models against all opponent styles",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Path to a specific model to evaluate (default: all models in models/)",
    )
    parser.add_argument(
        "--vs", type=str, default=None,
        help="Also pit the model against this trained model",
    )
    parser.add_argument(
        "--games", type=int, default=1000,
        help="Games per opponent (default: 1000)",
    )
    parser.add_argument(
        "--dir", type=str, default="models",
        help="Directory to scan for models (default: models/)",
    )
    args = parser.parse_args()

    if args.model:
        path = args.model if args.model.endswith(".zip") else args.model + ".zip"
        if not os.path.exists(path):
            print(f"Model not found: {path}")
            return
        eval_model(path, args.games, vs_path=args.vs)
        return

    # Evaluate all .zip files in the directory, sorted by modification time
    zips = sorted(
        glob.glob(os.path.join(args.dir, "*.zip")),
        key=os.path.getmtime,
    )
    # Skip pool checkpoints (gen_XXXX)
    zips = [z for z in zips if not Path(z).stem.startswith("gen_")]

    if not zips:
        print(f"No models found in {args.dir}/")
        return

    print(f"Found {len(zips)} model(s) to evaluate: "
          f"{[Path(z).stem for z in zips]}")

    all_results: dict[str, dict[str, float]] = {}
    for path in zips:
        all_results[Path(path).stem] = eval_model(path, args.games)

    # ── comparison table across models ───────────────────────────────────
    if len(all_results) > 1:
        models = list(all_results.keys())
        rivals = list(next(iter(all_results.values())).keys())

        print(f"\n{'═' * 62}")
        print("  COMPARACIÓN ENTRE MODELOS")
        print(f"{'═' * 62}")

        header = f"  {'Rival':<20}" + "".join(f"  {m[:12]:>12}" for m in models)
        print(header)
        print(f"  {'-'*20}" + "".join(f"  {'─'*12}" for _ in models))

        for rival in rivals:
            row = f"  {rival:<20}"
            wrs = [all_results[m].get(rival, 0.0) for m in models]
            best = max(wrs)
            for wr in wrs:
                mark = " ◀" if wr == best and len(models) > 1 else "  "
                row += f"  {wr*100:>10.1f}%{mark}"
            print(row)

        print(f"  {'─'*20}" + "".join(f"  {'─'*12}" for _ in models))
        avgs = [
            sum(all_results[m].values()) / len(all_results[m]) for m in models
        ]
        avg_row = f"  {'PROMEDIO':<20}"
        best_avg = max(avgs)
        for avg in avgs:
            mark = " ◀" if avg == best_avg and len(models) > 1 else "  "
            avg_row += f"  {avg*100:>10.1f}%{mark}"
        print(avg_row)
        print()


if __name__ == "__main__":
    main()
