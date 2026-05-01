"""train.py — SB3 MaskablePPO training for Truco AI.

Two-phase training pipeline:
  Phase 1: Shaped rewards against HeuristicPolicy
  Phase 2: Self-Play with a pool of historical checkpoints
"""

from __future__ import annotations

import argparse
import glob
import os
import random
import time
from pathlib import Path

import numpy as np
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks
from stable_baselines3.common.callbacks import BaseCallback

from truco_engine import TrucoEngine, NUM_ACTIONS
from truco_env import (
    TrucoEnv, HeuristicPolicy, RandomPolicy,
    AggressivePolicy, TimidPolicy, ErraticPolicy,
    ManoPriorityPolicy, PositionalPolicy,
    EnvidoSpecialistPolicy, RationalPolicy, TrappingPolicy,
    PredictableEnvidoPolicy,
    build_obs, build_mask, AGENT, OPPONENT, OBS_DIM,
)


# ═══════════════════════════════════════════════════════════════════════════
# Self-Play opponent policy
# ═══════════════════════════════════════════════════════════════════════════

class SelfPlayPolicy:
    """Opponent that plays using a saved MaskablePPO checkpoint.

    On each episode reset it picks an opponent:
      - heuristic_mix % chance → HeuristicPolicy  (prevents strategy forgetting)
      - remaining, 80 % → latest checkpoint
      - remaining, 20 % → random older checkpoint
    """

    # Pool of varied rule-based opponents to keep the AI well-rounded
    _HEURISTIC_POOL = [
        HeuristicPolicy,           # standard
        AggressivePolicy,          # bluffer
        TimidPolicy,               # passive
        ErraticPolicy,             # unpredictable
        ManoPriorityPolicy,        # exploits mano advantage
        PositionalPolicy,          # adapts to scoreboard
        EnvidoSpecialistPolicy,    # envido bluffer, truco coward
        RationalPolicy,            # never bluffs, pure math
        TrappingPolicy,            # sandbagger
        PredictableEnvidoPolicy,   # 100% readable envido range
    ]

    def __init__(self, pool_dir: str, heuristic_mix: float = 0.25):
        self.pool_dir = pool_dir
        self.heuristic_mix = heuristic_mix
        self._rng = random.Random()
        self._current_model: MaskablePPO | None = None
        self._using_heuristic: bool = False
        self._heuristic_instance = None

    def seed(self, seed: int | None):
        self._rng = random.Random(seed)

    def on_reset(self):
        """Pick a new opponent (called by the env on reset)."""
        if self._rng.random() < self.heuristic_mix:
            self._using_heuristic = True
            cls = self._rng.choice(self._HEURISTIC_POOL)
            self._heuristic_instance = cls()
            return

        self._using_heuristic = False
        zips = sorted(glob.glob(os.path.join(self.pool_dir, "gen_*.zip")))
        if not zips:
            self._current_model = None
            return
        if len(zips) == 1 or self._rng.random() < 0.8:
            chosen = zips[-1]
        else:
            chosen = self._rng.choice(zips[:-1])
        self._current_model = MaskablePPO.load(chosen)

    def select_action(self, engine: TrucoEngine, legal: list[int]) -> int:
        if self._using_heuristic:
            return self._heuristic_instance.select_action(engine, legal)

        if self._current_model is None:
            return self._rng.choice(legal)

        obs = build_obs(engine, OPPONENT)
        mask = build_mask(engine, OPPONENT)
        action, _ = self._current_model.predict(
            obs, action_masks=mask, deterministic=False,
        )
        act = int(action)
        if act not in legal:
            return self._rng.choice(legal)
        return act


# ═══════════════════════════════════════════════════════════════════════════
# Custom SB3 callback for self-play checkpointing
# ═══════════════════════════════════════════════════════════════════════════

class SelfPlayCallback(BaseCallback):
    """Periodically saves the training agent as a new opponent checkpoint."""

    def __init__(
        self,
        pool_dir: str,
        checkpoint_freq: int = 20_000,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.pool_dir = pool_dir
        self.checkpoint_freq = checkpoint_freq
        self._gen = 0
        self._last_checkpoint = 0

    def _on_step(self) -> bool:
        current = self.num_timesteps // self.checkpoint_freq
        if current > self._last_checkpoint:
            self._last_checkpoint = current
            self._gen += 1
            path = os.path.join(self.pool_dir, f"gen_{self._gen:04d}")
            self.model.save(path)
            if self.verbose:
                print(f"[SelfPlay] Saved generation {self._gen} "
                      f"at {self.num_timesteps} steps → {path}.zip")
        return True


# ═══════════════════════════════════════════════════════════════════════════
# Self-Play environment (hooks on_reset into the policy)
# ═══════════════════════════════════════════════════════════════════════════

class SelfPlayEnv(TrucoEnv):
    """TrucoEnv that calls opponent.on_reset() each episode."""

    def reset(self, seed=None, options=None):
        if hasattr(self.opponent, "on_reset"):
            self.opponent.on_reset()
        return super().reset(seed=seed, options=options)


# ═══════════════════════════════════════════════════════════════════════════
# Evaluation
# ═══════════════════════════════════════════════════════════════════════════

class ModelPolicy:
    """Opponent policy that wraps a trained MaskablePPO model.

    Useful for pitting two trained models against each other.
    """

    def __init__(self, model_path: str):
        self._model = MaskablePPO.load(model_path)
        self._rng = random.Random()

    def seed(self, seed: int | None):
        self._rng = random.Random(seed)

    def select_action(self, engine: TrucoEngine, legal: list[int]) -> int:
        obs = build_obs(engine, OPPONENT)
        mask = build_mask(engine, OPPONENT)
        action, _ = self._model.predict(
            obs, action_masks=mask, deterministic=False,
        )
        act = int(action)
        if act not in legal:
            return self._rng.choice(legal)
        return act


def evaluate(
    model: MaskablePPO,
    opponent_policy,
    n_games: int = 1000,
    label: str = "",
) -> float:
    """Return win-rate of *model* against *opponent_policy* over *n_games*."""
    env = TrucoEnv(opponent_policy=opponent_policy)
    wins = 0
    bar_width = 30
    for i in range(n_games):
        obs, info = env.reset(seed=i)
        done = False
        while not done:
            mask = get_action_masks(env)
            action, _ = model.predict(obs, action_masks=mask, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
        if reward > 0:
            wins += 1
        pct = (i + 1) / n_games
        filled = int(bar_width * pct)
        bar = "█" * filled + "░" * (bar_width - filled)
        wr = wins / (i + 1) * 100
        print(f"\r  vs {label:<10s} |{bar}| {i+1}/{n_games}  wr={wr:.1f}%", end="", flush=True)
    print()
    return wins / n_games


def print_eval(model: MaskablePPO, label: str = "Model", n_games: int = 1000):
    """Evaluate against all opponent styles."""
    evaluate(model, RandomPolicy(),             n_games, label="Random         ")
    evaluate(model, HeuristicPolicy(),          n_games, label="Heuristic      ")
    evaluate(model, AggressivePolicy(),         n_games, label="Aggressive     ")
    evaluate(model, TimidPolicy(),              n_games, label="Timid          ")
    evaluate(model, ErraticPolicy(),            n_games, label="Erratic        ")
    evaluate(model, ManoPriorityPolicy(),       n_games, label="ManoPriority   ")
    evaluate(model, PositionalPolicy(),         n_games, label="Positional     ")
    evaluate(model, EnvidoSpecialistPolicy(),   n_games, label="EnvidoSpec     ")
    evaluate(model, RationalPolicy(),           n_games, label="Rational       ")
    evaluate(model, TrappingPolicy(),           n_games, label="Trapping       ")
    evaluate(model, PredictableEnvidoPolicy(),  n_games, label="PredictEnvido  ")


# ═══════════════════════════════════════════════════════════════════════════
# Training phases
# ═══════════════════════════════════════════════════════════════════════════

def _tb_log(log_dir: str | None) -> str | None:
    """Return *log_dir* only if tensorboard is importable, else None."""
    if log_dir is None:
        return None
    try:
        import tensorboard  # noqa: F401
        return log_dir
    except ImportError:
        print("  (tensorboard not installed — skipping TB logging)")
        return None


def phase1(
    timesteps: int = 500_000,
    save_path: str = "models/phase1_heuristic",
    log_dir: str | None = "logs/phase1",
) -> MaskablePPO:
    """Phase 1: train with shaped rewards against HeuristicPolicy."""
    print("=" * 60)
    print("PHASE 1 — Shaped rewards vs HeuristicPolicy")
    print("=" * 60)

    env = TrucoEnv(
        opponent_policy=HeuristicPolicy(),
        reward_mode="shaped",
        shaping_weight=0.1,
        training_reveal=True,   # show opponent's real cards 50% of steps
        reveal_dropout=0.5,
    )

    model = MaskablePPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=4096,
        batch_size=128,
        n_epochs=10,
        gamma=0.999,
        ent_coef=0.05,
        verbose=1,
        tensorboard_log=_tb_log(log_dir),
    )

    t0 = time.time()
    model.learn(total_timesteps=timesteps, progress_bar=True)
    elapsed = time.time() - t0
    print(f"\nPhase 1 done in {elapsed:.0f}s ({timesteps} steps)")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.save(save_path)
    print(f"Model saved → {save_path}.zip")

    print("\nEvaluation after Phase 1:")
    print_eval(model, "Phase1")

    return model


def phase2(
    timesteps: int = 2_000_000,
    base_model_path: str | None = "models/phase1_heuristic",
    save_path: str = "models/selfplay_final",
    pool_dir: str = "models/selfplay_pool",
    checkpoint_freq: int = 20_000,
    log_dir: str | None = "logs/phase2",
    heuristic_mix: float = 0.4,
) -> MaskablePPO:
    """Phase 2: self-play with historical pool + heuristic mixing."""
    print("=" * 60)
    print("PHASE 2 — Self-Play with checkpoint pool")
    print(f"  Opponent mix: {int((1-heuristic_mix)*100)}% self-play  "
          f"/ {int(heuristic_mix*100)}% heuristic")
    print("=" * 60)

    os.makedirs(pool_dir, exist_ok=True)

    sp_policy = SelfPlayPolicy(pool_dir, heuristic_mix=heuristic_mix)
    env = SelfPlayEnv(
        opponent_policy=sp_policy,
        reward_mode="shaped",
        shaping_weight=0.2,
        training_reveal=True,   # show opponent's real cards 50% of steps
        reveal_dropout=0.5,
    )

    tb = _tb_log(log_dir)

    if base_model_path and os.path.exists(base_model_path + ".zip"):
        print(f"Loading base model from {base_model_path}.zip")
        # custom_objects overrides hyperparams stored inside the checkpoint
        # and correctly resizes the rollout buffer to the new n_steps.
        model = MaskablePPO.load(
            base_model_path,
            env=env,
            custom_objects={
                "n_steps": 4096,
                "batch_size": 128,
                "gamma": 0.999,
                "ent_coef": 0.05,
                "tensorboard_log": tb,
            },
        )
        # Seed the pool with the base model
        gen0_path = os.path.join(pool_dir, "gen_0000")
        model.save(gen0_path)
        print(f"Seeded pool with gen_0000 from base model")
    else:
        print("No base model found — starting Phase 2 from scratch")
        model = MaskablePPO(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            n_steps=4096,
            batch_size=128,
            n_epochs=10,
            gamma=0.999,
            ent_coef=0.05,
            verbose=1,
            tensorboard_log=tb,
        )

    callback = SelfPlayCallback(
        pool_dir=pool_dir,
        checkpoint_freq=checkpoint_freq,
        verbose=1,
    )

    t0 = time.time()
    model.learn(total_timesteps=timesteps, callback=callback, progress_bar=True)
    elapsed = time.time() - t0
    print(f"\nPhase 2 done in {elapsed:.0f}s ({timesteps} steps)")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.save(save_path)
    print(f"Model saved → {save_path}.zip")

    print("\nEvaluation after Phase 2:")
    print_eval(model, "SelfPlay")

    return model


def phase3(
    timesteps: int = 20_000_000,
    base_model_path: str = "models/selfplay_final",
    save_path: str = "models/phase3_refined",
    log_dir: str | None = "logs/phase3",
) -> MaskablePPO:
    """Phase 3: full consolidation against all 10 heuristic styles.

    Focuses heavily on TrappingPolicy (sandbagger) and RationalPolicy
    (predictable math player) — the two styles where phase 2 regressed.
    Uses a weighted pool: 50% Trapping, 30% Rational, 20% rest.
    Low learning rate to fix weak spots without overwriting phase 2 gains.
    """
    print("=" * 60)
    print("PHASE 3 — Surgical refinement (Trapping + Rational focus)")
    print("=" * 60)

    if not os.path.exists(base_model_path + ".zip"):
        print(f"Base model not found: {base_model_path}.zip")
        print("Run phase 2 first or copy a checkpoint to that path.")
        return None

    print(f"Loading base model from {base_model_path}.zip")

    # Full opponent pool — all 10 heuristic styles with equal weight.
    # Phase 3 is now a broad consolidation pass: the model must prove it can
    # beat every opponent type without the training reveal crutch.
    class FullHeuristicPolicy:
        _POOL = [
            HeuristicPolicy, AggressivePolicy, TimidPolicy, ErraticPolicy,
            ManoPriorityPolicy, PositionalPolicy, EnvidoSpecialistPolicy,
            RationalPolicy, TrappingPolicy, PredictableEnvidoPolicy,
        ]

        def __init__(self):
            self._rng = random.Random()
            self._current = HeuristicPolicy()

        def seed(self, seed):
            self._rng = random.Random(seed)
            cls = self._rng.choice(self._POOL)
            self._current = cls()

        def select_action(self, engine, legal):
            return self._current.select_action(engine, legal)

    env = TrucoEnv(
        opponent_policy=FullHeuristicPolicy(),
        reward_mode="shaped",
        shaping_weight=0.1,
        training_reveal=False,  # no crutch: model must use probability features alone
    )

    model = MaskablePPO.load(
        base_model_path,
        env=env,
        custom_objects={
            "n_steps": 4096,
            "batch_size": 128,
            "gamma": 0.999,
            "ent_coef": 0.02,       # lower than phase 2: exploit, don't explore
            "learning_rate": 5e-5,  # very small LR: surgical edits only
            "tensorboard_log": _tb_log(log_dir),
        },
    )

    t0 = time.time()
    model.learn(total_timesteps=timesteps, progress_bar=True)
    elapsed = time.time() - t0
    print(f"\nPhase 3 done in {elapsed:.0f}s ({timesteps} steps)")

    os.makedirs("models", exist_ok=True)
    model.save(save_path)
    print(f"Model saved → {save_path}.zip")

    print("\nEvaluation after Phase 3:")
    print_eval(model, "Phase3")

    return model


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Train Truco AI with MaskablePPO",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--phase", type=int, choices=[1, 2, 3], default=None,
        help="Run only phase 1, 2 or 3 (default: run all three)",
    )
    parser.add_argument(
        "--timesteps", type=int, default=None,
        help="Override timesteps for a single --phase run",
    )
    parser.add_argument(
        "--p1-steps", type=int, default=500_000, metavar="N",
        help="Phase 1 timesteps (default: 500 000)",
    )
    parser.add_argument(
        "--p2-steps", type=int, default=2_000_000, metavar="N",
        help="Phase 2 timesteps (default: 2 000 000)",
    )
    parser.add_argument(
        "--p3-steps", type=int, default=500_000, metavar="N",
        help="Phase 3 timesteps (default: 500 000)",
    )
    parser.add_argument(
        "--fresh", action="store_true",
        help="Delete models/ and logs/ before training (start from zero)",
    )
    parser.add_argument(
        "--eval", type=str, default=None, metavar="MODEL_PATH",
        help="Evaluate a saved model (skip training)",
    )
    parser.add_argument(
        "--vs", type=str, default=None, metavar="OPPONENT_MODEL",
        help="Pit --eval model against another trained model",
    )
    parser.add_argument(
        "--games", type=int, default=1000,
        help="Number of games for evaluation (default: 1000)",
    )
    args = parser.parse_args()

    # ── Evaluate only ───────────────────────────────────────────────────
    if args.eval:
        path = args.eval
        if not path.endswith(".zip"):
            path += ".zip"
        if not os.path.exists(path):
            print(f"Model not found: {path}")
            return
        model = MaskablePPO.load(args.eval)
        name = Path(args.eval).stem
        n = args.games

        print(f"\n{'=' * 60}")
        print(f"  Evaluando: {name}  ({n} partidas cada una)")
        print(f"{'=' * 60}")

        evaluate(model, RandomPolicy(), n, label="Random")
        evaluate(model, HeuristicPolicy(), n, label="Heuristic")

        if args.vs:
            vs_path = args.vs
            if not vs_path.endswith(".zip"):
                vs_path += ".zip"
            if not os.path.exists(vs_path):
                print(f"Opponent model not found: {vs_path}")
                return
            vs_name = Path(args.vs).stem
            evaluate(model, ModelPolicy(args.vs), n, label=vs_name)

        print()
        return

    # ── Fresh start: wipe previous models and logs ───────────────────────
    if args.fresh:
        import shutil
        for folder in ("models", "logs"):
            if os.path.exists(folder):
                shutil.rmtree(folder)
                print(f"Deleted {folder}/")

    # ── Training ─────────────────────────────────────────────────────────
    run_all = args.phase is None

    if args.phase == 1 or run_all:
        ts = args.timesteps if args.phase == 1 and args.timesteps else args.p1_steps
        phase1(timesteps=ts)

    if args.phase == 2 or run_all:
        ts = args.timesteps if args.phase == 2 and args.timesteps else args.p2_steps
        # Prefer selfplay_final (continued run) over phase1_heuristic (fresh start)
        if os.path.exists("models/selfplay_final.zip"):
            p2_base = "models/selfplay_final"
        else:
            p2_base = "models/phase1_heuristic"
        phase2(timesteps=ts, base_model_path=p2_base)

    if args.phase == 3 or run_all:
        ts = args.timesteps if args.phase == 3 and args.timesteps else args.p3_steps
        phase3(timesteps=ts)



if __name__ == "__main__":
    main()
