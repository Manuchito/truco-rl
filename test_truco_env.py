"""Validation tests for the Gymnasium TrucoEnv."""

import random
import numpy as np
import pytest
import gymnasium

from truco_env import TrucoEnv, RandomPolicy, HeuristicPolicy, OBS_DIM, NUM_ACTIONS
from truco_engine import POINTS_TO_WIN, NUM_ACTIONS as ENGINE_NUM_ACTIONS


# ═══════════════════════════════════════════════════════════════════════════
# env_checker
# ═══════════════════════════════════════════════════════════════════════════

class TestEnvChecker:
    def test_check_env_random_policy(self):
        from gymnasium.utils.env_checker import check_env
        env = TrucoEnv(opponent_policy=RandomPolicy(seed=0))
        check_env(env.unwrapped, skip_render_check=True)

    def test_check_env_heuristic_policy(self):
        from gymnasium.utils.env_checker import check_env
        env = TrucoEnv(opponent_policy=HeuristicPolicy(seed=0))
        check_env(env.unwrapped, skip_render_check=True)


# ═══════════════════════════════════════════════════════════════════════════
# Basic API
# ═══════════════════════════════════════════════════════════════════════════

class TestBasicAPI:
    def test_reset_returns_correct_shapes(self):
        env = TrucoEnv(opponent_policy=RandomPolicy(seed=0))
        obs, info = env.reset(seed=1)
        assert obs.shape == (OBS_DIM,)
        assert obs.dtype == np.float32
        assert "action_mask" in info
        assert info["action_mask"].shape == (NUM_ACTIONS,)

    def test_step_returns_correct_shapes(self):
        env = TrucoEnv(opponent_policy=RandomPolicy(seed=0))
        obs, info = env.reset(seed=1)
        mask = info["action_mask"]
        action = int(np.argmax(mask))
        obs, reward, term, trunc, info = env.step(action)
        assert obs.shape == (OBS_DIM,)
        assert isinstance(reward, float)
        assert isinstance(term, bool)
        assert isinstance(trunc, bool)
        assert "action_mask" in info

    def test_observation_in_bounds(self):
        env = TrucoEnv(opponent_policy=RandomPolicy(seed=0))
        obs, _ = env.reset(seed=42)
        assert np.all(obs >= 0.0)
        assert np.all(obs <= 1.0)

    def test_action_space_matches(self):
        env = TrucoEnv()
        assert env.action_space.n == NUM_ACTIONS
        assert env.observation_space.shape == (OBS_DIM,)


# ═══════════════════════════════════════════════════════════════════════════
# Simulate many games
# ═══════════════════════════════════════════════════════════════════════════

def _play_game(env, seed):
    """Play one full game using legal random actions. Returns (reward, steps)."""
    obs, info = env.reset(seed=seed)
    rng = random.Random(seed)
    steps = 0
    while steps < 10000:
        mask = info["action_mask"]
        legal = [a for a in range(NUM_ACTIONS) if mask[a]]
        if not legal:
            break
        action = rng.choice(legal)
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        if terminated or truncated:
            return reward, steps
    pytest.fail(f"Game with seed={seed} did not terminate in 10000 steps")


class TestMassSimulation:
    def test_1000_games_random_vs_heuristic(self):
        base = random.randint(0, 1_000_000)
        env = TrucoEnv(opponent_policy=HeuristicPolicy())
        wins = losses = 0
        for i in range(1000):
            reward, steps = _play_game(env, base + i)
            assert reward in (1.0, -1.0), f"Unexpected reward {reward}"
            if reward > 0:
                wins += 1
            else:
                losses += 1
        total = wins + losses
        assert total == 1000
        print(f"\nRandom agent vs Heuristic (base={base}): {wins}W / {losses}L "
              f"({100*wins/total:.1f}% winrate)")

    def test_1000_games_random_vs_random(self):
        base = random.randint(0, 1_000_000)
        env = TrucoEnv(opponent_policy=RandomPolicy())
        wins = losses = 0
        for i in range(1000):
            reward, steps = _play_game(env, base + i)
            assert reward in (1.0, -1.0)
            if reward > 0:
                wins += 1
            else:
                losses += 1
        total = wins + losses
        assert total == 1000
        print(f"\nRandom agent vs Random opp (base={base}): {wins}W / {losses}L "
              f"({100*wins/total:.1f}% winrate)")


# ═══════════════════════════════════════════════════════════════════════════
# Action mask invariants
# ═══════════════════════════════════════════════════════════════════════════

class TestActionMasks:
    def test_mask_never_empty_during_game(self):
        env = TrucoEnv(opponent_policy=RandomPolicy(seed=0))
        rng = random.Random(7)
        for seed in range(200):
            obs, info = env.reset(seed=seed)
            steps = 0
            while steps < 10000:
                mask = info["action_mask"]
                legal = [a for a in range(NUM_ACTIONS) if mask[a]]
                assert len(legal) > 0, (
                    f"Empty action mask at step {steps}, seed={seed}")
                action = rng.choice(legal)
                obs, reward, term, trunc, info = env.step(action)
                steps += 1
                if term or trunc:
                    break

    def test_mask_all_zero_when_game_over(self):
        env = TrucoEnv(opponent_policy=RandomPolicy(seed=0))
        rng = random.Random(1)
        obs, info = env.reset(seed=1)
        while True:
            mask = info["action_mask"]
            legal = [a for a in range(NUM_ACTIONS) if mask[a]]
            if not legal:
                break
            obs, reward, term, trunc, info = env.step(rng.choice(legal))
            if term:
                assert np.sum(info["action_mask"]) == 0
                break


# ═══════════════════════════════════════════════════════════════════════════
# Score consistency
# ═══════════════════════════════════════════════════════════════════════════

class TestScoreConsistency:
    def test_winner_reaches_30(self):
        env = TrucoEnv(opponent_policy=RandomPolicy(seed=0))
        for seed in range(500):
            reward, _ = _play_game(env, seed)
            assert max(env.engine.scores) >= POINTS_TO_WIN

    def test_reward_matches_winner(self):
        env = TrucoEnv(opponent_policy=RandomPolicy(seed=0))
        for seed in range(500):
            reward, _ = _play_game(env, seed)
            if env.engine.scores[0] >= POINTS_TO_WIN:
                assert reward == 1.0
            else:
                assert reward == -1.0


# ═══════════════════════════════════════════════════════════════════════════
# Render
# ═══════════════════════════════════════════════════════════════════════════

class TestRender:
    def test_ansi_render(self):
        env = TrucoEnv(opponent_policy=RandomPolicy(seed=0), render_mode="ansi")
        env.reset(seed=1)
        text = env.render()
        assert isinstance(text, str)
        assert "Scores" in text
        assert "Hand" in text
