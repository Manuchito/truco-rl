"""truco_env.py — Gymnasium wrapper for the Truco engine.

The learning agent is always player 0.
Player 1 is controlled by a pluggable opponent policy.
"""

from __future__ import annotations

import random
from itertools import combinations as _combinations
from typing import Any

import gymnasium
import numpy as np

from truco_engine import (
    TrucoEngine, Phase, NUM_CARDS, NUM_ACTIONS, POINTS_TO_WIN,
    POWER, ENVIDO_VAL, SUIT_OF,
    ACT_CARD0, ACT_CARD1, ACT_CARD2,
    ACT_ENVIDO, ACT_REAL_ENVIDO, ACT_FALTA_ENVIDO,
    ACT_TRUCO, ACT_QUIERO, ACT_NO_QUIERO, ACT_MAZO,
    calc_envido, hand_strength, _ACT_TO_ENVIDO, _ENVIDO_PTS,
)

# ═══════════════════════════════════════════════════════════════════════════
# Observation layout (220 floats, all in [0, 1])
# ═══════════════════════════════════════════════════════════════════════════
#
#   0..39   my hand               (one-hot 40)
#  40..79   my played cards       (one-hot 40)
#  80..119  opp played cards      (one-hot 40)
# 120       my score / 30
# 121       opp score / 30
# 122       am I mano?
# 123..125  trick number          (one-hot 3)
# 126..128  my tricks won         (one-hot 3)
# 129..131  opp tricks won        (one-hot 3)
# 132..135  truco level           (one-hot 4)
# 136       envido available?
#
# Envido reveal block (all 0 until opp envido is accepted with "quiero"):
# 137       opp_has_pair          1 if score >= 20 (has same-suit pair)
# 138       opp_pair_val_norm     (score - 20) / 13  → strength of the pair
# 139       opp_single_norm       score / 7  when no pair (else 0)
#
# NOTE: The SUIT of the pair is intentionally excluded.  In real Argentine
# Truco the scores are announced verbally at "quiero" time, but the actual
# cards (and therefore which specific suit generated the pair) are only
# shown physically at the END of the round.  During card play the AI
# legitimately knows the score but NOT the suit.
#
# Card probability block — P(opponent still holds card i) for i in 0..39:
# 140..179  opp_card_probs[0..39]
#
# Computed from:
#   - certainties (cards I hold, cards already played → P=0)
#   - envido constraint (if score revealed, only hands that match are valid)
#   - uniform prior over remaining unknowns otherwise
#
# Privileged reveal block — opponent's ACTUAL remaining hand (training only):
# 180..219  opp_true_hand[0..39]  (one-hot 40, always 0 during real play)
#
# This block is populated during training to simulate the "show cards"
# picardía rule in Truco: at end of round a player can reveal their hand.
# The AI learns to correlate its probability estimates (140..179) with the
# ground truth (180..219), and at play time relies on probabilities alone.
# To prevent over-dependence, the reveal is randomly masked ~30% of training
# steps (dropout on privileged information).
#
OBS_DIM = 220
AGENT = 0
OPPONENT = 1


# ═══════════════════════════════════════════════════════════════════════════
# Card-probability inference
# ═══════════════════════════════════════════════════════════════════════════

def compute_opp_card_probs(
    my_hand_orig: list[int],
    played_mine: list[int],
    played_opp: list[int],
    envido_score: int | None,
) -> np.ndarray:
    """Return P(opponent_has_card[i]) for all 40 cards.

    Combines three sources of information:
    1. **Certainties**: cards I hold or that have been played → P = 0.
    2. **Envido constraint**: when the opponent's envido score is revealed,
       only the hand combinations that produce exactly that score are valid.
       P(card) = fraction of valid completions that include it.
    3. **Uniform prior**: when no envido is revealed, every unknown card
       gets the same probability (remaining_hand_size / pool_size).

    The opponent always starts with exactly 3 cards and loses one per trick.
    """
    probs = np.zeros(NUM_CARDS, dtype=np.float32)

    my_set = set(my_hand_orig)
    opp_played_set = set(played_opp)
    mine_played_set = set(played_mine)

    rival_remaining = 3 - len(played_opp)
    if rival_remaining <= 0:
        return probs

    # Pool: cards that are unknown and could still be in the opponent's hand.
    # Excluded: my original hand + opponent's already-played cards + my played cards.
    excluded = my_set | opp_played_set | mine_played_set
    pool = [i for i in range(NUM_CARDS) if i not in excluded]

    if len(pool) < rival_remaining:
        return probs

    if envido_score is None:
        # No envido info → uniform distribution over the pool
        p = rival_remaining / len(pool)
        for i in pool:
            probs[i] = p
        return probs

    # Envido revealed → enumerate all possible completions of the opponent's
    # original 3-card hand and keep only those whose envido score matches.
    opp_played_list = list(played_opp)

    counts = np.zeros(NUM_CARDS, dtype=np.float32)
    total = 0
    for combo in _combinations(pool, rival_remaining):
        full_hand = opp_played_list + list(combo)
        if calc_envido(full_hand) == envido_score:
            for c in combo:
                counts[c] += 1
            total += 1

    if total > 0:
        probs = counts / total
    else:
        # Fallback (should never happen in a consistent game state)
        p = rival_remaining / len(pool)
        for i in pool:
            probs[i] = p

    return probs


# ═══════════════════════════════════════════════════════════════════════════
# Observation builder (usable by env and self-play policies)
# ═══════════════════════════════════════════════════════════════════════════

def build_obs(
    engine: TrucoEngine,
    player: int,
    reveal_opp_hand: bool = False,
) -> np.ndarray:
    """Build the 220-dim observation vector for *player*.

    Args:
        engine: the game engine.
        player: which player's perspective to build (0 = agent, 1 = opponent).
        reveal_opp_hand: when True, populates obs[180:220] with the opponent's
            actual remaining hand (privileged training signal).  Always False
            during real play or evaluation.
    """
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    if engine.game_over:
        obs[120] = engine.scores[player] / POINTS_TO_WIN
        obs[121] = engine.scores[1 - player] / POINTS_TO_WIN
        return obs

    state = engine.get_state(player)

    for cid in state["hand"]:
        if cid is not None:
            obs[cid] = 1.0
    for cid in state["played_mine"]:
        obs[40 + cid] = 1.0
    for cid in state["played_opp"]:
        obs[80 + cid] = 1.0

    obs[120] = state["score_mine"] / POINTS_TO_WIN
    obs[121] = state["score_opp"] / POINTS_TO_WIN
    obs[122] = float(state["am_mano"])

    tn = min(state["trick_num"], 2)
    obs[123 + tn] = 1.0

    twm = min(state["tricks_won_mine"], 2)
    obs[126 + twm] = 1.0
    two = min(state["tricks_won_opp"], 2)
    obs[129 + two] = 1.0

    tl = min(state["truco_lvl"], 3)
    obs[132 + tl] = 1.0

    obs[136] = float(state["envido_available"])

    rev = state["envido_revealed_opp"]
    if rev is not None:
        if rev >= 20:
            # Has a same-suit pair — encode strength only.
            # Suit is deliberately omitted: in real Truco the physical cards
            # (and therefore the suit) are only shown at END of round, not
            # when "quiero" is said.  The score IS announced verbally.
            obs[137] = 1.0              # opp_has_pair
            obs[138] = (rev - 20) / 13.0  # opp_pair_val_norm
        else:
            # No same-suit pair → best single card value
            obs[139] = rev / 7.0        # opp_single_norm

    # Card probability inference: P(opponent still holds card i) for i in 0..39
    opp_card_probs = compute_opp_card_probs(
        my_hand_orig=state["hand_orig"],
        played_mine=state["played_mine"],
        played_opp=state["played_opp"],
        envido_score=state["envido_revealed_opp"],
    )
    obs[140:180] = opp_card_probs

    # Privileged reveal block (obs[180:220]): opponent's actual remaining hand.
    # Only populated when training_reveal is active AND this step is not masked.
    # Always zero during real play — the AI must rely on obs[140:179] instead.
    if reveal_opp_hand:
        opp = 1 - player
        for cid in engine.hands[opp]:
            if cid is not None:
                obs[180 + cid] = 1.0

    return obs


def build_mask(engine: TrucoEngine, player: int) -> np.ndarray:
    """Build the 10-dim action mask for *player*."""
    m = np.zeros(NUM_ACTIONS, dtype=np.int8)
    if not engine.game_over:
        for a in engine.get_legal_actions(player):
            m[a] = 1
    return m


# ═══════════════════════════════════════════════════════════════════════════
# Opponent policies
# ═══════════════════════════════════════════════════════════════════════════

class RandomPolicy:
    """Picks uniformly among legal actions — useful for baseline testing."""

    def __init__(self, seed: int | None = None):
        self._rng = random.Random(seed)

    def seed(self, seed: int | None):
        self._rng = random.Random(seed)

    def select_action(self, engine: TrucoEngine, legal: list[int]) -> int:
        return self._rng.choice(legal)


class HeuristicPolicy:
    """Port of the original AI heuristics from truco.py to the engine actions."""

    def __init__(self, seed: int | None = None):
        self._rng = random.Random(seed)

    def seed(self, seed: int | None):
        self._rng = random.Random(seed)

    def select_action(self, engine: TrucoEngine, legal: list[int]) -> int:
        state = engine.get_state(OPPONENT)
        phase = Phase(state["phase"])

        if phase == Phase.PLAY:
            return self._play(engine, state, legal)
        elif phase == Phase.ENVIDO_RESP:
            return self._envido_resp(state, legal)
        elif phase == Phase.TRUCO_RESP:
            return self._truco_resp(engine, state, legal)
        return self._rng.choice(legal)

    # ── PLAY ────────────────────────────────────────────────────────────

    def _play(self, engine: TrucoEngine, state: dict, legal: list[int]) -> int:
        hand = state["hand"]
        env_score = calc_envido(state["hand_orig"])
        tw = state["tricks_won_mine"]
        hs = hand_strength(hand)

        if state["envido_available"] and self._should_call_envido(env_score):
            if ACT_ENVIDO in legal:
                return ACT_ENVIDO

        if self._should_call_truco(hs, tw, state["truco_lvl"]):
            if ACT_TRUCO in legal:
                return ACT_TRUCO

        return self._pick_card(hand, engine.trick_cards[AGENT], state, legal)

    def _should_call_envido(self, env: int) -> bool:
        if env >= 28:
            return True
        if env >= 25:
            return self._rng.random() < 0.55
        if env >= 23:
            return self._rng.random() < 0.20
        return False

    def _should_call_truco(self, hs: int, tw: int, lvl: int) -> bool:
        if lvl >= 3:
            return False
        if lvl == 0:
            if hs >= 22:
                return self._rng.random() < 0.7
            if tw >= 1 and hs >= 14:
                return self._rng.random() < 0.5
        elif lvl == 1 and hs >= 20:
            return self._rng.random() < 0.4
        elif lvl == 2 and hs >= 24:
            return self._rng.random() < 0.3
        return False

    def _pick_card(self, hand: list, opp_card, state: dict,
                   legal: list[int]) -> int:
        card_actions = [a for a in legal if a <= ACT_CARD2]
        if not card_actions:
            return ACT_MAZO
        valid = [(a, hand[a]) for a in card_actions if hand[a] is not None]
        if not valid:
            return ACT_MAZO

        if opp_card is None:
            if state["tricks_won_mine"] >= 1:
                return min(valid, key=lambda x: POWER[x[1]])[0]
            sorted_v = sorted(valid, key=lambda x: POWER[x[1]])
            return sorted_v[len(sorted_v) // 2][0]

        opp_pow = POWER[opp_card]
        beaters = [(a, c) for a, c in valid if POWER[c] > opp_pow]
        if beaters:
            return min(beaters, key=lambda x: POWER[x[1]])[0]
        return min(valid, key=lambda x: POWER[x[1]])[0]

    # ── ENVIDO_RESP ─────────────────────────────────────────────────────

    def _envido_resp(self, state: dict, legal: list[int]) -> int:
        env = calc_envido(state["hand_orig"])
        chain = state["envido_chain"]
        accumulated = sum(_ENVIDO_PTS.get(t, 0) for t in chain)
        last = chain[-1] if chain else "envido"

        if env >= 31 and last != "falta_envido" and ACT_FALTA_ENVIDO in legal:
            return ACT_FALTA_ENVIDO
        if env >= 28:
            if last == "envido" and ACT_REAL_ENVIDO in legal and self._rng.random() < 0.5:
                return ACT_REAL_ENVIDO
            return ACT_QUIERO
        if env >= 25:
            return ACT_QUIERO
        if env >= 22:
            return ACT_QUIERO if self._rng.random() < 0.45 else ACT_NO_QUIERO
        if env >= 20 and accumulated <= 2 and self._rng.random() < 0.3:
            return ACT_QUIERO
        return ACT_NO_QUIERO

    # ── TRUCO_RESP ──────────────────────────────────────────────────────

    def _truco_resp(self, engine: TrucoEngine, state: dict,
                    legal: list[int]) -> int:
        env_score = calc_envido(state["hand_orig"])
        if state["envido_available"] and self._should_call_envido(env_score):
            if ACT_ENVIDO in legal:
                return ACT_ENVIDO

        hs = hand_strength(state["hand"])
        tw = state["tricks_won_mine"]
        if hs >= 22 and ACT_TRUCO in legal:
            return ACT_TRUCO if self._rng.random() < 0.5 else ACT_QUIERO
        if hs >= 16:
            return ACT_QUIERO
        if hs >= 10:
            if tw >= 1:
                return ACT_QUIERO
            return ACT_QUIERO if self._rng.random() < 0.4 else ACT_NO_QUIERO
        return ACT_NO_QUIERO if self._rng.random() < 0.7 else ACT_QUIERO


class AggressivePolicy(HeuristicPolicy):
    """Bluffer: calls truco/envido with much weaker hands.

    Simulates a player who bets aggressively regardless of cards,
    forcing the AI to learn to detect bluffs and hold its nerve.
    """

    def _should_call_envido(self, env: int) -> bool:
        if env >= 22:
            return True
        if env >= 18:
            return self._rng.random() < 0.6
        if env >= 14:
            return self._rng.random() < 0.3
        return self._rng.random() < 0.1

    def _should_call_truco(self, hs: int, tw: int, lvl: int) -> bool:
        if lvl >= 3:
            return False
        if lvl == 0:
            if hs >= 14:
                return self._rng.random() < 0.85
            return self._rng.random() < 0.4
        elif lvl == 1 and hs >= 10:
            return self._rng.random() < 0.6
        elif lvl == 2 and hs >= 14:
            return self._rng.random() < 0.5
        return False

    def _envido_resp(self, state: dict, legal: list[int]) -> int:
        env = calc_envido(state["hand_orig"])
        chain = state["envido_chain"]
        last = chain[-1] if chain else "envido"
        # Always escalate if possible
        if last != "falta_envido" and ACT_FALTA_ENVIDO in legal and self._rng.random() < 0.4:
            return ACT_FALTA_ENVIDO
        if env >= 20:
            return ACT_QUIERO
        if env >= 16:
            return ACT_QUIERO if self._rng.random() < 0.6 else ACT_NO_QUIERO
        return ACT_QUIERO if self._rng.random() < 0.3 else ACT_NO_QUIERO


class TimidPolicy(HeuristicPolicy):
    """Timid/passive: rarely bets, folds easily, plays it safe.

    Simulates a conservative player. Forces the AI to learn
    to push advantage when the opponent won't fight back.
    """

    def _should_call_envido(self, env: int) -> bool:
        if env >= 31:
            return True
        if env >= 28:
            return self._rng.random() < 0.5
        return False

    def _should_call_truco(self, hs: int, tw: int, lvl: int) -> bool:
        if lvl >= 1:
            return False
        if hs >= 26:
            return self._rng.random() < 0.5
        return False

    def _envido_resp(self, state: dict, legal: list[int]) -> int:
        env = calc_envido(state["hand_orig"])
        if env >= 30:
            return ACT_QUIERO
        if env >= 27:
            return ACT_QUIERO if self._rng.random() < 0.5 else ACT_NO_QUIERO
        return ACT_NO_QUIERO

    def _truco_resp(self, engine: TrucoEngine, state: dict,
                    legal: list[int]) -> int:
        hs = hand_strength(state["hand"])
        tw = state["tricks_won_mine"]
        if hs >= 24 and tw >= 1:
            return ACT_QUIERO
        if hs >= 20:
            return ACT_QUIERO if self._rng.random() < 0.4 else ACT_NO_QUIERO
        return ACT_NO_QUIERO


class ErraticPolicy(HeuristicPolicy):
    """Erratic: makes mostly heuristic decisions but with high randomness.

    Simulates an unpredictable human player. Helps the AI
    avoid overfitting to purely rational opponents.
    """

    def __init__(self, seed: int | None = None, noise: float = 0.35):
        super().__init__(seed)
        self.noise = noise

    def select_action(self, engine: TrucoEngine, legal: list[int]) -> int:
        if self._rng.random() < self.noise:
            return self._rng.choice(legal)
        return super().select_action(engine, legal)


class ManoPriorityPolicy(HeuristicPolicy):
    """Exploits the mano positional advantage.

    When mano (plays first), calls envido with a lower threshold and
    plays a medium card first to disguise hand strength.
    After winning trick 1, calls truco from a position of control.
    """

    def _should_call_envido(self, env: int) -> bool:
        if env >= 22:
            return True
        if env >= 18:
            return self._rng.random() < 0.4
        return False

    def _pick_card(self, hand: list, opp_card, state: dict,
                   legal: list[int]) -> int:
        card_actions = [a for a in legal if a <= ACT_CARD2]
        if not card_actions:
            return ACT_MAZO
        valid = [(a, hand[a]) for a in card_actions if hand[a] is not None]
        if not valid:
            return ACT_MAZO

        # When mano and opening the trick, play the middle card to hide strength
        if opp_card is None and state["am_mano"]:
            sorted_v = sorted(valid, key=lambda x: POWER[x[1]])
            return sorted_v[len(sorted_v) // 2][0]

        if opp_card is None:
            if state["tricks_won_mine"] >= 1:
                return min(valid, key=lambda x: POWER[x[1]])[0]
            sorted_v = sorted(valid, key=lambda x: POWER[x[1]])
            return sorted_v[len(sorted_v) // 2][0]

        opp_pow = POWER[opp_card]
        beaters = [(a, c) for a, c in valid if POWER[c] > opp_pow]
        if beaters:
            return min(beaters, key=lambda x: POWER[x[1]])[0]
        return min(valid, key=lambda x: POWER[x[1]])[0]


class PositionalPolicy(HeuristicPolicy):
    """Adjusts risk appetite based on the current scoreboard.

    Leading comfortably → conservative (don't risk the lead).
    Losing badly       → desperate (call everything, can't afford to fold).
    Close game         → standard heuristic logic.
    """

    def _mode(self, state: dict) -> str:
        gap = state["score_mine"] - state["score_opp"]
        if gap >= 12:
            return "leading"
        if gap <= -12:
            return "trailing"
        return "normal"

    def select_action(self, engine: TrucoEngine, legal: list[int]) -> int:
        state = engine.get_state(OPPONENT)
        mode = self._mode(state)
        phase = Phase(state["phase"])

        if mode == "trailing":
            # Desperate: accept everything, escalate aggressively
            if phase == Phase.ENVIDO_RESP:
                if ACT_FALTA_ENVIDO in legal:
                    return ACT_FALTA_ENVIDO
                return ACT_QUIERO if ACT_QUIERO in legal else self._rng.choice(legal)
            if phase == Phase.TRUCO_RESP:
                return ACT_TRUCO if ACT_TRUCO in legal else (
                    ACT_QUIERO if ACT_QUIERO in legal else self._rng.choice(legal)
                )

        if mode == "leading":
            # Conservative: only accept with strong hands
            if phase == Phase.ENVIDO_RESP:
                env = calc_envido(state["hand_orig"])
                return ACT_QUIERO if env >= 28 else ACT_NO_QUIERO
            if phase == Phase.TRUCO_RESP:
                hs = hand_strength(state["hand"])
                return ACT_QUIERO if hs >= 22 else ACT_NO_QUIERO
            if phase == Phase.PLAY:
                # Don't initiate bets when leading
                state2 = state
                hand = state2["hand"]
                return self._pick_card(
                    hand, engine.trick_cards[AGENT], state2, legal
                )

        return super().select_action(engine, legal)


class EnvidoSpecialistPolicy(HeuristicPolicy):
    """Envido-first player: bluffs wildly in envido, plays truco defensively.

    Calls or raises envido with as few as 15 points. Launches falta envido
    as a bluff. Then protects those gained points by going to mazo in truco
    if the hand is weak.
    """

    def _should_call_envido(self, env: int) -> bool:
        if env >= 15:
            return True
        return self._rng.random() < 0.5

    def _should_call_truco(self, hs: int, tw: int, lvl: int) -> bool:
        if lvl >= 1:
            return False
        return hs >= 28 and self._rng.random() < 0.3

    def _envido_resp(self, state: dict, legal: list[int]) -> int:
        chain = state["envido_chain"]
        last = chain[-1] if chain else "envido"
        if last != "falta_envido" and ACT_FALTA_ENVIDO in legal:
            if self._rng.random() < 0.6:
                return ACT_FALTA_ENVIDO
        return ACT_QUIERO if ACT_QUIERO in legal else ACT_NO_QUIERO

    def _truco_resp(self, engine: TrucoEngine, state: dict,
                    legal: list[int]) -> int:
        env_score = calc_envido(state["hand_orig"])
        if state["envido_available"] and env_score >= 15:
            if ACT_ENVIDO in legal:
                return ACT_ENVIDO
        hs = hand_strength(state["hand"])
        tw = state["tricks_won_mine"]
        # Already got envido points and hand is weak → protect them, fold truco
        if tw == 0 and hs < 16:
            return ACT_NO_QUIERO if ACT_NO_QUIERO in legal else self._rng.choice(legal)
        return ACT_QUIERO if ACT_QUIERO in legal else ACT_NO_QUIERO

    def _play(self, engine: TrucoEngine, state: dict, legal: list[int]) -> int:
        hand = state["hand"]
        hs = hand_strength(hand)
        env_score = calc_envido(state["hand_orig"])

        if state["envido_available"]:
            if ACT_ENVIDO in legal:
                return ACT_ENVIDO

        if hs >= 28 and state["truco_lvl"] == 0:
            if ACT_TRUCO in legal and self._rng.random() < 0.3:
                return ACT_TRUCO

        # Weak hand in trick 2 with no tricks won → go to mazo
        if state["trick_num"] == 1 and state["tricks_won_mine"] == 0 and hs < 12:
            if ACT_MAZO in legal:
                return ACT_MAZO

        return self._pick_card(hand, engine.trick_cards[AGENT], state, legal)


class RationalPolicy(HeuristicPolicy):
    """Strictly rational: only bets when the math justifies it, never bluffs.

    Envido only with 27+. Truco only with genuinely strong cards.
    Escalation only when it makes mathematical sense.
    """

    def _should_call_envido(self, env: int) -> bool:
        return env >= 27

    def _should_call_truco(self, hs: int, tw: int, lvl: int) -> bool:
        if lvl >= 3:
            return False
        thresholds = {0: 24, 1: 26, 2: 28}
        return hs >= thresholds.get(lvl, 30)

    def _envido_resp(self, state: dict, legal: list[int]) -> int:
        env = calc_envido(state["hand_orig"])
        chain = state["envido_chain"]
        last = chain[-1] if chain else "envido"
        if env >= 31 and last != "falta_envido" and ACT_FALTA_ENVIDO in legal:
            return ACT_FALTA_ENVIDO
        if env >= 27:
            if last == "envido" and ACT_REAL_ENVIDO in legal:
                return ACT_REAL_ENVIDO
            return ACT_QUIERO
        return ACT_NO_QUIERO

    def _truco_resp(self, engine: TrucoEngine, state: dict,
                    legal: list[int]) -> int:
        hs = hand_strength(state["hand"])
        tw = state["tricks_won_mine"]
        required = 20 if tw >= 1 else 26
        return ACT_QUIERO if hs >= required else ACT_NO_QUIERO


class PredictableEnvidoPolicy(HeuristicPolicy):
    """100 % deterministic in envido decisions — zero randomness, zero bluffing.

    Designed so the AI can learn to read and exploit a transparent opponent:

    · Calls envido if and only if score >= 23 (never bluffs, never hides it).
    · Escalates to real_envido if score >= 28, falta_envido if score >= 32.
    · When responding: accepts if score > the score threshold implied by the
      chain; refuses otherwise.  Decisions are fully deterministic — given the
      same hand the opponent *always* makes the same envido call, making its
      range perfectly readable after enough exposure.

    Truco decisions follow the standard heuristic so the AI must still play
    good card strategy — the only "easy" part is envido.
    """

    def _should_call_envido(self, env: int) -> bool:
        return env >= 23

    def _envido_resp(self, state: dict, legal: list[int]) -> int:
        env = calc_envido(state["hand_orig"])
        chain = state["envido_chain"]
        last = chain[-1] if chain else "envido"

        # Strict escalation ladder — no randomness
        if env >= 32 and last != "falta_envido" and ACT_FALTA_ENVIDO in legal:
            return ACT_FALTA_ENVIDO
        if env >= 28:
            if last == "envido" and ACT_REAL_ENVIDO in legal:
                return ACT_REAL_ENVIDO
            return ACT_QUIERO
        if env >= 23:
            return ACT_QUIERO
        # Below threshold → always fold, never bluff
        return ACT_NO_QUIERO


class TrappingPolicy(HeuristicPolicy):
    """Sandbagger: hides strong hands to lure opponents into calling truco.

    With a powerful hand, plays a weak card in trick 1 and stays quiet.
    When the opponent calls truco thinking they have the edge, responds
    with a retruco. In trick 2+, reveals the strong hand.
    """

    def _has_strong_hand(self, hand: list) -> bool:
        cards = [c for c in hand if c is not None]
        if not cards:
            return False
        powers = sorted([POWER[c] for c in cards], reverse=True)
        top2 = sum(powers[:2]) if len(powers) >= 2 else powers[0]
        return top2 >= 22

    def _pick_weak_card(self, hand: list, legal: list[int]) -> int:
        card_actions = [a for a in legal if a <= ACT_CARD2]
        if not card_actions:
            return ACT_MAZO
        valid = [(a, hand[a]) for a in card_actions if hand[a] is not None]
        if not valid:
            return ACT_MAZO
        return min(valid, key=lambda x: POWER[x[1]])[0]

    def _play(self, engine: TrucoEngine, state: dict, legal: list[int]) -> int:
        hand = state["hand"]
        hs = hand_strength(hand)
        env_score = calc_envido(state["hand_orig"])

        if state["envido_available"] and self._should_call_envido(env_score):
            if ACT_ENVIDO in legal:
                return ACT_ENVIDO

        # Trap mode: strong hand in trick 1 → play weak, don't call truco
        if state["trick_num"] == 0 and self._has_strong_hand(hand):
            return self._pick_weak_card(hand, legal)

        # Trick 2+ with a won trick and strong cards → NOW call truco
        if state["trick_num"] >= 1 and state["tricks_won_mine"] >= 1:
            if state["truco_lvl"] == 0 and ACT_TRUCO in legal and hs >= 16:
                return ACT_TRUCO

        if self._should_call_truco(hs, state["tricks_won_mine"], state["truco_lvl"]):
            if ACT_TRUCO in legal:
                return ACT_TRUCO

        return self._pick_card(hand, engine.trick_cards[AGENT], state, legal)

    def _truco_resp(self, engine: TrucoEngine, state: dict,
                    legal: list[int]) -> int:
        hs = hand_strength(state["hand"])
        tw = state["tricks_won_mine"]
        # Opponent walked into the trap → retruco
        if hs >= 18 and ACT_TRUCO in legal:
            return ACT_TRUCO
        if hs >= 14:
            return ACT_QUIERO
        if tw >= 1 and hs >= 10:
            return ACT_QUIERO
        return ACT_NO_QUIERO


# ═══════════════════════════════════════════════════════════════════════════
# Gymnasium environment
# ═══════════════════════════════════════════════════════════════════════════

class TrucoEnv(gymnasium.Env):
    """Single-agent Gymnasium wrapper for Truco Argentino.

    The learning agent is player 0. Player 1 is driven by *opponent_policy*.
    """

    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(
        self,
        opponent_policy=None,
        render_mode: str | None = None,
        reward_mode: str = "sparse",
        shaping_weight: float = 0.1,
        training_reveal: bool = False,
        reveal_dropout: float = 0.3,
    ):
        """
        Args:
            opponent_policy: policy controlling player 1 (default: HeuristicPolicy)
            render_mode: "human" or "ansi"
            reward_mode: "sparse" (only +1/-1 at game end) or
                         "shaped" (small intermediate rewards for score changes)
            shaping_weight: multiplier for intermediate rewards (only used
                            when reward_mode="shaped").  Final game-end reward
                            is always +1/-1 regardless of this value.
            training_reveal: when True, populates obs[180:220] with the
                opponent's actual remaining hand each step (privileged info).
                Simulates the Truco "show cards" picardía rule so the AI can
                calibrate its probability estimates during training.
                Always False for real play and evaluation.
            reveal_dropout: fraction of steps where the reveal is randomly
                masked even when training_reveal=True.  Prevents the model
                from ignoring the probability features (140..179) and only
                relying on the ground-truth reveal.  Default: 30%.
        """
        super().__init__()
        self.action_space = gymnasium.spaces.Discrete(NUM_ACTIONS)
        self.observation_space = gymnasium.spaces.Box(
            low=0.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32,
        )
        self.engine = TrucoEngine()
        self.opponent = opponent_policy or HeuristicPolicy()
        self.render_mode = render_mode
        self._reward_mode = reward_mode
        self._shaping_weight = shaping_weight
        self._training_reveal = training_reveal
        self._reveal_dropout = reveal_dropout
        self._prev_scores: list[int] = [0, 0]
        self._rng = random.Random()

    # ── Gym API ─────────────────────────────────────────────────────────

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self.engine.reset(seed=seed)
        if hasattr(self.opponent, "seed"):
            self.opponent.seed(seed)
        self._prev_scores = [0, 0]
        self._advance_opponent()
        self._prev_scores = list(self.engine.scores)
        obs = self._observe()
        info = self._info()
        return obs, info

    def step(
        self, action: int,
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        mask = self._mask()
        if not mask[action]:
            obs = self._observe()
            return obs, -1.0, True, False, self._info()

        self.engine.step(AGENT, action)
        self._advance_opponent()

        obs = self._observe()
        reward = self._compute_reward()
        self._prev_scores = list(self.engine.scores)
        terminated = self.engine.game_over
        return obs, reward, terminated, False, self._info()

    def render(self):
        if self.render_mode == "ansi":
            return self._render_ansi()
        if self.render_mode == "human":
            print(self._render_ansi())

    # ── Internals ───────────────────────────────────────────────────────

    def _advance_opponent(self):
        """Step the opponent until it's the agent's turn or game ends."""
        while (not self.engine.game_over
               and self.engine.current_player == OPPONENT):
            legal = self.engine.get_legal_actions(OPPONENT)
            act = self.opponent.select_action(self.engine, legal)
            self.engine.step(OPPONENT, act)

    def action_masks(self) -> np.ndarray:
        """Expose action mask for sb3-contrib MaskablePPO."""
        return build_mask(self.engine, AGENT)

    def _observe(self) -> np.ndarray:
        reveal = (
            self._training_reveal
            and self._rng.random() >= self._reveal_dropout
        )
        return build_obs(self.engine, AGENT, reveal_opp_hand=reveal)

    def _mask(self) -> np.ndarray:
        return build_mask(self.engine, AGENT)

    def _compute_reward(self) -> float:
        if self.engine.game_over:
            if self.engine.scores[AGENT] >= POINTS_TO_WIN:
                return 1.0
            return -1.0

        if self._reward_mode == "sparse":
            return 0.0

        # shaped: small reward proportional to score changes
        my_delta = self.engine.scores[AGENT] - self._prev_scores[AGENT]
        opp_delta = self.engine.scores[OPPONENT] - self._prev_scores[OPPONENT]
        return (my_delta - opp_delta) / POINTS_TO_WIN * self._shaping_weight

    def _info(self) -> dict:
        return {"action_mask": self._mask()}

    def _render_ansi(self) -> str:
        from truco_engine import card_name, TRUCO_NAMES
        e = self.engine
        lines = [
            f"Scores: Agent={e.scores[0]} Opp={e.scores[1]}",
            f"Mano: {'Agent' if e.mano == 0 else 'Opp'}",
            f"Truco lvl: {e.truco_lvl}",
            f"Phase: {e.phase.name}",
            f"Trick: {e.trick_num}  Won: {e.tricks_won}",
        ]
        if not e.game_over:
            hand_str = [card_name(c) if c is not None else "---"
                        for c in e.hands[AGENT]]
            lines.append(f"Hand: {hand_str}")
            lines.append(f"Legal: {e.get_legal_actions(AGENT)}")
        return "\n".join(lines)
