"""truco_engine.py — Headless Truco Argentino state machine for RL.

Pure game logic: no prints, no inputs, no AI decisions.
Accepts integer actions, returns state and legal actions.
"""

from __future__ import annotations

import random
from enum import IntEnum

# ═══════════════════════════════════════════════════════════════════════════
# Card scheme: 40 cards, card_id = suit_index * 10 + number_index
# ═══════════════════════════════════════════════════════════════════════════

NUMBERS = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12]
SUIT_NAMES = ["Espada", "Basto", "Copa", "Oro"]
NUM_CARDS = 40
CARDS_PER_SUIT = 10
POINTS_TO_WIN = 30


def _build_lookup_tables():
    power = [0] * NUM_CARDS
    envido_val = [0] * NUM_CARDS
    suit_of = [0] * NUM_CARDS
    number_of = [0] * NUM_CARDS

    special = {
        (1, 0): 14,   # 1 de Espada
        (1, 1): 13,   # 1 de Basto
        (7, 0): 12,   # 7 de Espada
        (7, 3): 11,   # 7 de Oro
        (1, 2): 8,    # 1 de Copa
        (1, 3): 8,    # 1 de Oro
        (7, 2): 4,    # 7 de Copa
        (7, 1): 4,    # 7 de Basto
    }
    generic = {3: 10, 2: 9, 1: 8, 12: 7, 11: 6, 10: 5, 7: 4, 6: 3, 5: 2, 4: 1}

    for cid in range(NUM_CARDS):
        s = cid // CARDS_PER_SUIT
        ni = cid % CARDS_PER_SUIT
        n = NUMBERS[ni]
        suit_of[cid] = s
        number_of[cid] = n
        envido_val[cid] = n if n <= 7 else 0
        power[cid] = special.get((n, s), generic.get(n, 0))

    return power, envido_val, suit_of, number_of


POWER, ENVIDO_VAL, SUIT_OF, NUMBER_OF = _build_lookup_tables()

# ═══════════════════════════════════════════════════════════════════════════
# Game constants
# ═══════════════════════════════════════════════════════════════════════════

TRUCO_WIN_PTS = [1, 2, 3, 4]       # index = accepted truco level
TRUCO_NAMES = {0: "", 1: "Truco", 2: "Retruco", 3: "Vale Cuatro"}

# ── Actions ─────────────────────────────────────────────────────────────

ACT_CARD0 = 0
ACT_CARD1 = 1
ACT_CARD2 = 2
ACT_ENVIDO = 3
ACT_REAL_ENVIDO = 4
ACT_FALTA_ENVIDO = 5
ACT_TRUCO = 6
ACT_QUIERO = 7
ACT_NO_QUIERO = 8
ACT_MAZO = 9
NUM_ACTIONS = 10

_ACT_TO_ENVIDO = {
    ACT_ENVIDO: "envido",
    ACT_REAL_ENVIDO: "real_envido",
    ACT_FALTA_ENVIDO: "falta_envido",
}
_ENVIDO_PTS = {"envido": 2, "real_envido": 3, "falta_envido": 0}


class Phase(IntEnum):
    PLAY = 0
    ENVIDO_RESP = 1
    TRUCO_RESP = 2
    GAME_OVER = 3


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════

def calc_envido(hand_ids: list[int | None]) -> int:
    """Envido score for a hand of card_ids (Nones are skipped)."""
    return calc_envido_with_suit(hand_ids)[0]


def calc_envido_with_suit(hand_ids: list[int | None]) -> tuple[int, int | None]:
    """Return (envido_score, best_suit_index) for a hand.

    best_suit_index is the suit (0=Espada,1=Basto,2=Copa,3=Oro) that produced
    the highest pair (+20).  None when no same-suit pair was the best result
    (i.e. the player's best envido comes from a single card).
    """
    ids = [c for c in hand_ids if c is not None]
    if not ids:
        return 0, None
    by_suit: dict[int, list[int]] = {}
    for cid in ids:
        by_suit.setdefault(SUIT_OF[cid], []).append(ENVIDO_VAL[cid])
    best = max(ENVIDO_VAL[c] for c in ids)
    best_suit: int | None = None
    for s, vals in by_suit.items():
        if len(vals) >= 2:
            top2 = sorted(vals, reverse=True)[:2]
            pair_score = top2[0] + top2[1] + 20
            if pair_score > best:           # pair always beats single (20 > 7)
                best = pair_score
                best_suit = s
    return best, best_suit


def hand_strength(hand_ids: list[int | None]) -> int:
    """Sum of top-2 card powers — rough trick-taking measure."""
    powers = sorted((POWER[c] for c in hand_ids if c is not None), reverse=True)
    return sum(powers[:2])


def card_name(cid: int) -> str:
    """Human-readable card name for debugging."""
    return f"{NUMBER_OF[cid]} de {SUIT_NAMES[SUIT_OF[cid]]}"


# ═══════════════════════════════════════════════════════════════════════════
# Engine
# ═══════════════════════════════════════════════════════════════════════════

class TrucoEngine:
    """Turn-based Truco Argentino state machine.

    Usage::

        engine = TrucoEngine()
        engine.reset(seed=42)
        while not engine.game_over:
            p = engine.current_player
            actions = engine.get_legal_actions(p)
            engine.step(p, pick(actions))
    """

    # ── Lifecycle ───────────────────────────────────────────────────────

    def reset(self, seed: int | None = None):
        """Start a brand-new game (scores reset to 0-0)."""
        self._rng = random.Random(seed)
        self.scores: list[int] = [0, 0]
        self.mano: int = self._rng.randint(0, 1)
        self.phase = Phase.PLAY
        self._start_round()

    def _start_round(self):
        deck = list(range(NUM_CARDS))
        self._rng.shuffle(deck)
        self.hands: list[list[int | None]] = [
            [deck[0], deck[1], deck[2]],
            [deck[3], deck[4], deck[5]],
        ]
        self.hands_orig: list[list[int]] = [list(h) for h in self.hands]  # type: ignore[arg-type]

        self.trick_num: int = 0
        self.trick_cards: list[int | None] = [None, None]
        self.trick_results: list[int] = []
        self.tricks_won: list[int] = [0, 0]
        self.played_cards: list[list[int]] = [[], []]

        self.truco_lvl: int = 0
        self._truco_caller: int | None = None
        self._pending_truco_lvl: int | None = None

        self.envido_available: bool = True
        self._envido_chain: list[str] = []
        self.envido_revealed: list[int | None] = [None, None]
        # Suit (0=Espada,1=Basto,2=Copa,3=Oro) of the best envido pair per player.
        # Set when envido is accepted (quiero); None if no pair or not yet revealed.
        self.envido_pair_suit: list[int | None] = [None, None]

        self._play_turn_player: int = self.mano
        self._current_player: int = self.mano
        self.phase = Phase.PLAY

    # ── Properties ──────────────────────────────────────────────────────

    @property
    def current_player(self) -> int:
        return self._current_player

    @property
    def game_over(self) -> bool:
        return self.phase == Phase.GAME_OVER

    # ── Legal actions ───────────────────────────────────────────────────

    def get_legal_actions(self, player: int) -> list[int]:
        """Return sorted list of legal action ints for *player*."""
        if self.game_over or player != self._current_player:
            return []

        acts: list[int] = []

        if self.phase == Phase.PLAY:
            for s in range(3):
                if self.hands[player][s] is not None:
                    acts.append(s)
            if self.trick_num == 0 and self.envido_available:
                # Primera vez cantando: solo envido, real envido o falta envido
                # (la cadena está vacía, cualquiera es válido como apertura)
                acts.extend([ACT_ENVIDO, ACT_REAL_ENVIDO, ACT_FALTA_ENVIDO])
            if self.truco_lvl < 3 and self._truco_caller != player:
                acts.append(ACT_TRUCO)
            acts.append(ACT_MAZO)

        elif self.phase == Phase.ENVIDO_RESP:
            acts.extend([ACT_QUIERO, ACT_NO_QUIERO])
            last = self._envido_chain[-1]
            envido_count    = self._envido_chain.count("envido")
            has_real        = "real_envido" in self._envido_chain
            has_falta       = "falta_envido" in self._envido_chain

            if not has_falta:
                if last == "envido":
                    # Segundo envido solo si no se cantó todavía dos veces
                    if envido_count < 2:
                        acts.append(ACT_ENVIDO)
                    # Real envido solo si no se cantó aún
                    if not has_real:
                        acts.append(ACT_REAL_ENVIDO)
                    acts.append(ACT_FALTA_ENVIDO)
                elif last == "real_envido":
                    acts.append(ACT_FALTA_ENVIDO)

        elif self.phase == Phase.TRUCO_RESP:
            acts.extend([ACT_QUIERO, ACT_NO_QUIERO])
            if (self._pending_truco_lvl is not None
                    and self._pending_truco_lvl < 3):
                acts.append(ACT_TRUCO)
            if self.trick_num == 0 and self.envido_available:
                # Primera apertura del envido (cadena vacía)
                acts.extend([ACT_ENVIDO, ACT_REAL_ENVIDO, ACT_FALTA_ENVIDO])

        return sorted(acts)

    # ── Step dispatcher ─────────────────────────────────────────────────

    def step(self, player: int, action: int):
        """Execute *action* for *player*.  Mutates state in-place."""
        assert player == self._current_player, (
            f"Player {player} cannot act (current: {self._current_player})")
        assert action in self.get_legal_actions(player), (
            f"Illegal action {action} for player {player} "
            f"in phase {self.phase.name}")

        if self.phase == Phase.PLAY:
            self._step_play(player, action)
        elif self.phase == Phase.ENVIDO_RESP:
            self._step_envido_resp(player, action)
        elif self.phase == Phase.TRUCO_RESP:
            self._step_truco_resp(player, action)

    # ── PLAY phase ──────────────────────────────────────────────────────

    def _step_play(self, player: int, action: int):
        if action <= ACT_CARD2:
            self._play_card(player, action)
        elif action in _ACT_TO_ENVIDO:
            self._call_envido(player, action)
        elif action == ACT_TRUCO:
            self._call_truco(player)
        elif action == ACT_MAZO:
            self._ir_al_mazo(player)

    def _play_card(self, player: int, slot: int):
        card = self.hands[player][slot]
        self.hands[player][slot] = None
        self.trick_cards[player] = card
        self.played_cards[player].append(card)  # type: ignore[arg-type]

        if self.trick_cards[1 - player] is not None:
            self._resolve_trick()
        else:
            self._current_player = 1 - player

    def _resolve_trick(self):
        c0, c1 = self.trick_cards
        p0, p1 = POWER[c0], POWER[c1]  # type: ignore[index]
        if p0 > p1:
            winner = 0
        elif p1 > p0:
            winner = 1
        else:
            winner = -1

        self.trick_results.append(winner)
        if winner >= 0:
            self.tricks_won[winner] += 1

        self.envido_available = False

        decided = self._is_round_decided()
        if decided is not None:
            self._end_round(decided)
        else:
            self.trick_num += 1
            self.trick_cards = [None, None]
            leader = winner if winner >= 0 else self.mano
            self._current_player = leader
            self._play_turn_player = leader

    def _is_round_decided(self) -> int | None:
        """Return winning player (0/1) if the round is over, else None."""
        res = self.trick_results
        p = res.count(0)
        c = res.count(1)
        n = len(res)

        if p >= 2:
            return 0
        if c >= 2:
            return 1

        if n == 2:
            a, b = res
            if a == -1 and b != -1:
                return b
            if a != -1 and b == -1:
                return a
            return None

        if n == 3:
            if p > c:
                return 0
            if c > p:
                return 1
            for r in res:
                if r != -1:
                    return r
            return self.mano

        return None

    def _end_round(self, winner: int):
        pts = TRUCO_WIN_PTS[self.truco_lvl]
        self.scores[winner] += pts
        if max(self.scores) >= POINTS_TO_WIN:
            self.phase = Phase.GAME_OVER
        else:
            self.mano = 1 - self.mano
            self._start_round()

    def _ir_al_mazo(self, player: int):
        opp = 1 - player
        pts = TRUCO_WIN_PTS[self.truco_lvl]
        self.scores[opp] += pts
        if max(self.scores) >= POINTS_TO_WIN:
            self.phase = Phase.GAME_OVER
        else:
            self.mano = 1 - self.mano
            self._start_round()

    # ── Envido ──────────────────────────────────────────────────────────

    def _call_envido(self, player: int, action: int):
        self._envido_chain = [_ACT_TO_ENVIDO[action]]
        self.envido_available = False
        self._play_turn_player = player
        self.phase = Phase.ENVIDO_RESP
        self._current_player = 1 - player

    def _step_envido_resp(self, player: int, action: int):
        if action == ACT_QUIERO:
            self._envido_quiero()
        elif action == ACT_NO_QUIERO:
            self._envido_no_quiero(player)
        else:
            self._envido_chain.append(_ACT_TO_ENVIDO[action])
            self._current_player = 1 - player

    def _envido_quiero(self):
        e0, s0 = calc_envido_with_suit(self.hands_orig[0])
        e1, s1 = calc_envido_with_suit(self.hands_orig[1])
        self.envido_revealed = [e0, e1]
        self.envido_pair_suit = [s0, s1]
        winner = 0 if (e0 > e1 or (e0 == e1 and self.mano == 0)) else 1

        chain = self._envido_chain
        if "falta_envido" in chain:
            total = self._falta_envido_payout(winner)
        else:
            total = sum(_ENVIDO_PTS.get(t, 0) for t in chain)

        self.scores[winner] += total
        self._envido_chain = []

        if max(self.scores) >= POINTS_TO_WIN:
            self.phase = Phase.GAME_OVER
        else:
            self.phase = Phase.PLAY
            self._current_player = self._play_turn_player

    def _envido_no_quiero(self, player: int):
        beneficiary = 1 - player
        chain = self._envido_chain
        if len(chain) <= 1:
            rej_pts = 1
        else:
            rej_pts = max(sum(_ENVIDO_PTS.get(t, 0) for t in chain[:-1]), 1)

        self.scores[beneficiary] += rej_pts
        self._envido_chain = []

        if max(self.scores) >= POINTS_TO_WIN:
            self.phase = Phase.GAME_OVER
        else:
            self.phase = Phase.PLAY
            self._current_player = self._play_turn_player

    def _falta_envido_payout(self, winner: int) -> int:
        leader = max(self.scores)
        trailer = min(self.scores)
        w_score = self.scores[winner]
        if w_score >= leader:
            return POINTS_TO_WIN - leader
        return leader - trailer

    # ── Truco ───────────────────────────────────────────────────────────

    def _call_truco(self, player: int):
        self._pending_truco_lvl = self.truco_lvl + 1
        self._truco_caller = player
        self._play_turn_player = player
        self.phase = Phase.TRUCO_RESP
        self._current_player = 1 - player

    def _step_truco_resp(self, player: int, action: int):
        if action == ACT_QUIERO:
            self._truco_quiero()
        elif action == ACT_NO_QUIERO:
            self._truco_no_quiero(player)
        elif action == ACT_TRUCO:
            self._truco_raise(player)
        else:
            self._envido_from_truco(player, action)

    def _truco_quiero(self):
        self.truco_lvl = self._pending_truco_lvl  # type: ignore[assignment]
        self._pending_truco_lvl = None
        self.phase = Phase.PLAY
        self._current_player = self._play_turn_player

    def _truco_no_quiero(self, player: int):
        beneficiary = 1 - player
        pts = TRUCO_WIN_PTS[self.truco_lvl]
        self.scores[beneficiary] += pts
        self._pending_truco_lvl = None
        if max(self.scores) >= POINTS_TO_WIN:
            self.phase = Phase.GAME_OVER
        else:
            self.mano = 1 - self.mano
            self._start_round()

    def _truco_raise(self, player: int):
        # Raising implicitly accepts the pending level
        self.truco_lvl = self._pending_truco_lvl  # type: ignore[assignment]
        self._pending_truco_lvl = self.truco_lvl + 1
        self._truco_caller = player
        self._current_player = 1 - player
        # "Envido primero" only applies to the FIRST truco call (level 1).
        # Once there is a raise (retruco or higher), the envido window closes.
        self.envido_available = False

    def _envido_from_truco(self, player: int, action: int):
        """Envido primero — envido intercepts truco, voiding the truco."""
        self._envido_chain = [_ACT_TO_ENVIDO[action]]
        self.envido_available = False
        self._pending_truco_lvl = None
        self._truco_caller = None
        self.phase = Phase.ENVIDO_RESP
        self._current_player = 1 - player

    # ── State introspection ─────────────────────────────────────────────

    def get_state(self, player: int) -> dict:
        """State dict from *player*'s perspective (for observation building)."""
        opp = 1 - player
        return {
            "hand": list(self.hands[player]),
            "hand_orig": list(self.hands_orig[player]),
            "opp_hand_size": sum(1 for c in self.hands[opp] if c is not None),
            "played_mine": list(self.played_cards[player]),
            "played_opp": list(self.played_cards[opp]),
            "trick_cards": list(self.trick_cards),
            "trick_num": self.trick_num,
            "trick_results": list(self.trick_results),
            "tricks_won_mine": self.tricks_won[player],
            "tricks_won_opp": self.tricks_won[opp],
            "score_mine": self.scores[player],
            "score_opp": self.scores[opp],
            "mano": self.mano,
            "am_mano": self.mano == player,
            "truco_lvl": self.truco_lvl,
            "truco_caller": self._truco_caller,
            "envido_available": self.envido_available and self.trick_num == 0,
            "envido_chain": list(self._envido_chain),
            "envido_revealed_opp": self.envido_revealed[opp],
            "envido_pair_suit_opp": self.envido_pair_suit[opp],
            "phase": int(self.phase),
            "current_player": self._current_player,
            "is_my_turn": self._current_player == player,
        }
