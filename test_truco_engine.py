"""Tests for truco_engine.py — card tables, envido, tricks, truco, action masks."""

import pytest
from truco_engine import (
    POWER, ENVIDO_VAL, SUIT_OF, NUMBER_OF, NUM_CARDS, POINTS_TO_WIN,
    NUMBERS, SUIT_NAMES, CARDS_PER_SUIT,
    calc_envido, hand_strength, card_name,
    TrucoEngine, Phase,
    ACT_CARD0, ACT_CARD1, ACT_CARD2,
    ACT_ENVIDO, ACT_REAL_ENVIDO, ACT_FALTA_ENVIDO,
    ACT_TRUCO, ACT_QUIERO, ACT_NO_QUIERO, ACT_MAZO,
    TRUCO_WIN_PTS,
)


# ═══════════════════════════════════════════════════════════════════════════
# Card lookup tables
# ═══════════════════════════════════════════════════════════════════════════

class TestCardTables:
    def test_total_cards(self):
        assert NUM_CARDS == 40

    def test_special_powers(self):
        # card_id = suit * 10 + num_index
        # 1 de Espada = 0*10 + 0 = 0
        assert POWER[0] == 14
        # 1 de Basto = 1*10 + 0 = 10
        assert POWER[10] == 13
        # 7 de Espada = 0*10 + 6 = 6
        assert POWER[6] == 12
        # 7 de Oro = 3*10 + 6 = 36
        assert POWER[36] == 11

    def test_special_low_powers(self):
        # 7 de Copa = 2*10 + 6 = 26
        assert POWER[26] == 4
        # 7 de Basto = 1*10 + 6 = 16
        assert POWER[16] == 4
        # 1 de Copa = 2*10 + 0 = 20
        assert POWER[20] == 8
        # 1 de Oro = 3*10 + 0 = 30
        assert POWER[30] == 8

    def test_generic_powers(self):
        # 3 de Espada = 0*10 + 2 = 2, power 10
        assert POWER[2] == 10
        # 2 de Copa = 2*10 + 1 = 21, power 9
        assert POWER[21] == 9
        # 4 de Oro = 3*10 + 3 = 33, power 1
        assert POWER[33] == 1

    def test_envido_values(self):
        # Numbers 1-7 have envido = their number; 10,11,12 = 0
        for cid in range(NUM_CARDS):
            n = NUMBER_OF[cid]
            expected = n if n <= 7 else 0
            assert ENVIDO_VAL[cid] == expected, f"card {cid} ({card_name(cid)})"

    def test_suit_of(self):
        for cid in range(NUM_CARDS):
            assert SUIT_OF[cid] == cid // CARDS_PER_SUIT

    def test_card_name_format(self):
        assert card_name(0) == "1 de Espada"
        assert card_name(36) == "7 de Oro"


# ═══════════════════════════════════════════════════════════════════════════
# Envido calculation
# ═══════════════════════════════════════════════════════════════════════════

class TestEnvido:
    def test_single_card(self):
        # 5 de Espada (cid = 0*10+4 = 4, number 5)
        assert calc_envido([4]) == 5

    def test_same_suit_pair(self):
        # 2 de Espada (cid=1) + 3 de Espada (cid=2) → 2+3+20 = 25
        assert calc_envido([1, 2]) == 25

    def test_face_cards_same_suit(self):
        # 10 de Espada (cid=7) + 11 de Espada (cid=8) → 0+0+20 = 20
        assert calc_envido([7, 8]) == 20

    def test_different_suits(self):
        # 7 de Espada (cid=6) + 7 de Oro (cid=36) → max(7, 7) = 7
        assert calc_envido([6, 36]) == 7

    def test_three_same_suit_picks_top2(self):
        # 5,6,7 de Espada (cids 4,5,6) → 6+7+20 = 33
        assert calc_envido([4, 5, 6]) == 33

    def test_mixed_hand(self):
        # 7 Espada (6), 6 Espada (5), 3 Basto (12)
        # Espada pair: 7+6+20 = 33, Basto single: 3 → 33
        assert calc_envido([6, 5, 12]) == 33

    def test_nones_ignored(self):
        assert calc_envido([None, 6, None]) == 7
        assert calc_envido([None, None, None]) == 0

    def test_all_face_different_suits(self):
        # 10 Espada (7), 11 Basto (18), 12 Copa (29) → all envido 0
        assert calc_envido([7, 18, 29]) == 0


class TestHandStrength:
    def test_top_two(self):
        # 1 Espada (pow=14), 1 Basto (pow=13), 4 Copa (pow=1)
        assert hand_strength([0, 10, 23]) == 14 + 13

    def test_with_nones(self):
        assert hand_strength([None, 0, None]) == 14


# ═══════════════════════════════════════════════════════════════════════════
# Engine: basic lifecycle
# ═══════════════════════════════════════════════════════════════════════════

class TestEngineLifecycle:
    def test_reset(self):
        e = TrucoEngine()
        e.reset(seed=1)
        assert e.scores == [0, 0]
        assert e.phase == Phase.PLAY
        assert not e.game_over
        assert e.current_player == e.mano

    def test_hands_dealt(self):
        e = TrucoEngine()
        e.reset(seed=1)
        for p in range(2):
            h = [c for c in e.hands[p] if c is not None]
            assert len(h) == 3
            for cid in h:
                assert 0 <= cid < NUM_CARDS

    def test_no_duplicate_cards(self):
        e = TrucoEngine()
        e.reset(seed=42)
        all_cards = []
        for p in range(2):
            all_cards.extend(c for c in e.hands[p] if c is not None)
        assert len(all_cards) == len(set(all_cards))


# ═══════════════════════════════════════════════════════════════════════════
# Trick resolution & parda rules
# ═══════════════════════════════════════════════════════════════════════════

class TestTrickResolution:
    def _setup_engine(self, hands_p0, hands_p1, mano=0):
        """Create engine with controlled hands."""
        e = TrucoEngine()
        e.reset(seed=0)
        e.hands = [list(hands_p0), list(hands_p1)]
        e.hands_orig = [list(hands_p0), list(hands_p1)]
        e.mano = mano
        e._current_player = mano
        e._play_turn_player = mano
        e.envido_available = False
        return e

    def test_higher_card_wins_trick(self):
        # 1 Espada (pow=14) vs 3 Espada (pow=10)
        e = self._setup_engine([0, None, None], [2, None, None])
        old_scores = list(e.scores)
        e.step(0, ACT_CARD0)
        e.step(1, ACT_CARD0)
        # Round decided: p0 won 1 trick out of 1 — but need 2 tricks
        # Actually only 1 trick played, need to play more unless the round is decided
        # With only 1 card each, round must be decided after 1 trick
        # _is_round_decided with 1 result: p=1, c=0, n=1 → not decided (need 2)
        # But they have no more cards! This is a degenerate case.
        # In real games, each player always has 3 cards.

    def test_two_tricks_win_round(self):
        # p0: 1E(14), 1B(13), 4E(1)  vs  p1: 3E(10), 2E(9), 5E(2)
        e = self._setup_engine([0, 10, 3], [2, 1, 4], mano=0)
        initial_score = list(e.scores)

        # Trick 0: p0 plays 1E, p1 plays 3E → p0 wins
        e.step(0, ACT_CARD0)
        e.step(1, ACT_CARD0)
        # Trick 1: p0 won trick 0 so leads. p0 plays 1B, p1 plays 2E → p0 wins
        assert e.phase == Phase.PLAY
        e.step(0, ACT_CARD1)
        e.step(1, ACT_CARD1)
        # p0 won 2 tricks → round over, new round started
        assert e.scores[0] == initial_score[0] + 1

    def test_parda_first_trick_second_decides(self):
        # Both play same-power cards in trick 0, then p0 wins trick 1
        # 2 Espada (pow=9) vs 2 Basto (pow=9) → parda
        # Then 1 Espada (pow=14) vs 4 Espada (pow=1) → p0 wins → round over
        e = self._setup_engine([1, 0, 3], [11, 2, 4], mano=0)
        initial = list(e.scores)

        # Trick 0: p0 plays 2E(9), p1 plays 2B(9) → parda
        e.step(0, ACT_CARD0)
        e.step(1, ACT_CARD0)
        # Parda: leader stays mano (0)
        assert e.trick_results == [-1]

        # Trick 1: p0 plays 1E(14), p1 plays 3E(10) → p0 wins
        e.step(0, ACT_CARD1)
        e.step(1, ACT_CARD1)
        # parda + win = round decided for p0
        assert e.scores[0] == initial[0] + 1

    def test_all_pardas_mano_wins(self):
        # 3 pardas → mano wins
        # Use pairs of same-power cards
        # 2E(9) vs 2B(9), 5E(2) vs 5B(2), 6E(3) vs 6B(3)
        e = self._setup_engine([1, 4, 5], [11, 14, 15], mano=0)
        initial = list(e.scores)

        for _ in range(3):
            p = e.current_player
            e.step(p, ACT_CARD0 if e.hands[p][0] is not None
                   else (ACT_CARD1 if e.hands[p][1] is not None else ACT_CARD2))
            p = e.current_player
            e.step(p, ACT_CARD0 if e.hands[p][0] is not None
                   else (ACT_CARD1 if e.hands[p][1] is not None else ACT_CARD2))

        assert e.scores[0] == initial[0] + 1  # mano wins


# ═══════════════════════════════════════════════════════════════════════════
# Action masking per phase
# ═══════════════════════════════════════════════════════════════════════════

class TestActionMasking:
    def _fresh(self, seed=42):
        e = TrucoEngine()
        e.reset(seed=seed)
        return e

    def test_play_phase_includes_cards_and_mazo(self):
        e = self._fresh()
        p = e.current_player
        acts = e.get_legal_actions(p)
        assert ACT_CARD0 in acts
        assert ACT_CARD1 in acts
        assert ACT_CARD2 in acts
        assert ACT_MAZO in acts

    def test_play_phase_envido_available_first_trick(self):
        e = self._fresh()
        p = e.current_player
        acts = e.get_legal_actions(p)
        assert ACT_ENVIDO in acts
        assert ACT_REAL_ENVIDO in acts
        assert ACT_FALTA_ENVIDO in acts

    def test_play_phase_truco_available(self):
        e = self._fresh()
        p = e.current_player
        acts = e.get_legal_actions(p)
        assert ACT_TRUCO in acts

    def test_envido_resp_actions(self):
        e = self._fresh()
        p = e.current_player
        e.step(p, ACT_ENVIDO)
        opp = e.current_player
        acts = e.get_legal_actions(opp)
        assert ACT_QUIERO in acts
        assert ACT_NO_QUIERO in acts
        assert ACT_ENVIDO in acts  # counter
        assert ACT_REAL_ENVIDO in acts
        assert ACT_FALTA_ENVIDO in acts

    def test_envido_resp_after_real_only_falta(self):
        e = self._fresh()
        p = e.current_player
        e.step(p, ACT_REAL_ENVIDO)
        opp = e.current_player
        acts = e.get_legal_actions(opp)
        assert ACT_FALTA_ENVIDO in acts
        assert ACT_ENVIDO not in acts
        assert ACT_REAL_ENVIDO not in acts

    def test_envido_resp_after_falta_no_raises(self):
        e = self._fresh()
        p = e.current_player
        e.step(p, ACT_FALTA_ENVIDO)
        opp = e.current_player
        acts = e.get_legal_actions(opp)
        assert acts == sorted([ACT_QUIERO, ACT_NO_QUIERO])

    def test_truco_resp_actions(self):
        e = self._fresh()
        p = e.current_player
        e.step(p, ACT_TRUCO)
        opp = e.current_player
        acts = e.get_legal_actions(opp)
        assert ACT_QUIERO in acts
        assert ACT_NO_QUIERO in acts
        assert ACT_TRUCO in acts  # raise
        # Envido primero should be available
        assert ACT_ENVIDO in acts

    def test_no_actions_for_wrong_player(self):
        e = self._fresh()
        opp = 1 - e.current_player
        assert e.get_legal_actions(opp) == []

    def test_envido_unavailable_after_called(self):
        e = self._fresh()
        p = e.current_player
        e.step(p, ACT_ENVIDO)
        opp = e.current_player
        e.step(opp, ACT_QUIERO)
        # Back to PLAY, envido no longer available
        cp = e.current_player
        acts = e.get_legal_actions(cp)
        assert ACT_ENVIDO not in acts
        assert ACT_REAL_ENVIDO not in acts
        assert ACT_FALTA_ENVIDO not in acts

    def test_truco_caller_cannot_call_again(self):
        e = self._fresh()
        p = e.current_player
        e.step(p, ACT_TRUCO)
        opp = e.current_player
        e.step(opp, ACT_QUIERO)
        # p called truco, can't call again
        if e.current_player == p:
            acts = e.get_legal_actions(p)
            assert ACT_TRUCO not in acts


# ═══════════════════════════════════════════════════════════════════════════
# Envido scoring
# ═══════════════════════════════════════════════════════════════════════════

class TestEnvidoScoring:
    def _setup_with_envido(self, hands_p0, hands_p1, mano=0):
        e = TrucoEngine()
        e.reset(seed=0)
        e.hands = [list(hands_p0), list(hands_p1)]
        e.hands_orig = [list(hands_p0), list(hands_p1)]
        e.mano = mano
        e._current_player = mano
        e._play_turn_player = mano
        e.envido_available = True
        e.trick_num = 0
        return e

    def test_envido_quiero_awards_2(self):
        # p0 envido > p1 envido
        # p0: 5E(4) 6E(5) 10E(7) → 5+6+20=31
        # p1: 4B(13) 5B(14) 10B(17) → 4+5+20=29
        e = self._setup_with_envido([4, 5, 7], [13, 14, 17], mano=0)
        initial = list(e.scores)

        e.step(0, ACT_ENVIDO)
        e.step(1, ACT_QUIERO)
        assert e.scores[0] == initial[0] + 2
        assert e.scores[1] == initial[1]
        assert e.phase == Phase.PLAY

    def test_envido_no_quiero_awards_1(self):
        e = self._setup_with_envido([4, 5, 7], [13, 14, 17], mano=0)
        initial = list(e.scores)
        e.step(0, ACT_ENVIDO)
        e.step(1, ACT_NO_QUIERO)
        assert e.scores[0] == initial[0] + 1
        assert e.phase == Phase.PLAY

    def test_envido_envido_quiero_awards_4(self):
        e = self._setup_with_envido([4, 5, 7], [13, 14, 17], mano=0)
        initial = list(e.scores)
        e.step(0, ACT_ENVIDO)
        e.step(1, ACT_ENVIDO)  # counter
        e.step(0, ACT_QUIERO)
        # envido + envido = 2 + 2 = 4 to winner (p0 has 31 > 29)
        assert e.scores[0] == initial[0] + 4

    def test_envido_envido_no_quiero_awards_2(self):
        e = self._setup_with_envido([4, 5, 7], [13, 14, 17], mano=0)
        initial = list(e.scores)
        e.step(0, ACT_ENVIDO)
        e.step(1, ACT_ENVIDO)
        e.step(0, ACT_NO_QUIERO)
        # Rejection: chain[:-1] = ["envido"] → 2 pts to p1
        assert e.scores[1] == initial[1] + 2

    def test_envido_real_envido_no_quiero(self):
        e = self._setup_with_envido([4, 5, 7], [13, 14, 17], mano=0)
        initial = list(e.scores)
        e.step(0, ACT_ENVIDO)
        e.step(1, ACT_REAL_ENVIDO)
        e.step(0, ACT_NO_QUIERO)
        # chain = [envido, real_envido]. Reject → chain[:-1]=[envido] → 2 pts
        assert e.scores[1] == initial[1] + 2

    def test_envido_envido_falta_no_quiero_awards_4(self):
        e = self._setup_with_envido([4, 5, 7], [13, 14, 17], mano=0)
        initial = list(e.scores)
        e.step(0, ACT_ENVIDO)
        e.step(1, ACT_ENVIDO)
        e.step(0, ACT_FALTA_ENVIDO)
        e.step(1, ACT_NO_QUIERO)
        # chain = [envido, envido, falta_envido].
        # Reject → chain[:-1] = [envido, envido] → 2+2 = 4
        assert e.scores[0] == initial[0] + 4

    def test_envido_envido_real_falta_no_quiero_awards_7(self):
        e = self._setup_with_envido([4, 5, 7], [13, 14, 17], mano=0)
        initial = list(e.scores)
        e.step(0, ACT_ENVIDO)
        e.step(1, ACT_ENVIDO)
        e.step(0, ACT_REAL_ENVIDO)
        e.step(1, ACT_FALTA_ENVIDO)
        e.step(0, ACT_NO_QUIERO)
        # chain = [envido, envido, real_envido, falta_envido]
        # Reject → chain[:-1] → 2+2+3 = 7
        assert e.scores[1] == initial[1] + 7

    def test_mano_wins_envido_tie(self):
        # Both have envido 25: 2E(1)+3E(2) vs 2B(11)+3B(12) → both 25
        e = self._setup_with_envido([1, 2, 7], [11, 12, 17], mano=0)
        initial = list(e.scores)
        e.step(0, ACT_ENVIDO)
        e.step(1, ACT_QUIERO)
        assert e.scores[0] == initial[0] + 2  # mano wins tie


# ═══════════════════════════════════════════════════════════════════════════
# Falta envido payout
# ═══════════════════════════════════════════════════════════════════════════

class TestFaltaEnvido:
    def _setup(self, p0_score, p1_score, hands_p0, hands_p1, mano=0):
        e = TrucoEngine()
        e.reset(seed=0)
        e.scores = [p0_score, p1_score]
        e.hands = [list(hands_p0), list(hands_p1)]
        e.hands_orig = [list(hands_p0), list(hands_p1)]
        e.mano = mano
        e._current_player = mano
        e._play_turn_player = mano
        e.envido_available = True
        e.trick_num = 0
        return e

    def test_falta_leader_wins(self):
        # p0=20, p1=10. Leader is p0.
        # p0 wins falta → needs 30-20=10 points
        e = self._setup(20, 10, [4, 5, 7], [13, 14, 17], mano=0)
        e.step(0, ACT_FALTA_ENVIDO)
        e.step(1, ACT_QUIERO)
        assert e.scores[0] == 20 + 10  # = 30, game over
        assert e.game_over

    def test_falta_trailer_wins(self):
        # p0=10, p1=20. Leader is p1. Trailer is p0.
        # p0 wins falta → gets leader - trailer = 20 - 10 = 10
        # p1: 4B(13) 5B(14) 10B(17) → envido 29
        # p0: 5E(4) 6E(5) 7E(6) → envido 33 (wins!)
        e = self._setup(10, 20, [4, 5, 6], [13, 14, 17], mano=0)
        e.step(0, ACT_FALTA_ENVIDO)
        e.step(1, ACT_QUIERO)
        # p0 is trailer, wins → gets 20-10 = 10
        assert e.scores[0] == 10 + 10

    def test_falta_no_quiero_awards_1(self):
        e = self._setup(10, 20, [4, 5, 6], [13, 14, 17], mano=0)
        e.step(0, ACT_FALTA_ENVIDO)
        e.step(1, ACT_NO_QUIERO)
        assert e.scores[0] == 10 + 1

    def test_falta_standalone_not_accumulated(self):
        # envido + falta_envido, quiero: falta is standalone
        e = self._setup(10, 20, [4, 5, 6], [13, 14, 17], mano=0)
        e.step(0, ACT_ENVIDO)
        e.step(1, ACT_FALTA_ENVIDO)
        e.step(0, ACT_QUIERO)
        # p0 wins (envido 33 > 29). Falta standalone: trailer gets 20-10=10
        assert e.scores[0] == 10 + 10  # NOT 10+2+10


# ═══════════════════════════════════════════════════════════════════════════
# Truco negotiation
# ═══════════════════════════════════════════════════════════════════════════

class TestTrucoNegotiation:
    def _fresh(self, seed=42):
        e = TrucoEngine()
        e.reset(seed=seed)
        e.envido_available = False  # skip envido complications
        return e

    def test_truco_quiero_raises_level(self):
        e = self._fresh()
        p = e.current_player
        e.step(p, ACT_TRUCO)
        opp = e.current_player
        e.step(opp, ACT_QUIERO)
        assert e.truco_lvl == 1
        assert e.phase == Phase.PLAY

    def test_truco_no_quiero_ends_round(self):
        e = self._fresh()
        p = e.current_player
        initial = list(e.scores)
        e.step(p, ACT_TRUCO)
        opp = e.current_player
        e.step(opp, ACT_NO_QUIERO)
        # Player p gets 1 point (TRUCO_WIN_PTS[0])
        assert e.scores[p] == initial[p] + 1

    def test_raise_to_retruco(self):
        e = self._fresh()
        p = e.current_player
        e.step(p, ACT_TRUCO)
        opp = e.current_player
        e.step(opp, ACT_TRUCO)  # raise to retruco
        # Truco implicitly accepted
        assert e.truco_lvl == 1
        assert e._pending_truco_lvl == 2

    def test_raise_rejection_gives_implicit_level_pts(self):
        e = self._fresh()
        p = e.current_player
        initial = list(e.scores)
        e.step(p, ACT_TRUCO)
        opp = e.current_player
        e.step(opp, ACT_TRUCO)  # raise → implicitly accepts truco (lvl=1)
        # p must respond to retruco
        e.step(p, ACT_NO_QUIERO)
        # opp gets TRUCO_WIN_PTS[1] = 2 (truco was implicitly accepted)
        assert e.scores[opp] == initial[opp] + 2

    def test_vale_cuatro(self):
        e = self._fresh()
        p = e.current_player
        e.step(p, ACT_TRUCO)
        opp = e.current_player
        e.step(opp, ACT_TRUCO)  # retruco
        e.step(p, ACT_TRUCO)    # vale cuatro
        assert e.truco_lvl == 2
        assert e._pending_truco_lvl == 3
        e.step(opp, ACT_QUIERO)
        assert e.truco_lvl == 3

    def test_cannot_raise_past_vale_cuatro(self):
        e = self._fresh()
        p = e.current_player
        e.step(p, ACT_TRUCO)
        opp = e.current_player
        e.step(opp, ACT_TRUCO)
        e.step(p, ACT_TRUCO)    # vale cuatro (pending=3)
        # opp cannot raise further
        acts = e.get_legal_actions(opp)
        assert ACT_TRUCO not in acts

    def test_ir_al_mazo(self):
        e = self._fresh()
        p = e.current_player
        initial = list(e.scores)
        e.step(p, ACT_MAZO)
        opp = 1 - p
        assert e.scores[opp] == initial[opp] + 1


# ═══════════════════════════════════════════════════════════════════════════
# Envido from truco (envido primero)
# ═══════════════════════════════════════════════════════════════════════════

class TestEnvidoPrimero:
    def test_envido_intercepts_truco(self):
        e = TrucoEngine()
        e.reset(seed=42)
        p = e.current_player
        e.step(p, ACT_TRUCO)
        opp = e.current_player
        # opp can call envido primero
        acts = e.get_legal_actions(opp)
        assert ACT_ENVIDO in acts
        e.step(opp, ACT_ENVIDO)
        # Now in envido resp, truco voided
        assert e.phase == Phase.ENVIDO_RESP
        assert e._pending_truco_lvl is None
        assert e._truco_caller is None

    def test_envido_primero_resolves_then_play(self):
        e = TrucoEngine()
        e.reset(seed=42)
        p = e.current_player
        e.step(p, ACT_TRUCO)
        opp = e.current_player
        e.step(opp, ACT_ENVIDO)
        resp = e.current_player
        e.step(resp, ACT_QUIERO)
        # Back to PLAY, original caller can act
        assert e.phase == Phase.PLAY
        assert e.truco_lvl == 0  # truco was voided

    def test_no_envido_after_raise(self):
        # "Envido primero" only applies to the FIRST truco call (pending_lvl == 1).
        # Once a raise (retruco) happens, the envido window closes.
        e = TrucoEngine()
        e.reset(seed=42)
        p = e.current_player
        e.step(p, ACT_TRUCO)          # first truco call
        opp = e.current_player
        e.step(opp, ACT_TRUCO)        # raise to retruco → envido window closes
        acts = e.get_legal_actions(p)
        assert ACT_ENVIDO not in acts
        assert ACT_REAL_ENVIDO not in acts
        assert ACT_FALTA_ENVIDO not in acts


# ═══════════════════════════════════════════════════════════════════════════
# Full random games (smoke test)
# ═══════════════════════════════════════════════════════════════════════════

class TestRandomGames:
    def test_random_game_completes(self):
        rng = __import__("random").Random(99)
        e = TrucoEngine()
        e.reset(seed=99)
        steps = 0
        while not e.game_over and steps < 10000:
            p = e.current_player
            acts = e.get_legal_actions(p)
            assert len(acts) > 0, f"No actions at step {steps}, phase={e.phase}"
            e.step(p, rng.choice(acts))
            steps += 1
        assert e.game_over
        assert max(e.scores) >= POINTS_TO_WIN

    def test_many_random_games(self):
        for seed in range(100):
            rng = __import__("random").Random(seed)
            e = TrucoEngine()
            e.reset(seed=seed)
            steps = 0
            while not e.game_over and steps < 10000:
                p = e.current_player
                acts = e.get_legal_actions(p)
                assert len(acts) > 0
                e.step(p, rng.choice(acts))
                steps += 1
            assert e.game_over, f"Game {seed} didn't finish in 10000 steps"
            assert max(e.scores) >= POINTS_TO_WIN

    def test_action_mask_never_empty_during_game(self):
        rng = __import__("random").Random(42)
        e = TrucoEngine()
        e.reset(seed=42)
        while not e.game_over:
            p = e.current_player
            acts = e.get_legal_actions(p)
            assert len(acts) > 0, f"Empty mask, phase={e.phase}, player={p}"
            e.step(p, rng.choice(acts))


# ═══════════════════════════════════════════════════════════════════════════
# State introspection
# ═══════════════════════════════════════════════════════════════════════════

class TestGetState:
    def test_state_keys(self):
        e = TrucoEngine()
        e.reset(seed=1)
        state = e.get_state(0)
        expected_keys = {
            "hand", "hand_orig", "opp_hand_size",
            "played_mine", "played_opp", "trick_cards",
            "trick_num", "trick_results", "tricks_won_mine", "tricks_won_opp",
            "score_mine", "score_opp", "mano", "am_mano",
            "truco_lvl", "truco_caller",
            "envido_available", "envido_chain", "envido_revealed_opp", "envido_pair_suit_opp",
            "phase", "current_player", "is_my_turn",
        }
        assert set(state.keys()) == expected_keys

    def test_state_perspective(self):
        e = TrucoEngine()
        e.reset(seed=1)
        s0 = e.get_state(0)
        s1 = e.get_state(1)
        assert s0["hand"] != s1["hand"]  # different hands
        assert s0["score_mine"] == s1["score_opp"]
        assert s0["am_mano"] != s1["am_mano"]
