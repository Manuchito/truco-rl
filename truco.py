#!/usr/bin/env python3
"""Truco Argentino - Console Card Game

Play against the computer with full envido, real envido, falta envido,
truco, retruco, and vale cuatro mechanics.
"""

import random
import os
import sys

# =============================================================================
# Constants
# =============================================================================

ESPADA, BASTO, COPA, ORO = "Espada", "Basto", "Copa", "Oro"
SUITS = [ESPADA, BASTO, COPA, ORO]
NUMBERS = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12]
SUIT_SYM = {ESPADA: "⚔", BASTO: "♣", COPA: "♥", ORO: "♦"}
POINTS_TO_WIN = 30

CARD_POWER = {
    (1, ESPADA): 14, (1, BASTO): 13, (7, ESPADA): 12, (7, ORO): 11,
}
GENERIC_POWER = {3: 10, 2: 9, 1: 8, 12: 7, 11: 6, 10: 5, 7: 4, 6: 3, 5: 2, 4: 1}
SPECIAL_LOW = {(7, COPA): 4, (7, BASTO): 4, (1, COPA): 8, (1, ORO): 8}

TRUCO_NAMES = {0: "", 1: "Truco", 2: "Retruco", 3: "Vale Cuatro"}
TRUCO_WIN_PTS = {0: 1, 1: 2, 2: 3, 3: 4}
TRUCO_REJECT_PTS = {1: 1, 2: 2, 3: 3}

MANO_LABEL = {0: "Primera mano", 1: "Segunda mano", 2: "Tercera mano"}


# =============================================================================
# Card & Deck
# =============================================================================

class Card:
    def __init__(self, number, suit):
        self.number = number
        self.suit = suit
        key = (number, suit)
        if key in CARD_POWER:
            self._power = CARD_POWER[key]
        elif key in SPECIAL_LOW:
            self._power = SPECIAL_LOW[key]
        else:
            self._power = GENERIC_POWER.get(number, 0)

    @property
    def power(self):
        return self._power

    @property
    def envido_value(self):
        return self.number if self.number <= 7 else 0

    def __str__(self):
        return f"{self.number} de {self.suit} {SUIT_SYM[self.suit]}"

    def __repr__(self):
        return str(self)


class Deck:
    def __init__(self):
        self.cards = [Card(n, s) for s in SUITS for n in NUMBERS]
        random.shuffle(self.cards)

    def deal(self, n=3):
        hand, self.cards = self.cards[:n], self.cards[n:]
        return hand


# =============================================================================
# Envido helpers
# =============================================================================

def calculate_envido(hand):
    """Calculate the envido score for a hand of cards."""
    by_suit = {}
    for c in hand:
        by_suit.setdefault(c.suit, []).append(c.envido_value)

    best = max((c.envido_value for c in hand), default=0)
    for vals in by_suit.values():
        if len(vals) >= 2:
            top2 = sorted(vals, reverse=True)[:2]
            best = max(best, top2[0] + top2[1] + 20)
    return best


def get_envido_cards(hand):
    """Return (score, [cards]) forming the best envido combination."""
    by_suit = {}
    for c in hand:
        by_suit.setdefault(c.suit, []).append(c)

    best_score = 0
    best_cards = []

    for cards in by_suit.values():
        if len(cards) >= 2:
            top = sorted(cards, key=lambda c: c.envido_value, reverse=True)
            score = top[0].envido_value + top[1].envido_value + 20
            if score > best_score:
                best_score = score
                best_cards = top[:2]

    if not best_cards:
        best_card = max(hand, key=lambda c: c.envido_value)
        best_score = best_card.envido_value
        best_cards = [best_card]

    return best_score, best_cards


def hand_strength(hand):
    """Sum of top 2 card powers — rough measure of trick-taking ability."""
    powers = sorted((c.power for c in hand), reverse=True)
    return sum(powers[:2])


# =============================================================================
# Console UI
# =============================================================================

def clear_screen():
    os.system("cls" if os.name == "nt" else "clear")


def prompt(msg, valid=None):
    while True:
        try:
            ans = input(f"  >> {msg}: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n\n  ¡Hasta luego!")
            sys.exit(0)
        if valid is None or ans in valid:
            return ans
        print(f"     Opciones: {', '.join(valid)}")


def pause():
    prompt("Enter para continuar", valid=None)


def render_display(p_score, c_score, mano, p_hand, tricks, truco_lvl,
                   p_tw, c_tw, chat, pending=None):
    clear_screen()
    print("=" * 56)
    print("            🃏  TRUCO ARGENTINO  🃏")
    print("=" * 56)
    ps = "Buenas" if p_score >= 15 else "Malas"
    cs = "Buenas" if c_score >= 15 else "Malas"
    print(f"  Vos: {p_score:>2}/{POINTS_TO_WIN} ({ps})  │"
          f"  CPU: {c_score:>2}/{POINTS_TO_WIN} ({cs})")
    print("─" * 56)

    mano_lbl = "Vos" if mano == 0 else "CPU"
    truco_lbl = f" │ {TRUCO_NAMES[truco_lvl]}" if truco_lvl else ""
    print(f"  Mano: {mano_lbl}{truco_lbl}")
    print(f"  Manos ganadas ─ Vos: {p_tw}  CPU: {c_tw}")

    print()
    print("  ── Mesa ───────────────────────────────────────────")
    for i, (pc, cc, w) in enumerate(tricks):
        wl = {0: "Vos ✓", 1: "CPU ✓", -1: "Parda"}.get(w, "")
        print(f"  │ {MANO_LABEL[i]}: {str(pc):<24} vs {str(cc):<24} {wl}")
    if pending:
        idx = len(tricks)
        pc, cc = pending
        pc_s = str(pc) if pc else "···"
        cc_s = str(cc) if cc else "···"
        print(f"  │ {MANO_LABEL[idx]}: {pc_s:<24} vs {cc_s:<24}")
    if not tricks and not pending:
        print("  │")

    print()
    print("  ── Charla ──────────────────────────────────────")
    if chat:
        for speaker, msg in chat:
            if speaker:
                print(f"  │ {speaker}: {msg}")
            else:
                print(f"  │ ➜ {msg}")
    else:
        print("  │")

    print()
    if p_hand:
        print("  Tus cartas:")
        for i, c in enumerate(p_hand):
            print(f"    [{i+1}] {c}")
        print()


# =============================================================================
# AI
# =============================================================================

class AI:
    def should_call_envido(self, envido_score):
        if envido_score >= 28:
            return True
        if envido_score >= 25:
            return random.random() < 0.55
        if envido_score >= 23:
            return random.random() < 0.20
        return False

    def respond_envido(self, envido_score, accumulated, last_type):
        if envido_score >= 31:
            return "falta_envido" if last_type != "falta_envido" else "quiero"
        if envido_score >= 28:
            if last_type == "envido" and random.random() < 0.5:
                return "real_envido"
            return "quiero"
        if envido_score >= 25:
            return "quiero"
        if envido_score >= 22:
            return "quiero" if random.random() < 0.45 else "no_quiero"
        if envido_score >= 20:
            return "quiero" if accumulated <= 2 and random.random() < 0.3 else "no_quiero"
        return "no_quiero"

    def should_call_truco(self, hand, tricks_won, truco_lvl):
        if truco_lvl >= 3:
            return False
        hs = hand_strength(hand)
        if truco_lvl == 0:
            if hs >= 22:
                return random.random() < 0.7
            if tricks_won >= 1 and hs >= 14:
                return random.random() < 0.5
        elif truco_lvl == 1 and hs >= 20:
            return random.random() < 0.4
        elif truco_lvl == 2 and hs >= 24:
            return random.random() < 0.3
        return False

    def respond_truco(self, hand, tricks_won):
        hs = hand_strength(hand)
        if hs >= 22:
            return "raise" if random.random() < 0.5 else "quiero"
        if hs >= 16:
            return "quiero"
        if hs >= 10:
            if tricks_won >= 1:
                return "quiero"
            return "quiero" if random.random() < 0.4 else "no_quiero"
        return "no_quiero" if random.random() < 0.7 else "quiero"

    def pick_card(self, hand, opp_card, trick_num, tricks_won):
        if not hand:
            return 0
        if opp_card is None:
            if tricks_won >= 1:
                return min(range(len(hand)), key=lambda i: hand[i].power)
            idx_sorted = sorted(range(len(hand)), key=lambda i: hand[i].power)
            return idx_sorted[len(idx_sorted) // 2]
        beaters = [(i, hand[i]) for i in range(len(hand))
                   if hand[i].power > opp_card.power]
        if beaters:
            return min(beaters, key=lambda x: x[1].power)[0]
        return min(range(len(hand)), key=lambda i: hand[i].power)


# =============================================================================
# Game
# =============================================================================

class TrucoGame:
    def __init__(self):
        self.p_score = 0
        self.c_score = 0
        self.mano = random.choice([0, 1])
        self.ai = AI()

        self._chat_current = []
        self._chat_last = []
        self._envido_winner = None

        self._p_hand = []
        self._c_hand = []
        self._p_hand_orig = []
        self._c_hand_orig = []
        self._tricks_display = []
        self._pending = None
        self._truco_lvl = 0
        self._truco_caller = None
        self._p_tw = 0
        self._c_tw = 0
        self._envido_available = True

    # ── display & chat ─────────────────────────────────────────────────────

    def _display(self):
        chat = self._chat_current if self._chat_current else self._chat_last
        render_display(self.p_score, self.c_score, self.mano,
                       self._p_hand, self._tricks_display, self._truco_lvl,
                       self._p_tw, self._c_tw, chat,
                       pending=self._pending)

    def _say(self, speaker, msg):
        self._chat_current.append((speaker, msg))

    def _new_trick_chat(self):
        """Reset chat buffer for a new trick. Keeps last if current was empty."""
        if self._chat_current:
            self._chat_last = self._chat_current
        self._chat_current = []

    # ── helpers ────────────────────────────────────────────────────────────

    def _add_points(self, who, pts):
        if who == 0:
            self.p_score += pts
        else:
            self.c_score += pts

    def _game_over(self):
        return self.p_score >= POINTS_TO_WIN or self.c_score >= POINTS_TO_WIN

    # ── envido ─────────────────────────────────────────────────────────────

    @staticmethod
    def _envido_type_pts(etype):
        return {"envido": 2, "real_envido": 3}.get(etype, 0)

    @staticmethod
    def _envido_type_name(etype):
        return {"envido": "Envido", "real_envido": "Real Envido",
                "falta_envido": "Falta Envido"}[etype]

    def _falta_envido_payout(self, winner):
        leader = max(self.p_score, self.c_score)
        trailer = min(self.p_score, self.c_score)
        winner_score = self.p_score if winner == 0 else self.c_score
        if winner_score >= leader:
            return POINTS_TO_WIN - leader
        return leader - trailer

    def _envido_reject_pts(self, chain):
        if len(chain) <= 1:
            return 1
        return max(sum(self._envido_type_pts(t) for t in chain[:-1]), 1)

    def _resolve_envido_winner(self, p_env, c_env, chain):
        """Mano announces first; loser says 'Son buenas'."""
        mano_is_player = self.mano == 0
        mano_name = "Vos" if mano_is_player else "CPU"
        other_name = "CPU" if mano_is_player else "Vos"
        mano_env = p_env if mano_is_player else c_env
        other_env = c_env if mano_is_player else p_env

        self._say(mano_name, str(mano_env))

        if other_env > mano_env:
            self._say(other_name, str(other_env))
            winner = 1 if mano_is_player else 0
        else:
            self._say(other_name, "Son buenas")
            winner = 0 if mano_is_player else 1

        has_falta = "falta_envido" in chain
        if has_falta:
            total = self._falta_envido_payout(winner)
        else:
            total = sum(self._envido_type_pts(t) for t in chain)

        wname = "Vos" if winner == 0 else "CPU"
        self._say("", f"+{total} para {wname}")

        self._envido_winner = winner
        return (total, 0) if winner == 0 else (0, total)

    def _run_envido(self, initiator, first_type):
        p_env = calculate_envido(self._p_hand_orig)
        c_env = calculate_envido(self._c_hand_orig)
        chain = [first_type]
        if initiator == 0:
            return self._envido_cpu_responds(chain, p_env, c_env)
        return self._envido_player_responds(chain, p_env, c_env)

    def _envido_cpu_responds(self, chain, p_env, c_env):
        accumulated = sum(self._envido_type_pts(t) for t in chain)
        last = chain[-1]
        resp = self.ai.respond_envido(c_env, accumulated, last)

        if resp == "no_quiero":
            self._say("CPU", "No quiero")
            rej = self._envido_reject_pts(chain)
            self._say("", f"+{rej} para vos")
            return (rej, 0)

        if resp == "quiero":
            self._say("CPU", "¡Quiero!")
            return self._resolve_envido_winner(p_env, c_env, chain)

        raise_name = self._envido_type_name(resp)
        self._say("CPU", f"¡{raise_name}!")
        chain.append(resp)
        return self._envido_player_responds(chain, p_env, c_env)

    def _envido_player_responds(self, chain, p_env, c_env):
        self._display()
        print(f"  (Tu envido vale: {p_env})")

        last = chain[-1]
        opts = ["s", "n"]
        raises = []
        if last == "envido":
            raises = [("e", "envido"), ("r", "real_envido"),
                      ("f", "falta_envido")]
        elif last == "real_envido":
            raises = [("f", "falta_envido")]

        opt_str = "s=quiero / n=no quiero"
        for key, rtype in raises:
            opts.append(key)
            opt_str += f" / {key}={self._envido_type_name(rtype)}"

        resp = prompt(opt_str, opts)

        if resp == "n":
            self._say("Vos", "No quiero")
            rej = self._envido_reject_pts(chain)
            self._say("", f"+{rej} para CPU")
            return (0, rej)

        if resp == "s":
            self._say("Vos", "¡Quiero!")
            return self._resolve_envido_winner(p_env, c_env, chain)

        raise_map = dict(raises)
        raise_type = raise_map[resp]
        self._say("Vos", f"¡{self._envido_type_name(raise_type)}!")
        chain.append(raise_type)
        return self._envido_cpu_responds(chain, p_env, c_env)

    # ── truco ──────────────────────────────────────────────────────────────

    def _negotiate_truco(self, caller, envido_available=False):
        new_lvl = self._truco_lvl + 1
        name = TRUCO_NAMES[new_lvl]
        caller_name = "Vos" if caller == 0 else "CPU"
        self._say(caller_name, f"¡{name}!")

        if caller == 0:
            return self._truco_cpu_responds(new_lvl, envido_available)
        return self._truco_player_responds(new_lvl, envido_available)

    def _truco_cpu_responds(self, lvl, envido_available=False):
        if envido_available:
            c_env = calculate_envido(self._c_hand_orig)
            if self.ai.should_call_envido(c_env):
                self._say("CPU", "¡Envido primero!")
                result = self._run_envido(1, "envido")
                return ("envido", result)

        resp = self.ai.respond_truco(self._c_hand, self._c_tw)

        if resp == "no_quiero":
            self._say("CPU", "No quiero")
            rej = TRUCO_REJECT_PTS.get(lvl, 1)
            self._say("", f"+{rej} para vos")
            self._add_points(0, rej)
            return None

        if resp == "quiero":
            self._say("CPU", "¡Quiero!")
            return (lvl, 0)

        if resp == "raise" and lvl < 3:
            next_lvl = lvl + 1
            self._say("CPU", f"¡{TRUCO_NAMES[next_lvl]}!")
            return self._truco_player_responds(next_lvl, False)

        self._say("CPU", "¡Quiero!")
        return (lvl, 0)

    def _truco_player_responds(self, lvl, envido_available=False):
        self._display()
        name = TRUCO_NAMES[lvl]

        opts = ["s", "n"]
        opt_str = "s=quiero / n=no quiero"
        if lvl < 3:
            opts.append("r")
            opt_str += f" / r={TRUCO_NAMES[lvl + 1]}"
        if envido_available:
            opts.extend(["e", "re", "f"])
            opt_str += " / e=envido / re=real envido / f=falta envido"

        resp = prompt(f"{name} — {opt_str}", opts)

        if resp == "n":
            self._say("Vos", "No quiero")
            rej = TRUCO_REJECT_PTS.get(lvl, 1)
            self._say("", f"+{rej} para CPU")
            self._add_points(1, rej)
            return None

        if resp in ("e", "re", "f"):
            etype = {"e": "envido", "re": "real_envido",
                     "f": "falta_envido"}[resp]
            self._say("Vos", f"¡{self._envido_type_name(etype)} primero!")
            result = self._run_envido(0, etype)
            return ("envido", result)

        if resp == "s":
            self._say("Vos", "¡Quiero!")
            return (lvl, 1)

        if resp == "r" and lvl < 3:
            next_lvl = lvl + 1
            self._say("Vos", f"¡{TRUCO_NAMES[next_lvl]}!")
            return self._truco_cpu_responds(next_lvl, False)

        self._say("Vos", "¡Quiero!")
        return (lvl, 1)

    def _handle_truco_result(self, neg):
        """Process negotiation result. Returns False if round ended."""
        if neg is None:
            self._display()
            pause()
            return False

        if isinstance(neg, tuple) and neg[0] == "envido":
            p_pts, c_pts = neg[1]
            self._add_points(0, p_pts)
            self._add_points(1, c_pts)
            self._envido_available = False
            self._truco_caller = None
            self._display()
            pause()
            return not self._game_over()

        new_lvl, caller = neg
        self._truco_lvl = new_lvl
        self._truco_caller = caller
        return True

    # ── player action ──────────────────────────────────────────────────────

    def _player_action(self, can_envido, can_truco):
        hand = self._p_hand
        parts = [f"[1-{len(hand)}] jugar carta"]
        opts = [str(i + 1) for i in range(len(hand))]

        if can_envido:
            parts += ["e=envido", "r=real envido", "f=falta envido"]
            opts += ["e", "r", "f"]

        if can_truco:
            tname = TRUCO_NAMES.get(self._truco_lvl + 1, "")
            parts.append(f"t={tname.lower()}")
            opts.append("t")

        parts.append("m=me voy al mazo")
        opts.append("m")

        resp = prompt(" │ ".join(parts), opts)

        if resp == "e":
            return ("envido", "envido")
        if resp == "r":
            return ("envido", "real_envido")
        if resp == "f":
            return ("envido", "falta_envido")
        if resp == "t":
            return ("truco", None)
        if resp == "m":
            return ("mazo", None)
        return ("card", int(resp) - 1)

    # ── round logic ───────────────────────────────────────────────────────

    def _is_round_decided(self, trick_results):
        p = trick_results.count(0)
        c = trick_results.count(1)
        played = len(trick_results)

        if p >= 2:
            return 0
        if c >= 2:
            return 1

        if played == 2:
            a, b = trick_results
            if a == -1 and b != -1:
                return b
            if a != -1 and b == -1:
                return a
            return None

        if played == 3:
            if p > c:
                return 0
            if c > p:
                return 1
            for r in trick_results:
                if r != -1:
                    return r
            return self.mano

        return None

    def _do_envido_call(self, caller, etype, can_envido):
        """Handle an envido call from caller. Returns True if game continues."""
        if not can_envido:
            return True
        caller_name = "Vos" if caller == 0 else "CPU"
        self._say(caller_name, f"¡{self._envido_type_name(etype)}!")
        result = self._run_envido(caller, etype)
        self._add_points(0, result[0])
        self._add_points(1, result[1])
        self._envido_available = False
        self._display()
        pause()
        return not self._game_over()

    def _show_envido_en_mesa(self):
        """Add 'En mesa' to chat if envido was played this round."""
        if self._envido_winner is not None:
            orig = (self._p_hand_orig if self._envido_winner == 0
                    else self._c_hand_orig)
            _, ecards = get_envido_cards(orig)
            cards_str = " y ".join(str(c) for c in ecards)
            wname = "Vos" if self._envido_winner == 0 else "CPU"
            self._say(wname, f"En mesa → {cards_str}")

    def play_round(self):
        """Play one round of truco."""
        self._chat_current = []
        self._chat_last = []
        self._envido_winner = None
        deck = Deck()
        self._p_hand = deck.deal(3)
        self._c_hand = deck.deal(3)
        self._p_hand_orig = list(self._p_hand)
        self._c_hand_orig = list(self._c_hand)
        self._tricks_display = []
        self._pending = None
        self._truco_lvl = 0
        self._truco_caller = None
        self._p_tw = 0
        self._c_tw = 0
        self._envido_available = True

        trick_results = []
        leader = self.mano

        for trick_num in range(3):
            if self._game_over():
                return

            self._new_trick_chat()
            can_envido = self._envido_available and trick_num == 0
            p_card = None
            c_card = None

            # ── CPU leads ──────────────────────────────────────────
            if leader == 1:
                # CPU might call envido
                if can_envido and self.ai.should_call_envido(
                        calculate_envido(self._c_hand_orig)):
                    if not self._do_envido_call(1, "envido", can_envido):
                        return
                    can_envido = False

                # CPU might call truco
                if (self._truco_caller != 1
                        and self.ai.should_call_truco(
                            self._c_hand, self._c_tw, self._truco_lvl)):
                    neg = self._negotiate_truco(1, envido_available=can_envido)
                    if not self._handle_truco_result(neg):
                        return
                    can_envido = self._envido_available and trick_num == 0

                # CPU plays card
                ci = self.ai.pick_card(self._c_hand, None, trick_num,
                                       self._c_tw)
                c_card = self._c_hand.pop(ci)
                self._pending = (None, c_card)
                self._display()

                # Player responds
                while True:
                    action = self._player_action(
                        can_envido,
                        self._truco_lvl < 3 and self._truco_caller != 0)

                    if action[0] == "mazo":
                        self._say("Vos", "Me voy al mazo")
                        pts = TRUCO_WIN_PTS[self._truco_lvl]
                        self._say("", f"+{pts} para CPU")
                        self._add_points(1, pts)
                        self._display()
                        pause()
                        return

                    if action[0] == "envido":
                        self._say("Vos",
                                  f"¡{self._envido_type_name(action[1])}!")
                        result = self._run_envido(0, action[1])
                        self._add_points(0, result[0])
                        self._add_points(1, result[1])
                        self._envido_available = False
                        can_envido = False
                        self._display()
                        pause()
                        if self._game_over():
                            return
                        self._display()
                        continue

                    if action[0] == "truco":
                        neg = self._negotiate_truco(
                            0, envido_available=can_envido)
                        if not self._handle_truco_result(neg):
                            return
                        can_envido = (self._envido_available
                                      and trick_num == 0)
                        if self._game_over():
                            return
                        self._display()
                        continue

                    p_card = self._p_hand.pop(action[1])
                    break

            # ── Player leads ───────────────────────────────────────
            else:
                self._display()
                while True:
                    action = self._player_action(
                        can_envido,
                        self._truco_lvl < 3 and self._truco_caller != 0)

                    if action[0] == "mazo":
                        self._say("Vos", "Me voy al mazo")
                        pts = TRUCO_WIN_PTS[self._truco_lvl]
                        self._say("", f"+{pts} para CPU")
                        self._add_points(1, pts)
                        self._display()
                        pause()
                        return

                    if action[0] == "envido":
                        self._say("Vos",
                                  f"¡{self._envido_type_name(action[1])}!")
                        result = self._run_envido(0, action[1])
                        self._add_points(0, result[0])
                        self._add_points(1, result[1])
                        self._envido_available = False
                        can_envido = False
                        self._display()
                        pause()
                        if self._game_over():
                            return
                        self._display()
                        continue

                    if action[0] == "truco":
                        neg = self._negotiate_truco(
                            0, envido_available=can_envido)
                        if not self._handle_truco_result(neg):
                            return
                        can_envido = (self._envido_available
                                      and trick_num == 0)
                        if self._game_over():
                            return
                        self._display()
                        continue

                    p_card = self._p_hand.pop(action[1])
                    self._pending = (p_card, None)
                    self._display()
                    break

                # CPU might call envido in response
                if can_envido and self.ai.should_call_envido(
                        calculate_envido(self._c_hand_orig)):
                    self._say("CPU", "¡Envido!")
                    result = self._run_envido(1, "envido")
                    self._add_points(0, result[0])
                    self._add_points(1, result[1])
                    self._envido_available = False
                    self._display()
                    pause()
                    if self._game_over():
                        return

                # CPU might call truco
                if (self._truco_caller != 1
                        and self.ai.should_call_truco(
                            self._c_hand, self._c_tw, self._truco_lvl)):
                    neg = self._negotiate_truco(1)
                    if not self._handle_truco_result(neg):
                        return
                    if self._game_over():
                        return
                    self._display()

                ci = self.ai.pick_card(self._c_hand, p_card, trick_num,
                                       self._c_tw)
                c_card = self._c_hand.pop(ci)

            # ── Resolve trick ──────────────────────────────────────
            self._envido_available = False

            if p_card.power > c_card.power:
                winner = 0
                self._p_tw += 1
            elif c_card.power > p_card.power:
                winner = 1
                self._c_tw += 1
            else:
                winner = -1

            trick_results.append(winner)
            self._pending = None
            self._tricks_display.append((p_card, c_card, winner))
            self._display()

            result_label = MANO_LABEL[trick_num]
            if winner == 0:
                print(f"  → ¡Ganaste la {result_label.lower()}!")
            elif winner == 1:
                print(f"  → CPU ganó la {result_label.lower()}.")
            else:
                print(f"  → ¡Parda! ({result_label.lower()})")
            pause()

            if winner == 0:
                leader = 0
            elif winner == 1:
                leader = 1
            else:
                leader = self.mano

            decided = self._is_round_decided(trick_results)
            if decided is not None:
                pts = TRUCO_WIN_PTS[self._truco_lvl]
                self._add_points(decided, pts)
                self._new_trick_chat()
                self._show_envido_en_mesa()
                who = "vos" if decided == 0 else "CPU"
                self._say("", f"Ronda terminada. +{pts} para {who}")
                self._display()
                if decided == 0:
                    print(f"  ★ ¡Ganaste la ronda! +{pts} puntos")
                else:
                    print(f"  ★ CPU ganó la ronda. +{pts} puntos para CPU")
                pause()
                return

        # Fallback after 3 tricks
        if self._game_over():
            return
        decided = self._is_round_decided(trick_results)
        if decided is None:
            decided = self.mano
        pts = TRUCO_WIN_PTS[self._truco_lvl]
        self._add_points(decided, pts)
        self._new_trick_chat()
        self._show_envido_en_mesa()
        who = "vos" if decided == 0 else "CPU"
        self._say("", f"Ronda terminada. +{pts} para {who}")
        self._display()
        if decided == 0:
            print(f"  ★ ¡Ganaste la ronda! +{pts} puntos")
        else:
            print(f"  ★ CPU ganó la ronda. +{pts} puntos para CPU")
        pause()

    # ── main game loop ─────────────────────────────────────────────────────

    def play(self):
        clear_screen()
        print("=" * 56)
        print("            🃏  TRUCO ARGENTINO  🃏")
        print("=" * 56)
        print()
        print("  ¡Bienvenido al Truco!")
        print(f"  Primer jugador a {POINTS_TO_WIN} puntos gana.")
        print()
        print("  Reglas rápidas:")
        print("  ─ Envido: se canta en la primera mano")
        print("    • Envido = 2 pts │ Real Envido = 3 pts")
        print("    • Falta Envido = lo que le falta al que va ganando")
        print("    • Si cantás truco, el rival puede pedir envido primero")
        print("  ─ Truco: se puede cantar en cualquier mano")
        print("    • Truco = 2 pts │ Retruco = 3 pts │ Vale Cuatro = 4 pts")
        print("  ─ Me voy al mazo: te retirás de la ronda")
        print()
        print("  Cálculo del envido:")
        print("    Dos cartas del mismo palo → suma de valores + 20")
        print("    (10, 11, 12 valen 0 para envido)")
        print()
        mano_label = "Vos" if self.mano == 0 else "CPU"
        print(f"  Mano inicial: {mano_label}")
        print()
        pause()

        while not self._game_over():
            self.play_round()
            self.mano = 1 - self.mano

        clear_screen()
        print("=" * 56)
        print("            🃏  TRUCO ARGENTINO  🃏")
        print("=" * 56)
        print()
        if self.p_score >= POINTS_TO_WIN:
            print("  🎉 ¡¡¡GANASTE!!! ¡Sos un crack del truco! 🎉")
        else:
            print("  😔 Perdiste... ¡La CPU te ganó esta vez!")
        print()
        print(f"  Resultado final: Vos {self.p_score} - CPU {self.c_score}")
        print()


# =============================================================================
# Entry point
# =============================================================================

if __name__ == "__main__":
    game = TrucoGame()
    game.play()
