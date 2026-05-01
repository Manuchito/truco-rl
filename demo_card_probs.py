"""demo_card_probs.py — 10 concrete examples of compute_opp_card_probs().

Run:  python demo_card_probs.py
"""

from itertools import combinations as _combinations

import numpy as np

from truco_engine import (
    NUM_CARDS, NUMBERS, SUIT_NAMES, SUIT_OF, NUMBER_OF, ENVIDO_VAL, POWER,
    card_name, calc_envido,
)


# Inline copy so the demo runs without importing gymnasium via truco_env
def compute_opp_card_probs(
    my_hand_orig: list,
    played_mine: list,
    played_opp: list,
    envido_score,
) -> np.ndarray:
    probs = np.zeros(NUM_CARDS, dtype=np.float32)
    my_set = set(my_hand_orig)
    opp_played_set = set(played_opp)
    mine_played_set = set(played_mine)
    rival_remaining = 3 - len(played_opp)
    if rival_remaining <= 0:
        return probs
    excluded = my_set | opp_played_set | mine_played_set
    pool = [i for i in range(NUM_CARDS) if i not in excluded]
    if len(pool) < rival_remaining:
        return probs
    if envido_score is None:
        p = rival_remaining / len(pool)
        for i in pool:
            probs[i] = p
        return probs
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
        p = rival_remaining / len(pool)
        for i in pool:
            probs[i] = p
    return probs


# ─── helpers ─────────────────────────────────────────────────────────────────

def cid(number: int, suit: str) -> int:
    """Return card_id for (number, suit_name)."""
    s = SUIT_NAMES.index(suit)
    ni = NUMBERS.index(number)
    return s * 10 + ni


def show(title: str, my_orig: list, played_mine: list, played_opp: list,
         envido_score: int | None, highlight: list | None = None):
    """Print a formatted example with the top-probability cards."""
    probs = compute_opp_card_probs(my_orig, played_mine, played_opp, envido_score)

    # Rival's remaining card count
    rival_remaining = 3 - len(played_opp)

    print("=" * 65)
    print(f"  {title}")
    print("=" * 65)
    print(f"  Mi mano original : {[card_name(c) for c in my_orig]}")
    if played_mine:
        print(f"  Yo jugué         : {[card_name(c) for c in played_mine]}")
    if played_opp:
        print(f"  Rival jugó       : {[card_name(c) for c in played_opp]}")
    env_str = str(envido_score) if envido_score is not None else "no revelado"
    print(f"  Envido rival     : {env_str}")
    print(f"  Cartas que le quedan al rival: {rival_remaining}")
    print()

    # Collect non-zero probabilities
    entries = [(i, probs[i]) for i in range(NUM_CARDS) if probs[i] > 0.001]
    entries.sort(key=lambda x: -x[1])

    # Show top results, always show highlighted cards even if low prob
    shown = set()
    top = entries[:8]
    if highlight:
        for h in highlight:
            if not any(i == h for i, _ in top):
                top.append((h, probs[h]))
    top.sort(key=lambda x: -x[1])

    print(f"  {'Carta':<22} {'P(rival la tiene)':>18}  {'Notas'}")
    print(f"  {'-'*22} {'-'*18}  {'-'*20}")
    for i, p in top:
        bar = "█" * int(p * 20)
        note = ""
        if highlight and i in highlight:
            note = "← ¡CLAVE!"
        if p >= 0.999:
            note = "← CERTEZA ABSOLUTA"
        elif p >= 0.8:
            note = "← muy probable"
        elif p >= 0.5:
            note = "← probable"
        print(f"  {card_name(i):<22} {p:>7.1%}  {bar:<20}  {note}")

    if not entries:
        print("  (todas las cartas del rival ya fueron jugadas)")
    print()


# ─── 10 examples ─────────────────────────────────────────────────────────────

# Mano del "yo" usada en la mayoría de los ejemplos
MY_HAND = [cid(3, "Espada"), cid(5, "Oro"), cid(12, "Basto")]

# ── Ejemplo 1 ────────────────────────────────────────────────────────────────
show(
    "1. INICIO DE RONDA — sin ningún dato extra",
    my_orig    = MY_HAND,
    played_mine= [],
    played_opp = [],
    envido_score = None,
)

# ── Ejemplo 2 ────────────────────────────────────────────────────────────────
show(
    "2. RIVAL JUGÓ 7 DE ESPADA (la carta más poderosa del juego)",
    my_orig    = MY_HAND,
    played_mine= [],
    played_opp = [cid(7, "Espada")],
    envido_score = None,
)

# ── Ejemplo 3 ────────────────────────────────────────────────────────────────
show(
    "3. ENVIDO RIVAL = 33 (el máximo posible: 7+6 del mismo palo)",
    my_orig    = MY_HAND,
    played_mine= [],
    played_opp = [],
    envido_score = 33,
    highlight  = [cid(7, "Espada"), cid(6, "Espada"),
                  cid(7, "Basto"), cid(6, "Basto"),
                  cid(7, "Copa"), cid(6, "Copa"),
                  cid(7, "Oro"), cid(6, "Oro")],
)

# ── Ejemplo 4 ────────────────────────────────────────────────────────────────
show(
    "4. ENVIDO RIVAL = 21 (ancho + figura del mismo palo: 1+0+20)",
    my_orig    = MY_HAND,
    played_mine= [],
    played_opp = [],
    envido_score = 21,
    highlight  = [cid(1, "Espada"), cid(1, "Basto"),
                  cid(1, "Copa"), cid(1, "Oro")],
)

# ── Ejemplo 5 ────────────────────────────────────────────────────────────────
show(
    "5. ENVIDO = 21 + RIVAL JUGÓ 10 DE COPA (figura de copa)",
    my_orig    = MY_HAND,
    played_mine= [],
    played_opp = [cid(10, "Copa")],
    envido_score = 21,
    highlight  = [cid(1, "Copa"), cid(1, "Espada"),
                  cid(1, "Basto"), cid(1, "Oro")],
)

# ── Ejemplo 6 — EL EJEMPLO DEL USUARIO ───────────────────────────────────────
# Rival tiene envido 23.  Jugó 10 de Copa y 5 de Espada.
# 23 = par_val 3 → mismo palo que suma 3 → el único par posible es
# Copa(0) + Copa(3) → 10♣ ya jugado, queda 3 DE COPA con certeza absoluta.
show(
    "6. ENVIDO=23, jugó 10♣ y 5♠ → P(3 de Copa) = 100%",
    my_orig    = MY_HAND,
    played_mine= [],
    played_opp = [cid(10, "Copa"), cid(5, "Espada")],
    envido_score = 23,
    highlight  = [cid(3, "Copa")],
)

# ── Ejemplo 7 ────────────────────────────────────────────────────────────────
# Envido rival = 7 (sin par: el mejor individual es un 7).
# Rival aún no jugó nada → tiene tres cartas que producen envido 7 sin par.
show(
    "7. ENVIDO = 7 (sin par, tiene un 7 aislado) — rival sin jugar",
    my_orig    = MY_HAND,
    played_mine= [],
    played_opp = [],
    envido_score = 7,
    highlight  = [cid(7, "Espada"), cid(7, "Basto"),
                  cid(7, "Copa"), cid(7, "Oro")],
)

# ── Ejemplo 8 ────────────────────────────────────────────────────────────────
# Envido rival = 33 (7♠ + 6♠ + algo) y ya jugó el 7 de Espada.
# El par que forma 33 es exactamente 7♠ + 6♠.
# 7♠ ya jugado → le QUEDA 6 DE ESPADA con certeza.
show(
    "8. ENVIDO=33 + rival jugó 7♠ → P(6 de Espada) = 100%",
    my_orig    = MY_HAND,
    played_mine= [],
    played_opp = [cid(7, "Espada")],
    envido_score = 33,
    highlight  = [cid(6, "Espada")],
)

# ── Ejemplo 9 ────────────────────────────────────────────────────────────────
# Envido rival = 28 (par que suma 8: 7+1=8 o 6+2=8 o 5+3=8)
# Rival jugó el 7 de Basto.  El par más probable que incluye 7♦ es 7♦+1♦
# (ya que 7 de Basto en envido vale 7, y 1 = ancho vale 1 → suma 8).
show(
    "9. ENVIDO=28 + rival jugó 7 de Basto → ¿le queda el Ancho de Basto?",
    my_orig    = MY_HAND,
    played_mine= [],
    played_opp = [cid(7, "Basto")],
    envido_score = 28,
    highlight  = [cid(1, "Basto"), cid(6, "Basto"),
                  cid(1, "Espada"), cid(2, "Basto")],
)

# ── Ejemplo 10 ───────────────────────────────────────────────────────────────
# Rival jugó sus 3 cartas (fin de ronda sin envido).
# No le queda nada → todas las probabilidades son 0.
show(
    "10. RIVAL YA JUGÓ SUS 3 CARTAS — vector completamente en cero",
    my_orig    = MY_HAND,
    played_mine= [cid(3, "Espada"), cid(5, "Oro"), cid(12, "Basto")],
    played_opp = [cid(2, "Copa"), cid(4, "Oro"), cid(11, "Espada")],
    envido_score = None,
)

print("Dimensión total del vector de observación ahora: 180")
print("  0-139  : mismo que antes (mano, cartas jugadas, puntajes, etc.)")
print("140-179  : P(rival_tiene_carta[i]) para i=0..39")
