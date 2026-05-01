"""play.py — Jugar Truco contra el modelo entrenado en la consola.

Uso:
    python play.py                                  # usa models/phase3_refined.zip
    python play.py --model models/selfplay_final    # especifica modelo
    python play.py --model models/phase3_refined --mano 0  # vos sos mano
"""

from __future__ import annotations

import argparse
import os
import random
import sys

from sb3_contrib import MaskablePPO

from truco_engine import (
    TrucoEngine, Phase, POINTS_TO_WIN,
    ACT_CARD0, ACT_CARD1, ACT_CARD2,
    ACT_ENVIDO, ACT_REAL_ENVIDO, ACT_FALTA_ENVIDO,
    ACT_TRUCO, ACT_QUIERO, ACT_NO_QUIERO, ACT_MAZO,
    TRUCO_NAMES, card_name, calc_envido,
)
from truco_env import build_obs, build_mask

# ─── Constantes ────────────────────────────────────────────────────────────

HUMAN  = 0   # el jugador humano siempre es player 0
AI     = 1

ACTION_NAMES = {
    ACT_ENVIDO:       "Envido",
    ACT_REAL_ENVIDO:  "Real Envido",
    ACT_FALTA_ENVIDO: "Falta Envido",
    ACT_TRUCO:        "Truco / Retruco / Vale Cuatro",
    ACT_QUIERO:       "Quiero",
    ACT_NO_QUIERO:    "No Quiero",
    ACT_MAZO:         "Ir al Mazo",
}

TRUCO_LEVEL_NAMES = {0: "", 1: "Truco", 2: "Retruco", 3: "Vale Cuatro"}

# ─── Utilidades de display ──────────────────────────────────────────────────

def clear():
    os.system("clear" if os.name == "posix" else "cls")

def sep(char="─", width=58):
    print(char * width)

def fmt_card(cid: int | None) -> str:
    if cid is None:
        return "   ---   "
    return f" {card_name(cid):>16s} "

def print_header(engine: TrucoEngine):
    sep("═")
    print(f"  TRUCO ARGENTINO   |  Vos: {engine.scores[HUMAN]:>2d} pts   IA: {engine.scores[AI]:>2d} pts  |  Meta: {POINTS_TO_WIN}")
    sep("═")

def print_round_banner(engine: TrucoEngine):
    """Muestra un aviso claro de inicio de nueva ronda."""
    clear()
    sep("═")
    print(f"  TRUCO ARGENTINO   |  Vos: {engine.scores[HUMAN]:>2d} pts   IA: {engine.scores[AI]:>2d} pts  |  Meta: {POINTS_TO_WIN}")
    sep("═")
    mano_who = "VOS" if engine.mano == HUMAN else "LA IA"
    print(f"")
    print(f"  *** NUEVA RONDA ***")
    print(f"  Esta ronda es MANO: {mano_who}  →  {mano_who} juega primero")
    print(f"")
    sep("═")

def _ai_action_str(action: int, engine_after: TrucoEngine, hand_before: list) -> str:
    """Descripción corta de la acción de la IA (para el contexto del humano)."""
    if action <= ACT_CARD2:
        cid = hand_before[action]
        return f"La IA jugó: {card_name(cid) if cid is not None else '???'}"
    labels = {
        ACT_TRUCO:        f"La IA cantó: {TRUCO_LEVEL_NAMES.get(engine_after.truco_lvl or (engine_after._pending_truco_lvl or 1), 'Truco')}",
        ACT_ENVIDO:       "La IA cantó: Envido",
        ACT_REAL_ENVIDO:  "La IA cantó: Real Envido",
        ACT_FALTA_ENVIDO: "La IA cantó: Falta Envido",
        ACT_QUIERO:       "La IA dijo: ¡Quiero!",
        ACT_NO_QUIERO:    "La IA dijo: No Quiero",
        ACT_MAZO:         "La IA se fue al Mazo",
    }
    return labels.get(action, "La IA actuó")

def _phase_context(engine: TrucoEngine, last_ai_action: int | None,
                   last_ai_hand_before: list | None) -> str:
    """Línea de contexto que describe qué está esperando el juego del humano."""
    phase = engine.phase
    mano_tag = "(vos sos MANO — jugás primero)" if engine.mano == HUMAN else "(la IA es MANO — respondés)"

    if phase == Phase.ENVIDO_RESP:
        # El último elemento de la cadena fue cantado por la IA (actual respondedor es el humano)
        last = engine._envido_chain[-1] if engine._envido_chain else "envido"
        last_str = last.replace("_", " ").upper()
        chain_str = " → ".join(c.replace("_", " ") for c in engine._envido_chain)
        return f"  Situación: IA cantó [{last_str}]  (cadena: {chain_str}) — respondé"
    if phase == Phase.TRUCO_RESP:
        lvl = TRUCO_LEVEL_NAMES.get(engine._pending_truco_lvl or 1, "Truco")
        return f"  Situación: La IA cantó [{lvl.upper()}] — respondé"
    # PLAY phase
    if last_ai_action is not None and last_ai_hand_before is not None:
        return f"  Situación: {_ai_action_str(last_ai_action, engine, last_ai_hand_before)} — tu turno  {mano_tag}"
    mano_n = engine.trick_num + 1
    return f"  Situación: Primera mano #{mano_n} — tu turno  {mano_tag}"

def print_table(engine: TrucoEngine,
                last_ai_action: int | None = None,
                last_ai_hand_before: list | None = None):
    """Muestra el estado de la mesa."""
    # Mano indicator
    mano_str = "★ MANO (primero)" if engine.mano == HUMAN else "  mano (segundo)"
    ai_mano  = "★ MANO (primero)" if engine.mano == AI    else "  mano (segundo)"

    # Context line
    ctx = _phase_context(engine, last_ai_action, last_ai_hand_before)
    print(ctx)

    sep()
    print(f"  IA  [{ai_mano}]")

    # Cartas de la IA (ocultas, pero muestra cuántas le quedan)
    ai_remaining = sum(1 for c in engine.hands[AI] if c is not None)
    print(f"  Cartas: {'[???] ' * ai_remaining}")

    # Cartas jugadas en la mesa (turno actual)
    tc_human = engine.trick_cards[HUMAN]
    tc_ai    = engine.trick_cards[AI]
    sep()
    print(f"  Mesa (mano actual):")
    print(f"    IA    : {card_name(tc_ai) if tc_ai is not None else '...'}")
    print(f"    Vos   : {card_name(tc_human) if tc_human is not None else '...'}")

    # Historial de manos
    sep()
    print(f"  Historial de manos:")
    if not engine.trick_results:
        print(f"    (ninguna mano jugada aún)")
    for i, (winner, cards) in enumerate(zip(engine.trick_results,
                                             zip(engine.played_cards[HUMAN],
                                                 engine.played_cards[AI]))):
        winner_str = "Vos" if winner == HUMAN else ("IA" if winner == AI else "Parda")
        human_c = card_name(cards[0]) if i < len(engine.played_cards[HUMAN]) else "---"
        ai_c    = card_name(cards[1]) if i < len(engine.played_cards[AI])    else "---"
        print(f"    Mano {i+1}: Vos [{human_c}]  vs  IA [{ai_c}]  → {winner_str}")

    # Truco
    sep()
    truco_info = f"Nivel: {TRUCO_LEVEL_NAMES[engine.truco_lvl]}" if engine.truco_lvl > 0 else "Sin truco aún"
    print(f"  Truco  → {truco_info}")

    # Tu mano
    sep()
    hand = engine.hands[HUMAN]
    envido = calc_envido(engine.hands_orig[HUMAN])
    print(f"  TUS CARTAS  (Envido: {envido})  [vos sos {'MANO' if engine.mano == HUMAN else 'pie'}]")
    for i, cid in enumerate(hand):
        if cid is not None:
            print(f"    [{i}] {card_name(cid)}")
    sep("═")

def show_envido_quiero_result(engine: TrucoEngine):
    """Muestra el intercambio de puntajes cuando el envido se acepta (quiero)."""
    mano = engine.mano
    pie  = 1 - mano
    score_mano = engine.envido_revealed[mano]
    score_pie  = engine.envido_revealed[pie]
    mano_name  = "Vos" if mano == HUMAN else "IA"
    pie_name   = "Vos" if pie  == HUMAN else "IA"

    sep("─")
    print(f"  ══ ENVIDO EN MESA ══")
    # Mano siempre canta primero
    print(f"  {mano_name} (mano): {score_mano}")
    if score_pie > score_mano:
        print(f"  {pie_name}:  {score_pie} son mejores!  →  Gana {pie_name}")
    else:
        print(f"  {pie_name}:  Son buenas  →  Gana {mano_name}")
    sep("─")


def show_envido_no_quiero_result(scores_before: list, engine: TrucoEngine):
    """Muestra cuántos puntos se ganaron cuando alguien no quiere el envido."""
    pts = [engine.scores[i] - scores_before[i] for i in range(2)]
    winner = 0 if pts[0] > 0 else 1
    winner_name = "Vos" if winner == HUMAN else "IA"
    sep("─")
    print(f"  No quiero  →  {winner_name} gana {max(pts)} punto(s) de envido")
    sep("─")


def print_ai_action(engine: TrucoEngine, action: int, hand_before: list):
    """Describe la acción que tomó la IA de forma legible."""
    sep()
    if action <= ACT_CARD2:
        cid = hand_before[action]
        name = card_name(cid) if cid is not None else "???"
        print(f"  >> IA jugó: {name}")
    elif action == ACT_TRUCO:
        lvl = engine._pending_truco_lvl or (engine.truco_lvl + 1)
        print(f"  >> IA cantó: {TRUCO_LEVEL_NAMES.get(lvl, 'Truco')}")
    elif action == ACT_ENVIDO:
        print(f"  >> IA cantó: Envido")
    elif action == ACT_REAL_ENVIDO:
        print(f"  >> IA cantó: Real Envido")
    elif action == ACT_FALTA_ENVIDO:
        print(f"  >> IA cantó: Falta Envido")
    elif action == ACT_QUIERO:
        print(f"  >> IA dijo: ¡Quiero!")
    elif action == ACT_NO_QUIERO:
        print(f"  >> IA dijo: No Quiero")
    elif action == ACT_MAZO:
        print(f"  >> IA se fue al Mazo")
    sep()

def build_action_menu(engine: TrucoEngine, legal: list[int]) -> dict[str, int]:
    """Construye el menú de acciones disponibles para el humano."""
    menu = {}
    hand = engine.hands[HUMAN]

    for act in legal:
        if act == ACT_CARD0 and hand[0] is not None:
            menu["0"] = ACT_CARD0
        elif act == ACT_CARD1 and hand[1] is not None:
            menu["1"] = ACT_CARD1
        elif act == ACT_CARD2 and hand[2] is not None:
            menu["2"] = ACT_CARD2
        elif act == ACT_ENVIDO:
            menu["e"] = ACT_ENVIDO
        elif act == ACT_REAL_ENVIDO:
            menu["r"] = ACT_REAL_ENVIDO
        elif act == ACT_FALTA_ENVIDO:
            menu["f"] = ACT_FALTA_ENVIDO
        elif act == ACT_TRUCO:
            lvl = engine._pending_truco_lvl or (engine.truco_lvl + 1)
            menu["t"] = ACT_TRUCO
        elif act == ACT_QUIERO:
            menu["q"] = ACT_QUIERO
        elif act == ACT_NO_QUIERO:
            menu["n"] = ACT_NO_QUIERO
        elif act == ACT_MAZO:
            menu["m"] = ACT_MAZO

    return menu

def print_action_menu(menu: dict[str, int], engine: TrucoEngine):
    hand = engine.hands[HUMAN]
    truco_lvl_next = (engine._pending_truco_lvl or (engine.truco_lvl + 1))

    labels = {
        "0": f"Jugar {card_name(hand[0])}" if hand[0] is not None else "",
        "1": f"Jugar {card_name(hand[1])}" if hand[1] is not None else "",
        "2": f"Jugar {card_name(hand[2])}" if hand[2] is not None else "",
        "e": "Cantar Envido",
        "r": "Cantar Real Envido",
        "f": "Cantar Falta Envido",
        "t": f"Cantar {TRUCO_LEVEL_NAMES.get(truco_lvl_next, 'Truco')}",
        "q": "Quiero",
        "n": "No Quiero",
        "m": "Ir al Mazo",
    }

    # Show a reminder of whose mano it is
    mano_reminder = "  (Vos sos MANO — jugás primero)" if engine.mano == HUMAN else "  (IA es MANO — ella jugó/cantó primero)"
    print(f"\n  ¿Qué hacés?{mano_reminder}")
    for key, act in menu.items():
        print(f"    [{key}] {labels.get(key, '')}")

def ask_human(engine: TrucoEngine) -> int:
    legal = engine.get_legal_actions(HUMAN)
    menu = build_action_menu(engine, legal)
    print_action_menu(menu, engine)

    while True:
        choice = input("\n  > ").strip().lower()
        if choice in menu:
            return menu[choice]
        print(f"  Opción inválida. Elegí entre: {', '.join(sorted(menu.keys()))}")


# ─── Loop principal ─────────────────────────────────────────────────────────

def play_round(engine: TrucoEngine, model: MaskablePPO, verbose: bool = True):
    """Juega una partida completa (múltiples rondas) hasta que alguien llega a los puntos."""
    # Identifica la ronda actual: (mano, score0, score1)
    # Cambia cada vez que una ronda termina y empieza otra.
    round_key: tuple | None = None
    is_first_round = True

    # Contexto de la última acción de la IA para mostrarlo cuando sea el turno humano
    last_ai_action: int | None = None
    last_ai_hand_before: list | None = None

    while not engine.game_over:
        current_round_key = (engine.mano, engine.scores[0], engine.scores[1])

        if current_round_key != round_key:
            # Empezó una nueva ronda
            prev_was_first = is_first_round
            is_first_round = False
            round_key = current_round_key
            last_ai_action = None
            last_ai_hand_before = None

            if verbose and not prev_was_first:
                # Muestra el cartel de nueva ronda entre rondas (no al inicio)
                print_round_banner(engine)
                input("  [Enter para comenzar la nueva ronda]")

        if engine.current_player == HUMAN:
            if verbose:
                clear()
                print_header(engine)
                print_table(engine, last_ai_action, last_ai_hand_before)
            # Limpia el contexto de IA después de mostrarlo
            last_ai_action = None
            last_ai_hand_before = None
            action = ask_human(engine)
            # Captura estado antes del step para detectar resolución de envido
            phase_before   = engine.phase
            scores_before  = list(engine.scores)
            envido_hidden  = engine.envido_revealed[0] is None
            engine.step(HUMAN, action)
            if verbose and phase_before == Phase.ENVIDO_RESP:
                if envido_hidden and engine.envido_revealed[0] is not None:
                    show_envido_quiero_result(engine)
                    input("  [Enter para continuar]")
                elif action == ACT_NO_QUIERO:
                    show_envido_no_quiero_result(scores_before, engine)
                    input("  [Enter para continuar]")
        else:
            # IA actúa
            ai_hand_before = list(engine.hands[AI])
            obs  = build_obs(engine, AI)
            mask = build_mask(engine, AI)
            act, _ = model.predict(obs, action_masks=mask, deterministic=True)
            action = int(act)
            legal = engine.get_legal_actions(AI)
            if action not in legal:
                action = random.choice(legal)
            # Captura estado antes del step para detectar resolución de envido
            phase_before   = engine.phase
            scores_before  = list(engine.scores)
            envido_hidden  = engine.envido_revealed[0] is None
            engine.step(AI, action)
            # Guarda el contexto para mostrarlo en el próximo turno humano
            last_ai_action = action
            last_ai_hand_before = ai_hand_before
            if verbose:
                print_ai_action(engine, action, ai_hand_before)
                if phase_before == Phase.ENVIDO_RESP:
                    if envido_hidden and engine.envido_revealed[0] is not None:
                        show_envido_quiero_result(engine)
                    elif action == ACT_NO_QUIERO:
                        show_envido_no_quiero_result(scores_before, engine)
                input("  [Enter para continuar]")


def play_game(engine: TrucoEngine, model: MaskablePPO):
    """Loop de partida completa hasta que alguien llega a 30."""
    engine.reset()
    play_round(engine, model)   # play_round ya corre hasta game_over

    clear()
    sep("═")
    if engine.scores[HUMAN] >= POINTS_TO_WIN:
        print("  *** GANASTE ***")
    else:
        print("  --- Gano la IA ---")
    print(f"  Resultado final: Vos {engine.scores[HUMAN]} - IA {engine.scores[AI]}")
    sep("═")


# ─── Entry point ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Jugar Truco contra la IA entrenada")
    parser.add_argument(
        "--model", type=str, default="models/phase3_refined",
        help="Ruta al modelo (.zip)",
    )
    args = parser.parse_args()

    model_path = args.model
    if not model_path.endswith(".zip"):
        model_path += ".zip"

    if not os.path.exists(model_path):
        print(f"Modelo no encontrado: {model_path}")
        print("Opciones disponibles:")
        for f in os.listdir("models"):
            if f.endswith(".zip"):
                print(f"  models/{f}")
        sys.exit(1)

    print(f"Cargando modelo: {model_path}")
    model = MaskablePPO.load(args.model)
    engine = TrucoEngine()

    print("\n  ¡Bienvenido al Truco!")
    print("  Vos sos el Jugador 0. La IA es el Jugador 1.")
    print("  Primero a 30 puntos gana.\n")

    while True:
        play_game(engine, model)
        print()
        again = input("  ¿Otra partida? [s/n]: ").strip().lower()
        if again != "s":
            break

    print("\n  ¡Hasta luego!\n")


if __name__ == "__main__":
    main()
