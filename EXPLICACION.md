# Como le estamos ensenando a una computadora a jugar al Truco

## La idea general

Vos sabes jugar al truco. Lo aprendiste mirando, jugando, perdiendo, ganando, agarrandole la mano. Nadie te dio un manual de 500 paginas: simplemente jugaste miles de partidas y tu cerebro fue aprendiendo que funciona y que no.

Eso es **exactamente** lo que estamos haciendo aca, pero con una computadora. La tecnica se llama **Reinforcement Learning** (Aprendizaje por Refuerzo), y la idea es simple:

> La computadora juega millones de partidas contra si misma, y despues de cada partida completa le decimos una sola cosa: "ganaste" o "perdiste". Con el tiempo, va descubriendo sola que conviene hacer en cada situacion.

Pero para que eso funcione, necesitamos construir tres cosas:

1. **Un motor de juego** que sepa todas las reglas del truco (sin pantalla, sin humanos)
2. **Un "traductor"** que convierta el estado del juego a numeros que la red neuronal pueda entender
3. **Tests** que verifiquen que todo funciona bien antes de entrenar

---

## Paso 1: El Motor de Juego (`truco_engine.py`)

### El problema con el juego original

El `truco.py` que ya teniamos funciona perfecto para jugar en la consola: te muestra las cartas, te pide que escribas que queres hacer, muestra la charla entre los jugadores, etc.

Pero para entrenar una IA, eso es un desastre. Imaginate: la IA necesita jugar **millones** de partidas. No puede estar esperando a que alguien apriete Enter. No necesita ver dibujitos en la pantalla. Solo necesita las reglas puras.

### La solucion: un juego "sin cabeza"

`truco_engine.py` es el mismo truco, pero sin nada visual. Es como si tuvieras un arbitro invisible que sabe todas las reglas, lleva el puntaje, reparte las cartas, y lo unico que hace es:

- Decirte que jugadas son legales
- Recibir tu jugada
- Actualizar el estado del juego
- Decirte de quien es el turno

Nada de `print()`, nada de `input()`, nada de "presione Enter para continuar". Pura logica.

### Como representamos las cartas

En el juego original, una carta era un objeto con nombre y palo: "7 de Espada". Muy lindo para un humano, pero una red neuronal no entiende texto. Necesita numeros.

Entonces inventamos un sistema simple: cada carta tiene un **ID numerico del 0 al 39**:

```
ID = palo * 10 + indice_del_numero

Palos:    Espada=0, Basto=1, Copa=2, Oro=3
Numeros:  1,2,3,4,5,6,7,10,11,12  (indices 0 a 9)
```

Ejemplos:
- **1 de Espada** = 0 * 10 + 0 = **0**
- **7 de Espada** = 0 * 10 + 6 = **6**
- **1 de Basto** = 1 * 10 + 0 = **10**
- **7 de Oro** = 3 * 10 + 6 = **36**

Y para cada carta, tenemos tablas precalculadas:
- `POWER[id]` = que tan fuerte es para ganar manos (1 de Espada = 14, la mas fuerte)
- `ENVIDO_VAL[id]` = cuanto vale para el envido (las figuras valen 0)
- `SUIT_OF[id]` = de que palo es

Esto hace que calcular quien gana una mano, o cuanto vale un envido, sea instantaneo. Sin estas tablas, la computadora tendria que estar descifrando "7 de Espada" cada vez. Con las tablas, es simplemente `POWER[6]` = 12. Listo.

### Las jugadas posibles (acciones)

En el truco real, vos podes hacer muchas cosas: jugar una carta, cantar envido, cantar truco, irte al mazo, decir quiero, decir no quiero...

Nosotros convertimos todas esas opciones en **10 numeros**:

| Numero | Que significa |
|--------|--------------|
| 0 | Jugar la carta del slot 0 (la primera de tu mano) |
| 1 | Jugar la carta del slot 1 (la segunda) |
| 2 | Jugar la carta del slot 2 (la tercera) |
| 3 | Cantar Envido |
| 4 | Cantar Real Envido |
| 5 | Cantar Falta Envido |
| 6 | Cantar Truco / Retruco / Vale Cuatro (el siguiente nivel) |
| 7 | Quiero |
| 8 | No quiero |
| 9 | Irse al mazo |

Entonces una partida entera se reduce a una secuencia de numeros. "Cantar envido" es decirle al motor "mi jugada es 3". "Jugar la primera carta" es "mi jugada es 0".

### La mascara de acciones (Action Masking)

Aca esta lo crucial: **no siempre podes hacer todo**. No podes cantar envido en la segunda mano. No podes decir "quiero" si nadie te pregunto nada. No podes jugar una carta que ya jugaste.

Por eso el motor tiene una funcion `get_legal_actions()` que en cada momento te dice **que jugadas son validas**. Devuelve una lista como `[0, 1, 2, 6, 9]` (podes jugar tus 3 cartas, cantar truco, o irte al mazo).

Esto se llama **Action Masking** (enmascaramiento de acciones). Es como un semaforo que le dice a la IA: "de estas 10 opciones, solo podes elegir estas 5". Asi la IA nunca intenta hacer algo ilegal.

### La maquina de estados (State Machine)

El truco tiene una estructura particular: hay momentos en los que tenes que jugar cartas, momentos en los que alguien te pregunta "quiero o no quiero", y momentos en los que se estan negociando apuestas.

El motor maneja esto con **fases**:

```
PLAY ──────── La fase normal: jugas cartas, cantas cosas
    |
    ├─── ENVIDO_RESP ── Alguien canto envido, hay que responder
    |                   (quiero / no quiero / redoblar)
    |
    ├─── TRUCO_RESP ─── Alguien canto truco, hay que responder
    |                   (quiero / no quiero / subir la apuesta)
    |
    └─── GAME_OVER ──── Alguien llego a 30, se termino
```

La fase actual determina que jugadas son legales. En la fase `PLAY` podes jugar cartas o cantar. En `ENVIDO_RESP` solo podes responder al envido. En `TRUCO_RESP` solo podes responder al truco.

Todas las reglas del truco argentino estan implementadas aca:

- **Pardas**: si hay empate en la primera mano y alguien gana la segunda, la ronda termina (no se juega la tercera). Si las tres son parda, gana el que es mano.
- **Envido primero**: si alguien canta truco en la primera mano, el otro puede responder "envido primero". Se resuelve el envido, se anula el truco, y el que canto truco puede volver a cantarlo si quiere.
- **Falta envido**: el puntaje es lo que le falta al que va ganando para llegar a 30. Si gana el que va perdiendo, suma la diferencia entre los puntajes.
- **Rechazo del envido/truco**: si rechazas, el otro se lleva los puntos que habia en juego ANTES de la ultima apuesta.
- **Subir la apuesta implica aceptar la anterior**: si alguien canta truco y vos decis "retruco", eso significa que aceptaste el truco y subiste a retruco.

---

## Paso 2: El Entorno de Gymnasium (`truco_env.py`)

### Que es Gymnasium

**Gymnasium** (antes se llamaba OpenAI Gym) es una libreria de Python que es el estandar para entrenar IAs con Reinforcement Learning. Es como un "enchufe universal" entre el juego y el algoritmo de aprendizaje.

Cualquier juego o problema que sigas la interfaz de Gymnasium puede ser resuelto por cualquier algoritmo de RL sin modificaciones. Es como tener un control de PlayStation que funciona con cualquier juego.

La interfaz es super simple:

```python
obs, info = env.reset()          # "empieza una partida nueva"
obs, reward, done, _, info = env.step(action)  # "hago esta jugada"
```

- `obs` = lo que la IA puede "ver" (la observacion)
- `reward` = la recompensa que recibio (+1 gano, -1 perdio, 0 todavia no se termino)
- `done` = si la partida se termino
- `info` = informacion extra (como la mascara de acciones)

### El vector de observacion (lo que la IA "ve")

Una red neuronal no puede mirar una mesa de truco. No puede leer cartas. Lo unico que entiende son **listas de numeros entre 0 y 1**.

Entonces necesitamos traducir el estado del juego a una lista de 137 numeros. Cada numero tiene un significado:

**Mis cartas en mano (posiciones 0-39):**
Imaginate una fila de 40 casilleros, uno por cada carta posible. Si tenes el 1 de Espada (carta 0) en la mano, el casillero 0 tiene un `1`. Si no la tenes, tiene un `0`. Eso se llama **one-hot encoding**.

Ejemplo: si tu mano es [1 de Espada, 3 de Basto, 7 de Oro]:
```
Posicion:  0  1  2  3  4  5  6 ... 12 ... 36 ...
Valor:     1  0  0  0  0  0  0 ...  1 ...  1 ...
```

**Mis cartas jugadas (posiciones 40-79):**
Igual, pero para las cartas que ya jugaste a la mesa. La IA puede saber que cartas ya uso.

**Cartas jugadas por el rival (posiciones 80-119):**
Las cartas que el oponente tiro a la mesa. Son visibles (como en el truco real, donde ves las cartas del otro en la mesa).

**Puntajes (posiciones 120-121):**
Tu puntaje y el del rival, divididos por 30. Asi quedan entre 0 y 1.
- Si vas 15 a 10: `[0.5, 0.33]`

**Soy mano? (posicion 122):**
`1` si sos mano, `0` si no.

**Numero de mano actual (posiciones 123-125):**
Tres casilleros: [primera, segunda, tercera]. Solo uno tiene `1`.

**Manos ganadas por mi (posiciones 126-128):**
[gane 0, gane 1, gane 2]. Solo uno tiene `1`.

**Manos ganadas por el rival (posiciones 129-131):**
Igual para el rival.

**Nivel de truco (posiciones 132-135):**
[sin truco, truco, retruco, vale cuatro]. Solo uno tiene `1`.

**Envido disponible? (posicion 136):**
`1` si todavia se puede cantar envido, `0` si no.

### Por que one-hot encoding?

Podrias pensar: "por que no poner simplemente el numero 2 para indicar que estoy en la segunda mano, en vez de usar 3 casilleros?"

Porque las redes neuronales trabajan mejor cuando los datos no tienen un orden jerarquico implicito. Si pones `segunda mano = 2` y `tercera mano = 3`, la red podria pensar que la tercera mano es "mas grande" o "mejor" que la segunda. Con one-hot, cada opcion es independiente y la red no asume relaciones que no existen.

### La recompensa (reward)

Este es uno de los puntos mas importantes. Le damos a la IA una recompensa **solo al final de la partida completa**:

- `+1.0` si gano la partida (llego a 30 o mas)
- `-1.0` si perdio
- `0.0` en todos los demas turnos

Esto se llama **recompensa esparsa** (sparse reward). No le decimos "buen envido" ni "mala jugada". Solo "ganaste" o "perdiste". Con millones de partidas, la IA sola descubre que jugadas la llevan a ganar mas seguido.

Es como aprender truco de pibe: nadie te explica la teoria, simplemente jugas y te das cuenta solo de que funciona.

La alternativa seria darle "premios chiquitos" por ganar cada mano, cantar bien el envido, etc. Pero eso tiene un riesgo: la IA podria volverse conservadora, asegurando puntitos chiquitos sin arriesgar, y perdiendo partidas. La recompensa esparsa fuerza a la IA a pensar a largo plazo.

### El oponente

Para entrenar, la IA necesita alguien contra quien jugar. La IA siempre es el **jugador 0**, y el jugador 1 es controlado por una **politica de oponente** que se puede cambiar.

Implementamos dos:

**RandomPolicy (oponente random):**
Elige al azar entre las jugadas legales. Es como jugar contra alguien que no tiene idea. Util para probar que el sistema no se rompe.

**HeuristicPolicy (oponente con reglas):**
Es el mismo "cerebro" que tenia la CPU en el juego de consola, pero traducido al motor nuevo. Tiene reglas como:
- "Si mi envido es 28 o mas, canto envido"
- "Si mi mano es muy fuerte, canto truco"
- "Si el rival jugo una carta, trato de ganarla con la carta mas barata que pueda"

Es un oponente razonable, no genial. Cuando entrenemos la IA, va a empezar perdiendo contra este oponente (porque al principio juega random), pero eventualmente deberia ganarle consistentemente.

### El loop del oponente

Un detalle importante: cuando la IA (jugador 0) hace una jugada, el motor podria pasar el turno al oponente (jugador 1). El oponente podria hacer varias jugadas seguidas antes de que vuelva a ser el turno de la IA.

Por ejemplo: la IA juega una carta, el oponente canta truco (automaticamente), y ahora le toca a la IA responder. Todo eso pasa dentro de un solo `env.step()`.

El metodo `_advance_opponent()` se encarga de esto: ejecuta jugadas del oponente en un loop hasta que sea el turno de la IA o la partida termine.

---

## Paso 3: Los Tests

### Por que testeamos

Antes de entrenar una IA durante horas (o dias), necesitamos estar **100% seguros** de que las reglas estan bien. Si hay un bug (por ejemplo, el envido se calcula mal, o la parda no funciona bien), la IA va a aprender un juego incorrecto y todo va a ser basura.

### Que testeamos

**Tests del motor (`test_truco_engine.py` - 61 tests):**

- **Tablas de cartas**: que el 1 de Espada tenga poder 14, que el 7 de Oro tenga poder 11, etc.
- **Calculo de envido**: que dos cartas del mismo palo sumen bien, que las figuras valgan 0, etc.
- **Resolucion de manos**: que la carta mas fuerte gane, que las pardas funcionen bien.
- **Reglas de parda**: parda en primera + gano segunda = ronda terminada. Tres pardas = gana mano.
- **Mascara de acciones**: que en cada fase solo se ofrezcan las acciones legales.
- **Puntaje de envido**: envido da 2, real envido da 3, rechazos dan los puntos correctos.
- **Falta envido**: que el calculo asimetrico funcione bien (lo que le falta al que va ganando).
- **Negociacion de truco**: quiero, no quiero, retruco, vale cuatro, todo con los puntos correctos.
- **Envido primero**: que si alguien canta truco, el otro pueda cantar envido primero.
- **100 partidas random**: que el motor no se rompa nunca, sin importar que jugadas hagan.

**Tests del entorno (`test_truco_env.py` - 13 tests):**

- **check_env de Gymnasium**: un test automatico que verifica que nuestro entorno cumple con el estandar.
- **1000 partidas random vs heuristic**: la IA random gana ~6% contra el oponente con reglas (logico).
- **1000 partidas random vs random**: gana ~50% cada uno (logico, es justo).
- **Mascara nunca vacia**: siempre hay al menos una jugada disponible durante la partida.
- **Mascara vacia al terminar**: cuando se termina, no hay jugadas (logico).
- **Puntaje consistente**: el ganador siempre llega a 30 o mas.
- **Recompensa correcta**: +1 cuando el agente gana, -1 cuando pierde.

---

## Resumen del proyecto

```
truco.py            ← El juego de consola original (para que vos juegues)
truco_engine.py     ← El motor sin interfaz (para que la IA juegue)
truco_env.py        ← El adaptador Gymnasium + oponentes
test_truco_engine.py ← Tests del motor (61 tests)
test_truco_env.py    ← Tests del entorno (13 tests)
requirements.txt     ← Dependencias (gymnasium, numpy, pytest)
```

### Estado actual

Completamos el **Paso 1** del roadmap de `CLAUDE.md`: "Crear el Entorno de Simulacion (Gymnasium)". Todo funciona, todos los tests pasan, y el entorno esta listo para que un algoritmo de Deep RL (como PPO) empiece a entrenar.

### Que sigue

Los siguientes pasos del roadmap son:

2. **Definir la representacion del estado** -- ya hecho (el vector de 137 dimensiones)
3. **Disenar el espacio de acciones y mascaras** -- ya hecho (10 acciones con masking)
4. **Definir la funcion de recompensa** -- ya hecho (+1/-1 esparsa)
5. **Seleccionar la libreria de RL** -- probablemente Ray RLlib o Stable Baselines3
6. **Implementar el bucle de Self-Play** -- la IA juega contra versiones anteriores de si misma
7. **Entrenamiento y evaluacion continua** -- miles de partidas en paralelo, monitoreando el progreso

La parte mas emocionante viene ahora: entrenar a la IA, ver como pasa de jugar como un nene de 5 anios a (esperemos) jugar como un campeon de truco.
