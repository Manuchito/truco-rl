# Explicacion del Entrenamiento con Machine Learning

Este documento explica en detalle como funciona el sistema de entrenamiento de la IA de Truco, paso a paso. Esta pensado para que lo entiendas incluso si nunca tocaste Machine Learning.

---

## Indice

1. [La libreria: Stable-Baselines3 (SB3)](#1-la-libreria-stable-baselines3-sb3)
2. [El algoritmo: MaskablePPO](#2-el-algoritmo-maskableppo)
3. [Fase 1: Entrenamiento contra el Heuristico](#3-fase-1-entrenamiento-contra-el-heuristico)
4. [Fase 2: Self-Play (jugar contra si mismo)](#4-fase-2-self-play-jugar-contra-si-mismo)
5. [La recompensa: como aprende lo que esta bien y mal](#5-la-recompensa-como-aprende-lo-que-esta-bien-y-mal)
6. [SelfPlayPolicy: como funciona el oponente clonado](#6-selfplaypolicy-como-funciona-el-oponente-clonado)
7. [El callback de checkpoints](#7-el-callback-de-checkpoints)
8. [Como correr el entrenamiento](#8-como-correr-el-entrenamiento)
9. [Como interpretar los resultados](#9-como-interpretar-los-resultados)
10. [Que aprende la IA en cada etapa](#10-que-aprende-la-ia-en-cada-etapa)

---

## 1. La libreria: Stable-Baselines3 (SB3)

**Stable-Baselines3** es una libreria de Python que implementa los algoritmos mas usados de **Reinforcement Learning** (aprendizaje por refuerzo). Pensa en ella como una caja de herramientas: vos le das un entorno (el juego de Truco), le decis "aprende a jugar", y ella se encarga de toda la matematica pesada.

Usamos especificamente `sb3-contrib`, que es una extension de SB3 que incluye algoritmos extra. El que necesitamos es **MaskablePPO**, que soporta **action masking** (enmascaramiento de acciones).

### Por que SB3 y no otra cosa?

- **Facil de usar**: pocas lineas de codigo para empezar a entrenar
- **Bien documentada**: mucha comunidad y ejemplos
- **Soporta action masking**: crucial para Truco, donde no todas las acciones son legales en cada momento
- **Funciona bien con un solo agente**: ideal para nuestro setup donde la IA juega contra un oponente fijo

---

## 2. El algoritmo: MaskablePPO

### Que es PPO?

**PPO** (Proximal Policy Optimization) es uno de los algoritmos mas populares de RL. Funciona asi:

1. La IA juega muchas partidas y registra que hizo en cada situacion
2. Despues de juntar suficiente experiencia, analiza: "cuando hice X en la situacion Y, me fue bien o mal?"
3. Ajusta su "cerebro" (una red neuronal) para hacer mas de lo que funciono y menos de lo que no
4. Repite

La clave de PPO es que hace cambios **pequeños y controlados** en cada actualizacion. No cambia toda su estrategia de golpe (eso seria inestable), sino que la va refinando de a poco.

### Que es el "Maskable" de MaskablePPO?

En Truco, no siempre podes hacer cualquier cosa. Si ya cantaste Truco, no podes volver a cantarlo. Si no es la primera mano, no podes cantar Envido. La IA tiene 10 acciones posibles, pero en cada turno solo algunas son legales.

**Action masking** significa que le pasamos a la IA una mascara booleana (una lista de True/False) que le dice "estas acciones son legales, estas no". Asi la IA ni siquiera considera las acciones ilegales — solo elige entre las validas. Esto acelera mucho el aprendizaje porque no pierde tiempo explorando movimientos imposibles.

### Los hiperparametros

Cuando creamos el modelo, configuramos varios parametros:

```python
MaskablePPO(
    "MlpPolicy",           # Tipo de red neuronal (perceptron multicapa)
    env,                    # El entorno de Truco
    learning_rate=3e-4,     # Velocidad de aprendizaje (0.0003)
    n_steps=2048,           # Cuantos pasos junta antes de actualizar
    batch_size=64,          # Tamaño de los "mini-lotes" de entrenamiento
    n_epochs=10,            # Cuantas veces repasa cada lote de experiencia
    gamma=0.99,             # Importancia del futuro vs el presente
    ent_coef=0.01,          # Coeficiente de entropia (fomenta la exploracion)
)
```

- **`learning_rate=3e-4`**: Que tan rapido aprende. Muy alto = inestable, muy bajo = lento
- **`n_steps=2048`**: Junta 2048 pasos de juego antes de sentarse a "estudiar". Esto incluye varias partidas completas
- **`batch_size=64`**: Al estudiar, procesa la experiencia en grupos de 64
- **`n_epochs=10`**: Repasa cada tanda de experiencia 10 veces
- **`gamma=0.99`**: Le dice que el futuro importa casi tanto como el presente. Un valor de 1.0 = el futuro importa igual, 0.0 = solo importa lo inmediato. Para Truco queremos 0.99 porque ganar la partida (futuro) es lo mas importante
- **`ent_coef=0.01`**: Incentiva a la IA a explorar jugadas nuevas en vez de quedarse con la primera que le funciono. Sin esto, la IA podria aprender una estrategia mediocre y nunca probar algo mejor

---

## 3. Fase 1: Entrenamiento contra el Heuristico

### Que pasa en esta fase?

La IA empieza sin saber nada de Truco — literalmente elige acciones al azar. La ponemos a jugar miles de partidas contra el **HeuristicPolicy**, que es la IA original del juego de consola (la que usa reglas manuales como "si tengo mas de 28 de envido, canto").

### Por que empezar contra el heuristico?

Porque aprender desde cero jugando contra si misma seria como dos personas que nunca vieron un partido de futbol tratando de aprender jugando entre ellas — no van a aprender nada util. El heuristico le da a la IA un "profesor" que al menos juega razonablemente, para que aprenda los conceptos basicos:

- Jugar cartas altas cuando conviene
- Cantar envido cuando tiene buenos tantos
- Aceptar o rechazar truco segun la mano
- No irse al mazo sin razon

### Recompensa "shaped"

En esta fase usamos recompensa "shaped" (moldeada). Esto significa que ademas del +1/-1 al final de la partida, la IA recibe **pequeñas recompensas intermedias** cuando sube su puntaje. Por ejemplo:

- Si gana un envido y sube de 0 a 3 puntos: recibe una pequeña recompensa positiva
- Si el oponente le gana un truco: recibe una pequeña recompensa negativa
- Al final de la partida: +1 si gano, -1 si perdio

La formula es: `(mi_cambio_de_puntaje - cambio_del_rival) / 30 * 0.1`

Esto le da "pistas" a la IA durante la partida, no solo al final. Sin estas pistas, le costaria mucho mas conectar "esta accion que hice hace 40 turnos contribuyo a que gane/pierda".

### Duracion

Por defecto entrena 500,000 pasos. Cada partida de Truco tiene entre 15 y 60 pasos, asi que son aproximadamente 10,000 a 30,000 partidas completas.

---

## 4. Fase 2: Self-Play (jugar contra si mismo)

### El problema del heuristico

Despues de la Fase 1, la IA probablemente ya le gana al heuristico la mayoria de las veces. Pero el heuristico tiene un techo — es una estrategia fija, predecible. La IA puede aprender a "explotarlo" sin necesariamente aprender a jugar bien al Truco en general.

### La solucion: Self-Play

En la Fase 2, la IA juega **contra versiones anteriores de si misma**. Esto crea una "carrera armamentista" donde:

1. La IA encuentra una estrategia que funciona
2. Esa estrategia se guarda como un oponente
3. La IA tiene que encontrar una estrategia MEJOR que esa
4. Esa nueva estrategia tambien se guarda
5. Y asi sucesivamente...

Es como un jugador de ajedrez que juega contra grabaciones de sus partidas anteriores y va mejorando con cada ronda.

### El pool de oponentes

Mantenemos una **carpeta de checkpoints** (`models/selfplay_pool/`). Cada cierta cantidad de pasos (20,000 por defecto), guardamos una copia del modelo actual como `gen_0001.zip`, `gen_0002.zip`, etc.

Cuando empieza una nueva partida, la IA elige un oponente:
- **80% de las veces**: juega contra la version mas reciente (el desafio mas duro)
- **20% de las veces**: juega contra una version anterior al azar

### Por que 80/20?

Si solo jugara contra la ultima version, podria caer en un ciclo: la estrategia A le gana a B, B le gana a C, pero C le gana a A. Al mezclar oponentes viejos, la IA tiene que mantener una estrategia **robusta** que funcione contra todo tipo de estilos, no solo contra el ultimo.

### Duracion

Por defecto entrena 2,000,000 de pasos (unas 40,000 a 130,000 partidas). Es mas largo que la Fase 1 porque el Self-Play necesita mas tiempo para converger.

---

## 5. La recompensa: como aprende lo que esta bien y mal

La IA recibe una señal numerica despues de cada accion que le dice "eso estuvo bien" (positivo) o "eso estuvo mal" (negativo). Tenemos dos modos:

### Modo "sparse" (escaso)

- Durante la partida: 0 (no recibe nada)
- Al ganar: +1
- Al perder: -1

Simple pero dificil de aprender — la IA tiene que jugar partidas enteras y al final descifrar cuales de sus acciones contribuyeron al resultado.

### Modo "shaped" (moldeado)

- Durante la partida: pequeñas recompensas proporcionales a cambios de puntaje
- Al ganar: +1
- Al perder: -1

Mas facil de aprender porque recibe feedback constante. Usamos este modo en la Fase 1 con peso 0.1, y en la Fase 2 con peso 0.05 (menor porque queremos que se enfoque mas en ganar la partida que en ganar puntos intermedios).

### Ejemplo concreto

Imagina que la IA canta Envido, el rival dice quiero, y la IA gana 2 puntos:

- **Sparse**: recibe 0 (no pasa nada hasta el final)
- **Shaped**: recibe `(2 - 0) / 30 * 0.1 = 0.0067` (una señal pequeña pero positiva)

Ahora imagina que la IA miente con un truco (canta truco sin cartas buenas) y el rival acepta y gana:

- **Sparse**: recibe 0 (hasta el final)
- **Shaped**: recibe `(0 - 2) / 30 * 0.1 = -0.0067` (señal negativa)

Estas señales pequeñas guian a la IA en la direccion correcta mucho mas rapido.

---

## 6. SelfPlayPolicy: como funciona el oponente clonado

`SelfPlayPolicy` es la clase que controla al oponente durante la Fase 2. Asi funciona:

### Al iniciar una partida (`on_reset`)

1. Busca todos los archivos `.zip` en la carpeta del pool
2. Elige uno: 80% el ultimo, 20% uno aleatorio
3. Carga ese modelo en memoria

### En cada turno (`select_action`)

1. Construye el vector de observacion **desde la perspectiva del oponente** (jugador 1, no jugador 0)
2. Construye la mascara de acciones legales del oponente
3. Le pasa ambos al modelo cargado, que devuelve una accion
4. Si la accion no es legal (por alguna inconsistencia), elige una legal al azar

### El truco de la perspectiva

Este es un punto sutil pero importante. La IA que estamos entrenando siempre es el jugador 0. Cuando guardamos un checkpoint y lo cargamos como oponente, ese checkpoint tambien fue entrenado como jugador 0. Pero ahora necesitamos que juegue como jugador 1.

Para resolver esto, usamos la funcion `build_obs(engine, player)` que extrajimos del entorno. Al llamarla con `player=1`, construye el vector de observacion desde el punto de vista del jugador 1: sus cartas, sus puntos, sus bazas ganadas. El modelo cargado "cree" que es el jugador 0 y juega normalmente, pero en realidad esta viendo el mundo desde la perspectiva del oponente.

---

## 7. El callback de checkpoints

`SelfPlayCallback` es un mecanismo de SB3 que se ejecuta periodicamente durante el entrenamiento. Lo que hace:

1. **Cada 20,000 pasos**: guarda una copia del modelo actual como `gen_XXXX.zip`
2. Imprime un mensaje indicando que generacion guardo

Asi el pool de oponentes va creciendo automaticamente durante el entrenamiento. Al principio la IA solo tiene un oponente (gen_0000, que viene de la Fase 1). Despues de 20k pasos tiene 2, despues 3, y asi.

Con 2,000,000 de pasos y checkpoints cada 20,000, terminas con ~100 generaciones de oponentes en el pool.

---

## 8. Como correr el entrenamiento

### Pipeline completo (Fase 1 + Fase 2)

```bash
python train.py
```

Esto tarda varias horas dependiendo del hardware.

### Solo Fase 1

```bash
python train.py --phase 1 --timesteps 500000
```

### Solo Fase 2 (necesita que ya exista el modelo de Fase 1)

```bash
python train.py --phase 2 --timesteps 2000000
```

### Evaluar un modelo guardado

```bash
python train.py --eval models/selfplay_final
```

Esto juega 1000 partidas contra el heuristico y 1000 contra el random, y muestra los porcentajes de victoria.

### Archivos generados

```
models/
  phase1_heuristic.zip        # Modelo de la Fase 1
  selfplay_final.zip           # Modelo final de la Fase 2
  selfplay_pool/
    gen_0000.zip               # Semilla inicial (Fase 1)
    gen_0001.zip               # Generacion 1
    gen_0002.zip               # Generacion 2
    ...
    gen_0100.zip               # Generacion 100
```

---

## 9. Como interpretar los resultados

Durante el entrenamiento, SB3 imprime estadisticas cada cierta cantidad de pasos:

```
| rollout/           |          |
|    ep_len_mean     | 28.9     |   ← Largo promedio de cada partida (en pasos)
|    ep_rew_mean     | -0.5     |   ← Recompensa promedio por partida
| train/             |          |
|    entropy_loss    | -1.58    |   ← Que tan exploratoria es la IA
|    loss            | 0.05     |   ← Error de prediccion (menor = mejor)
|    learning_rate   | 0.0003   |   ← Velocidad de aprendizaje
```

### Señales de que esta aprendiendo:

- **`ep_rew_mean` sube**: la IA gana mas partidas
- **`entropy_loss` baja (se hace mas negativa)**: la IA se vuelve mas decisiva (menos aleatoria)
- **`loss` baja**: la red neuronal predice mejor

### Señales de problemas:

- **`ep_rew_mean` no cambia**: la IA no esta aprendiendo
- **`entropy_loss` cerca de 0**: la IA se volvio demasiado predecible (dejo de explorar)
- **`loss` sube**: el entrenamiento es inestable

### Evaluacion final

Los winrates contra Heuristic y Random te dicen que tan buena es la IA:

- **vs Random ~90%+**: la IA entiende las reglas basicas
- **vs Heuristic ~60%+**: la IA supera la estrategia basada en reglas
- **vs Heuristic ~70%+**: la IA es significativamente mejor que el heuristico

---

## 10. Que aprende la IA en cada etapa

### Fase 1 (vs Heuristico)

La IA aprende las **bases del juego**:

- Que conviene jugar cartas altas cuando va ganando y guardarlas cuando no
- Que cantar envido con mas de 27 puntos casi siempre conviene
- Que aceptar truco con una mano muy debil es mala idea
- Que el mazo existe como opcion cuando la mano es pesima
- Los patrones basicos de "si gane la primera, puedo jugar conservador en la segunda"

### Fase 2 (Self-Play)

La IA aprende **estrategia avanzada**:

- **Mentir (bluffear)**: cantar truco sin cartas buenas para asustar al oponente
- **Detectar mentiras**: cuando el oponente canta truco pero jugo una carta debil
- **Timing de envido**: cuando conviene cantar envido vs cuando conviene esperar
- **Manejo de riesgo**: cuando vale la pena arriesgarse con un retruco vs cuando es mejor asegurar los 2 puntos
- **Adaptacion**: como ajustar la estrategia segun el puntaje de la partida (no es lo mismo ir 25-10 que 15-15)
- **Falta envido**: calcular cuando conviene cantarlo basandose en los puntos que faltan

La clave del Self-Play es que no tiene limite superior — mientras mas entrena, mejores estrategias descubre, porque sus oponentes tambien mejoran. Es un ciclo virtuoso de mejora continua.
