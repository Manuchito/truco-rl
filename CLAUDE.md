# Roadmap: Entrenamiento de IA para Truco con Deep RL y Self-Play

Este documento detalla los pasos necesarios para transformar el script de consola de Truco Argentino en un entorno de aprendizaje por refuerzo profundo (Deep RL) optimizado para el auto-juego (Self-Play).

## 1. Crear el Entorno de Simulación (Gymnasium)
* **Aislar la lógica del juego:** Separar completamente el motor de estado del juego de la interfaz de usuario. Eliminar los `print`, `input` y pausas que bloquean la ejecución autónoma.
* **Estructura Gymnasium:** Implementar una clase que herede de `gymnasium.Env` (o una adaptación multiagente usando `PettingZoo`).
* **Métodos principales requeridos:** * `reset()`: Reinicia la partida, reparte las cartas, asigna la mano y devuelve la observación inicial.
  * `step(action)`: Ejecuta la acción elegida, calcula el impacto en los puntos de vida/ronda, avanza el turno y devuelve una tupla `(observation, reward, terminated, truncated, info)`.

## 2. Definir la Representación del Estado (Observación)
* **Vectorización:** La red neuronal no interpreta strings (ej. "1 de Espada"). Necesita ver el juego codificado numéricamente (un arreglo o tensor NumPy).
* **One-Hot Encoding para Cartas:** Representar las cartas de forma binaria. Por ejemplo, un vector de 40 posiciones por cada conjunto de cartas, donde un `1` indica qué carta se posee o se jugó.
* **Composición del Estado:** El vector debe contener:
  * Las cartas en la mano del agente.
  * Las cartas jugadas en la mesa, identificando quién las tiró.
  * Los puntos propios y los del rival (normalizados entre 0 y 1).
  * Quién es la *mano* en la ronda actual (booleano).
  * El estado de la negociación (Nivel actual del truco, estado del envido, si ya se cantó, etc.).

## 3. Diseñar el Espacio de Acciones y las Máscaras
* **Espacio de Acción Discreto (`Discrete`):** Asignar un número entero a cada jugada legal posible en el Truco.
  * *Ejemplo:* `0-2` (jugar carta de la mano), `3` (envido), `4` (real envido), `5` (falta envido), `6` (truco), `7` (retruco), `8` (vale cuatro), `9` (quiero), `10` (no quiero), `11` (irse al mazo).
* **Action Masking (Enmascaramiento Dinámico):** Al ser un juego estructurado en fases, muchas acciones son inválidas la mayor parte del tiempo (ej. cantar envido en segunda mano). Debes implementar una máscara booleana (`True/False` para cada acción) en cada turno. El framework obligará a la IA a elegir solo entre las acciones legales (`True`), castigando o ignorando las inválidas.

## 4. Definir la Función de Recompensa
* **Enfoque inicial (Sparse Rewards):** Mantener las recompensas al mínimo para que la IA descubra por sí misma las mecánicas ganadoras. 
* **Sistema de puntos:** Otorgar `+1` si el agente gana la partida completa (llega a 30 puntos) y `-1` si la pierde.
* **Manejo de miopía:** Al principio, es recomendable evitar recompensas densas (como dar +0.1 por ganar una mano parcial), ya que la IA podría volverse conservadora, asegurando pequeñas ganancias pero perdiendo la partida general. El comportamiento de farol/engaño emerge mejor con recompensas a largo plazo.

## 5. Seleccionar la Librería de Deep RL
* **Ray RLlib:** Es la opción más robusta para ecosistemas de auto-juego (Self-Play) y entornos multiagente asimétricos o competitivos.
* **Stable Baselines3:** Es más amigable para construir el prototipo y validar que el entorno funciona (haciendo que un agente juegue contra un oponente de reglas estáticas), pero requiere personalización extra para Self-Play real.
* **Algoritmo Base:** Utilizar PPO (Proximal Policy Optimization) debido a su excelente estabilidad de entrenamiento y compatibilidad con Action Masking.

## 6. Implementar el Bucle de Self-Play
* **Enfrentamientos iterativos:** Para que la IA no se estanque, no puede entrenar eternamente contra sí misma en su versión más actual, ya que sobreoptimizaría sus respuestas contra una táctica única.
* **Pool de Oponentes Históricos:** Guardar periódicamente los "pesos" del modelo ("checkpoints").
* **Selección probabilística:** Configurar el entrenamiento para que la IA enfrente a su versión más reciente el 80% del tiempo, y a versiones antiguas suyas el 20% del tiempo. Esto previene el "olvido catastrófico" (olvidarse de cómo jugar contra estrategias básicas).

## 7. Entrenamiento y Evaluación Continua
* **Computación paralela:** Ejecutar miles de partidas concurrentes utilizando *workers* en paralelo para generar experiencia masiva (millones de *steps*).
* **Callbacks de Evaluación:** Crear un mecanismo externo que, cada X generaciones, ponga a la IA en entrenamiento a jugar contra el antiguo "Bot Heurístico" (basado en reglas estáticas). 
* **Métricas Clave:** Utilizar TensorBoard para monitorear:
  * *Winrate* contra el bot antiguo y oponentes aleatorios.
  * Longitud promedio de las rondas (rondas más cortas pueden indicar que la IA o el rival se van mucho al mazo).
  * Entropía (nivel de exploración de la red).