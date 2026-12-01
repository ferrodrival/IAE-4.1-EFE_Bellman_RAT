"""Piezas comunes para correr agentes en el RAT (exp1 exploratorio y 1.5): creencia, agentes y episodios.

Mismo procedimiento que `exp/exp1_rat/exp1_rat.ipynb` (que conserva su propio código, ya ejecutado),
pero cada episodio guarda más datos: si encontró la palabra (t = 1) o adivinó, en qué sondeo, y la
secuencia de pistas.

Flujo típico: crear_modelo (la creencia con los ítems de entrenamiento) -> agentes_fijos (Bellman, EFE-h1, EFE-DP, …)
-> agregar_qlearning (entrena Q-learning) -> correr_semilla (cada agente juega los 144 ítems de Bowden) y
correr_ancla (el modelo de Schatz) -> una fila por episodio con acierto, sondeos, recompensa, ARC y Smith.
"""
import numpy as np
from .pomdp_busqueda import primer_acierto_por_lista, primer_acierto_con_ruido, ModeloCreencia, EntornoRAT, jugar
from .agente_bellman import BellmanBusqueda
from .agente_efe import AgenteEFE
from .agente_efe_dp import AgenteEFEDP
from .agente_qlearning_lineal import QLearningLineal, entrenar
from .activacion_propagada import ModeloSchatz, responder, pista_principal
from .metricas_estrategia import arc, smith


class AgenteAleatorio:
    """Control: sondea una pista al azar en cada paso y nunca se rinde (agota T si no acierta).
    Aleatorio solo en QUÉ pista: dentro de cada pista recibe los asociados de más a menos fuerte, igual que los
    demás. Por eso acierta casi como la EFE (ver la explicación en exp/exp1_rat/README.md, E3)."""

    def __init__(self, rng=None):
        self.rng = rng if rng is not None else np.random.default_rng(0)

    def actuar(self, n):
        return int(self.rng.integers(3))                 # 0, 1 o 2 con la misma probabilidad; nunca "parar"


def crear_modelo(entren, fuerza, entrantes, T, ruido, rng, muestras=10):
    """La creencia del agente (distribución conjunta empírica) con los ítems de entrenamiento."""
    if ruido == 0:
        # un (k, q) por ítem: dónde aparece la primera palabra buena en cada lista y si es la solución
        kq = [primer_acierto_por_lista((r.pista1, r.pista2, r.pista3), {r.solucion}, fuerza, entrantes, T)
              for r in entren.itertuples()]
    else:
        # con ruido el orden de recuperación cambia: 10 sorteos por ítem (1592 ítems -> 15,920 filas)
        kq = [x for r in entren.itertuples()
              for x in primer_acierto_con_ruido((r.pista1, r.pista2, r.pista3), {r.solucion}, fuerza, entrantes,
                                                T, ruido, rng, muestras)]
    return ModeloCreencia(np.array([a for a, _ in kq]), np.array([b for _, b in kq]), T)


def agentes_fijos(m, T, c, betas=(1, 16), aleatorio=True):
    """Bellman (T) y miope, EFE-h1 y EFE-DP con cada beta, EFE-h1 sin IG y, si se pide, el aleatorio."""
    ag = {"Bellman (T)": BellmanBusqueda(m, T, c), "Bellman miope": BellmanBusqueda(m, T, c, horizonte=1)}
    for b in betas:
        bb = 1e9 if np.isinf(b) else b                   # β = ∞ se implementa como 10⁹ (el límite de Da Costa)
        ag[f"EFE-h1 b={b:g}"] = AgenteEFE(m, T, c, bb)
        ag[f"EFE-DP b={b:g}"] = AgenteEFEDP(m, T, c, bb)
    ag["EFE-h1 b=1 sin IG"] = AgenteEFE(m, T, c, 1, epistemico=False)   # la ablación del término epistémico
    if aleatorio:
        ag["Aleatorio"] = AgenteAleatorio()
    return ag


def fila_episodio(contexto, agente, s, i, correcto, encontro, sondeos, secuencia, tope, c):
    """Una fila de la tabla de episodios (raw/): lo que pasó en un ítem con un agente y una semilla."""
    a, (so, sa) = arc(secuencia), smith(secuencia)
    return dict(**contexto, agente=agente, semilla=s, item=i, correcto=float(correcto), encontro=float(encontro),
                sondeos=sondeos, rinde_antes=float((not encontro) and sondeos < tope),   # paró antes de agotar T
                recompensa=float(correcto) - c * sondeos, ARC=a, smith_obs=so, smith_azar=sa,  # +1 si acierta − c·sondeos
                secuencia="".join(map(str, secuencia)))


def correr_semilla(agentes, pistas, soluciones, fuerza, entrantes, T, c, ruido, rng, contexto, s):
    """Juega cada agente en cada ítem con el generador de esta semilla. Devuelve filas de episodios."""
    for v in agentes.values():
        if hasattr(v, "rng"):
            v.rng = rng                                  # el azar de los agentes (softmax, aleatorio) depende de la semilla
    filas = []
    for k, ag in agentes.items():
        for i in range(len(pistas)):
            e = jugar(ag, EntornoRAT(pistas[i], soluciones[i], fuerza, entrantes, T, rng, ruido))
            filas.append(fila_episodio(contexto, k, s, i, e.correcto, e.adivino is False, e.sondeos, e.secuencia, T, c))
    return filas


def agregar_qlearning(agentes, entren, fuerza, entrantes, T, costos, rng, ruido, epocas=3, alfa=0.01):
    """Entrena un Q-learning lineal por costo (con los ítems de entrenamiento) y lo agrega al diccionario."""
    for cq in costos:                                    # p. ej. c = 0.04 (el del proyecto) y 0.01 (de referencia)
        ql = QLearningLineal(T, cq, alfa=alfa, rng=rng)
        entrenar(ql, entren, fuerza, entrantes, epocas, rng, ruido=ruido)
        agentes["Q-learning lineal" if cq == costos[0] else f"Q-learning lineal c={cq:g}"] = ql
    return agentes


def correr_ancla(modelo_s, pistas, soluciones, ruido, intentos, rng, contexto, s, c):
    """El ancla de Schatz et al. con `intentos` recuperaciones (no usa el entorno)."""
    filas = []
    for i in range(len(pistas)):
        sec = modelo_s.secuencia(pistas[i], intentos, ruido, rng)       # recuperaciones del ancla
        w, adv = responder(sec, intentos, rng)
        # las palabras que de verdad usó: todas si adivinó; si no, hasta la que pasó la prueba
        usadas = sec[:intentos] if adv else sec[:next(j for j, (_, n) in enumerate(sec) if n == 3) + 1]
        seq = [pista_principal(modelo_s, x, pistas[i]) for x, _ in usadas]   # a qué pista se atribuye cada una (para ARC)
        filas.append(fila_episodio(contexto, f"Ancla r={ruido}, {intentos} int.", s, i, w in soluciones[i],
                                   not adv, len(usadas), seq, intentos, c))
    return filas
