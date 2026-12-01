"""Bucles de B1: repiten el protocolo de `trial_ql.py` y `trial_dpefe.py` de Paul et al. (2024).

Sirven tanto para su agente como para el nuestro, de modo que la ÚNICA diferencia entre las
dos corridas sea el agente. Devuelven una matriz (corridas x episodios) con el puntaje de cada
episodio: +10 al llegar a la meta y -0.001 por paso (el entorno corta a los 10,000 pasos).
"""
from pathlib import Path
import numpy as np


def correr_ql(crear_agente, env, n_corridas, n_episodios, max_pasos=15000, imprimir=None):
    """Protocolo de su `trial_ql.py`: semilla = número de corrida; el entorno se reinicia al
    terminar cada episodio. `crear_agente()` devuelve un agente con elegir(s) y aprender(...)."""
    puntajes = np.zeros((n_corridas, n_episodios))
    for c in range(n_corridas):
        ag = crear_agente()
        np.random.seed(c)
        obs, _ = env.reset(seed=42)
        for e in range(n_episodios):
            total = 0.0
            for _ in range(max_pasos):
                a = ag.elegir(obs)
                prev = obs
                obs, r, termino, corte, _ = env.step(a)
                ag.aprender(prev, a, obs, r)
                total += r
                if termino or corte:
                    obs, _ = env.reset(seed=42)
                    break
            puntajes[c, e] = total
        if imprimir:
            imprimir(c, puntajes[c])
    return puntajes


def correr_dpefe(crear_agente, env, n_corridas, n_episodios, semilla=10, max_pasos=15000,
                 imprimir=None, punto_control=None):
    """Protocolo de su `trial_dpefe.py`: UNA semilla al inicio para todas las corridas; el
    agente planifica al empezar cada episodio y da un paso extra al terminar (para aprender la
    última transición). `crear_agente()` debe devolver un agente con planificar() y paso(obs).

    punto_control: ruta .npz opcional. Tras cada corrida se guardan los puntajes y el ESTADO del
    generador aleatorio; si el archivo existe, se reanuda desde ahí con el mismo generador, así que
    el resultado es idéntico al de una corrida sin interrupciones."""
    np.random.seed(semilla)
    puntajes = np.zeros((n_corridas, n_episodios))
    inicio = 0
    if punto_control is not None and Path(punto_control).exists():
        pc = np.load(punto_control, allow_pickle=True)
        inicio = int(pc["hechas"])
        puntajes[:inicio] = pc["puntajes"][:inicio]
        np.random.set_state(tuple(pc["estado"]))
    for c in range(inicio, n_corridas):
        ag = crear_agente()
        for e in range(n_episodios):
            ag.planificar()
            obs, _ = env.reset(seed=42)
            ag.tau = 0
            total = 0.0
            for _ in range(max_pasos):
                a = ag.paso(obs)
                obs, r, termino, corte, _ = env.step(a)
                total += r
                if termino or corte:
                    ag.paso(obs)
                    break
            puntajes[c, e] = total
        if punto_control is not None:
            estado = np.empty(5, dtype=object)
            estado[:] = np.random.get_state()
            np.savez(punto_control, hechas=c + 1, puntajes=puntajes, estado=estado)
        if imprimir:
            imprimir(c, puntajes[c])
    return puntajes


class AdaptadorPaulDPEFE:
    """Envuelve el `dpefe_agent` de Paul et al. con la interfaz planificar()/paso(obs), sin
    cambiar su código."""
    def __init__(self, agente_paul):
        self.ag = agente_paul

    @property
    def tau(self):
        return self.ag.tau

    @tau.setter
    def tau(self, v):
        self.ag.tau = v

    def planificar(self):
        self.ag.plan_using_dynprog()

    def paso(self, obs):
        return self.ag.step([obs], learning=True)


class AdaptadorPaulQL:
    """Envuelve el `dynaq_agent` de Paul et al. (replay = 0 es Q-learning)."""
    def __init__(self, agente_paul):
        self.ag = agente_paul

    def elegir(self, s):
        return self.ag.decision_making(s)

    def aprender(self, s, a, s2, r):
        self.ag.learning_with_replay(s, a, s2, r)


def ic_bootstrap_media(x, n_boot=10000, nivel=0.95, semilla=0):
    """IC por bootstrap (percentiles) de la media de x. Usa su propio generador, para no
    mover el generador global que usan los agentes."""
    rng = np.random.default_rng(semilla)
    x = np.asarray(x, dtype=float)
    medias = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    a = (1 - nivel) / 2
    return float(np.quantile(medias, a)), float(np.quantile(medias, 1 - a))


def ic_bootstrap_diferencia(x, y, n_boot=10000, nivel=0.95, semilla=0):
    """IC por bootstrap de media(x) - media(y), con x e y remuestreadas por separado."""
    rng = np.random.default_rng(semilla)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    d = (rng.choice(x, size=(n_boot, len(x))).mean(axis=1)
         - rng.choice(y, size=(n_boot, len(y))).mean(axis=1))
    a = (1 - nivel) / 2
    return float(np.quantile(d, a)), float(np.quantile(d, 1 - a))
