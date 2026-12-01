"""El FrozenLake de 3x3 con dos contextos de Sajid et al. (2021), reimplementado.

Su repositorio (github.com/ucbtns/dai, sin licencia) depende de un gym de 2019 modificado, así que
aquí se reescribe a partir de su `src/env/frozen_context.py` (solo se consultó, no se copió):
- dos mapas; S = inicio, F = hielo, H = hoyo, G = meta;
- determinista (sin resbalar); +100 al llegar a G y 0 en cualquier otro caso;
- el episodio termina al caer en H o llegar a G.
Estados numerados por filas: 0 1 2 / 3 4 5 / 6 7 8.  Acciones: 0 izquierda, 1 abajo, 2 derecha, 3 arriba.
"""
import numpy as np

MAPAS = {
    "uno": ["SFF",
            "FFG",
            "FHF"],   # G en el estado 5, H en el 7
    "dos": ["SFF",
            "FFH",
            "FGF"],   # G en el estado 7, H en el 5 (el que usa su experimento estacionario)
}


class FrozenLake3x3:
    n_estados, n_acciones = 9, 4

    def __init__(self, mapa):
        self.desc = MAPAS[mapa]
        self.s = 0

    def reset(self):
        self.s = 0
        return self.s

    def step(self, a):
        fila, col = divmod(self.s, 3)
        if a == 0:
            col = max(col - 1, 0)
        elif a == 1:
            fila = min(fila + 1, 2)
        elif a == 2:
            col = min(col + 1, 2)
        elif a == 3:
            fila = max(fila - 1, 0)
        self.s = fila * 3 + col
        letra = self.desc[fila][col]
        return self.s, (100.0 if letra == "G" else 0.0), letra in "GH"


def mapa_del_episodio(episodio, episodios_mapa_uno):
    """Su `environment_update`: en los episodios de la lista se usa el mapa 'uno'; en los demás, 'dos'."""
    return "uno" if episodio in episodios_mapa_uno else "dos"


# Su experimento no estacionario (main.py): mapa 'uno' en los episodios 0-19, 120-139 y 250-449.
# En numeración desde 1, la meta cambia de lugar en los episodios 21, 121, 141, 251 y 451 (su artículo).
EPISODIOS_MAPA_UNO_NO_ESTACIONARIO = frozenset(list(range(20)) + list(range(120, 140)) + list(range(250, 450)))


def correr_sajid(crear_agente, n_ensayos, n_episodios=500, max_pasos=100, episodios_mapa_uno=frozenset(),
                 epsilon_de=None, semilla=0, imprimir=None):
    """Su protocolo "online": el puntaje de un episodio es la recompensa del ÚLTIMO paso (100 o 0).
    epsilon_de(episodio, epsilon_inicial) da el epsilon que se usa en ese episodio.
    Devuelve una matriz (episodios x ensayos), con la misma forma que sus .npy."""
    puntajes = np.zeros((n_episodios, n_ensayos))
    for t in range(n_ensayos):
        np.random.seed(semilla + t)
        ag = crear_agente()
        eps0 = ag.epsilon
        for e in range(n_episodios):
            ag.epsilon = epsilon_de(e, eps0) if epsilon_de else eps0
            env = FrozenLake3x3(mapa_del_episodio(e, episodios_mapa_uno))
            s = env.reset()
            r = 0.0
            for _ in range(max_pasos):
                a = ag.elegir(s)
                s2, r, fin = env.step(a)
                ag.aprender(s, a, s2, r)
                s = s2
                if fin:
                    break
            puntajes[e, t] = r
        if imprimir:
            imprimir(t, puntajes[:, t])
    return puntajes
