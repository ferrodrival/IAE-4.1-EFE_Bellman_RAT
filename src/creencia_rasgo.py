"""Variante de exp1 en que puede importar QUÉ pista sondear (exploratoria; decidida contigo el 19/11).

Con la creencia del núcleo (ModeloCreencia) las tres pistas de un ítem son intercambiables: h_i(n) no
depende de nada observable de la pista, así que elegir una u otra no puede ayudar (E3 de exp1: el agente
aleatorio acierta igual que la EFE). Aquí la creencia se condiciona a algo observable antes de sondear:

    b_i = nivel (0, 1, 2) de la fuerza del SIGUIENTE asociado de la pista i, en tercios calculados por
          lugar en la lista (la fuerza del lugar j se compara con la de los lugares j de las listas de
          entrenamiento; una lista agotada da nivel 0). Es lo mismo que observa Q-learning lineal.

Estado: (n, b) con b = (b_1, b_2, b_3). Aproximación declarada: h_i y p_i dependen de (n, b_i), no de b_j.
    h_i(n, b_i)   = P(el siguiente sondeo de i da t = 1 | ningún acierto en n, nivel b_i)
    p_i(n, b_i)   = P(es la solución | t = 1)
    P(b_i' | n, i) = nivel del asociado que queda siguiente en i tras un sondeo fallido.
Con menos de N_MIN ítems en una celda se usa la estimación sin nivel (la del núcleo).
Solo recuperación determinista (con ruido, el "siguiente" observable no es el que se recupera).

Agentes: Bellman (horizonte T o 1), EFE-h1 y EFE-DP sobre (n, b), con las mismas fórmulas que
`agente_bellman.py`, `agente_efe.py` y `agente_efe_dp.py` (C_beta ∝ exp(beta R), IG = entropía del
resultado, precisión 1 en la recursión y 1024 al elegir).
"""
from functools import lru_cache
from itertools import product
import numpy as np
from .pomdp_busqueda import listas_de_asociados, prueba, estados
from .agente_efe import entropia

N_MIN = 5
ACCIONES = (0, 1, 2, "parar")


def cortes_por_lugar(items, fuerza, T):
    """Tercios (dos cortes) de la fuerza del asociado en cada lugar j = 0..T, con las listas de entrenamiento."""
    por_lugar = [[] for _ in range(T + 1)]
    for r in items.itertuples():
        pistas = (r.pista1, r.pista2, r.pista3)
        for c, lista in zip(pistas, listas_de_asociados(pistas, fuerza, T + 1)):
            for j, w in enumerate(lista):
                por_lugar[j].append(fuerza[c][w])
    return [np.quantile(v, [1 / 3, 2 / 3]) if v else np.array([np.inf, np.inf]) for v in por_lugar]


def nivel(f, j, cortes):
    if f <= 0 or j >= len(cortes):
        return 0
    return int(np.searchsorted(cortes[j], f, side="right"))


class ModeloRasgo:
    def __init__(self, items, fuerza, entrantes, T, cortes=None):
        self.T = T
        self.cortes = cortes if cortes is not None else cortes_por_lugar(items, fuerza, T)
        K, Q, B = [], [], []
        for r in items.itertuples():
            pistas, sol = (r.pista1, r.pista2, r.pista3), {r.solucion}
            k, q, b = [], [], []
            for c, lista in zip(pistas, listas_de_asociados(pistas, fuerza, T + 1)):
                pos = next((j for j, w in enumerate(lista[:T]) if prueba(w, pistas, fuerza, entrantes)), None)
                k.append(T + 1 if pos is None else pos + 1)
                q.append(0 if pos is None else int(lista[pos] in sol))
                b.append([nivel(fuerza[c][lista[j]] if j < len(lista) else 0.0, j, self.cortes) for j in range(T + 1)])
            K.append(k); Q.append(q); B.append(b)
        self._estimar(K, Q, B)

    def _estimar(self, K, Q, B):
        T = self.T
        self.k, self.q, self.b = np.array(K), np.array(Q), np.array(B)      # b: ítems x 3 x (T+1)
        self.h, self.p, self.pb = {}, {}, {}
        for n in estados(T):
            vivos = np.all(self.k > np.array(n), axis=1)
            for i in range(3):
                if sum(n) >= T:
                    continue
                j = n[i]
                acierta = vivos & (self.k[:, i] == j + 1)
                h0 = acierta.sum() / max(vivos.sum(), 1)
                p0 = self.q[acierta, i].mean() if acierta.any() else 0.0
                for bi in range(3):
                    celda = vivos & (self.b[:, i, j] == bi)
                    if celda.sum() >= N_MIN:
                        ac = celda & (self.k[:, i] == j + 1)
                        self.h[n, i, bi] = ac.sum() / celda.sum()
                        self.p[n, i, bi] = self.q[ac, i].mean() if ac.any() else p0
                    else:
                        self.h[n, i, bi], self.p[n, i, bi] = h0, p0
                sigue = vivos & (self.k[:, i] > j + 1)
                if j + 1 <= T and sigue.sum() > 0:
                    self.pb[n, i] = np.bincount(self.b[sigue, i, j + 1], minlength=3) / sigue.sum()
                else:
                    self.pb[n, i] = np.array([1.0, 0.0, 0.0])

    def niveles(self, entorno):
        """El b observable en el entorno (determinista): nivel del siguiente asociado de cada pista."""
        return tuple(nivel(entorno.fuerza_siguiente(i), entorno.n[i], self.cortes) for i in range(3))


def _con(b, i, v):
    return tuple(v if j == i else x for j, x in enumerate(b))


class BellmanRasgo:
    usa_entorno = True

    def __init__(self, modelo, T, c, horizonte=None):
        self.m, self.T, self.c, self.horizonte = modelo, T, c, horizonte
        self._V = lru_cache(maxsize=None)(self._valor)

    def q(self, n, b, a, k=None):
        k = (self.horizonte or self.T) if k is None else k
        if a == "parar":
            return 0.0
        if sum(n) >= self.T or k <= 0:
            return -np.inf
        h, p = self.m.h[n, a, b[a]], self.m.p[n, a, b[a]]
        n2 = tuple(x + (j == a) for j, x in enumerate(n))
        futuro = sum(pr * self._V(n2, _con(b, a, v), k - 1) for v, pr in enumerate(self.m.pb[n, a]) if pr > 0) if k > 1 else 0.0
        return -self.c + h * p + (1 - h) * futuro

    def _valor(self, n, b, k):
        if sum(n) >= self.T or k <= 0:
            return 0.0
        return max(self.q(n, b, a, k) for a in ACCIONES)

    def actuar(self, n, entorno):
        b = self.m.niveles(entorno)
        v = [self.q(n, b, a) for a in ACCIONES]
        mejor = max(v)
        return next(a for a, x in zip(ACCIONES, v) if x >= mejor - 1e-12)    # empates: menor índice, sondear antes que parar


class EFERasgo:
    """EFE-h1 (dp=False) o EFE-DP (dp=True) sobre el estado (n, b)."""
    usa_entorno = True

    def __init__(self, modelo, T, c, beta, dp=False, precision=1024.0, precision_plan=1.0, epistemico=True, rng=None):
        self.m, self.T, self.c, self.beta, self.dp = modelo, T, c, beta, dp
        self.precision, self.precision_plan, self.epistemico = precision, precision_plan, epistemico
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self._Gk = lru_cache(maxsize=None)(self._G_k)

    def G1(self, n, b, a):
        if a == "parar":
            return 0.0
        h, p = self.m.h[n, a, b[a]], self.m.p[n, a, b[a]]
        prob = np.array([h * p, h * (1 - p), 1 - h])
        R = np.array([1 - self.c, -self.c, -self.c])
        return -self.beta * float(prob @ R) - (entropia(prob) if self.epistemico else 0.0)

    def _G_k(self, n, b, a, k):
        if a != "parar" and sum(n) >= self.T:
            return np.inf
        g = self.G1(n, b, a)
        if a == "parar" or k <= 1 or not self.dp:
            return g
        n2 = tuple(x + (j == a) for j, x in enumerate(n))
        esperado = 0.0
        for v, pr in enumerate(self.m.pb[n, a]):
            if pr <= 0:
                continue
            gs = np.array([self._Gk(n2, _con(b, a, v), a2, k - 1) for a2 in ACCIONES])
            f = np.isfinite(gs)
            x = -self.precision_plan * (gs[f] - gs[f].min())
            qd = np.exp(x) / np.exp(x).sum()
            esperado += pr * float(qd @ gs[f])
        return g + (1 - self.m.h[n, a, b[a]]) * esperado

    def G(self, n, b, a):
        return self._Gk(n, b, a, self.T - sum(n) + 1)

    def actuar_determinista(self, n, b):
        g = [self.G(n, b, a) for a in ACCIONES]
        return ACCIONES[min(range(4), key=lambda j: (round(g[j], 12), j))]

    def actuar(self, n, entorno):
        b = self.m.niveles(entorno)
        g = np.array([self.G(n, b, a) for a in ACCIONES])
        x = -self.precision * (g - g[np.isfinite(g)].min())
        e = np.where(np.isfinite(g), np.exp(x), 0.0)
        return ACCIONES[int(self.rng.choice(4, p=e / e.sum()))]


def estados_rasgo(T):
    """Todos los (n, b) vivos (para comprobar la cordura beta -> infinito)."""
    return [(n, b) for n in estados(T) if sum(n) < T for b in product(range(3), repeat=3)]


class ModeloRasgoRuido(ModeloRasgo):
    """La misma creencia con recuperación RUIDOSA (pendiente; decidido contigo el 20/11).

    Con ruido, el agente observa la fuerza del asociado más fuerte que queda en la lista (`fuerza_siguiente`),
    pero lo que se recupera es el de mayor log(fuerza) + ruido. La creencia se estima simulando, en cada ítem
    de entrenamiento, `muestras` recuperaciones ruidosas por pista: en cada lugar j se guarda el nivel
    observado ANTES de sondear y si lo recuperado pasa la prueba (y si es la solución). Los tercios de cada
    lugar se calculan con esas mismas fuerzas observadas.
    """

    def __init__(self, items, fuerza, entrantes, T, ruido, rng, muestras=10):
        from .pomdp_busqueda import EntornoRAT
        self.T = T
        crudo = []                                     # (k, q, fuerzas observadas por lugar) por pista
        for r in items.itertuples():
            pistas, sol = (r.pista1, r.pista2, r.pista3), {r.solucion}
            for _ in range(muestras):
                ent = EntornoRAT(pistas, sol, fuerza, entrantes, T, rng, ruido)
                fila = []
                for i in range(3):
                    fs, pos, q = [], None, 0
                    for j in range(T + 1):
                        fs.append(ent.fuerza_siguiente(i))
                        if j < T:
                            w, t = ent.sondear(i)
                            if t == 1 and pos is None:
                                pos, q = j, int(w in sol)
                    fila.append((T + 1 if pos is None else pos + 1, q, fs))
                crudo.append(fila)
        por_lugar = [[fila[i][2][j] for fila in crudo for i in range(3) if fila[i][2][j] > 0] for j in range(T + 1)]
        self.cortes = [np.quantile(v, [1 / 3, 2 / 3]) if v else np.array([np.inf, np.inf]) for v in por_lugar]
        K = [[fila[i][0] for i in range(3)] for fila in crudo]
        Q = [[fila[i][1] for i in range(3)] for fila in crudo]
        B = [[[nivel(f, j, self.cortes) for j, f in enumerate(fila[i][2])] for i in range(3)] for fila in crudo]
        self._estimar(K, Q, B)
