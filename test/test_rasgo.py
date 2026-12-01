"""Pruebas de la variante con rasgo observable (src/creencia_rasgo.py): cordura beta -> infinito."""
import numpy as np
from src.creencia_rasgo import ModeloRasgo, BellmanRasgo, EFERasgo, estados_rasgo, ACCIONES
from src.pomdp_busqueda import estados

T, C = 6, 0.04


def _modelo_falso(semilla=0):
    rng = np.random.default_rng(semilla)
    m = ModeloRasgo.__new__(ModeloRasgo)
    m.T, m.h, m.p, m.pb = T, {}, {}, {}
    for n in estados(T):
        if sum(n) >= T:
            continue
        for i in range(3):
            for b in range(3):
                m.h[n, i, b], m.p[n, i, b] = rng.uniform(0, 0.3), rng.uniform(0.3, 0.9)
            m.pb[n, i] = rng.dirichlet(np.ones(3))
    return m


def test_cordura_rasgo():
    for semilla in range(2):
        m = _modelo_falso(semilla)
        for hor, dp in ((1, False), (None, True)):
            bel = BellmanRasgo(m, T, C, horizonte=hor)
            efe = EFERasgo(m, T, C, beta=1e9, dp=dp)
            for n, b in estados_rasgo(T):
                v = {a: bel.q(n, b, a) for a in ACCIONES}
                assert v[efe.actuar_determinista(n, b)] >= max(v.values()) - 1e-9, (semilla, dp, n, b)


def test_rasgo_importa():
    m = _modelo_falso(3)
    bel = BellmanRasgo(m, T, C)
    elegidas = {bel.q((0, 0, 0), b, 0) for b in [(0, 0, 0), (2, 0, 0)]}
    assert len(elegidas) == 2              # el nivel del siguiente asociado cambia el valor de sondear
