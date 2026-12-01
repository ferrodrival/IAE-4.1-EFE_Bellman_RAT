"""Pruebas de los agentes de B1: Q-learning tabular y DPEFE.

Las de igualdad con Paul et al. necesitan el repositorio clonado en referencias/dpefe_2023;
si no está, se saltan (no fallan).
"""
import sys
import numpy as np
import pytest

from src import rutas
from src.agente_qlearning import QLearningTabular
from src.agente_dpefe import AgenteDPEFE, softmax
from src.correr_b1 import correr_ql, correr_dpefe

REPO = rutas.REF_DPEFE
hay_repo = pytest.mark.skipif(not REPO.exists(), reason="falta referencias/dpefe_2023")


def _entorno():
    sys.path[:0] = [str(REPO), str(REPO / "main")]
    from environments.grid_environment import grid_environment as Env
    return Env(path=str(REPO / "main" / "environments" / "grid10.txt"), end_state=37)


def test_qlearning_regla():
    """Una actualización a mano: Q = 0 + 0.5 * (1 + 1 * 0 - 0) = 0.5."""
    ag = QLearningTabular(2, 2, alfa=0.5, gamma_d=1.0)
    ag.aprender(0, 1, 1, 1.0)
    assert ag.Q[0, 1] == 0.5 and ag.Q.sum() == 0.5


def test_dpefe_planifica_hacia_la_meta():
    """Cadena de 3 estados 0-1-2 con B conocida: desde 0, la acción 'derecha' debe ganar."""
    np.random.seed(0)
    ag = AgenteDPEFE(3, 2, horizonte=4, C_crudo=np.array([0.0, 0.0, 100.0]))
    B = np.zeros((3, 3, 2))
    for s in range(3):
        B[max(s - 1, 0), s, 0] = 1.0   # acción 0: izquierda
        B[min(s + 1, 2), s, 1] = 1.0   # acción 1: derecha
    ag.B = B
    ag.planificar()
    assert ag.G.shape == (3, 2, 3)
    assert np.allclose(ag.q.sum(axis=1), 1.0)          # cada q[k, :, s] es una distribución
    assert ag.G[0, 1, 0] < ag.G[0, 0, 0]               # derecha tiene menor EFE que izquierda


def test_softmax_estable():
    p = softmax(np.array([1000.0, 0.0]))
    assert np.isclose(p.sum(), 1.0) and p[0] > 0.999


@hay_repo
def test_qlearning_identico_a_paul():
    env = _entorno()
    ref = np.load(REPO / "main" / "1_det_grid_100states" / "data_ql.npy")
    q = correr_ql(lambda: QLearningTabular(env.numS, env.numA), env, 3, 50)
    assert np.array_equal(q, ref[:3])


@hay_repo
def test_dpefe_identica_a_paul_primeros_episodios():
    env = _entorno()
    ref = np.load(REPO / "main" / "1_det_grid_100states" / "data_dpefe.npy")
    C = np.zeros(env.numS); C[37] = 100
    d = correr_dpefe(lambda: AgenteDPEFE(env.numS, env.numA, 80, C), env, 1, 5, semilla=10)
    assert np.allclose(d[0], ref[0, :5])


def test_frozenlake_sajid():
    """Mapa 'dos': abajo, abajo, derecha llega a G (estado 7, +100); derecha, derecha, abajo cae en H (5)."""
    from src.frozenlake_sajid import FrozenLake3x3, mapa_del_episodio, EPISODIOS_MAPA_UNO_NO_ESTACIONARIO
    env = FrozenLake3x3("dos"); env.reset()
    assert env.step(1)[:2] == (3, 0.0) and env.step(1)[:2] == (6, 0.0) and env.step(2) == (7, 100.0, True)
    env.reset(); env.step(2); env.step(2)
    assert env.step(1) == (5, 0.0, True)
    # la meta cambia de lugar en los episodios 21, 121, 141, 251 y 451 (contando desde 1)
    cambios = [e + 1 for e in range(1, 500) if mapa_del_episodio(e, EPISODIOS_MAPA_UNO_NO_ESTACIONARIO)
               != mapa_del_episodio(e - 1, EPISODIOS_MAPA_UNO_NO_ESTACIONARIO)]
    assert cambios == [21, 121, 141, 251, 451]


def test_desempate_al_azar():
    np.random.seed(0)
    ag = QLearningTabular(1, 4, epsilon=0.0, desempate="azar")
    assert len({ag.elegir(0) for _ in range(50)}) == 4      # con Q en ceros elige cualquiera
    ag2 = QLearningTabular(1, 4, epsilon=0.0)
    assert {ag2.elegir(0) for _ in range(50)} == {0}         # el de Paul elige siempre la primera
