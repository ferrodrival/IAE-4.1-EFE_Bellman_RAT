"""Pruebas del núcleo: el POMDP de búsqueda, Bellman y EFE-h1 (incluida la prueba de cordura beta -> inf)."""
import numpy as np
from src.invertir_grafo import invertir_grafo
from src.pomdp_busqueda import (estados, ModeloCreencia, EntornoRAT, jugar, listas_de_asociados,
                                primer_acierto_por_lista)
from src.agente_bellman import BellmanBusqueda
from src.agente_efe import AgenteEFE

T, C = 10, 0.01


def _modelo_sintetico(semilla=0, N=500):
    rng = np.random.default_rng(semilla)
    k = rng.integers(1, T + 2, size=(N, 3))            # lugar del primer acierto en cada lista (T+1 = ninguno)
    q = (rng.random((N, 3)) < 0.8).astype(int)         # 80% de los aciertos son la solución
    return ModeloCreencia(k, q, T)


def test_estados_y_creencia():
    assert len(estados(T)) == 286                      # n1 + n2 + n3 <= 10
    m = _modelo_sintetico()
    assert m.S[(0, 0, 0)] == 1.0
    for n in estados(T):
        for i in range(3):
            assert 0 <= m.h[n, i] <= 1 and 0 <= m.p[n, i] <= 1


def test_bellman_costo_enorme_se_rinde():
    m = _modelo_sintetico()
    assert BellmanBusqueda(m, T, c=10.0).actuar((0, 0, 0)) == "parar"


def test_bellman_completo_vale_al_menos_el_miope():
    m = _modelo_sintetico()
    b, b1 = BellmanBusqueda(m, T, C), BellmanBusqueda(m, T, C, horizonte=1)
    for n in estados(T):
        assert max(b.q(n, a) for a in b.ACCIONES) >= max(b1.q(n, a) for a in b1.ACCIONES) - 1e-12


def test_cordura_beta_infinito_efe_coincide_con_bellman_miope():
    """H.1 / M2: con beta -> inf, EFE-h1 elige siempre una acción óptima del Bellman miope.
    Si Bellman tiene empates, cualquier acción empatada cuenta (Da Costa et al.: la EFE desempata
    hacia la de mayor entropía)."""
    for semilla in range(3):
        m = _modelo_sintetico(semilla)
        b1 = BellmanBusqueda(m, T, C, horizonte=1)
        efe = AgenteEFE(m, T, C, beta=1e9)
        for n in estados(T):
            if sum(n) >= T:
                continue
            valores = {a: b1.q(n, a) for a in b1.ACCIONES}
            mejor = max(valores.values())
            assert valores[efe.actuar_determinista(n)] >= mejor - 1e-9, (semilla, n)


def test_beta_bajo_explora_mas():
    """Con beta pequeño pesa la ganancia de información: no se rinde en el estado inicial."""
    m = _modelo_sintetico()
    assert AgenteEFE(m, T, c=0.5, beta=0.01).actuar_determinista((0, 0, 0)) != "parar"
    assert AgenteEFE(m, T, c=0.5, beta=1e6).actuar_determinista((0, 0, 0)) == "parar"


def test_entorno_juguete():
    f = {"cottage": {"cheese": 0.2, "snow": 0.3}, "swiss": {"cheese": 0.1, "snow": 0.9, "bank": 0.5},
         "cake": {"cheese": 0.05, "chocolate": 0.9}}
    e = invertir_grafo(f)
    pistas, sol = ("cottage", "swiss", "cake"), {"cheese"}
    assert listas_de_asociados(pistas, f) == [["snow", "cheese"], ["snow", "bank", "cheese"], ["chocolate", "cheese"]]
    assert primer_acierto_por_lista(pistas, sol, f, e, T) == ([2, 3, 2], [1, 1, 1])
    ent = EntornoRAT(pistas, sol, f, e, T, np.random.default_rng(0))
    assert ent.sondear(1) == ("snow", 0) and ent.sondear(0) == ("snow", 0) and ent.sondear(0) == ("cheese", 1)
    assert ent.correcto and ent.sondeos == 3

    class SiempreLaCero:
        def actuar(self, n):
            return 0
    fin = jugar(SiempreLaCero(), EntornoRAT(pistas, sol, f, e, T, np.random.default_rng(0)))
    assert fin.correcto and fin.secuencia == [0, 0]


def test_cordura_beta_infinito_efe_dp_coincide_con_bellman_T():
    from src.agente_efe_dp import AgenteEFEDP
    m = _modelo_sintetico(1)
    b = BellmanBusqueda(m, T, C)
    efe = AgenteEFEDP(m, T, C, beta=1e9)
    for n in estados(T):
        if sum(n) < T:
            v = {a: b.q(n, a) for a in b.ACCIONES}
            assert v[efe.actuar_determinista(n)] >= max(v.values()) - 1e-9, n


def test_arc_y_smith():
    from src.metricas_estrategia import arc, smith
    assert arc([0, 0, 0, 1, 1, 1, 2, 2, 2]) == 1.0                    # agrupamiento perfecto
    assert arc([0, 1, 2, 0, 1, 2, 0, 1, 2]) < 0                       # alterna
    obs, azar = smith([0, 0, 1, 1])
    assert obs == 2 / 3 and abs(azar - 4 / 12) < 1e-12


def test_ruido_y_qlearning_lineal_corren():
    from src.agente_qlearning_lineal import QLearningLineal
    f = {"cottage": {"cheese": 0.2, "snow": 0.3}, "swiss": {"cheese": 0.1, "snow": 0.9, "bank": 0.5},
         "cake": {"cheese": 0.05, "chocolate": 0.9}}
    e = invertir_grafo(f)
    rng = np.random.default_rng(0)
    ent = EntornoRAT(("cottage", "swiss", "cake"), {"cheese"}, f, e, T, rng, ruido=0.5)
    vistas = {ent.sondear(2)[0], ent.sondear(2)[0]}
    assert vistas == {"chocolate", "cheese"}                          # con ruido, sin repetir
    ag = QLearningLineal(T, C, alfa=0.1, epsilon=0.5, rng=rng)
    for _ in range(20):
        ag.episodio_de_entrenamiento(EntornoRAT(("cottage", "swiss", "cake"), {"cheese"}, f, e, T, rng))
    assert np.isfinite(ag.w).all()
