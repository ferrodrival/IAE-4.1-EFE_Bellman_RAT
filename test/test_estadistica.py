"""Pruebas de src/estadistica.py y de la atribución de pista del ancla."""
import numpy as np
from src.estadistica import wilcoxon_pareado, holm, a12_pareado, friedman_nemenyi, spearman_ic
from src.activacion_propagada import ModeloSchatz, pista_principal
from src.invertir_grafo import invertir_grafo


def test_holm_y_wilcoxon():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert wilcoxon_pareado([1, 2, 3], [1, 2, 3]) == (np.nan, 1.0) or wilcoxon_pareado([1, 2, 3], [1, 2, 3])[1] == 1.0
    assert wilcoxon_pareado(np.arange(20) + 1.0, np.zeros(20))[1] < 0.001


def test_a12_y_friedman():
    assert a12_pareado([1, 1, 0, 0], [0, 1, 0, 1]) == 0.5
    assert a12_pareado([1, 1, 1], [0, 0, 0]) == 1.0
    rng = np.random.default_rng(0)
    M = np.column_stack([rng.random(50) + 1, rng.random(50), rng.random(50) - 1])
    chi2, p, rangos, cd = friedman_nemenyi(M)
    assert p < 1e-6 and np.allclose(rangos, [1, 2, 3]) and abs(cd - 2.343 * np.sqrt(12 / 300)) < 1e-12


def test_spearman_ic():
    x = np.arange(30.0)
    rho, lo, hi = spearman_ic(x, x ** 2, n_boot=200)
    assert rho == 1.0 and lo <= 1.0 <= hi + 1e-12


def test_pista_principal():
    f = {"a": {"x": 0.9, "y": 0.1}, "b": {"x": 0.2, "y": 0.8}, "c": {"x": 0.5, "z": 0.5}}   # normalizadas por fuente: c -> x vale 0.5
    m = ModeloSchatz(f, invertir_grafo(f))
    assert pista_principal(m, "x", ("a", "b", "c")) == 0 and pista_principal(m, "y", ("a", "b", "c")) == 1


def test_correr_rat_juguete():
    import pandas as pd
    from src.correr_rat import agentes_fijos, correr_semilla, crear_modelo, correr_ancla, AgenteAleatorio
    f = {"cottage": {"cheese": 0.2, "snow": 0.3}, "swiss": {"cheese": 0.1, "snow": 0.9, "bank": 0.5},
         "cake": {"cheese": 0.05, "chocolate": 0.9}}
    e = invertir_grafo(f)
    entren = pd.DataFrame([dict(pista1="cottage", pista2="swiss", pista3="cake", solucion="cheese")] * 5)
    rng = np.random.default_rng(0)
    m = crear_modelo(entren, f, e, 10, 0.0, rng)
    ag = agentes_fijos(m, 10, 0.04)
    filas = correr_semilla(ag, [("cottage", "swiss", "cake")], [{"cheese"}], f, e, 10, 0.04, 0.0, rng, {"v": "x"}, 0)
    assert len(filas) == len(ag) and all(r["correcto"] in (0.0, 1.0) for r in filas)
    al = [r for r in filas if r["agente"] == "Aleatorio"][0]
    assert al["rinde_antes"] == 0.0 and al["sondeos"] >= 2
    anc = correr_ancla(ModeloSchatz(f, e), [("cottage", "swiss", "cake")], [{"cheese"}], 0.0, 3, rng, {"v": "x"}, 0, 0.04)
    assert anc[0]["correcto"] == 1.0 and anc[0]["encontro"] == 1.0
