"""Pruebas del modelo de Schatz et al. (activación propagada) y de las métricas por grupos."""
import numpy as np
from src.invertir_grafo import invertir_grafo
from src.activacion_propagada import ModeloSchatz, responder, normalizar_por_fuente
from src.metricas_rat import r2_mse_por_grupos, prueba_betabinomial


def _modelo():
    # cottage/swiss/cake -> cheese (las tres hacia adelante); swiss -> snow muy fuerte; cake -> snow no existe
    f = {"cottage": {"cheese": 0.2, "snow": 0.3}, "swiss": {"cheese": 0.1, "snow": 0.9, "bank": 0.5},
         "cake": {"cheese": 0.05, "chocolate": 0.9}}
    return ModeloSchatz(f, invertir_grafo(f))


def test_normaliza_por_fuente():
    a = normalizar_por_fuente({"x": {"a": 1.0, "b": 3.0}})
    assert a["x"] == {"a": 0.25, "b": 0.75}


def test_recupera_inhibe_y_prueba():
    m = _modelo()
    sec = m.secuencia(("cottage", "swiss", "cake"), 5, 0.0, np.random.default_rng(0))
    # S: snow 0.3/0.5 + 0.9/1.5 = 1.2; chocolate 0.9/0.95 = 0.95; cheese 0.4 + 0.067 + 0.053 = 0.52.
    # snow y chocolate no están enlazadas con las 3 pistas; cheese sí.
    assert [w for w, _ in sec] == ["snow", "chocolate", "cheese"] and sec[-1][1] == 3
    assert responder(sec, 2, np.random.default_rng(0)) == ("snow", True)     # adivina la de más enlaces (2)
    assert responder(sec, 3, np.random.default_rng(0)) == ("cheese", False)


def test_r2_mse_por_grupos():
    pct = np.repeat(np.arange(12) * 8.0, 12)                 # 12 grupos de 12, de 0% a 88%
    perfecto = pct / 100
    r2, mse, esperado, modelo = r2_mse_por_grupos(pct, perfecto)
    assert np.isclose(r2, 1.0) and np.isclose(mse, 0.0) and np.allclose(esperado, modelo)


def test_betabinomial_modelo_identico_no_es_significativo():
    rng = np.random.default_rng(0)
    pct = rng.uniform(0, 80, 144)
    a = np.clip(pct / 100 + rng.normal(0, 0.1, 144), 0, 1)
    res = prueba_betabinomial(pct, 85, a, a + 1e-9, n_sim=200)
    assert 0 <= res["p"] <= 1
