"""Pruebas de la tarea de metáforas (src/metaforas.py)."""
import numpy as np
from src.metaforas import (Novedad, Valor, EntornoMetafora, jugar_metafora, ModeloMetafora, BellmanMetafora,
                           EFEMetafora, AleatorioMetafora, estados_metafora, ACCIONES, grafo_r23)

B, C = 6, 0.04


def _modelo_falso(semilla=0):
    rng = np.random.default_rng(semilla)
    m = ModeloMetafora.__new__(ModeloMetafora)
    m.U, m.presupuesto, m.P = np.array([0.0, 0.3, 0.6, 0.9]), B, {}
    for n, v in estados_metafora(B):
        if sum(n) < B:
            for i in (0, 1):
                m.P[n, v, i] = rng.dirichlet([6, 1, 1, 1])
    return m


def test_cordura_beta_infinito():
    for semilla in range(3):
        m = _modelo_falso(semilla)
        for hor, dp in ((1, False), (None, True)):
            bel, efe = BellmanMetafora(m, B, C, horizonte=hor), EFEMetafora(m, B, C, 1e9, dp=dp)
            for n, v in estados_metafora(B):
                if sum(n) < B:
                    q = {a: bel.q(n, v, a) for a in ACCIONES}
                    assert q[efe.actuar_determinista(n, v)] >= max(q.values()) - 1e-9, (semilla, dp, n, v)


def test_entorno_juguete():
    f1 = {"love": {"fire": 0.5, "heart": 0.3, "warm": 0.2}, "war": {"fire": 0.4, "gun": 0.6},
          "fire": {"hot": 1.0}, "heart": {"love": 1.0}}
    nov = Novedad(f1)
    val = Valor(np.array([0.01, 0.1, 0.2]), np.array([0.0, 1.0, 2.0]), lam=0.0)
    ent = EntornoMetafora("love", "war", f1, nov, val, 4, np.random.default_rng(0))
    assert ent.sondear(1) == ("gun", 0)
    w, o = ent.sondear(0)
    assert w == "fire" and o >= 1 and ent.mejor == "fire"
    fin = jugar_metafora(AleatorioMetafora(np.random.default_rng(1)), EntornoMetafora("love", "war", f1, nov, val, 4, np.random.default_rng(0)))
    assert fin.sondeos == 4 and fin.mejor == "fire"
    assert np.isfinite(nov.psi("fire", "love")) and abs(nov.psi("fire", "love")) < 1e-12   # fire es la moda de love


def test_grafo_r23(tmp_path):
    r123, r1 = tmp_path / "r123.csv", tmp_path / "r1.csv"
    r123.write_text("cue\tresponse\tR123\tN\tR123.Strength\nA\tb\t3\t6\t0.5\nA\tc\t3\t6\t0.5\n", encoding="utf-8")
    r1.write_text("cue\tresponse\tR1\tN\tR1.Strength\nA\tb\t2\t2\t1.0\n", encoding="utf-8")
    f23 = grafo_r23(r123, r1)
    assert f23 == {"a": {"b": 0.25, "c": 0.75}}
