"""B2, pendiente de DESIGN.md (17): ¿qué variante de Q-learning produjo los datos guardados de Sajid et al.?

Búsqueda acotada (40 ensayos por variante) sobre lo que su código deja abierto o su artículo sugiere:
- tope de pasos por episodio: 100 (su código) o 15 (el horizonte que el artículo da a la inferencia activa);
- programa de epsilon: fijo (0.01, 0.05, 0.1) o que decae desde 1.0 o desde 0.1, con tasa 0.001, 0.005 o 0.01;
- alfa: 0.5 (su código) o 0.1.
Se compara cada variante con sus cuatro series guardadas por las medias por tramo (RMSE).
Uso (desde Código/):  python exp/expB_benchmarks/b2_busqueda.py
"""
import sys
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd

CODIGO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODIGO))
from src.agente_qlearning import QLearningTabular
from src.frozenlake_sajid import correr_sajid, EPISODIOS_MAPA_UNO_NO_ESTACIONARIO

R = CODIGO / "referencias" / "dai" / "src" / "results"
SERIES = {("estacionario", "Q 0.1"): np.load(R / "deterministic" / "ql_tr_det_online_no.npy").mean(1),
          ("estacionario", "Q decae"): np.load(R / "deterministic" / "ql_tr_det_online.npy").mean(1),
          ("no estacionario", "Q 0.1"): np.load(R / "stochastic" / "ql_tr_online_no.npy").mean(1),
          ("no estacionario", "Q decae"): np.load(R / "stochastic" / "ql_tr_online.npy").mean(1)}
TRAMOS = {"estacionario": [(0, 25), (25, 50), (50, 100), (100, 200), (200, 300), (300, 400), (400, 500)],
          "no estacionario": [(0, 20), (20, 120), (120, 140), (140, 250), (250, 450), (450, 500)]}
tramos = lambda m, amb: np.array([m[a:b].mean() for a, b in TRAMOS[amb]])


def programa(tipo, eps, tasa):
    if tipo == "fijo":
        return eps, (lambda e, e0: e0)
    return eps, (lambda e, e0: e0 if e == 0 else 0.01 + (e0 - 0.01) * np.exp(-tasa * (e - 1)))


variantes = [("fijo", eps, None) for eps in (0.01, 0.05, 0.1)] + \
            [("decae", eps, tasa) for eps, tasa in product((1.0, 0.1), (0.001, 0.005, 0.01))]
filas = []
for (tipo, eps, tasa), pasos, alfa in product(variantes, (100, 15), (0.5, 0.1)):
    e0, f = programa(tipo, eps, tasa)
    for amb, mapa_uno in (("estacionario", frozenset()), ("no estacionario", EPISODIOS_MAPA_UNO_NO_ESTACIONARIO)):
        x = correr_sajid(lambda: QLearningTabular(9, 4, epsilon=e0, alfa=alfa, gamma_d=0.99, desempate="azar"),
                         40, 500, pasos, mapa_uno, f, semilla=99).mean(1)
        for (amb2, serie), y in SERIES.items():
            if amb2 == amb:
                filas.append(dict(serie=f"{amb}, {serie}", variante=f"{tipo} desde {eps}" + (f", tasa {tasa}" if tasa else ""),
                                  max_pasos=pasos, alfa=alfa, media=round(x.mean(), 2), suya=round(y.mean(), 2),
                                  rmse_tramos=round(float(np.sqrt(np.mean((tramos(x, amb) - tramos(y, amb)) ** 2))), 2)))
tabla = pd.DataFrame(filas).sort_values(["serie", "rmse_tramos"])
tabla.to_csv(CODIGO / "exp" / "expB_benchmarks" / "tables" / "b2_busqueda.csv", index=False)
for serie, g in tabla.groupby("serie"):
    print(f"\n== {serie} (su media {g.suya.iloc[0]}): las 3 variantes más parecidas por tramos")
    print(g.head(3).drop(columns=["serie", "suya"]).to_string(index=False))

# --- Fase 2 (confirmación con 200 ensayos, como ellos): la variante que explica sus series ---
# Hallazgo de la fase 1: el tope de 15 pasos gana siempre. Para "Q 0.1": epsilon decae desde 0.1
# (no desde 1) con tasa 0.001. Para "Q decae" se afina la tasa (desde 1.0).
confirmar = [("Q 0.1", 0.1, 0.001)] + [("Q decae", 1.0, t) for t in (0.002, 0.003, 0.004, 0.005, 0.006)]
filas = []
for serie, e0, tasa in confirmar:
    _, f = programa("decae", e0, tasa)
    for amb, mapa_uno in (("estacionario", frozenset()), ("no estacionario", EPISODIOS_MAPA_UNO_NO_ESTACIONARIO)):
        x = correr_sajid(lambda: QLearningTabular(9, 4, epsilon=e0, alfa=0.5, gamma_d=0.99, desempate="azar"),
                         200, 500, 15, mapa_uno, f, semilla=5).mean(1)
        y = SERIES[(amb, serie)]
        filas.append(dict(serie=f"{amb}, {serie}", variante=f"decae desde {e0}, tasa {tasa}, 15 pasos",
                          media=round(x.mean(), 2), suya=round(y.mean(), 2),
                          tramos_nuestros=np.round(tramos(x, amb), 1).tolist(), tramos_suyos=np.round(tramos(y, amb), 1).tolist(),
                          rmse_tramos=round(float(np.sqrt(np.mean((tramos(x, amb) - tramos(y, amb)) ** 2))), 2)))
conf = pd.DataFrame(filas)
conf.to_csv(CODIGO / "exp" / "expB_benchmarks" / "tables" / "b2_busqueda_confirmacion.csv", index=False)
print("\n== Confirmación (200 ensayos)")
print(conf.drop(columns=["tramos_nuestros", "tramos_suyos"]).to_string(index=False))
