"""B2, pendiente (decidido contigo el 20/11): buscar el programa de epsilon de sus series "Q decae".

Su código (`ql.py`) usa epsilon = min + (max − min) · exp(−tasa · episodio), actualizado al final de cada episodio.
La búsqueda anterior (`b2_busqueda.py`) solo probó max ∈ {1.0, 0.1} y min = 0.01; con 15 pasos, la tasa 0.003
explicaba el estacionario (RMSE 3.53) y el no estacionario prefería 0.006. Aquí se amplía:
- max ∈ {1.0, 0.5, 0.3, 0.2}; min ∈ {0.0, 0.01, 0.05}; tasa ∈ {0.002, 0.003, 0.004, 0.006, 0.008, 0.01, 0.015, 0.02};
- tope de 15 pasos (ganó siempre en la búsqueda anterior) y 100 (su código); alfa 0.5, gamma 0.99 (su código).
Fase 1: 40 ensayos por variante; criterio = RMSE por tramos sumado en los dos ambientes (una MISMA variante debe
explicar las dos series). Fase 2: las 5 mejores con 200 ensayos, como ellos.
Uso (desde Código/):  python exp/expB_benchmarks/b2_busqueda_eps.py
"""
import sys, time
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd

CODIGO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODIGO))
from src.agente_qlearning import QLearningTabular
from src.frozenlake_sajid import correr_sajid, EPISODIOS_MAPA_UNO_NO_ESTACIONARIO

R = CODIGO / "referencias" / "dai" / "src" / "results"
SERIES = {"estacionario": np.load(R / "deterministic" / "ql_tr_det_online.npy").mean(1),
          "no estacionario": np.load(R / "stochastic" / "ql_tr_online.npy").mean(1)}
MAPA = {"estacionario": frozenset(), "no estacionario": EPISODIOS_MAPA_UNO_NO_ESTACIONARIO}
TRAMOS = {"estacionario": [(0, 25), (25, 50), (50, 100), (100, 200), (200, 300), (300, 400), (400, 500)],
          "no estacionario": [(0, 20), (20, 120), (120, 140), (140, 250), (250, 450), (450, 500)]}
tramos = lambda m, amb: np.array([m[a:b].mean() for a, b in TRAMOS[amb]])


def correr(maxe, mine, tasa, pasos, amb, ensayos, semilla):
    f = lambda e, e0: maxe if e == 0 else mine + (maxe - mine) * np.exp(-tasa * (e - 1))
    return correr_sajid(lambda: QLearningTabular(9, 4, epsilon=maxe, alfa=0.5, gamma_d=0.99, desempate="azar"),
                        ensayos, 500, pasos, MAPA[amb], f, semilla=semilla).mean(1)


def medir(x, amb):
    y = SERIES[amb]
    return dict(media=x.mean(), suya=y.mean(), rmse=float(np.sqrt(np.mean((tramos(x, amb) - tramos(y, amb)) ** 2))))


t0 = time.time()
filas = []
for maxe, mine, tasa, pasos in product((1.0, 0.5, 0.3, 0.2), (0.0, 0.01, 0.05), (0.002, 0.003, 0.004, 0.006, 0.008, 0.01, 0.015, 0.02), (15, 100)):
    fila = dict(max=maxe, min=mine, tasa=tasa, pasos=pasos)
    for amb in SERIES:
        m = medir(correr(maxe, mine, tasa, pasos, amb, 40, 99), amb)
        fila.update({f"media_{amb}": round(m["media"], 2), f"rmse_{amb}": round(m["rmse"], 2)})
    fila["rmse_suma"] = fila["rmse_estacionario"] + fila["rmse_no estacionario"]
    filas.append(fila)
tabla = pd.DataFrame(filas).sort_values("rmse_suma")
tabla.to_csv(CODIGO / "exp" / "expB_benchmarks" / "tables" / "b2_busqueda_eps.csv", index=False)
print(f"Fase 1 ({len(tabla)} variantes, {(time.time() - t0) / 60:.1f} min). Sus medias: "
      f"{SERIES['estacionario'].mean():.2f} (estacionario) y {SERIES['no estacionario'].mean():.2f} (no estacionario)")
print("Las 10 mejores por RMSE sumado:"); print(tabla.head(10).to_string(index=False))
print("La mejor para cada ambiente por separado:")
for amb in SERIES:
    print(tabla.sort_values(f"rmse_{amb}").head(3).to_string(index=False))

filas = []
for r in tabla.head(5).itertuples():
    fila = dict(max=r.max, min=r.min, tasa=r.tasa, pasos=r.pasos)
    for amb in SERIES:
        x = correr(r.max, r.min, r.tasa, r.pasos, amb, 200, 5)
        m = medir(x, amb)
        fila.update({f"media_{amb}": round(m["media"], 2), f"rmse_{amb}": round(m["rmse"], 2),
                     f"tramos_{amb}": np.round(tramos(x, amb), 1).tolist(), f"suyos_{amb}": np.round(tramos(SERIES[amb], amb), 1).tolist()})
    filas.append(fila)
conf = pd.DataFrame(filas)
conf.to_csv(CODIGO / "exp" / "expB_benchmarks" / "tables" / "b2_busqueda_eps_confirmacion.csv", index=False)
print("\nFase 2 (200 ensayos):")
print(conf.to_string(index=False))
print(f"Listo en {(time.time() - t0) / 60:.1f} min.")
