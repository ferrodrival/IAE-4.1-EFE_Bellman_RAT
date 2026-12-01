"""runOne: una sola corrida para observar el método. NO reporta resultados (las cifras salen de ejecutar.py).

Una semilla, los 144 ítems de Bowden sin ruido y tres agentes (EFE-DP con β = 1, Bellman (T) y el aleatorio que nunca se
rinde). Imprime aciertos, sondeos, fracción que se rinde antes y alternancia entre pistas (ARC), y comprueba la cordura
teórica: con β → ∞ la EFE-DP elige en todos los estados la misma acción que Bellman (T).
Necesita SWOW y la tabla de Bowden en datos/ y los ítems generados (exp/exp0_datos/exp0_datos.ipynb); ver README.md.
Correr desde la raíz del repositorio:  python exp/runOne.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import rutas                                                          # noqa: E402
from src.leer_swow import leer_swow                                            # noqa: E402
from src.invertir_grafo import invertir_grafo                                  # noqa: E402
from src.pomdp_busqueda import estados                                         # noqa: E402
from src.agente_bellman import BellmanBusqueda                                 # noqa: E402
from src.agente_efe_dp import AgenteEFEDP                                      # noqa: E402
from src.correr_rat import crear_modelo, correr_semilla, AgenteAleatorio       # noqa: E402

T, C, SEMILLA = 10, 0.04, 2026          # presupuesto de sondeos, costo por sondeo y semilla de esta corrida
rutas.comprobar_rutas()
fuerza, _ = leer_swow(rutas.SWOW_EN_R123)
entrantes = invertir_grafo(fuerza)
v4 = pd.read_csv(rutas.DATOS / "items_en_v4.csv", keep_default_na=False)
modelo = crear_modelo(v4[v4.particion == "entrenamiento"], fuerza, entrantes, T, 0.0, None)   # la creencia, sin ruido
bowden = pd.read_csv(rutas.BOWDEN)
pistas = [(r.pista1.lower(), r.pista2.lower(), r.pista3.lower()) for r in bowden.itertuples()]
soluciones = [{s.strip().lower() for s in str(r.solucion).split("/")} for r in bowden.itertuples()]

# cordura: con β muy grande la EFE-DP debe elegir una acción óptima de Bellman (T) en los estados vivos
bellman = BellmanBusqueda(modelo, T, C)
efe_inf = AgenteEFEDP(modelo, T, C, 1e9)
vivos = [n for n in estados(T) if sum(n) < T]
iguales = np.mean([bellman.q(n, efe_inf.actuar_determinista(n)) >= max(bellman.q(n, a) for a in bellman.ACCIONES) - 1e-9
                   for n in vivos])
print(f"Cordura: con β → ∞, la EFE-DP elige como Bellman (T) en {100 * iguales:.0f} % de {len(vivos)} estados vivos")

agentes = {"EFE-DP b=1": AgenteEFEDP(modelo, T, C, 1), "Bellman (T)": bellman, "Aleatorio": AgenteAleatorio()}
ep = pd.DataFrame(correr_semilla(agentes, pistas, soluciones, fuerza, entrantes, T, C, 0.0,
                                 np.random.default_rng(SEMILLA), {"version": "sin ruido"}, 0))
print(ep.groupby("agente").agg(
    aciertos=("correcto", "sum"), sondeos=("sondeos", "mean"), se_rinde=("rinde_antes", "mean"), ARC=("ARC", "mean")).round(3))
