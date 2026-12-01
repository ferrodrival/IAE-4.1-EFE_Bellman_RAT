"""exp0, pares tópico–vehículo v2 para exp2 (19/11, decidido contigo: 1,000 de entrenamiento + 300 de prueba
por idioma; sin filtro gramatical, que queda como limitación).

- Se generan en SWOW **R1** (la memoria del agente en exp2) con `generar_pares` (k >= 3 asociados comunes
  hacia adelante, sin enlace directo T <-> V en R1) y además se exige que no haya enlace directo en R123.
- Partición sin palabras compartidas: primero 300 pares de prueba; luego 1,000 de entrenamiento entre los
  que no usan ninguna palabra (T ni V) de la prueba.
- Semillas: exp0 + 2 (inglés) y exp0 + 3 (español).
"""
import sys, json
from pathlib import Path
raiz = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(raiz))
import pandas as pd
from src import rutas
from src.leer_swow import leer_swow
from src.invertir_grafo import invertir_grafo
from src.generar_pares import generar_pares
from src.nlf import nlf

N_PRUEBA, N_ENTREN, N_CANDIDATOS = 300, 1000, 2600
base = json.loads((rutas.EXP / "semillas.json").read_text(encoding="utf-8"))["exp0"]
for idioma, r1, r123, cod, extra in (("en", rutas.SWOW_EN_R1, rutas.SWOW_EN_R123, "en", 2), ("es", rutas.SWOW_RP_R1, rutas.SWOW_RP_R123, "es", 3)):
    f1, _ = leer_swow(r1)
    f123, _ = leer_swow(r123)
    # 2,600 pares candidatos en R1 (≥ 3 asociados comunes y sin enlace directo T <-> V en R1)
    cand = generar_pares(f1, invertir_grafo(f1), N_CANDIDATOS, base + extra, k_min=3)
    # además, sin enlace directo en R123 (la red completa): si las personas los asocian directamente, no es metáfora
    sin_enlace = [(t not in f123.get(v, {})) and (v not in f123.get(t, {})) for t, v in zip(cand.topico, cand.vehiculo)]
    cand = cand[sin_enlace].reset_index(drop=True)
    prueba = cand.iloc[:N_PRUEBA].copy()                        # los primeros 300 son de prueba
    palabras = set(prueba.topico) | set(prueba.vehiculo)
    resto = cand.iloc[N_PRUEBA:]
    # entrenamiento: pares que no repiten ninguna palabra de la prueba (para que no haya fuga entre particiones)
    entren = resto[~resto.topico.isin(palabras) & ~resto.vehiculo.isin(palabras)].iloc[:N_ENTREN].copy()
    if len(entren) < N_ENTREN:
        raise RuntimeError(f"{idioma}: solo {len(entren)} pares de entrenamiento")
    prueba["particion"], entren["particion"] = "prueba", "entrenamiento"
    tabla = pd.concat([entren, prueba], ignore_index=True)
    tabla["nlf_topico"] = [nlf(w, cod) for w in tabla.topico]       # rareza de cada palabra (covariable de exp2)
    tabla["nlf_vehiculo"] = [nlf(w, cod) for w in tabla.vehiculo]
    tabla.to_csv(rutas.DATOS / f"pares_{idioma}_v2.csv", index=False)  # datos/pares_<idioma>_v2.csv (o IAE_DATOS)
    print(f"{idioma}: {len(cand)} candidatos sin enlace en R123 | {len(entren)} entrenamiento + {len(prueba)} prueba | "
          f"k_comunes mediana {tabla.k_comunes.median():.0f} | ejemplos: {list(zip(prueba.topico[:5], prueba.vehiculo[:5], prueba.puente_mejor[:5]))}")
