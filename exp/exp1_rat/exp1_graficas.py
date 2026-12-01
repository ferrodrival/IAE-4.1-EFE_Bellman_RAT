"""Regenera figs/exp1_acierto_sondeos.* desde las tablas guardadas, sin volver a simular.

Es el mismo código de la primera figura de exp1_rat.ipynb (celda [12/12]); solo cambia el título de cada
panel, que ya no dice "144 ítems" (23/11). Lee tables/exp1_resumen.csv (los 144 ítems de Bowden,
20 semillas) y las normas humanas de Bowden para las líneas de 7 y 15 s.

Correr (desde esta carpeta, con el entorno del proyecto):
  python exp1_graficas.py
"""
import sys
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP1 = Path(__file__).resolve().parent
raiz = next(p for p in [EXP1, *EXP1.parents] if (p / "src" / "rutas.py").exists())
sys.path.insert(0, str(raiz))
from src import rutas  # noqa: E402

desc = pd.read_csv(EXP1 / "tables" / "exp1_resumen.csv", dtype={"conjunto": str})   # un renglón por agente y versión
bowden = pd.read_csv(rutas.BOWDEN)                              # % de personas que resuelven cada ítem a 7 s y 15 s

fig, ejes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, version in zip(ejes, ("determinista", "ruido 0.5")):
    d = desc[(desc.version == version) & (desc.conjunto == "144")]   # los 144 ítems (no solo los 101 cubiertos)
    for _, r in d.iterrows():                                      # un punto por agente: (sondeos, acierto)
        color = "#4a7ab0" if r.agente.startswith("EFE-DP") else "#7bb07a" if r.agente.startswith("EFE-h1") else "#d9822b" if r.agente.startswith("Ancla") else "#8a6fb0" if r.agente.startswith("Q") else "#555555"
        ax.scatter(r.sondeos, r.acierto, color=color, s=18)
        ax.annotate(r.agente.replace("EFE-", "").replace("Bellman (T)", "Bellman"), (r.sondeos, r.acierto), fontsize=5)
    # líneas de referencia: acierto medio de las personas a 15 s y a 7 s (Bowden y Jung-Beeman, 2003)
    ax.axhline(bowden.pct_15s.mean() / 100, ls="--", color="#999999", lw=0.8); ax.text(0.2, bowden.pct_15s.mean() / 100 + 0.005, "personas, 15 s", fontsize=6)
    ax.axhline(bowden.pct_7s.mean() / 100, ls=":", color="#999999", lw=0.8); ax.text(0.2, bowden.pct_7s.mean() / 100 + 0.005, "personas, 7 s", fontsize=6)
    ax.set_title(version, fontsize=9); ax.set_xlabel("sondeos promedio")
ejes[0].set_ylabel("acierto")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(EXP1 / "figs" / f"exp1_acierto_sondeos.{ext}", dpi=200)
plt.close(fig)
print(f"Listo: figs/exp1_acierto_sondeos.* ({len(desc[desc.conjunto == '144'])} filas de los 144 ítems)")
