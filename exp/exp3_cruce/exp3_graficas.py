"""Regenera figs/exp3_cruce.* y figs/exp3_cruce_es.* desde las tablas guardadas, sin volver a simular.

Grafica lo mismo que la celda [6/6] de exp3_cruce.ipynb y exp3_cruce_es.ipynb (acierto en el RAT contra
novedad, un punto por individuo, color = log2 beta), con una maquetación sin texto encimado (23/11):
títulos solo en la fila de arriba, lambda en la columna izquierda, etiquetas de eje compartidas y
"sin ruido" en lugar de "determinista", como en el artículo.

  figs/exp3_cruce.*     <- tables/exp3_individuos.csv     (inglés, 220 individuos por familia y condición)
  figs/exp3_cruce_es.*  <- tables/exp3_individuos_es.csv  (español, acierto en los ítems generados)

Correr (desde esta carpeta, con el entorno del proyecto):
  python exp3_graficas.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # raíz del repositorio (Código/)
from src import paleta  # noqa: E402  (paleta pastel, copia de la del skill ci-diagramas)

EXP3 = Path(__file__).resolve().parent
paleta.aplicar(tamano=7)
LAMBDAS = (0.0, 0.25)
COLUMNAS = [("EFE-DP", "determinista"), ("EFE-h1", "determinista"), ("EFE-DP", "ruido 0.5"), ("EFE-h1", "ruido 0.5")]
NOMBRE_VERSION = {"determinista": "sin ruido", "ruido 0.5": "ruido 0.5"}

for archivo, salida, eje_x in (("exp3_individuos.csv", "exp3_cruce", "acierto en el RAT"),
                               ("exp3_individuos_es.csv", "exp3_cruce_es", "acierto en el RAT (ítems generados)")):
    ind = pd.read_csv(EXP3 / "tables" / archivo)
    fig, ejes = plt.subplots(2, 4, figsize=(7.0, 3.4), sharex="col", constrained_layout=True)
    for i, lam in enumerate(LAMBDAS):
        for j, (fam, version) in enumerate(COLUMNAS):
            ax = ejes[i, j]
            g = ind[(ind.familia == fam) & (ind.version == version)]   # los 220 individuos (11 β × 20 experiencias)
            # x = acierto del individuo en el RAT; y = novedad media de sus puentes; color = log2 β (β = ∞ se pinta como 6)
            sc = ax.scatter(g.acierto, g[f"psi_l{lam:g}"], c=np.log2(np.where(np.isinf(g.beta), 64, g.beta)),
                            cmap="viridis", vmin=0, vmax=6, s=4, lw=0)
            ax.tick_params(labelsize=5.5, length=2)
            if i == 0:
                ax.set_title(f"{fam}, {NOMBRE_VERSION[version]}", fontsize=7)
            if j == 0:
                ax.set_ylabel(f"$\\lambda={lam:g}$\nnovedad $\\Psi_m$", fontsize=7)
    fig.supxlabel(eje_x, fontsize=7)
    barra = fig.colorbar(sc, ax=ejes, shrink=0.85, pad=0.01)
    barra.set_label("$\\log_2\\beta$ (6 = $\\infty$)", fontsize=7)
    barra.ax.tick_params(labelsize=5.5)
    paleta.guardar(fig, str(EXP3 / "figs" / salida))
    plt.close(fig)
    print("Listo:", salida, f"({len(ind)} filas)")
