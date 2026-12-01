"""Regenera las figuras de exp2 desde las tablas guardadas, sin volver a simular.

Es el mismo código de graficación de los notebooks (exp2_metaforas.ipynb, celda [7/9], y
exp2_exploratorio.ipynb, celda [5/5]); solo cambia la etiqueta del eje de la adecuación, que ya no
dice "R2+R3" (23/11): el artículo la llama "parte oculta de la red".

  figs/exp2_curva.*            <- tables/exp2_resumen.csv              (20 semillas, 300 pares por idioma)
  figs/exp2_E4_curva_lambda.*  <- tables/exp2_exploratorio_resumen.csv (20 semillas, 300 pares por idioma)

Correr (desde esta carpeta, con el entorno del proyecto):
  python exp2_graficas.py
"""
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP2 = Path(__file__).resolve().parent
ETIQUETA_ADECUACION = "adecuación media (parte oculta de la red)"

# ---------------- exp2_curva (copia de exp2_metaforas.ipynb, celda [7/9]) ----------------
res = pd.read_csv(EXP2 / "tables" / "exp2_resumen.csv")    # un renglón por idioma, versión y agente (media de 20 semillas)
fig, ejes = plt.subplots(2, 2, figsize=(11, 7))             # paneles: (inglés, español) × (sin ruido, ruido 0.5)
for ax, ((idioma, version), g) in zip(ejes.ravel(), res.groupby(["idioma", "version"])):
    for fam, color in (("EFE-h1", "#7bb07a"), ("EFE-DP", "#4a7ab0"), ("Bellman (T)", "#555555"), ("Q-learning", "#8a6fb0")):
        # una curva por familia: cada punto es un β (EFE) o un λ (Bellman, Q-learning); x = novedad, y = adecuación
        h = g[g.agente.str.startswith(fam) & ~g.agente.str.contains("sin IG")]
        ax.plot(h.psi, h.a23, "o-", color=color, ms=3, lw=0.8, label=fam.replace(" (T)", ""))
        for _, r in h.iterrows():
            ax.annotate(r.agente.split(" ")[-1], (r.psi, r.a23), fontsize=5, color=color)
    for nombre_ag, color in (("Aleatorio", "#d9822b"), ("Ancla", "#c04040"), ("EFE-h1 b=1 sin IG", "#999999")):
        r = g[g.agente == nombre_ag]                         # las referencias, un solo punto cada una
        ax.scatter(r.psi, r.a23, color=color, s=18, label=nombre_ag)
    ax.set_title(f"{idioma}, {version}", fontsize=9); ax.set_xlabel("novedad (Psi_m medio)"); ax.set_ylabel(ETIQUETA_ADECUACION)
ejes[0, 0].legend(fontsize=6)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(EXP2 / "figs" / f"exp2_curva.{ext}", dpi=200)
plt.close(fig)

# ---------------- exp2_E4_curva_lambda (copia de exp2_exploratorio.ipynb, celda [5/5]) ----------------
res = pd.read_csv(EXP2 / "tables" / "exp2_exploratorio_resumen.csv")
fig, ejes = plt.subplots(2, 2, figsize=(11, 7))
colores = {0.0: "#4a7ab0", 0.25: "#7bb07a", 0.5: "#d9822b", 1.0: "#c04040"}   # un color por λ
for ax, ((idioma, version), g) in zip(ejes.ravel(), res.groupby(["idioma", "version"])):
    for lam, color in colores.items():
        # E4: con λ fijo, la curva recorre los β de EFE-DP (ordenados); el cuadro es Bellman con el mismo λ
        h = g[(g.familia == "EFE-DP") & (g.lam == lam)].sort_values("beta")
        ax.plot(h.psi, h.a23, "o-", color=color, ms=3, lw=0.8, label=f"EFE-DP, lambda {lam:g}")
        bel = g[(g.familia == "Bellman") & (g.lam == lam)]
        ax.scatter(bel.psi, bel.a23, marker="s", color=color, s=30, edgecolor="k", label=f"Bellman, lambda {lam:g}")
    ax.set_title(f"{idioma}, {version}", fontsize=9); ax.set_xlabel("novedad (Psi_m)"); ax.set_ylabel(ETIQUETA_ADECUACION)
ejes[0, 0].legend(fontsize=5)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(EXP2 / "figs" / f"exp2_E4_curva_lambda.{ext}", dpi=200)
plt.close(fig)
print("Listo: figs/exp2_curva.* y figs/exp2_E4_curva_lambda.*")

# ---------------- Versiones por idioma (23/11): el artículo deja inglés en el cuerpo y español en el anexo ----------------
# Mismo código de arriba, una figura de 1 x 2 (sin ruido, ruido 0.5) por idioma.
TITULO = {"determinista": "sin ruido", "ruido 0.5": "ruido 0.5"}
res_c = pd.read_csv(EXP2 / "tables" / "exp2_resumen.csv")
res_e = pd.read_csv(EXP2 / "tables" / "exp2_exploratorio_resumen.csv")
for idioma, sufijo in (("inglés", "en"), ("español", "es")):
    fig, ejes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, version in zip(ejes, ("determinista", "ruido 0.5")):
        g = res_c[(res_c.idioma == idioma) & (res_c.version == version)]
        for fam, color in (("EFE-h1", "#7bb07a"), ("EFE-DP", "#4a7ab0"), ("Bellman (T)", "#555555"), ("Q-learning", "#8a6fb0")):
            h = g[g.agente.str.startswith(fam) & ~g.agente.str.contains("sin IG")]
            ax.plot(h.psi, h.a23, "o-", color=color, ms=3, lw=0.8, label=fam.replace(" (T)", ""))
            for _, r in h.iterrows():
                ax.annotate(r.agente.split(" ")[-1], (r.psi, r.a23), fontsize=5, color=color)
        for nombre_ag, color in (("Aleatorio", "#d9822b"), ("Ancla", "#c04040"), ("EFE-h1 b=1 sin IG", "#999999")):
            r = g[g.agente == nombre_ag]
            ax.scatter(r.psi, r.a23, color=color, s=18, label=nombre_ag)
        ax.set_title(TITULO[version], fontsize=9); ax.set_xlabel("novedad (Psi_m medio)"); ax.set_ylabel(ETIQUETA_ADECUACION)
    ejes[0].legend(fontsize=6)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(EXP2 / "figs" / f"exp2_curva_{sufijo}.{ext}", dpi=200)
    plt.close(fig)

    fig, ejes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, version in zip(ejes, ("determinista", "ruido 0.5")):
        g = res_e[(res_e.idioma == idioma) & (res_e.version == version)]
        for lam, color in colores.items():
            h = g[(g.familia == "EFE-DP") & (g.lam == lam)].sort_values("beta")
            ax.plot(h.psi, h.a23, "o-", color=color, ms=3, lw=0.8, label=f"EFE-DP, lambda {lam:g}")
            bel = g[(g.familia == "Bellman") & (g.lam == lam)]
            ax.scatter(bel.psi, bel.a23, marker="s", color=color, s=30, edgecolor="k", label=f"Bellman, lambda {lam:g}")
        ax.set_title(TITULO[version], fontsize=9); ax.set_xlabel("novedad (Psi_m)"); ax.set_ylabel(ETIQUETA_ADECUACION)
    ejes[0].legend(fontsize=5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(EXP2 / "figs" / f"exp2_E4_curva_lambda_{sufijo}.{ext}", dpi=200)
    plt.close(fig)
print("Listo: versiones _en y _es")
