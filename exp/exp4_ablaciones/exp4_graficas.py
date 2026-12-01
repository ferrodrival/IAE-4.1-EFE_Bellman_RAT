"""Gráficas de exp4 (ablaciones) a partir de los episodios guardados en raw/.

No vuelve a correr las ablaciones: lee los episodios de exp4_ablaciones.ipynb (inglés, 20 semillas) y
calcula todo lo que se grafica. La única excepción es la correlación de Spearman con las personas, que
se lee de tables/exp4b_rat.csv (la calculó el notebook, con IC bootstrap por ítem).

Salidas en figs/ (PDF + PNG con fondo transparente):
  exp4a_sin_ig.*        (a) sin término epistémico: acierto, sondeos y ARC contra beta, con y sin IG
  exp4b_sin_fuerzas.*   (b) sin fuerzas de asociación: acierto, Spearman con las personas y metáforas
Además imprime los valores de la Tabla 5 del artículo, para comprobarlos.

Correr (desde esta carpeta, con el entorno del proyecto):
  python exp4_graficas.py
"""
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # raíz del repositorio (Código/)
from src import paleta  # noqa: E402  (paleta pastel, copia de la del skill ci-diagramas)

AQUI = Path(__file__).resolve().parent
RAW, TAB, FIGS = AQUI / "raw", AQUI / "tables", AQUI / "figs"
FIGS.mkdir(exist_ok=True)
paleta.aplicar(tamano=8)

# Colores con el mismo significado que el diagrama general del artículo:
# naranja = EFE (EFE-DP), café = EFE-h1, morado = RL (Bellman), gris = referencias.
COL = {"EFE-DP": 0, "EFE-h1": 6, "Bellman": 1, "Aleatorio": 9, "Ancla": 9}
VERSIONES = {"determinista": "sin ruido", "ruido 0.5": "ruido 0.5"}


def por_semilla(d, claves, medidas):
    """Media por semilla (sobre los ítems) y luego media y DE entre las 20 semillas."""
    s = d.groupby(claves + ["semilla"])[medidas].mean().reset_index()   # paso 1: promedio sobre ítems, por semilla
    m = s.groupby(claves)[medidas].agg(["mean", "std"])                 # paso 2: media y DE entre las 20 semillas
    m.columns = [f"{a}_{b}" for a, b in m.columns]
    return m.reset_index()


# ======================================================================================
# (a) Sin término epistémico: barrido de beta, con y sin IG
# ======================================================================================
a = pd.read_csv(RAW / "exp4a_rat_episodios.csv.gz")
patron = re.compile(r"^(EFE-DP|EFE-h1) b=([0-9.]+|inf) (con|sin) IG$")   # p. ej. "EFE-DP b=4 sin IG"
a[["familia", "beta", "ig"]] = a.agente.str.extract(patron)               # se separa el nombre en sus tres partes
efe = a.dropna(subset=["familia"]).copy()
efe["beta"] = efe.beta.astype(float)
ra = por_semilla(efe, ["version", "familia", "beta", "ig"], ["correcto", "sondeos", "ARC"])
bell = por_semilla(a[a.agente == "Bellman (T)"], ["version"], ["correcto", "sondeos", "ARC"])

betas = sorted(ra.beta.unique())                       # 1, 4, 8, 12, 16, 32, inf
xpos = {b: (np.log2(b) if np.isfinite(b) else np.log2(32) + 1.5) for b in betas}   # eje x en log2 β; ∞ al final
etiquetas = [("$\\infty$" if not np.isfinite(b) else f"{b:g}") for b in betas]
medidas = [("correcto", "Acierto en el RAT"), ("sondeos", "Sondeos por ítem"), ("ARC", "ARC (< 0: alterna)")]

fig, ejes = plt.subplots(3, 2, figsize=(6.3, 6.0), sharex=True)
for j, (version, titulo) in enumerate(VERSIONES.items()):
    for i, (col, nombre) in enumerate(medidas):
        ax = ejes[i, j]
        for fam, marca in (("EFE-DP", "o"), ("EFE-h1", "s")):
            k = COL[fam]
            for ig, estilo in (("con", "-"), ("sin", "--")):
                q = ra[(ra.version == version) & (ra.familia == fam) & (ra.ig == ig)].sort_values("beta")
                x = q.beta.map(xpos)
                # banda = media ± DE entre semillas; línea continua = con IG, discontinua = sin IG
                ax.fill_between(x, q[f"{col}_mean"] - q[f"{col}_std"], q[f"{col}_mean"] + q[f"{col}_std"],
                                color=paleta.pastel[k], alpha=0.8, lw=0)
                ax.plot(x, q[f"{col}_mean"], estilo, marker=marca, ms=3.5, lw=1.1, color=paleta.borde[k],
                        mfc=(paleta.medio[k] if ig == "con" else "white"), mec=paleta.borde[k],
                        label=f"{fam} {ig} IG")
        b = bell[bell.version == version][f"{col}_mean"].iloc[0]           # Bellman no depende de β: una línea
        ax.axhline(b, color=paleta.borde[COL["Bellman"]], ls=":", lw=1.1, label="Bellman")
        if col == "ARC":
            ax.axhline(0, color="black", lw=0.4)
        if i == 0:
            ax.set_title(titulo)
        if j == 0:
            ax.set_ylabel(nombre)
        if i == 2:
            ax.set_xticks([xpos[b] for b in betas], etiquetas)
            ax.set_xlabel("precisión $\\beta$")
        ax.margins(x=0.04)
h, l = ejes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.05, 1, 1))
paleta.guardar(fig, str(FIGS / "exp4a_sin_ig"))
plt.close(fig)

# ======================================================================================
# (b) Sin fuerzas de asociación (orden de recuperación aleatorio)
# ======================================================================================
b = pd.read_csv(RAW / "exp4b_rat_episodios.csv.gz")
rb = por_semilla(b, ["version", "fuerzas", "agente"], ["correcto"])
rho = pd.read_csv(TAB / "exp4b_rat.csv")                 # la ρ con las personas (con IC) la calculó el notebook
m = pd.read_csv(RAW / "exp4b_metaforas_episodios.csv.gz")
rm = m.groupby(["version", "fuerzas", "agente"]).agg(psi=("psi", "mean"), a23_pos=("a23_pos", "mean")).reset_index()

agentes_rat = [("Bellman (T)", "determinista", "Bellman", "Bellman"),
               ("EFE-h1 b=1", "determinista", "EFE-h1", "EFE-h1"),
               ("EFE-DP b=1", "determinista", "EFE-DP", "EFE-DP"),
               ("Aleatorio", "determinista", "Aleatorio", "Aleatorio"),
               ("Ancla r=1.0, 9 int.", "ancla", "Ancla", "Ancla (9 int.)")]

fig, ejes = plt.subplots(1, 3, figsize=(6.6, 2.5), gridspec_kw={"width_ratios": [1.15, 1.15, 1]})
ancho = 0.38
for ax, medida in ((ejes[0], "acierto"), (ejes[1], "rho")):
    for n, (ag, ver, fam, etiqueta) in enumerate(agentes_rat):
        k = COL[fam]
        for desp, fz in ((-ancho / 2, "con fuerzas"), (ancho / 2, "sin fuerzas")):
            relleno = paleta.medio[k] if fz == "con fuerzas" else "white"   # barra llena = con fuerzas; rayada = sin
            if medida == "acierto":
                q = rb[(rb.version == ver) & (rb.fuerzas == fz) & (rb.agente == ag)]
                y, e = q.correcto_mean.iloc[0], q.correcto_std.iloc[0]
                err = [[e], [e]]
            else:
                q = rho[(rho.version == ver) & (rho.fuerzas == fz) & (rho.agente == ag)]
                y = q.rho_15s.iloc[0]
                if np.isnan(y):          # Bellman sin fuerzas no sondea: no hay correlación que medir
                    ax.text(n + desp, 0.02, "n/d", ha="center", va="bottom", fontsize=6)
                    continue
                err = [[y - q.rho_lo_15s.iloc[0]], [q.rho_hi_15s.iloc[0] - y]]
            ax.bar(n + desp, y, ancho, color=relleno, edgecolor=paleta.borde[k], lw=0.8,
                   hatch=(None if fz == "con fuerzas" else "////"))
            ax.errorbar(n + desp, y, yerr=err, color="black", lw=0.7, capsize=1.5)
    ax.set_xticks(range(len(agentes_rat)), [x[3] for x in agentes_rat], rotation=35, ha="right")
    ax.axhline(0, color="black", lw=0.4)
ejes[0].set_ylabel("Acierto en el RAT")
ejes[0].set_title("Acierto")
ejes[1].set_ylabel("$\\rho$ de Spearman con las personas")
ejes[1].set_title("Semejanza a 15 s")

ax = ejes[2]
for ag, fam, marca in (("Bellman (T) l=0", "Bellman", "D"), ("EFE-DP b=1 l=0", "EFE-DP", "o"), ("Aleatorio", "Aleatorio", "^")):
    k = COL[fam]
    c = rm[(rm.version == "determinista") & (rm.fuerzas == "con fuerzas") & (rm.agente == ag)].iloc[0]
    s = rm[(rm.version == "determinista") & (rm.fuerzas == "sin fuerzas") & (rm.agente == ag)].iloc[0]
    # flecha de "con fuerzas" a "sin fuerzas": sin el orden de SWOW los puentes son más novedosos y menos adecuados
    ax.annotate("", xy=(s.psi, s.a23_pos), xytext=(c.psi, c.a23_pos),
                arrowprops=dict(arrowstyle="-|>", color=paleta.borde[k], lw=0.8, shrinkA=3, shrinkB=3))
    ax.plot(c.psi, c.a23_pos, marca, color=paleta.borde[k], mfc=paleta.medio[k], ms=5, label=ag.replace(" l=0", "").replace(" (T)", ""))
    ax.plot(s.psi, s.a23_pos, marca, color=paleta.borde[k], mfc="white", ms=5)
ax.set_xlabel("Novedad $\\Psi_m$")
ax.set_ylabel("Adecuación (fracción > 0)")
ax.set_title("Metáforas, $\\lambda=0$")
ax.legend(fontsize=6, frameon=False, loc="upper right")
ax.margins(0.12)
from matplotlib.patches import Patch  # noqa: E402
fig.legend(handles=[Patch(facecolor=paleta.medio[9], edgecolor=paleta.borde[9], label="con fuerzas (relleno)"),
                    Patch(facecolor="white", edgecolor=paleta.borde[9], hatch="////", label="sin fuerzas (rayado o vacío)")],
           loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.9))
paleta.guardar(fig, str(FIGS / "exp4b_sin_fuerzas"))
plt.close(fig)

# ======================================================================================
# Valores de la Tabla 5 del artículo (EFE-DP, inglés, sin ruido), calculados aquí
# ======================================================================================
def media(d, **filtro):
    q = d
    for k, v in filtro.items():
        q = q[q[k] == v]
    return q


d1 = media(a, version="determinista")
ma = pd.read_csv(RAW / "exp4a_metaforas_episodios.csv.gz")
print("Tabla 5 (media de los episodios de 20 semillas):")
for ig in ("con", "sin"):
    q = d1[d1.agente == f"EFE-DP b=1 {ig} IG"]
    qm = ma[(ma.version == "determinista") & (ma.agente == f"EFE-DP b=1 l=0.25 {ig} IG")]
    print(f"  (a) {ig} IG: acierto {q.correcto.mean():.4f}  sondeos {q.sondeos.mean():.3f}  "
          f"ARC {q.ARC.mean():.4f}  novedad(l=0.25) {qm.psi.mean():.4f}")
for fz in ("con fuerzas", "sin fuerzas"):
    q = b[(b.version == "determinista") & (b.fuerzas == fz) & (b.agente == "EFE-DP b=1")]
    r = rho[(rho.version == "determinista") & (rho.fuerzas == fz) & (rho.agente == "EFE-DP b=1")].iloc[0]
    mm = rm[(rm.version == "determinista") & (rm.fuerzas == fz) & (rm.agente == "EFE-DP b=1 l=0")].iloc[0]
    print(f"  (b) {fz}: acierto {q.correcto.mean():.4f}  rho15 {r.rho_15s:.4f} [{r.rho_lo_15s:.3f}, {r.rho_hi_15s:.3f}]  "
          f"adecuación {mm.a23_pos:.4f}  novedad {mm.psi:.4f}")
print("Figuras:", sorted(p.name for p in FIGS.iterdir()))
