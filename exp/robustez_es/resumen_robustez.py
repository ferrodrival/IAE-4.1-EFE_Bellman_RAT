"""Resumen de la robustez en español: ¿qué resultados se repiten en las 5 muestras de ítems y pares? (25/11/2026)

Muestra 0 = la corrida original (exp/); muestras 1 a 4 = exp/robustez_es/muestra_k/exp/ (correr_robustez.py).
Para cada muestra se leen las MISMAS tablas que reporta el proyecto en español y se anota:
  1. Exp. 3, H5 (exp3_h5_es.csv): el veredicto de cada condición (versión × familia × λ).
  2. Exp. 2, H.3 con λ = 0 (exp2_2_1_tendencia.csv): la ρ(β, Ψ) de cada familia y versión y si es significativa.
  3. Exp. 2, E4 con λ > 0 (exp2_E4_rho_por_lambda.csv): en cuántos de los 12 casos bajar β aumenta la novedad
     (ρ(β, Ψ) < 0 con p < 0.05), la cifra que da el artículo.
  4. Exp. 2, tabla principal (exp2_resumen.csv, λ = 0): EFE-DP β = 1 contra Bellman (T) en adecuación y novedad.
Salida: tables/robustez_por_muestra.csv (todo, una fila por muestra y resultado) y tables/robustez_estabilidad.csv
(cuántas de las 5 muestras repiten el resultado de la muestra original).

Correr desde Código/:  python exp/robustez_es/resumen_robustez.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

CODIGO = Path(__file__).resolve().parents[2]
AQUI = Path(__file__).resolve().parent
(AQUI / "tables").mkdir(exist_ok=True)
EXPS = {0: CODIGO / "exp", **{k: AQUI / f"muestra_{k}" / "exp" for k in (1, 2, 3, 4)}}

filas = []
for k, exp in EXPS.items():
    t = lambda rel: exp / rel
    if not t("exp3_cruce/tables/exp3_h5_es.csv").exists():
        print(f"muestra {k}: sin exp3_h5_es.csv (no terminó); se omite")
        continue
    h5 = pd.read_csv(t("exp3_cruce/tables/exp3_h5_es.csv"))
    for r in h5.itertuples():
        filas.append(dict(muestra=k, resultado=f"H5 {r.version}, {r.familia}, λ = {r.lam:g}", valor=r.veredicto,
                          detalle=f"ρ = {r.rho:.2f} [{r.ic_lo:.2f}, {r.ic_hi:.2f}]"))
    tend = pd.read_csv(t("exp2_metaforas/tables/exp2_2_1_tendencia.csv"))
    for r in tend[tend.idioma == "español"].itertuples():
        signo = "ρ < 0 (menos β, más novedad)" if r.rho_beta_psi < 0 else "ρ ≥ 0"
        filas.append(dict(muestra=k, resultado=f"Exp. 2 H.3 (λ = 0) {r.version}, {r.familia}",
                          valor=f"{signo}{', p < 0.05' if r.p_psi < 0.05 else ', n.s.'}",
                          detalle=f"ρ = {r.rho_beta_psi:.2f}, p = {r.p_psi:.3f}"))
    e4 = pd.read_csv(t("exp2_metaforas/tables/exp2_E4_rho_por_lambda.csv"))
    e4 = e4[(e4.idioma == "español") & (e4.lam > 0)].drop_duplicates(["version", "familia", "lam"])
    casos = int(((e4.rho_beta_psi < 0) & (e4.p < 0.05)).sum())
    filas.append(dict(muestra=k, resultado="Exp. 2 E4 (λ > 0): casos con 'menos β, más novedad'",
                      valor=f"{casos} de {len(e4)}", detalle=""))
    res = pd.read_csv(t("exp2_metaforas/tables/exp2_resumen.csv"))
    res = res[res.idioma == "español"].set_index(["version", "agente"])
    for v in ("determinista", "ruido 0.5"):
        efe, bel = res.loc[(v, "EFE-DP b=1")], res.loc[(v, "Bellman (T) l=0")]
        for medida, nombre in (("a23_pos", "adecuación"), ("psi", "novedad Ψ")):
            d = efe[medida] - bel[medida]
            filas.append(dict(muestra=k, resultado=f"Exp. 2 {v}: {nombre}, EFE-DP β = 1 − Bellman",
                              valor="EFE mayor" if d > 0 else "Bellman mayor o igual", detalle=f"{d:+.3f}"))

tabla = pd.DataFrame(filas)
tabla.to_csv(AQUI / "tables" / "robustez_por_muestra.csv", index=False)
n_muestras = tabla.muestra.nunique()
est = []
for res_, g in tabla.groupby("resultado", sort=False):
    original = g[g.muestra == 0].valor.iloc[0] if (g.muestra == 0).any() else None
    cuenta = g.valor.value_counts()
    est.append(dict(resultado=res_, original=original, repiten_original=int((g.valor == original).sum()),
                    muestras=len(g), mas_frecuente=cuenta.index[0], veces_mas_frecuente=int(cuenta.iloc[0]),
                    por_muestra=" | ".join(f"{m}: {v}" for m, v in zip(g.muestra, g.valor))))
est = pd.DataFrame(est)
est.to_csv(AQUI / "tables" / "robustez_estabilidad.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 70)
print(f"{n_muestras} muestras con resultados")
print(est[["resultado", "original", "repiten_original", "muestras", "mas_frecuente", "veces_mas_frecuente"]].to_string(index=False))
