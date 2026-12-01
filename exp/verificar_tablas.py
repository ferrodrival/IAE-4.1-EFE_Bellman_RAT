"""Verificación 5 del plan (sección 6.9; decidida contigo el 20/11): un número de cada tabla del artículo, recalculado
desde `raw/` con código independiente (pandas, numpy y scipy directamente; sin usar las funciones de `src/` ni de los
notebooks), y comparado con lo guardado en `tables/`.
Solo verifica resultados que reporta el artículo (23/11: se quitaron exp1 en español, robustez y variante).
Uso (desde Código/):  python exp/verificar_tablas.py   -> imprime OK / FALLA y guarda exp/verificacion_tablas.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, spearmanr

EXP = Path(__file__).resolve().parent
CODIGO = EXP.parent
filas = []


def comparar(tabla, que, recalculado, guardado, tol=1e-9):
    # coinciden si la diferencia es menor que 1e-9 (absoluta o relativa): solo errores de redondeo de punto flotante
    ok = bool(np.isclose(recalculado, guardado, atol=tol, rtol=1e-9))
    filas.append(dict(tabla=tabla, numero=que, recalculado=recalculado, guardado=guardado, ok=ok))


bowden = pd.read_csv(CODIGO / "datos" / "bowden2003_items_RAT.csv")

# exp1: aciertos, ARC, Wilcoxon y Spearman (EFE-DP b=1, sin ruido, 144 ítems)
ep = pd.read_csv(EXP / "exp1_rat" / "raw" / "exp1_episodios.csv.gz")
g = ep[(ep.version == "determinista") & (ep.agente == "EFE-DP b=1")]   # 144 ítems × 20 semillas episodios
item = g.groupby("item")[["correcto", "sondeos", "ARC"]].mean()          # promedio sobre semillas, por ítem
res = pd.read_csv(EXP / "exp1_rat" / "tables" / "exp1_resumen.csv")
r = res[(res.version == "determinista") & (res.conjunto == 144) & (res.agente == "EFE-DP b=1")].iloc[0]
comparar("exp1_resumen", "aciertos EFE-DP b=1, sin ruido, 144", item.correcto.sum(), r.aciertos)
comparar("exp1_resumen", "ARC EFE-DP b=1, sin ruido, 144", np.nanmean(item.ARC), r.ARC)
bel = ep[(ep.version == "determinista") & (ep.agente == "Bellman (T)")].groupby("item").sondeos.mean()
d = (item.sondeos - bel).values                                # diferencia de sondeos por ítem, EFE-DP − Bellman
w = pd.read_csv(EXP / "exp1_rat" / "tables" / "exp1_wilcoxon_1_1.csv")
wr = w[(w.version == "determinista") & (w.conjunto == 144) & (w.medida == "sondeos") & (w.X == "EFE-DP b=1") & (w.Y == "Bellman (T)")].iloc[0]
comparar("exp1_wilcoxon_1_1", "p Wilcoxon sondeos EFE-DP contra Bellman", wilcoxon(d[d != 0]).pvalue, wr.p)
s = pd.read_csv(EXP / "exp1_rat" / "tables" / "exp1_semejanza_1_3.csv")
sr = s[(s.version == "determinista") & (s.conjunto == 144) & (s.agente == "EFE-DP b=1") & (s.tiempo == "15s")].iloc[0]
comparar("exp1_semejanza_1_3", "rho Spearman EFE-DP b=1 contra % a 15 s", spearmanr(item.correcto.values, bowden.pct_15s.values).statistic, sr.rho)

# exp2: novedad media de EFE-DP b=1, inglés, sin ruido
ep = pd.read_csv(EXP / "exp2_metaforas" / "raw" / "exp2_episodios.csv.gz")
v = ep[(ep.idioma == "inglés") & (ep.version == "determinista") & (ep.agente == "EFE-DP b=1")].psi.mean()
t = pd.read_csv(EXP / "exp2_metaforas" / "tables" / "exp2_resumen.csv")
comparar("exp2_resumen", "Psi medio EFE-DP b=1, inglés, sin ruido", v, t[(t.idioma == "inglés") & (t.version == "determinista") & (t.agente == "EFE-DP b=1")].psi.iloc[0])

# exp3: rho entre individuos (EFE-DP, sin ruido, lambda 0)
rat = pd.read_csv(EXP / "exp3_cruce" / "raw" / "exp3_rat_episodios.csv.gz")
met = pd.read_csv(EXP / "exp3_cruce" / "raw" / "exp3_metaforas_episodios.csv.gz")
rat = rat[(rat.version == "determinista") & rat.agente.str.startswith("EFE-DP")].groupby(["agente", "k"]).correcto.mean().rename("ac").reset_index()
met = met[(met.version == "determinista") & met.agente.str.startswith("EFE-DP") & met.agente.str.endswith("l=0")].copy()
met["agente"] = met.agente.str.replace(" l=0", "", regex=False)
met = met.groupby(["agente", "k"]).psi.mean().rename("psi").reset_index()
j = rat.merge(met, on=["agente", "k"])
t = pd.read_csv(EXP / "exp3_cruce" / "tables" / "exp3_h5.csv")
comparar("exp3_h5", "rho(acierto RAT, Psi) EFE-DP, sin ruido, lambda 0", spearmanr(j.ac, j.psi).statistic,
         t[(t.version == "determinista") & (t.familia == "EFE-DP") & (t.lam == 0)].rho.iloc[0])

# exp4: acierto de EFE-DP b=1 sin IG, sin ruido
ep = pd.read_csv(EXP / "exp4_ablaciones" / "raw" / "exp4a_rat_episodios.csv.gz")
v = ep[(ep.version == "determinista") & (ep.agente == "EFE-DP b=1 sin IG")].correcto.mean()
t = pd.read_csv(EXP / "exp4_ablaciones" / "tables" / "exp4a_rat.csv")
comparar("exp4a_rat", "acierto EFE-DP b=1 sin IG, sin ruido", v, t[(t.version == "determinista") & (t.familia == "EFE-DP") & (t.beta == 1) & (t.ig == "sin IG")].correcto.iloc[0])

# B1: media de su DPEFE 100 x 50 (corrida con su código) contra la de sus datos guardados
a = np.load(EXP / "expB_benchmarks" / "raw" / "b1_dpefe_paul_100x50.npy")
comparar("B1 (README)", "media de su DPEFE 100 x 50 (texto: 9.818)", round(a.mean(), 3), 9.818)

out = pd.DataFrame(filas)
out.to_csv(EXP / "verificacion_tablas.csv", index=False)
pd.set_option("display.width", 200)
print(out.to_string(index=False))
print(f"\n{out.ok.sum()} de {len(out)} números coinciden" + ("" if out.ok.all() else "  <-- REVISAR"))
