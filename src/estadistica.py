"""Estadística de exp1 a exp4 (S1 a S4 del glosario).

S1, Wilcoxon pareado por ítem: compara dos agentes con sus valores por ítem (promedio sobre semillas).
    Si todas las diferencias son 0, p = 1 (scipy no lo admite).
S2, corrección de Holm sobre una familia de pruebas declarada de antemano.
S3, A12 pareado: la probabilidad de que, en un ítem al azar, el agente X supere al Y (empates cuentan
    1/2). Es la lectura de Vargha y Delaney adaptada a datos pareados por ítem (así lo define el plan).
S4, Friedman + Nemenyi: rangos promedio por ítem (rango 1 = el mejor) y la diferencia crítica
    CD = q_alfa sqrt(k (k + 1) / (6 N)), con q_alfa de la tabla de Demšar (2006) para alfa = 0.05.
Spearman con IC bootstrap (remuestreo de ítems) para M6.

Por qué pruebas por ítem y no por semilla: lo que varía de verdad entre condiciones son los ítems (144 de Bowden); las
semillas solo cambian el azar de los agentes, así que se promedian dentro de cada ítem y luego se compara ítem a ítem.

Ejemplo de Holm: tres pruebas con p = (0.01, 0.04, 0.03). Ordenadas: 0.01·3 = 0.03, 0.03·2 = 0.06, 0.04·1 = 0.04 -> como
deben crecer, la última pasa a 0.06. Resultado (en el orden original): (0.03, 0.06, 0.06); solo la primera es < 0.05.
Ejemplo de A12: X acierta (1, 0, 1, 1) y Y (0, 0, 1, 0) en cuatro ítems: X > Y en 2, empatan en 2 -> A12 = 2/4 + ½·2/4 = 0.75.
"""
import numpy as np
from scipy.stats import wilcoxon, friedmanchisquare, rankdata, spearmanr

# Demšar (2006), tabla 5a: valores críticos de Nemenyi (rango studentizado / sqrt 2), alfa = 0.05
Q_NEMENYI_05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def wilcoxon_pareado(x, y):
    """(estadístico, p) de Wilcoxon de dos colas sobre x - y; p = 1 si no hay diferencias."""
    d = np.asarray(x, float) - np.asarray(y, float)            # diferencia por ítem
    d = d[np.isfinite(d)]                                       # se quitan los ítems sin valor (nan)
    if len(d) == 0 or np.all(d == 0):
        return np.nan, 1.0                                      # sin diferencias no hay nada que probar
    r = wilcoxon(d, zero_method="wilcox", alternative="two-sided")   # "wilcox": los ceros se descartan
    return float(r.statistic), float(r.pvalue)


def wilcoxon_contra_cero(x):
    """Wilcoxon de una muestra (dos colas) contra 0, ignorando NaN."""
    x = np.asarray(x, float)
    return wilcoxon_pareado(x[np.isfinite(x)], np.zeros(np.isfinite(x).sum()))   # p. ej. ¿el ARC es distinto de 0?


def holm(pvalores):
    """p ajustados por Holm (en el orden original)."""
    p = np.asarray(pvalores, float)
    m = len(p)
    orden = np.argsort(p)                                       # de menor a mayor p
    ajust = np.empty(m)
    acumulado = 0.0
    for j, i in enumerate(orden):
        # el j-ésimo más chico se multiplica por (m − j); el máximo acumulado mantiene el orden (y el tope es 1)
        acumulado = max(acumulado, min(1.0, (m - j) * p[i]))
        ajust[i] = acumulado
    return ajust


def a12_pareado(x, y):
    """P(x_i > y_i) + 0.5 P(x_i = y_i) sobre los ítems con ambos valores definidos."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    return float(np.mean(x > y) + 0.5 * np.mean(x == y)) if len(x) else np.nan   # 0.5 = sin diferencia


def friedman_nemenyi(matriz, mayor_es_mejor=True):
    """matriz: ítems x agentes. Devuelve (chi2, p, rangos promedio por agente, CD)."""
    M = np.asarray(matriz, float)
    N, k = M.shape                                              # N ítems, k agentes
    chi2, p = friedmanchisquare(*[M[:, j] for j in range(k)])   # ¿algún agente es distinto?
    # en cada ítem se ordenan los agentes (rango 1 = el mejor) y se promedia sobre ítems
    rangos = np.array([rankdata(-fila if mayor_es_mejor else fila) for fila in M]).mean(axis=0)
    cd = Q_NEMENYI_05[k] * np.sqrt(k * (k + 1) / (6 * N))       # dos agentes difieren si sus rangos distan más que CD
    return float(chi2), float(p), rangos, float(cd)


def spearman_ic(x, y, n_boot=2000, semilla=0, nivel=0.95):
    """(rho, IC bajo, IC alto) de Spearman, IC por bootstrap de percentiles sobre los ítems."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = spearmanr(x, y).statistic                             # correlación de rangos con los datos reales
    rng = np.random.default_rng(semilla)
    boot = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))                     # remuestreo de ítems con reemplazo
        if np.ptp(x[i]) > 0 and np.ptp(y[i]) > 0:               # si una muestra sale constante, ρ no existe
            boot.append(spearmanr(x[i], y[i]).statistic)
    a = (1 - nivel) / 2
    return float(rho), float(np.quantile(boot, a)), float(np.quantile(boot, 1 - a))   # percentiles 2.5 y 97.5
