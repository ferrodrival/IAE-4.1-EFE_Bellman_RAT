"""Métricas de semejanza con las personas en el RAT (M5 y S6 del glosario; Schatz et al., 2022).

M5, R² y MSE por grupos: se ordenan los 144 ítems por el % humano (del más difícil al más fácil)
y se forman 12 grupos de 12. En cada grupo: esperado humano = suma de % / 100; modelo = número de
ítems que acierta (promedio sobre corridas). R² = r de Pearson al cuadrado entre los 12 pares;
MSE = media de las diferencias al cuadrado.

S6, remuestreo beta-binomial (su apéndice B): para cada ítem, con k de N personas que aciertan,
otra muestra humana sería n ~ BetaBinomial(N, k + 1/2, N - k + 1/2) (previo de Jeffreys). Se
simulan 10,000 experimentos humanos; p = proporción de simulaciones en que se INVIERTE el orden
por MSE de los dos modelos. Detalle no especificado por ellos: en cada simulación los grupos se
rehacen con el % simulado (los grupos se definen por la dificultad humana de esa muestra).

Ejemplo de M5: si en el grupo de los 12 ítems más difíciles las personas aciertan en promedio 5 % (esperado
= 12 · 0.05 = 0.6 ítems) y el agente acierta 1.2 de esos 12, ese grupo aporta (0.6 − 1.2)² al MSE. Si el agente
acierta más en los grupos fáciles y menos en los difíciles, como las personas, R² sale alto.
"""
import numpy as np
from scipy.stats import betabinom


def grupos(pct_humano, n_grupos=12):
    """Índices de los ítems de cada grupo, del más difícil al más fácil (orden estable)."""
    orden = np.argsort(np.asarray(pct_humano, dtype=float), kind="stable")   # de menor a mayor % humano
    return np.array_split(orden, n_grupos)                                  # 144 ítems -> 12 grupos de 12


def r2_mse_por_grupos(pct_humano, acierto_modelo, n_grupos=12):
    """acierto_modelo: proporción de corridas en que el modelo acierta cada ítem (0 a 1).
    Devuelve (R², MSE, esperado humano por grupo, modelo por grupo)."""
    pct = np.asarray(pct_humano, dtype=float)
    acierto = np.asarray(acierto_modelo, dtype=float)
    g = grupos(pct, n_grupos)
    esperado = np.array([pct[i].sum() / 100 for i in g])        # ítems que acertaría "la persona promedio" por grupo
    modelo = np.array([acierto[i].sum() for i in g])            # ítems que acierta el modelo por grupo
    r = np.corrcoef(esperado, modelo)[0, 1]                     # r de Pearson entre los 12 pares
    return float(r ** 2), float(np.mean((esperado - modelo) ** 2)), esperado, modelo


def prueba_betabinomial(pct_humano, n_personas, acierto_A, acierto_B, n_sim=10000, semilla=0, n_grupos=12):
    """p = proporción de experimentos humanos simulados en que el orden por MSE de A y B se invierte."""
    rng = np.random.default_rng(semilla)
    pct = np.asarray(pct_humano, dtype=float)
    k = np.rint(pct * n_personas / 100).astype(int)             # personas que aciertan cada ítem (k de N)
    _, mse_A, _, _ = r2_mse_por_grupos(pct, acierto_A, n_grupos)
    _, mse_B, _, _ = r2_mse_por_grupos(pct, acierto_B, n_grupos)
    signo = np.sign(mse_A - mse_B)                              # quién gana con los datos reales
    # otra muestra humana posible por ítem: BetaBinomial(N, k + ½, N − k + ½) (previo de Jeffreys)
    sim = betabinom.rvs(n_personas, k + 0.5, n_personas - k + 0.5, size=(n_sim, len(pct)), random_state=rng)
    invertidos = 0
    for fila in sim:                                            # cada fila = un experimento humano simulado
        p_sim = fila / n_personas * 100
        _, a, _, _ = r2_mse_por_grupos(p_sim, acierto_A, n_grupos)
        _, b, _, _ = r2_mse_por_grupos(p_sim, acierto_B, n_grupos)
        invertidos += np.sign(a - b) != signo                   # ¿con estos humanos gana el otro modelo?
    return dict(mse_A=mse_A, mse_B=mse_B, p=invertidos / n_sim)
