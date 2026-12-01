"""Métricas de estrategia de búsqueda (M3 y M4 del glosario): ¿el agente se queda en una pista o alterna?

ARC (adjusted ratio of clustering; Roenker et al., 1971; lo usa Davelaar, 2015):
    ARC = (R - E[R]) / (R_max - E[R]),  R = repeticiones adyacentes de la misma pista,
    E[R] = sum_k n_k^2 / N - 1,  R_max = N - K  (N sondeos, K pistas distintas usadas).
    0 = azar, 1 = agrupamiento perfecto, negativo = alterna. Indefinido (NaN) si R_max = E[R].
Índice de Smith et al. (2013): proporción de pares adyacentes con la misma pista, contra lo esperado
por azar con las mismas frecuencias: sum_k n_k (n_k - 1) / (N (N - 1)). Referencia humana: 42.8% frente
a 40.6% de azar.

Entrada:  la secuencia de pistas que sondeó el agente en un episodio, p. ej. [0, 0, 1, 2, 2, 2].
Ejemplo con [0, 0, 1, 2, 2, 2]: N = 6, K = 3 pistas usadas, cuentas n = (2, 1, 3).
    R = repeticiones adyacentes = (0,0), (2,2), (2,2) = 3
    E[R] = (2² + 1² + 3²) / 6 − 1 = 14/6 − 1 = 1.33     (lo esperado si el orden fuera al azar)
    R_max = 6 − 3 = 3                                   (todas las de una misma pista juntas)
    ARC = (3 − 1.33) / (3 − 1.33) = 1: agrupa perfecto.
Con [0, 1, 2, 0, 1, 2]: R = 0, E[R] = 1, R_max = 3, ARC = (0 − 1)/(3 − 1) = −0.5: alterna.
"""
from collections import Counter
import numpy as np


def arc(secuencia):
    N = len(secuencia)                                # número de sondeos del episodio
    if N < 2:
        return np.nan                                 # con 0 o 1 sondeo no hay pares adyacentes
    cuenta = Counter(secuencia)                       # n_k: cuántas veces se sondeó cada pista
    K = len(cuenta)                                   # cuántas pistas distintas se usaron
    R = sum(1 for a, b in zip(secuencia, secuencia[1:]) if a == b)   # pares seguidos de la misma pista
    ER = sum(v * v for v in cuenta.values()) / N - 1  # E[R] = Σ n_k² / N − 1 (Roenker et al.)
    Rmax = N - K                                      # el máximo posible de repeticiones adyacentes
    # si R_max = E[R] (p. ej. una sola pista usada) el cociente no está definido: nan
    return np.nan if np.isclose(Rmax, ER) else (R - ER) / (Rmax - ER)


def smith(secuencia):
    """Devuelve (proporción observada de repeticiones adyacentes, proporción esperada por azar)."""
    N = len(secuencia)
    if N < 2:
        return np.nan, np.nan
    cuenta = Counter(secuencia)
    obs = sum(1 for a, b in zip(secuencia, secuencia[1:]) if a == b) / (N - 1)   # de los N − 1 pares, cuántos repiten
    azar = sum(v * (v - 1) for v in cuenta.values()) / (N * (N - 1))            # prob. de repetir si se barajan
    return obs, azar
