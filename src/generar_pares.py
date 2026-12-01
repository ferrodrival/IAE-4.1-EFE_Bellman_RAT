"""Genera pares tópico–vehículo (T, V) para la tarea de metáforas.

Idea: una metáfora "T es V" necesita un puente w que comparta algo con los dos (p. ej. "ear / designer -> jewelry").
Aquí se sortean pares que tengan varios asociados en común (posibles puentes) pero que NO estén enlazados
directamente (si lo estuvieran, sería una asociación simple y no una metáfora).
Ejemplo de la salida: sarcastic / amusing, k_comunes = 5, puente_mejor = funny.
"""
from collections import Counter
import numpy as np
import pandas as pd


def generar_pares(fuerza, entrantes, n_pares, semilla, k_min=3, excluir=frozenset()):
    """Un par (T, V) es válido si:
      - T y V son pistas de SWOW, alfabéticas y fuera de `excluir`;
      - no hay enlace directo T -> V ni V -> T (si lo hubiera, sería asociación, no metáfora);
      - comparten al menos k_min asociados hacia adelante (posibles puentes w, con T -> w y V -> w).
    Para cada par se guarda el mejor puente por adecuación a(w) = A_T[w] * A_V[w] (ec. E12; Xiao
    et al., 2016), calculada aquí con el mismo grafo (en exp2 se medirá en R2+R3).
    Limitación: SWOW no trae categoría gramatical, así que T y V no se filtran por sustantivo.
    """
    rng = np.random.default_rng(semilla)
    pistas = sorted(c for c in fuerza if c.isalpha() and c not in excluir)    # candidatas a tópico
    usados, filas, intentos = set(), [], 0
    while len(filas) < n_pares:
        intentos += 1
        if intentos > 50 * n_pares:                                           # salida de emergencia
            raise RuntimeError(f"Solo se encontraron {len(filas)} pares en {intentos} intentos")
        T = pistas[rng.integers(len(pistas))]                                 # tópico al azar
        # para cada otra pista c: cuántos asociados de T también produce c (posibles puentes compartidos)
        conteo = Counter(c for w in fuerza[T] for c in entrantes.get(w, {}) if c != T)
        opciones = sorted(c for c, k in conteo.items()
                          if k >= k_min and c in fuerza and c.isalpha() and c not in excluir
                          and c not in fuerza[T] and T not in fuerza[c])      # sin enlace directo T <-> V
        if not opciones:
            continue
        V = opciones[rng.integers(len(opciones))]                             # vehículo al azar entre las válidas
        if (T, V) in usados or (V, T) in usados:                              # no repetir el par
            continue
        usados.add((T, V))
        comunes = set(fuerza[T]) & set(fuerza[V])                             # los puentes del par
        a = {w: fuerza[T][w] * fuerza[V][w] for w in comunes}                 # a(w) = A_T[w] · A_V[w]
        w_mejor = max(a, key=a.get)                                           # (con empates, el orden del conjunto decide)
        filas.append(dict(topico=T, vehiculo=V, k_comunes=len(comunes), puente_mejor=w_mejor,
                          a_mejor=a[w_mejor]))
    return pd.DataFrame(filas)
