"""Genera ítems del RAT desde SWOW con la regla de comRAT-G (Oltețeanu et al., 2017; ec. E17).

Es la primera versión (v1 y v2 del exp0). Los ítems que se usan (v4) salen de `generar_items_conjunto`, que aplica la
misma regla pero llena cuotas por estratos de fuerza y frecuencia para parecerse a Bowden.
Ejemplo de un ítem: la solución "cheese" tiene muchas pistas que la producen (cottage, swiss, cake, cheddar, ...); se
eligen tres al azar y P_item = promedio de P(cheese | pista).
"""
import numpy as np
import pandas as pd
from .diagnosticar_item import diagnosticar_item
from .nlf import nlf


def generar_items(fuerza, entrantes, n_items, semilla, n_min=3, n_max=100, excluir=frozenset(),
                  filtro=None, intentos_por_solucion=20):
    """Regla de comRAT-G con SWOW en lugar de 2-gramas del COCA:
      - es solución posible toda palabra w con entre n_min y n_max pistas c tales que c -> w;
      - las tres pistas se eligen al azar entre esas c;
      - P(w | c_i) = fuerza[c_i][w] y P(item) = promedio de las tres (como comRAT-G).
    Solo palabras alfabéticas y fuera de `excluir` (las palabras de Bowden, para que no haya fuga).

    filtro (decidido el 19/11, con umbrales tomados de los 101 ítems de Bowden cubiertos):
      dict(idioma, nlf_min, nlf_max, P_min, max_alternativas)
      (a) la solución tiene NLF en [nlf_min, nlf_max]          -> se filtra la lista de candidatas;
      (b) P_item >= P_min                                       -> se prueba por tríada;
      (c) n_alternativas <= max_alternativas                    -> se prueba por tríada.
      Para cada solución se prueban hasta `intentos_por_solucion` tríadas al azar; si ninguna pasa
      (b) y (c), la solución se descarta y se toma otra.
    Devuelve (tabla de ítems, conteos del proceso). Falla si no se alcanzan n_items.
    """
    rng = np.random.default_rng(semilla)

    def pistas_de(w):
        # las pistas posibles de w: las que producen w, alfabéticas, distintas de w y fuera de `excluir`
        return sorted(c for c in entrantes[w] if c.isalpha() and c != w and c not in excluir)

    # soluciones posibles: entre n_min y n_max pistas que las producen (la regla de comRAT-G)
    candidatas = sorted(w for w in entrantes
                        if w.isalpha() and w not in excluir and n_min <= len(pistas_de(w)) <= n_max)
    conteos = dict(candidatas_regla=len(candidatas))
    if filtro is not None:
        candidatas = [w for w in candidatas
                      if filtro["nlf_min"] <= nlf(w, filtro["idioma"]) <= filtro["nlf_max"]]  # nan no pasa
        conteos["candidatas_tras_frecuencia"] = len(candidatas)
    orden = rng.permutation(len(candidatas))                     # las soluciones se recorren en orden aleatorio
    filas, descartadas = [], 0
    for idx in orden:
        if len(filas) == n_items:
            break
        w = candidatas[idx]
        pw = pistas_de(w)
        for _ in range(intentos_por_solucion if filtro is not None else 1):
            c1, c2, c3 = rng.choice(pw, size=3, replace=False)   # tres pistas distintas al azar
            d = diagnosticar_item(c1, c2, c3, w, fuerza, entrantes)
            if filtro is None or (d["P_item"] >= filtro["P_min"] and d["n_alternativas"] <= filtro["max_alternativas"]):
                filas.append(dict(pista1=c1, pista2=c2, pista3=c3, solucion=w, n_pistas_posibles=len(pw), **d))
                break
        else:                                                    # ninguna tríada pasó los filtros (b) y (c)
            descartadas += 1
    conteos.update(soluciones_descartadas=descartadas, items=len(filas))
    if len(filas) < n_items:
        raise ValueError(f"Solo se lograron {len(filas)} de {n_items} ítems ({conteos})")
    return pd.DataFrame(filas), conteos
