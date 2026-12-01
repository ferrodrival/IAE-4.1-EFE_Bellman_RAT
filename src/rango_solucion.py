"""Dificultad relativa para el agente (DESIGN.md, 15): ¿en qué LUGAR aparece la solución en la lista de
asociados de cada pista?

El agente sondea los asociados de cada pista por orden de fuerza, así que su dificultad depende más
de ese lugar que de la fuerza absoluta P. Para cada pista c se calcula:
- rango: posición de w entre los asociados de c ordenados de más a menos fuerte (1 = el más fuerte);
- rango relativo: rango / número de asociados de c (0 a 1; comparable entre idiomas);
Si c no tiene enlace hacia adelante con w, el rango queda vacío (NaN).

Ejemplo: si cottage tiene 120 asociados y cheese es el más fuerte, su rango es 1 y su rango relativo 1/120 ≈ 0.008;
el agente lo encuentra en el primer sondeo de esa pista.
"""
import numpy as np


def rango_solucion(c1, c2, c3, w, fuerza):
    rangos, relativos = [], []
    for c in (c1, c2, c3):
        asoc = fuerza.get(c, {})                       # los asociados de la pista con su fuerza
        if w in asoc:
            fw = asoc[w]
            r = 1 + sum(1 for f in asoc.values() if f > fw)   # empates: el mejor lugar
            rangos.append(r)
            relativos.append(r / len(asoc))            # normalizado por el largo de la lista
        else:
            rangos.append(np.nan)                      # la pista no produce w: nunca lo encontraría en su lista
            relativos.append(np.nan)
    rangos, relativos = np.array(rangos, dtype=float), np.array(relativos, dtype=float)
    return dict(rango_min=np.nanmin(rangos) if np.isfinite(rangos).any() else np.nan,     # la pista más útil
                rango_medio=np.nanmean(rangos) if np.isfinite(rangos).any() else np.nan,
                rango_rel_medio=np.nanmean(relativos) if np.isfinite(relativos).any() else np.nan,
                n_adelante=int(np.isfinite(rangos).sum()))                              # pistas con enlace c -> w
