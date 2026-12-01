"""Estadísticas básicas de un grafo de SWOW.

Para qué: comprobar que SWOW se leyó bien comparando con lo que reportan De Deyne et al. (2019): p. ej. 12,217 pistas
en SWOW-EN R123. Se imprime en el exp0.
"""
import numpy as np


def resumen_grafo(fuerza, entrantes):
    """Pistas, aristas, palabras únicas y grados. Se usa para comparar con De Deyne et al. (2019)."""
    grado_salida = np.array([len(v) for v in fuerza.values()])        # cuántas respuestas distintas tiene cada pista
    palabras = set(fuerza) | set(entrantes)                           # todas las palabras (pistas o respuestas)
    return dict(pistas=len(fuerza), respuestas_unicas=len(entrantes), palabras=len(palabras),
                aristas=int(grado_salida.sum()), grado_salida_medio=round(float(grado_salida.mean()), 1),
                grado_salida_mediana=float(np.median(grado_salida)),
                # qué fracción de las respuestas también se usó como pista (las demás no tienen lista propia)
                respuestas_que_son_pistas=round(float(np.mean([r in fuerza for r in entrantes])), 3))
