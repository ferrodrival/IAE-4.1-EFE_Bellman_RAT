"""B3, pendiente (decidido contigo el 20/11): la diferencia sin ruido, partiendo de SWOW-R1 CON mayúsculas.

Con mayúsculas salen exactamente sus 51 ítems completos, así que esa es la base. En `b3_pendientes.py` las
mayúsculas y la renormalización solas no explicaron que, sin ruido, aciertemos de más con 4 o más intentos
(su tabla 11: 11.0, 16.9, 23.7, 30.2, 34.5). Aquí se cruzan, sobre la base con mayúsculas, tres detalles que su
artículo no fija:
- **desempate** entre candidatas con la misma activación: por orden alfabético (lo nuestro: argmax del primero)
  o al azar (ruido de 1e-9, que solo rompe empates);
- **prueba** de solución: enlace en cualquier sentido con las tres pistas (lo nuestro) o solo pista → palabra;
- **pistas recuperables:** no (lo nuestro, decisión 19) o sí (una pista activada por otra puede salir y gasta un intento).
30 corridas por variante; ruido 0; 1 a 8 intentos. Se reportan la curva de 1 a 5 intentos, la diferencia máxima
con la suya y R² con 5 (7 s) y 8 intentos (15 s) (los suyos: 0.97 y 0.91).
Uso (desde Código/):  python exp/expB_benchmarks/b3_sin_ruido_mayusculas.py
"""
import sys
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd

CODIGO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODIGO))
from src import rutas
from src.invertir_grafo import invertir_grafo
from src.activacion_propagada import ModeloSchatz, responder
from src.metricas_rat import r2_mse_por_grupos

SUYA = [11.0, 16.9, 23.7, 30.2, 34.5]
b = pd.read_csv(rutas.BOWDEN)
items = [(r.pista1.lower(), r.pista2.lower(), r.pista3.lower()) for r in b.itertuples()]
sols = [{s.strip().lower() for s in str(r.solucion).split("/")} for r in b.itertuples()]


def leer_con_mayusculas():
    f = {}
    with open(rutas.SWOW_EN_R1, encoding="utf-8") as fh:
        next(fh)
        for linea in fh:
            c, r, _, _, s = linea.rstrip("\n").split("\t")
            if c.isalpha() and r.isalpha():
                f.setdefault(c, {})[r] = float(s)
    return f


class Variante(ModeloSchatz):
    def __init__(self, fuerza, entrantes, solo_adelante, pistas_recuperables):
        super().__init__(fuerza, entrantes)
        self.solo_adelante, self.pistas_recuperables = solo_adelante, pistas_recuperables

    def candidatas(self, pistas):
        if not self.pistas_recuperables:
            return super().candidatas(pistas)
        total = {}
        for c in pistas:
            for r, a in self.a.get(c, {}).items():
                total[r] = total.get(r, 0.0) + a
        palabras = sorted(total)
        return palabras, np.log(np.array([total[w] for w in palabras]))

    def enlaces_con_pistas(self, w, pistas):
        if self.solo_adelante:
            return sum(1 for c in pistas if w in self.fuerza.get(c, {}))
        return super().enlaces_con_pistas(w, pistas)


f = leer_con_mayusculas()
e = invertir_grafo(f)
rng = np.random.default_rng(20261121 + 7)
filas = []
for desempate, solo_adelante, recuperables in product(("alfabético", "al azar"), (False, True), (False, True)):
    m = Variante(f, e, solo_adelante, recuperables)
    ruido = 1e-9 if desempate == "al azar" else 0.0
    n = 30 if desempate == "al azar" else 1
    ac = np.zeros((8, len(items)))
    for _ in range(n):
        for i, p in enumerate(items):
            sec = m.secuencia(p, 8, ruido, rng)
            for A in range(1, 9):
                w, adv = responder(sec, A, rng)
                if p and w in p:          # una pista recuperada nunca es la respuesta correcta
                    w = None
                ac[A - 1, i] += w in sols[i]
    ac /= n
    curva = [round(ac[A - 1].sum(), 1) for A in range(1, 6)]
    r7, m7, *_ = r2_mse_por_grupos(b.pct_7s, ac[4]); r15, m15, *_ = r2_mse_por_grupos(b.pct_15s, ac[7])
    filas.append(dict(desempate=desempate, prueba="solo pista -> palabra" if solo_adelante else "cualquier sentido",
                      pistas_recuperables="sí" if recuperables else "no", **{f"{A} int.": v for A, v in zip(range(1, 6), curva)},
                      dif_max=round(max(abs(x - s) for x, s in zip(curva, SUYA)), 1), R2_7_5int=round(r7, 2), R2_15_8int=round(r15, 2),
                      aciertos_8int=round(ac[7].sum(), 1)))
tabla = pd.DataFrame(filas).sort_values("dif_max")
tabla.to_csv(CODIGO / "exp" / "expB_benchmarks" / "tables" / "b3_sin_ruido_mayusculas.csv", index=False)
print(f"Su tabla 11, ruido 0: {SUYA} (R² 0.97 a 7 s con 5 int. y 0.91 a 15 s con 8; 48.6 aciertos con 8)")
print(tabla.to_string(index=False))
