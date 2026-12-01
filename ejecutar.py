"""Muestra todos los resultados de los Experimentos 0 a 4, los benchmarks y la robustez del español.

Uso, desde la raíz del repositorio:
    python ejecutar.py

Corre articulo.ipynb de principio a fin con REEJECUTAR = False: reconstruye cada tabla desde los resultados guardados
en exp/*/tables/ y regenera las figuras en exp/*/figs/ (tarda unos minutos y no necesita SWOW). Después imprime los
resultados que el notebook no muestra: la robustez del español en 5 muestras de ítems, la verificación independiente
de los datos y los modelos, y la variante con rasgo. No hace falta Jupyter: las celdas se ejecutan con IPython.
Para volver a correr los experimentos desde cero, ver «Volver a correr los experimentos» en el README.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"                    # las figuras se guardan en archivos, sin ventanas
import matplotlib                                    # noqa: E402
matplotlib.use("Agg")
import pandas as pd                                  # noqa: E402
from IPython.core.interactiveshell import InteractiveShell   # noqa: E402

RAIZ = Path(__file__).resolve().parent
EXP = RAIZ / "exp"
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def mostrar(*objetos, **_):
    """Versión de display() para la terminal: tablas como texto, Markdown como texto plano."""
    for o in objetos:
        if hasattr(o, "data") and hasattr(o, "to_html") and not isinstance(o, pd.DataFrame):   # Styler de pandas
            o = o.data
        if isinstance(o, (pd.DataFrame, pd.Series)):
            print(o.to_string(), "\n")
        elif type(o).__name__ == "Markdown":
            print(o.data, "\n")
        else:
            print(o)


def ver(ruta, ancho=900):
    """Versión de ver() para la terminal: dice dónde está la figura."""
    print(f"[figura: {Path(ruta).resolve().relative_to(RAIZ)}]\n")


def titulo(texto):
    print(f"\n{'=' * 78}\n{texto}\n{'=' * 78}", flush=True)


t0 = time.time()
os.chdir(RAIZ)
InteractiveShell.clear_instance()
shell = InteractiveShell.instance()
celdas = json.loads((RAIZ / "articulo.ipynb").read_text(encoding="utf-8"))["cells"]
for i, c in enumerate(celdas):
    fuente = "".join(c["source"])
    if c["cell_type"] == "markdown":
        if fuente.startswith("#"):
            titulo(fuente.splitlines()[0].lstrip("# "))
        continue
    if not shell.run_cell(fuente).success:
        sys.exit(f"\nError en la celda {i} de articulo.ipynb")
    if i == 1:                                       # tras la configuración: salida de texto en lugar de imágenes
        assert shell.user_ns["REEJECUTAR"] is False, "ejecutar.py solo lee lo guardado"
        shell.user_ns.update(display=mostrar, ver=ver)
    import matplotlib.pyplot as plt
    plt.close("all")

titulo("10. Robustez del español: 5 muestras de ítems y pares (la original y 4 nuevas)")
print(pd.read_csv(EXP / "robustez_es" / "tables" / "robustez_estabilidad.csv").to_string(index=False), "\n")
print("Detalle por muestra: exp/robustez_es/tables/robustez_por_muestra.csv")

titulo("11. Verificación independiente (sin el código de src/)")
t = pd.read_csv(EXP / "verificacion_tablas.csv")
print(f"Tablas: {int(t.ok.sum())} de {len(t)} números recalculados desde raw/ coinciden "
      "(la sección 9 los recalcula de nuevo si están los raw/)\n")
print(t.to_string(index=False), "\n")
v = pd.read_csv(EXP / "verificacion_datos_modelos.csv")
print(f"Datos y modelos: {int(v.ok.sum())} de {len(v)} comprobaciones coinciden\n")
print(v.to_string(index=False))

titulo("12. Variante con rasgo contra el agente aleatorio (Exp. 1, exploratorio)")
print(pd.read_csv(EXP / "exp1_rat" / "tables" / "exp1_variante_contra_aleatorio.csv").to_string(index=False))

print(f"\nListo en {(time.time() - t0) / 60:.1f} min. Figuras en exp/*/figs/ y tablas en exp/*/tables/.")
