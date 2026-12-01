"""Robustez en español (25/11/2026, decidida contigo): ¿cuánto dependen los resultados en español de la muestra de ítems?

La corrida del 24/11 mostró que, al cambiar el grafo de SWOW-RP, la muestra de ítems y pares en español cambió casi
entera y con ella los veredictos de H5. Aquí se generan 4 muestras nuevas con el MISMO procedimiento (exp0 y
generar_pares_v2.py) y otra semilla de generación (la de exp0), y se corren los MISMOS notebooks del Exp. 2 y del Exp. 3
en español sobre cada una. Las semillas de los agentes (exp2, exp3) no cambian: solo cambia la muestra.

Cada muestra k vive en exp/robustez_es/muestra_k/ (datos/ y exp/ con su semillas.json); los originales no se tocan
gracias a las variables de entorno IAE_DATOS e IAE_EXP de src/rutas.py. La muestra 0 es la corrida del 24/11 (exp/).
Si una muestra ya terminó (existe su exp3_h5_es.csv), no se vuelve a correr.

Correr desde Código/:  python exp/robustez_es/correr_robustez.py        (unas 7 h para 4 muestras)
"""
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import nbformat
from nbclient import NotebookClient

CODIGO = Path(__file__).resolve().parents[2]
EXP_ORIG = CODIGO / "exp"
AQUI = Path(__file__).resolve().parent
MUESTRAS = [1, 2, 3, 4]                       # *FIJ* 4 muestras nuevas + la original = 5
PASO_SEMILLA = 1000                           # semilla de exp0 de la muestra k = exp0 + 1000 k
NOTEBOOKS = ["exp0_datos/exp0_datos.ipynb", "exp2_metaforas/exp2_metaforas.ipynb",
             "exp2_metaforas/exp2_exploratorio.ipynb", "exp3_cruce/exp3_cruce_es.ipynb"]
t0 = time.time()
log = lambda *a: print(f"[{(time.time() - t0) / 60:6.1f} min]", *a, flush=True)


def correr_notebook(rel, exp_k):
    """Ejecuta el notebook ORIGINAL pero lo guarda (con sus salidas) dentro de la muestra, con su carpeta como cwd."""
    destino = exp_k / rel
    destino.parent.mkdir(parents=True, exist_ok=True)
    nb = nbformat.read(EXP_ORIG / rel, as_version=4)
    NotebookClient(nb, timeout=None, kernel_name="iae_proyecto_final",
                   resources={"metadata": {"path": str(destino.parent)}}).execute()
    nbformat.write(nb, destino)


semillas = json.loads((EXP_ORIG / "semillas.json").read_text(encoding="utf-8"))
for k in MUESTRAS:
    base_k = AQUI / f"muestra_{k}"
    datos_k, exp_k = base_k / "datos", base_k / "exp"
    if (exp_k / "exp3_cruce" / "tables" / "exp3_h5_es.csv").exists():
        log(f"muestra {k}: ya estaba terminada")
        continue
    datos_k.mkdir(parents=True, exist_ok=True)
    for rel in NOTEBOOKS:                          # los notebooks dan por hecho que existen tables/, figs/ y raw/
        for sub in ("tables", "figs", "raw"):
            (exp_k / Path(rel).parent / sub).mkdir(parents=True, exist_ok=True)
    sem = dict(semillas, exp0=semillas["exp0"] + PASO_SEMILLA * k)
    (exp_k / "semillas.json").write_text(json.dumps(sem, ensure_ascii=False, indent=2), encoding="utf-8")
    os.environ["IAE_DATOS"], os.environ["IAE_EXP"] = str(datos_k), str(exp_k)
    log(f"muestra {k}: semilla de generación exp0 = {sem['exp0']} | datos en {datos_k.relative_to(CODIGO)}")
    try:
        t = time.time()
        correr_notebook(NOTEBOOKS[0], exp_k)                                   # ítems v4 (y pares v1)
        subprocess.run([sys.executable, str(EXP_ORIG / "exp0_datos" / "generar_pares_v2.py")], check=True,
                       cwd=str(EXP_ORIG / "exp0_datos"), env=os.environ.copy())  # pares v2
        log(f"  datos generados en {(time.time() - t) / 60:.1f} min")
        for rel in NOTEBOOKS[1:]:
            t = time.time()
            correr_notebook(rel, exp_k)
            log(f"  {rel} listo en {(time.time() - t) / 60:.1f} min")
    except Exception:
        log(f"  muestra {k} FALLÓ:\n{traceback.format_exc()[-1500:]}")
    finally:
        os.environ.pop("IAE_DATOS", None)
        os.environ.pop("IAE_EXP", None)
log("listo")
