"""Rutas fijas del proyecto. Si algo no existe, falla en voz alta (sin rutas por defecto silenciosas).

Variables de entorno opcionales (25/11/2026, para la robustez en español; sin ellas todo es como antes):
    IAE_DATOS  carpeta de la que se leen y en la que se escriben los ítems y pares (por defecto Código/datos)
    IAE_EXP    carpeta raíz de los experimentos: semillas.json, tablas, figuras y raw (por defecto Código/exp)
Así una muestra alternativa de ítems corre los mismos notebooks sin pisar los datos ni las tablas originales.
"""
import os
from pathlib import Path

CODIGO = Path(__file__).resolve().parent.parent          # la raíz del repositorio
DATOS_EXTERNOS = CODIGO / "datos"                         # SWOW y Bowden se descargan aquí (ver README.md)
SWOW_EN_R123 = DATOS_EXTERNOS / "SWOW-EN18" / "strength.SWOW-EN.R123.20180827.csv"
SWOW_EN_R1 = DATOS_EXTERNOS / "SWOW-EN18" / "strength.SWOW-EN.R1.20180827.csv"
SWOW_RP_R123 = DATOS_EXTERNOS / "SWOW-RP22" / "strength.SWOWRP.R123.20220426.csv"
SWOW_RP_R1 = DATOS_EXTERNOS / "SWOW-RP22" / "strength.SWOWRP.R1.20220426.csv"
BOWDEN = DATOS_EXTERNOS / "bowden2003_items_RAT.csv"
DATOS = Path(os.environ["IAE_DATOS"]) if os.environ.get("IAE_DATOS") else CODIGO / "datos"
EXP = Path(os.environ["IAE_EXP"]) if os.environ.get("IAE_EXP") else CODIGO / "exp"
# Repositorio de Paul et al. (2024), clonado (MIT) en referencias/; no se versiona aquí
REF_DPEFE = CODIGO / "referencias" / "dpefe_2023"


def comprobar_rutas():
    """Devuelve la lista de rutas de datos y lanza un error si falta alguna."""
    rutas = [SWOW_EN_R123, SWOW_EN_R1, SWOW_RP_R123, SWOW_RP_R1, BOWDEN]
    faltan = [str(r) for r in rutas if not r.exists()]
    if faltan:
        raise FileNotFoundError("Faltan archivos de datos: " + "; ".join(faltan))
    return rutas
