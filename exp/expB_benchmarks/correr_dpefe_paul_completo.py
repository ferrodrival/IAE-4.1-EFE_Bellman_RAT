"""B1, corrida larga: SU DPEFE (Paul et al., 2024) con su protocolo completo, 100 corridas x 50 episodios.

Tarda unas 8 horas (su planificación tiene bucles en Python). Guarda un punto de control tras cada
corrida (raw/b1_dpefe_paul_100x50_pc.npz): si se interrumpe, volver a correrlo reanuda donde iba.
Al terminar escribe raw/b1_dpefe_paul_100x50.npy, que el notebook expB1_paul.ipynb reutiliza.

Uso (desde Código/):  python exp/expB_benchmarks/correr_dpefe_paul_completo.py
"""
import sys
import time
from pathlib import Path
import numpy as np

CODIGO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODIGO))
from src import rutas
from src.correr_b1 import correr_dpefe, AdaptadorPaulDPEFE

REPO = rutas.REF_DPEFE
sys.path[:0] = [str(REPO), str(REPO / "main")]
from environments.grid_environment import grid_environment as Env
from agents.agent_dpefe import dpefe_agent
from pymdp.utils import random_A_matrix, obj_array_zeros

N_CORRIDAS, N_EPISODIOS, SEMILLA = 100, 50, 10
RAW = CODIGO / "exp" / "expB_benchmarks" / "raw"
RAW.mkdir(exist_ok=True)
env = Env(path=str(REPO / "main" / "environments" / "grid10.txt"), end_state=37)


def crear():
    A = random_A_matrix([env.numS], [env.numS]); A[0] = np.eye(env.numS)
    C = obj_array_zeros([env.numS]); C[0][37] = 100
    return AdaptadorPaulDPEFE(dpefe_agent(num_states=[env.numS], num_obs=[env.numS], num_controls=[env.numA],
                                          A=A, planning_horizon=80, action_precision=1024, C=C))


t0 = time.time()
aviso = lambda c, fila: print(f"{time.strftime('%H:%M')} corrida {c + 1}/{N_CORRIDAS} lista "
                              f"({(time.time() - t0) / 60:.0f} min en esta sesión); media {fila.mean():.3f}", flush=True)
p = correr_dpefe(crear, env, N_CORRIDAS, N_EPISODIOS, semilla=SEMILLA, imprimir=aviso,
                 punto_control=RAW / "b1_dpefe_paul_100x50_pc.npz")
np.save(RAW / "b1_dpefe_paul_100x50.npy", p)
ref = np.load(REPO / "main" / "1_det_grid_100states" / "data_dpefe.npy")
nuestro = np.load(RAW / "b1_dpefe_nuestro_100x50.npy")
print(f"Listo. ¿Igual a la nuestra? {np.allclose(p, nuestro)} | corridas iguales a data_dpefe.npy: "
      f"{np.isclose(p, ref).all(axis=1).sum()}/{N_CORRIDAS}")
