"""Piezas comunes para correr agentes en metáforas (exploratorios de exp2): mismo procedimiento que
`exp/exp2_metaforas/exp2_metaforas.ipynb` (que conserva su propio código, ya ejecutado).

Flujo: preparar_idioma (grafos, novedad, pares y valor percibido) -> crear_modelo_metafora (la creencia P(o | n, v, i)
con los pares de entrenamiento) -> correr_agentes_metafora (los agentes buscan un puente en cada par de prueba) ->
evaluar_respuesta (adecuación en R2+R3 y novedad Ψ del puente elegido).
"""
import numpy as np
import pandas as pd
from . import rutas
from .leer_swow import leer_swow
from .nlf import nlf
from .metaforas import grafo_r23, Novedad, Valor, EntornoMetafora, jugar_metafora, secuencias_de_niveles, ModeloMetafora


def preparar_idioma(cod, r1, r123, lambdas):
    """Grafos, novedad, pares v2 y valor percibido (uno por lambda) de un idioma.

    Devuelve un diccionario con: f1 (memoria del agente, R1), f23 (R2+R3, para evaluar), nov (novedad sobre R123),
    entren y prueba (los pares) y valores[λ] (el valor percibido u = pct_a + λ pct_Ψ calibrado en entrenamiento)."""
    f1, _ = leer_swow(r1)                                       # R1: lo que el agente "recuerda"
    f123, _ = leer_swow(r123)                                   # R123: el lector de referencia para la novedad
    nov = Novedad(f123)
    pares = pd.read_csv(rutas.DATOS / f"pares_{cod}_v2.csv", keep_default_na=False)
    entren, prueba = pares[pares.particion == "entrenamiento"], pares[pares.particion == "prueba"]
    a_tr, psi_tr = [], []
    for r in entren.itertuples():
        # puentes del par: asociados de T y de V a la vez (en R1), sin T ni V
        for w in set(f1[r.topico]) & set(f1[r.vehiculo]) - {r.topico, r.vehiculo}:
            a_tr.append(f1[r.topico][w] * f1[r.vehiculo][w]); psi_tr.append(nov.psi(w, r.topico))   # a(w) y Ψ(w)
    a_tr, psi_tr = np.array(a_tr), np.array(psi_tr)
    psi_tr = np.where(np.isfinite(psi_tr), psi_tr, np.nanmax(psi_tr))   # Ψ indefinida -> la más novedosa observada
    return dict(cod=cod, f1=f1, f23=grafo_r23(r123, r1), nov=nov, entren=entren, prueba=prueba,
                valores={lam: Valor(a_tr, psi_tr, lam) for lam in lambdas})


def crear_modelo_metafora(d, lam, presupuesto, ruido, rng, muestras=10, pares=None):
    """Creencia con los pares de entrenamiento (o con `pares`, p. ej. un remuestreo bootstrap). Usa d["orden"] si existe."""
    pares_tr = zip(d["entren"].topico, d["entren"].vehiculo) if pares is None else pares
    # por cada par: los niveles que saldrían al sondear cada lista (1 sorteo sin ruido; `muestras` con ruido)
    seqs = [s for T_, V_ in pares_tr for s in secuencias_de_niveles(T_, V_, d["f1"], d["nov"], d["valores"][lam], presupuesto,
                                                                   rng, ruido, 1 if ruido == 0 else muestras, d.get("orden"))]
    return ModeloMetafora(seqs, d["valores"][lam], presupuesto)     # P(o | n, v, i) empírica


def evaluar_respuesta(d, w, T_, V_):
    """Medidas del puente elegido w para el par (T, V): adecuación en R2+R3 (que el agente no ve) y novedad."""
    if w is None:                                               # no encontró ningún puente
        return dict(responde=0.0, a23=0.0, a23_pos=0.0, psi=np.nan, n1=np.nan, nlf=np.nan)
    a23 = d["f23"].get(T_, {}).get(w, 0.0) * d["f23"].get(V_, {}).get(w, 0.0)   # a23(w) = F23[T, w] · F23[V, w]
    # a23_pos = 1 si las mismas personas también dieron w en sus respuestas 2 y 3 para T y para V
    return dict(responde=1.0, a23=a23, a23_pos=float(a23 > 0), psi=d["nov"].psi(w, T_), n1=d["nov"].n1(w, T_), nlf=nlf(w, d["cod"]))


def correr_agentes_metafora(d, agentes, presupuesto, ruido, rng, contexto, s):
    """agentes: {nombre: (agente, lambda)}. Devuelve filas de episodios (uno por agente y par de prueba)."""
    filas = []
    pares_te = list(zip(d["prueba"].topico, d["prueba"].vehiculo))
    for nombre, (a, lam) in agentes.items():
        if hasattr(a, "rng"):
            a.rng = rng                                         # cada semilla con su propio generador
        for i, (T_, V_) in enumerate(pares_te):
            e = jugar_metafora(a, EntornoMetafora(T_, V_, d["f1"], d["nov"], d["valores"][lam], presupuesto, rng, ruido, d.get("orden")))
            filas.append(dict(**contexto, agente=nombre, semilla=s, par=i, sondeos=e.sondeos, puente=e.mejor,
                              u=e.u_mejor if e.mejor else np.nan, **evaluar_respuesta(d, e.mejor, T_, V_)))
    return filas
