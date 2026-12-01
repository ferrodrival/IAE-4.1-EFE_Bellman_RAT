"""Verificación independiente de los DATOS y los MODELOS antes de rehacer los experimentos 1 a 4 (24/11/2026).

Idea: cada pieza se vuelve a calcular con código escrito aquí desde cero (pandas, numpy y bucles simples) y se
compara con lo que da `src/`. Si los dos caminos coinciden, la pieza está bien implementada; si no, se imprime
la diferencia. `verificar_tablas.py` ya revisa que las TABLAS salgan de `raw/`; este archivo revisa lo de antes:
que los datos se lean bien y que cada modelo calcule lo que dicen sus fórmulas.

Bloques:
  D. Datos:   D1-D2 SWOW (EN y RP) | D3 cobertura de Bowden | D4 ítems generados | D5 pares de metáforas
  M. Modelos: M1 creencia | M2 Bellman | M3 EFE-h1 | M4 EFE-DP | M5 límite beta -> inf | M6 entorno y agentes
              M7 novedad y adecuación en metáforas | M8 Q-learning (por qué no sondea con c = 0.04)

Correr desde Código/:  python exp/verificar_datos_modelos.py      (unos 3 a 5 minutos)
Salida: exp/verificacion_datos_modelos.csv (una fila por comprobación: bloque, qué, valor, esperado, ok).
"""
import csv
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from src import rutas                                                     # noqa: E402
from src.leer_swow import leer_swow                                        # noqa: E402
from src.invertir_grafo import invertir_grafo                              # noqa: E402
from src.cobertura_items import cobertura_items                            # noqa: E402
from src.pomdp_busqueda import primer_acierto_por_lista, ModeloCreencia, EntornoRAT, jugar   # noqa: E402
from src.agente_bellman import BellmanBusqueda                             # noqa: E402
from src.agente_efe import AgenteEFE                                       # noqa: E402
from src.agente_efe_dp import AgenteEFEDP                                  # noqa: E402
from src.agente_qlearning_lineal import QLearningLineal, entrenar          # noqa: E402
from src.correr_rat import AgenteAleatorio                                 # noqa: E402
from src.metaforas import grafo_r23, Novedad                               # noqa: E402

T, C = 10, 0.04                     # presupuesto y costo por sondeo, como en exp1
RESULTADOS = []


def registrar(bloque, que, valor, esperado, ok):
    RESULTADOS.append(dict(bloque=bloque, que=que, valor=valor, esperado=esperado, ok=bool(ok)))
    print(f"  [{'OK ' if ok else 'NO '}] {bloque} {que}: {valor} (esperado: {esperado})")


# =====================================================================================================  D. DATOS
def leer_swow_pandas(ruta):
    """Lectura independiente: pandas sin comillas (QUOTE_NONE), minúsculas y la fuerza mayor si chocan."""
    d = pd.read_csv(ruta, sep="\t", quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False)
    d.columns = ["cue", "response", "k", "N", "fuerza"]
    d["fuerza"] = d.fuerza.astype(float)
    # grafías de pista que solo difieren en mayúsculas ("Papa" y "papa"): la que no está en minúsculas se conserva
    variantes = pd.Series(d.cue.unique())
    por_minus = variantes.groupby(variantes.str.lower()).agg(set)
    conservar = {v for minus, vs in por_minus.items() if len(vs) > 1 for v in vs if v != minus}
    baja = lambda s: s.where(s.isin(conservar), s.str.lower())
    d["cue"], d["response"] = baja(d.cue), baja(d.response)
    d = d.groupby(["cue", "response"], as_index=False).fuerza.max()
    return d


def comparar_swow(bloque, ruta, pistas_esperadas):
    print(f"\n{bloque}. {ruta.name}")
    f_src, info = leer_swow(ruta)
    d = leer_swow_pandas(ruta)
    registrar(bloque, "pistas (src)", info["pistas"], pistas_esperadas, info["pistas"] == pistas_esperadas)
    registrar(bloque, "pistas (pandas) = src", d.cue.nunique(), info["pistas"], d.cue.nunique() == info["pistas"])
    registrar(bloque, "aristas (pandas) = src", len(d), info["aristas"], len(d) == info["aristas"])
    dif = max(abs(f_src[c][r] - x) for c, r, x in d.sample(20000, random_state=0).itertuples(index=False))
    registrar(bloque, "máx |fuerza src - pandas| (20k aristas)", f"{dif:.2e}", "0", dif == 0)
    registrar(bloque, "fuerzas en (0, 1]", f"[{d.fuerza.min():.4f}, {d.fuerza.max():.4f}]", "(0, 1]",
              d.fuerza.min() > 0 and d.fuerza.max() <= 1)
    # Desde el 24/11 las grafías de pista que solo difieren en mayúsculas ("Papa" y "papa") quedan separadas:
    # ninguna pista debe sumar más de 1.
    suma = d.groupby("cue").fuerza.sum()
    excede = sorted(suma[suma > 1 + 1e-6].index)
    registrar(bloque, "grafías separadas (src)", info["separadas"], "las que el archivo trae como pistas distintas", True)
    registrar(bloque, "pistas cuya fuerza suma > 1", excede or "ninguna", "ninguna", not excede)
    return f_src, d


def bloque_datos():
    f123, d123 = comparar_swow("D1", rutas.SWOW_EN_R123, 12217)
    comparar_swow("D2", rutas.SWOW_RP_R123, 13498)       # 13,493 + las 5 grafías que ya no se funden
    ent = invertir_grafo(f123)

    print("\nD3. Cobertura de Bowden en SWOW-EN R123 (la solución enlazada con las tres pistas en algún sentido)")
    bowden = pd.read_csv(rutas.BOWDEN)
    aristas = set(zip(d123.cue, d123.response))
    cubiertos = 0
    for r in bowden.itertuples():
        pistas = [r.pista1.lower(), r.pista2.lower(), r.pista3.lower()]
        sols = [s.strip().lower() for s in str(r.solucion).split("/")]
        cubiertos += any(all((c, s) in aristas or (s, c) in aristas for c in pistas) for s in sols)
    registrar("D3", "ítems de Bowden", len(bowden), 144, len(bowden) == 144)
    registrar("D3", "cubiertos (independiente)", cubiertos, 101, cubiertos == 101)
    registrar("D3", "cubiertos (src) = independiente", int(cobertura_items(f123, bowden).cubierto.sum()), cubiertos,
              int(cobertura_items(f123, bowden).cubierto.sum()) == cubiertos)

    print("\nD4. Ítems generados (comRAT-G sobre SWOW), inglés v4")
    # pandas convierte por defecto palabras como "null", "nan" o "NA" en NaN: se comprueba cuántas hay leyendo
    # como lo hacen los notebooks y, para lo demás, se lee sin esa conversión (keep_default_na=False).
    for nombre in ("items_en_v4.csv", "items_es_v4.csv", "pares_en_v2.csv", "pares_es_v2.csv"):
        tal_cual = pd.read_csv(rutas.DATOS / nombre)
        crudo = pd.read_csv(rutas.DATOS / nombre, keep_default_na=False, dtype=str)
        cols = [c for c in ("pista1", "pista2", "pista3", "solucion", "topico", "vehiculo", "puente_mejor") if c in tal_cual]
        perdidas = [(crudo.loc[i, c], crudo.loc[i, "particion"]) for c in cols for i in tal_cual.index[tal_cual[c].isna()]]
        # Desde el 24/11 todas las lecturas de datos/ usan keep_default_na=False: la palabra se conserva.
        conservadas = all(isinstance(pd.read_csv(rutas.DATOS / nombre, keep_default_na=False).loc[i, c], str) and
                          pd.read_csv(rutas.DATOS / nombre, keep_default_na=False).loc[i, c] != ""
                          for c in cols for i in tal_cual.index[tal_cual[c].isna()])
        registrar("D4", f"palabras que pandas leería como NaN en {nombre} (se conservan con keep_default_na=False)",
                  perdidas or "ninguna", "conservadas", conservadas)
    v4 = pd.read_csv(rutas.DATOS / "items_en_v4.csv", keep_default_na=False)
    cuenta = v4.particion.value_counts().to_dict()
    registrar("D4", "entrenamiento / prueba", f"{cuenta.get('entrenamiento')} / {cuenta.get('prueba')}", "1592 / 408",
              cuenta == {"entrenamiento": 1592, "prueba": 408})
    triada = lambda r: frozenset((r.pista1.lower(), r.pista2.lower(), r.pista3.lower()))
    tr = {triada(r) for r in v4[v4.particion == "entrenamiento"].itertuples()}
    te = {triada(r) for r in v4[v4.particion == "prueba"].itertuples()}
    bw = {triada(r) for r in bowden.itertuples()}
    registrar("D4", "tríadas repetidas entre entrenamiento y prueba", len(tr & te), 0, len(tr & te) == 0)
    registrar("D4", "tríadas de Bowden dentro de los generados", len((tr | te) & bw), 0, len((tr | te) & bw) == 0)
    sol_bw = {s.strip().lower() for x in bowden.solucion for s in str(x).split("/")}
    n_sol = v4.solucion.str.lower().isin(sol_bw).sum()
    registrar("D4", "soluciones de Bowden reutilizadas (informativo)", int(n_sol), "cualquiera; no es fuga si la tríada es otra", True)
    p_rec = np.array([[f123.get(c, {}).get(r.solucion, 0.0) for c in (r.pista1, r.pista2, r.pista3)] for r in v4.itertuples()])
    dif = np.abs(p_rec - v4[["P1", "P2", "P3"]].values).max()
    registrar("D4", "P_i = fuerza(pista_i -> solución), máx dif", f"{dif:.2e}", "0", dif < 1e-6)
    dif = np.abs(p_rec.mean(1) - v4.P_item.values).max()
    registrar("D4", "P_item = promedio de P1, P2, P3, máx dif", f"{dif:.2e}", "0", dif < 1e-6)
    adelante = (p_rec > 0).all(1).mean()
    registrar("D4", "fracción con enlace pista -> solución en las 3", f"{adelante:.3f}", "1.000", adelante == 1)

    print("\nD5. Pares tópico-vehículo para metáforas (inglés v2, memoria = SWOW-EN R1)")
    f1, _ = leer_swow(rutas.SWOW_EN_R1)
    pares = pd.read_csv(rutas.DATOS / "pares_en_v2.csv")
    cuenta = pares.particion.value_counts().to_dict()
    registrar("D5", "entrenamiento / prueba", f"{cuenta.get('entrenamiento')} / {cuenta.get('prueba')}", "1000 / 300",
              cuenta == {"entrenamiento": 1000, "prueba": 300})
    ok_puente = ok_a = ok_k = 0
    for r in pares.itertuples():
        comunes = set(f1.get(r.topico, {})) & set(f1.get(r.vehiculo, {})) - {r.topico, r.vehiculo}
        ok_puente += r.puente_mejor in comunes
        a = {w: f1[r.topico][w] * f1[r.vehiculo][w] for w in comunes}
        # puente_mejor = el de mayor producto; si hay empate cualquiera de los empatados es válido (el generador
        # desempata por el orden de un conjunto de Python, que no es fijo)
        ok_a += bool(a) and abs(max(a.values()) - r.a_mejor) < 1e-9 and abs(a[r.puente_mejor] - r.a_mejor) < 1e-12
        ok_k += len(comunes) == r.k_comunes
    registrar("D5", "puente_mejor está en las dos listas R1", f"{ok_puente}/{len(pares)}", f"{len(pares)}/{len(pares)}", ok_puente == len(pares))
    registrar("D5", "a_mejor = máx A_T[w] A_V[w] y puente_mejor lo alcanza (empates válidos)", f"{ok_a}/{len(pares)}", f"{len(pares)}/{len(pares)}", ok_a == len(pares))
    registrar("D5", "k_comunes = número de puentes en R1", f"{ok_k}/{len(pares)}", f"{len(pares)}/{len(pares)}", ok_k == len(pares))
    return f123, ent, v4, bowden


# =====================================================================================================  M. MODELOS
def k_q_independiente(pistas, solucion, F, ent, T):
    """k_i = lugar de la primera palabra que pasa la prueba en la lista de la pista i; q_i = 1 si es la solución."""
    k, q = [], []
    for c in pistas:
        lista = [w for _, w in sorted((-f, w) for w, f in F.get(c, {}).items() if w not in pistas)][:T]
        pos = None
        for j, w in enumerate(lista):
            vec = set(F.get(w, {})) | set(ent.get(w, {}))
            if all(x in vec for x in pistas):
                pos = j
                break
        k.append(T + 1 if pos is None else pos + 1)
        q.append(0 if pos is None else int(lista[pos] == solucion))
    return k, q


def bloque_modelos(f123, ent, v4, bowden):
    entren = v4[v4.particion == "entrenamiento"]
    print("\nM1. Creencia (sin ruido) con los 1592 ítems de entrenamiento")
    kq = [primer_acierto_por_lista((r.pista1, r.pista2, r.pista3), {r.solucion}, f123, ent, T) for r in entren.itertuples()]
    K, Q = np.array([a for a, _ in kq]), np.array([b for _, b in kq])
    muestra = entren.sample(150, random_state=1)
    iguales = sum(k_q_independiente((r.pista1, r.pista2, r.pista3), r.solucion, f123, ent, T) == kq[entren.index.get_loc(i)]
                  for i, r in zip(muestra.index, muestra.itertuples()))
    registrar("M1", "k, q (src) = independiente en 150 ítems", f"{iguales}/150", "150/150", iguales == 150)
    m = ModeloCreencia(K, Q, T)
    estados = [n for n in product(range(T + 1), repeat=3) if sum(n) <= T]
    registrar("M1", "número de estados n con n1+n2+n3 <= 10", len(estados), 286, len(estados) == 286)
    dif_h = dif_p = 0.0
    for n in estados:
        vivos = [j for j in range(len(K)) if all(K[j, i] > n[i] for i in range(3))]
        for i in range(3):
            if sum(n) >= T or not vivos:
                h = p = 0.0
            else:
                ac = [j for j in vivos if K[j, i] == n[i] + 1]
                h = len(ac) / len(vivos)
                p = np.mean([Q[j, i] for j in ac]) if ac else 0.0
            dif_h, dif_p = max(dif_h, abs(h - m.h[n, i])), max(dif_p, abs(p - m.p[n, i]))
    registrar("M1", "máx |h src - independiente| (286 estados x 3)", f"{dif_h:.1e}", "0", dif_h < 1e-12)
    registrar("M1", "máx |p src - independiente|", f"{dif_p:.1e}", "0", dif_p < 1e-12)
    registrar("M1", "S(0,0,0) = 1 (prior: ningún ítem descartado)", m.S[(0, 0, 0)], 1.0, m.S[(0, 0, 0)] == 1)
    mono = all(m.S[n] >= m.S[tuple(x + (j == i) for j, x in enumerate(n))] - 1e-12
               for n in estados if sum(n) < T for i in range(3))
    registrar("M1", "S(n) no crece al sondear más (supervivencia)", mono, True, mono)
    h0 = [round(m.h[(0, 0, 0), i], 4) for i in range(3)]
    p0 = [round(m.p[(0, 0, 0), i], 4) for i in range(3)]
    registrar("M1", "h_i(0,0,0) (informativo: las tres pistas casi iguales)", h0, "≈ parejo", max(h0) - min(h0) < 0.03)
    registrar("M1", "p_i(0,0,0) (informativo)", p0, "en [0, 1]", all(0 <= x <= 1 for x in p0))

    print("\nM2. Bellman: V_k(n) = max(0, max_i [-c + h p + (1-h) V_{k-1}(n+e_i)]) recalculado con un diccionario")
    V = {}
    for n in sorted(estados, key=sum, reverse=True):     # de atrás hacia adelante: los n con más sondeos primero
        if sum(n) >= T:
            V[n] = 0.0
            continue
        qs = [-C + m.h[n, i] * m.p[n, i] + (1 - m.h[n, i]) * V[tuple(x + (j == i) for j, x in enumerate(n))] for i in range(3)]
        V[n] = max(0.0, *qs)
    bel = BellmanBusqueda(m, T, C)
    dif = max(abs(bel._V(n, T) - V[n]) for n in estados)
    registrar("M2", "máx |V src - independiente|", f"{dif:.1e}", "0", dif < 1e-12)
    registrar("M2", "V(0,0,0)", round(V[(0, 0, 0)], 5), "> 0 si conviene empezar a buscar", True)

    print("\nM3. EFE-h1: G(a) = -beta E[R] - H[Q(o|a)], o = (acierto, fallo, sigue), R = (1-c, -c, -c); parar: G = 0")
    def g_h1(n, a, beta, ig=True):
        if a == "parar":
            return 0.0
        h, p = m.h[n, a], m.p[n, a]
        pr = np.array([h * p, h * (1 - p), 1 - h])
        R = np.array([1 - C, -C, -C])
        H = -sum(x * np.log(x) for x in pr if x > 0)
        return -beta * pr @ R - (H if ig else 0.0)
    for beta in (1, 4, 16):
        efe = AgenteEFE(m, T, C, beta)
        dif = max(abs(efe.G(n, a) - g_h1(n, a, beta)) for n in estados if sum(n) < T for a in efe.ACCIONES)
        registrar("M3", f"máx |G src - independiente|, beta = {beta}", f"{dif:.1e}", "0", dif < 1e-12)
    sin = AgenteEFE(m, T, C, 1, epistemico=False)
    dif = max(abs(sin.G(n, a) - g_h1(n, a, 1, False)) for n in estados if sum(n) < T for a in sin.ACCIONES)
    registrar("M3", "máx |G sin IG src - independiente|", f"{dif:.1e}", "0", dif < 1e-12)
    p = AgenteEFE(m, T, C, 1).probabilidades((0, 0, 0))
    registrar("M3", "softmax(-1024 G) suma 1 en (0,0,0)", round(float(p.sum()), 12), 1.0, abs(p.sum() - 1) < 1e-12)

    print("\nM4. EFE-DP: G_k(n,a) = G_1(n,a) + P(sigue) sum_a' softmax(-G_{k-1}(n',.))_a' G_{k-1}(n',a')")
    memo = {}
    def g_dp(n, a, k, beta):
        if a != "parar" and sum(n) >= T:
            return np.inf
        g = g_h1(n, a, beta)
        if a == "parar" or k <= 1:
            return g
        clave = (n, a, k)
        if clave in memo:
            return memo[clave]
        n2 = tuple(x + (j == a) for j, x in enumerate(n))
        gs = np.array([g_dp(n2, b, k - 1, beta) for b in (0, 1, 2, "parar")])
        gs = gs[np.isfinite(gs)]
        q = np.exp(-(gs - gs.min()))
        q /= q.sum()
        memo[clave] = g + (1 - m.h[n, a]) * float(q @ gs)
        return memo[clave]
    dp = AgenteEFEDP(m, T, C, 1)
    dif = max(abs(dp.G(n, a) - g_dp(n, a, T - sum(n) + 1, 1)) for n in estados if sum(n) < T for a in dp.ACCIONES)
    registrar("M4", "máx |G src - independiente|, beta = 1", f"{dif:.1e}", "0", dif < 1e-9)

    print("\nM5. Límite beta -> inf (Da Costa et al., 2023): la EFE elige lo mismo que Bellman")
    vivos = [n for n in estados if sum(n) < T]
    for nombre, agente, ref in (("EFE-h1", AgenteEFE(m, T, C, 1e9), BellmanBusqueda(m, T, C, horizonte=1)),
                                ("EFE-DP", AgenteEFEDP(m, T, C, 1e9), bel)):
        ok = 0
        for n in vivos:
            qv = {a: ref.q(n, a) for a in ref.ACCIONES}
            ok += qv[agente.actuar_determinista(n)] >= max(qv.values()) - 1e-9
        registrar("M5", f"{nombre} beta = 1e9: acción óptima de Bellman {'miope' if nombre == 'EFE-h1' else '(T)'}",
                  f"{ok}/{len(vivos)}", f"{len(vivos)}/{len(vivos)}", ok == len(vivos))

    print("\nM6. Entorno y agentes en un ítem conocido (cottage, swiss, cake -> cheese) y presupuesto del aleatorio")
    pistas = ("cottage", "swiss", "cake")
    k, q = primer_acierto_por_lista(pistas, {"cheese"}, f123, ent, T)
    registrar("M6", "k, q de cottage/swiss/cake", f"k = {k}, q = {q}", "algún q = 1 (cheese se encuentra)", max(q) == 1)
    rng = np.random.default_rng(0)
    peor = 0
    for r in bowden.itertuples():
        e = jugar(AgenteAleatorio(rng), EntornoRAT((r.pista1.lower(), r.pista2.lower(), r.pista3.lower()),
                                                  {s.strip().lower() for s in str(r.solucion).split("/")}, f123, ent, T, rng))
        peor = max(peor, e.sondeos)
    registrar("M6", "máximo de sondeos del aleatorio en los 144", peor, f"<= {T}", peor <= T)

    print("\nM7. Metáforas: novedad (P0 sobre R123) y adecuación (R2+R3, que el agente no ve)")
    f1, _ = leer_swow(rutas.SWOW_EN_R1)
    nov = Novedad(f123)
    pares = pd.read_csv(rutas.DATOS / "pares_en_v2.csv").head(50)
    sumas = [sum(nov._p0(t)[0].values()) for t in pares.topico]
    registrar("M7", "P0(.|T) suma 1 (50 tópicos)", f"[{min(sumas):.6f}, {max(sumas):.6f}]", 1.0, max(abs(s - 1) for s in sumas) < 1e-9)
    moda_cero = all(abs(nov.psi(max(nov.P[t], key=nov.P[t].get), t)) < 1e-12 for t in pares.topico)
    registrar("M7", "Psi_m(m|T) = 0 para el asociado más fuerte m", moda_cero, True, moda_cero)
    f23 = grafo_r23(rutas.SWOW_EN_R123, rutas.SWOW_EN_R1)
    vals = [x for fila in list(f23.values())[:3000] for x in fila.values()]
    registrar("M7", "fuerzas R2+R3 en (0, 1]", f"[{min(vals):.4f}, {max(vals):.4f}]", "(0, 1]", min(vals) > 0 and max(vals) <= 1)
    solap = np.mean([len(set(f1.get(t, {})) & set(f23.get(t, {}))) / max(len(f1.get(t, {})), 1) for t in pares.topico])
    registrar("M7", "fracción de asociados R1 que también salen en R2+R3 (informativo)", f"{solap:.2f}",
              "la adecuación no es independiente de la memoria: mismas personas", True)

    print("\nM8. Q-learning lineal (una semilla, c = 0.04): ¿por qué no sondea?")
    rng = np.random.default_rng(20261122)
    ql = QLearningLineal(T, C, alfa=0.01, rng=rng)
    entrenar(ql, entren, f123, ent, 3, rng)
    prefiere_parar = 0
    for r in bowden.itertuples():
        e = EntornoRAT((r.pista1.lower(), r.pista2.lower(), r.pista3.lower()), set(), f123, ent, T, rng)
        v = ql.valores((0, 0, 0), e)
        prefiere_parar += v["parar"] >= max(v[i] for i in range(3))
    registrar("M8", "ítems de Bowden en que Q(parar) >= Q(sondear) en (0,0,0)", f"{prefiere_parar}/144",
              "≈ 144/144 (por eso acierta 0)", prefiere_parar >= 140)
    registrar("M8", "pesos aprendidos (sondear: 1, n_i/T, Σn/T, f, log f; parar: 1, Σn/T)", np.round(ql.w, 3).tolist(),
              "informativo", True)


if __name__ == "__main__":
    print("Verificación independiente de datos y modelos (T = 10, c = 0.04)")
    f123, ent, v4, bowden = bloque_datos()
    bloque_modelos(f123, ent, v4, bowden)
    tabla = pd.DataFrame(RESULTADOS)
    tabla.to_csv(rutas.EXP / "verificacion_datos_modelos.csv", index=False)
    print(f"\n{tabla.ok.sum()} de {len(tabla)} comprobaciones OK  ->  exp/verificacion_datos_modelos.csv")
    for r in tabla[~tabla.ok].itertuples():
        print(f"  NO: {r.bloque} {r.que}: {r.valor} (esperado {r.esperado})")
