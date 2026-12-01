# exp2: los agentes en metáforas (ejercicios 2.1 y 2.2; H.3)

**Objetivo.** ¿Al bajar β, la EFE encuentra puentes tópico–vehículo más novedosos, aun después de controlar
la frecuencia léxica, a costa de algo de adecuación? ¿Y cómo se compara con Bellman y Q-learning, que
solo buscan novedad si se la pedimos con λ?

## Diseño (decidido contigo el 19/11)

- **B4 se omite:** no se consiguieron los datos de Roncero y de Almeida (2014). Solo pares generados.
- **Pares v2** (`exp/exp0_datos/generar_pares_v2.py`, `datos/pares_{en,es}_v2.csv`): 1,000 de
  entrenamiento + 300 de prueba por idioma, generados en SWOW R1 (k ≥ 3 asociados comunes, sin enlace
  directo T ↔ V ni en R1 ni en R123), sin palabras compartidas entre particiones. **Limitación:** SWOW no
  trae categoría gramatical; hay verbos, adjetivos y palabras funcionales (p. ej., *with–she*).
- **Memoria del agente: R1. La adecuación se evalúa en R2+R3** (R123 − R1), que el agente no ve.
- **Episodio "aceptar o seguir"** (`src/metaforas.py`): sondear la lista de T o de V; un puente es una
  palabra con enlace hacia adelante desde T y desde V; el agente guarda el mejor y decide cuándo parar.
  T = 10 sondeos, c = 0.04. Sin ruido y con ruido 0.5.
- **Valor percibido:** u = pct_a + λ·pct_Ψ (percentiles con los puentes de entrenamiento); el estado ve
  el nivel (tercio) del mejor puente; recompensa incremental U(nivel nuevo) − U(nivel previo) − c.
- **Novedad:** Ψm (principal) y −ln P₀ (secundaria), con P₀ = 0.5·P + 0.5·P² sobre R123 (lector de referencia).
- **Frecuencia:** NLF de `wordfreq` (E15).

## Prerregistro (19/11, escrito ANTES de correr)

**Agentes.** EFE-h1 y EFE-DP con λ = 0 y β ∈ {0.5, 1, 2, 4, 8, 16, ∞}; EFE-h1 β = 1 sin IG; Bellman (T) con
λ ∈ {0, 0.25, 0.5, 1} y Bellman miope (λ = 0); Q-learning lineal con λ ∈ {0, 0.25, 0.5, 1}; el agente
aleatorio (agota el presupuesto); el ancla de Schatz sobre R1 (ruido 1.0, 9 intentos, responde el primer
puente). 300 pares de prueba, 20 semillas, inglés y español, sin ruido y con ruido 0.5. Q-learning se
entrena **una vez** por idioma, ruido y λ (3 épocas con los 1,000 pares de entrenamiento), por tiempo de cómputo.

**Medidas por episodio** (sobre la respuesta): adecuación en R2+R3 (a₂₃ = A₂₃,T[w]·A₂₃,V[w]), Ψm, −ln P₀,
NLF; tasa de respuesta; sondeos. Sin respuesta: adecuación 0 y novedad faltante (se reporta la tasa).

| Ejercicio | Medida y prueba | Se espera (H.3) | Refuta |
|---|---|---|---|
| 2.1 La curva | Adecuación media contra Ψm medio, un punto por agente y configuración | Al bajar β, la EFE se mueve hacia más novedad y menos adecuación; Bellman con λ = 0 se queda en lo obvio (Ψm bajo) | La novedad de la EFE no sube al bajar β (Spearman entre β y Ψm medio por par ≥ 0) |
| 2.2 Control de frecuencia | MCO por (par, β) con β finito: Ψm ~ log₂β + NLF, IC 95% por bootstrap de pares del coeficiente de log₂β, en EFE-DP y EFE-h1 | Coeficiente < 0 con y sin NLF (una parte se explica por la frecuencia, pero queda un residuo que depende de β) | Sin NLF el IC excluye 0 y con NLF lo incluye: era solo rareza |

Lo demás (λ de Bellman y Q-learning, español, ruido, el aleatorio y el ancla) es descriptivo.

## Resultados (19/11, `exp2_metaforas.ipynb` v1; 16 min; 624,000 episodios; `tables/exp2_*.csv`, `figs/exp2_curva.*`)

- **H.3 se refuta en su forma prerregistrada.** Al bajar β la EFE **no** se mueve de forma consistente
  hacia más novedad, y la adecuación **sube** en vez de bajar:
  - 2.1, ρ(β, Ψm) por par (se esperaba < 0): inglés sin ruido −0.31 (EFE-h1) y −0.48 (EFE-DP), a favor;
    español sin ruido +0.18 y +0.17, y con ruido +0.27 y +0.19, en contra; inglés con ruido +0.08 y +0.12.
  - ρ(β, adecuación) (se esperaba > 0): negativa en los 8 casos (−0.11 a −0.39): con β bajo, más adecuación.
  - 2.2, coeficiente de log₂β sobre Ψm: solo EFE-DP en inglés sin ruido es < 0 con IC que excluye 0 (−0.011
    sin NLF y −0.011 con NLF); en los otros 7 casos el IC incluye 0. La frecuencia casi no explica la
    novedad aquí (ρ(NLF, Ψm) ≈ 0.05), así que controlarla no cambia nada.
- **Qué hace β en metáforas: lo mismo que en el RAT, gradúa la persistencia.** Con β ≤ 8 la EFE agota los
  10 sondeos (como el aleatorio) y con β ≥ 16 para pronto (4.7 a 6 sondeos, como Bellman). Al buscar más,
  se queda con el puente de más adecuación percibida entre más candidatos, y eso se transfiere a R2+R3
  (puentes con a₂₃ > 0: 0.65 contra 0.61 en inglés; 0.54 contra 0.52 en español). La novedad cambia poco
  y con signo distinto por idioma. Entre β = 0.5 y 8 las filas son casi idénticas: β satura.
- **Quien sí recorre la curva adecuación–novedad es Bellman con λ:** con λ = 1, Ψm sube de 0.90 a 1.40
  (español) y de 1.01 a 1.43 (inglés), con poca pérdida de adecuación. Q-learning sigue la misma
  dirección, más débil. El ancla da la novedad más alta entre los de λ = 0 (1.07 y 1.25), con la menor
  adecuación.
- **Lectura:** la EFE con λ = 0 no tiene preferencia por la novedad, y su término epistémico solo la hace
  seguir buscando; buscar más con un criterio de adecuación da puentes más adecuados, no más novedosos.

## Exploratorios (19/11, `exp2_exploratorio.ipynb`; NO prerregistrados; 5 semillas, otra semilla)

- **E4, EFE con preferencia por la novedad (λ > 0 en C_β): al bajar β sube la novedad, en los 24 casos
  con λ > 0** (inglés y español, con y sin ruido, EFE-h1 y EFE-DP, λ = 0.25, 0.5 y 1): ρ(β, Ψm) por par
  entre −0.07 y −0.67, todos con p < 0.05. Con λ = 0 el efecto solo aparece en inglés sin ruido (como en exp2).
- **La EFE amplifica la preferencia por la novedad respecto de Bellman con el mismo λ.** Con λ = 0.25:
  EFE-DP β = 1 llega a Ψm = 1.20 contra 0.93 de Bellman (español, sin ruido) y 1.25 contra 1.09 (inglés, sin
  ruido); con ruido, 1.06 contra 0.89 y 1.22 contra 1.10. **Y paga en adecuación**, que es el patrón que
  predecía H.3: puentes con a₂₃ > 0, 0.48 contra 0.51 (español) y 0.64 contra 0.62 (inglés; ahí no paga).
  Con λ = 1 las diferencias se achican (Bellman también busca novedad).
- **Mecanismo:** con λ > 0 hay puentes valiosos más abajo en las listas; la EFE con β bajo agota los 10
  sondeos (el término epistémico la mantiene buscando) y los encuentra; Bellman para tras 4 a 5 sondeos.
- **E5, barrido fino de β (λ = 0):** igual que en el RAT, el cambio de conducta es un salto, entre β = 12 y 16
  (de 9.6 a 4.7 sondeos), en los dos idiomas y con o sin ruido.
- **Lectura para el artículo:** H.3 prerregistrada se refuta (con λ = 0 la EFE no produce novedad por sí
  misma); pero, cuando la novedad está en las preferencias, β regula cuánto se persigue y la EFE la persigue
  más que Bellman, a costa de adecuación. Como es post hoc, se reporta como exploratorio.

## Ablación de P₀ en la medida de novedad (20/11, `exp2_ablacion_p0.ipynb`; plan 6.10; 5 semillas, otra semilla)

Mismos agentes (su percepción sigue con α = 0.5); se guarda el puente y la novedad se mide con P₀ = 0.5·P + 0.5·P² (α = 0.5)
y solo con la fuerza directa (α = 0).
- **Las dos medidas casi coinciden:** Spearman 0.977 por respuesta.
- **2.1:** misma conclusión en 11 de 16 casos; los 5 que cambian son casos con ρ ≈ 0 y no significativos con alguna de las dos
  medidas (sobre todo inglés con ruido). El patrón principal no cambia: con λ = 0.25 bajar β sube la novedad; con λ = 0 solo en inglés
  sin ruido.
- **2.2:** con α = 0 el coeficiente de log₂β es algo más negativo y excluye 0 en más casos en inglés (EFE-h1 sin ruido y EFE-DP con
  ruido); en español no cambia. Controlar NLF sigue sin cambiar nada.
- **E4:** la amplificación de la novedad por la EFE con λ = 0.25 se mantiene con las dos medidas (p. ej., español sin ruido: 1.38
  contra 1.07 de Bellman con α = 0; 1.20 contra 0.93 con α = 0.5).
- **Conclusión:** las conclusiones de exp2 no dependen de la caminata de 2 pasos en P₀. Nota: esta corrida (5 semillas) da algunos
  valores algo distintos de exp2 (20 semillas), dentro de la variación por semilla.

**20/11, ablación de P₀ v2 con 20 semillas (antes 5; decidido contigo).** Reemplaza a la v1: correlación entre medidas 0.977;
2.1 con la **misma conclusión en 14 de 16 casos** (los 2 que cambian: inglés con ruido y λ = 0, ρ ≈ 0.1, significativo solo con
α = 0); 2.2 igual que en la v1 (α = 0 algo más negativo en inglés); E4 igual (español sin ruido, λ = 0.25: 1.38 contra 1.07 con
α = 0; 1.20 contra 0.93 con α = 0.5). **Las conclusiones de exp2 no dependen de P₀.**

**20/11, exploratorios v2 con 20 semillas (antes 5; decidido contigo). CORRIGE la v1 en un punto.**
- **E4:** con λ > 0, bajar β sube la novedad en **19 de 24 casos** con p < 0.05 (no en los 24, como decía la v1 con 5 semillas).
  Los 5 que no salen significativos son todos **con ruido** (español con λ = 0.25 en EFE-h1 y EFE-DP; inglés con λ = 0.25 en las dos
  familias y con λ = 1 en EFE-DP); ninguno va en la dirección contraria. Sin ruido: 12 de 12.
- La amplificación respecto de Bellman con el mismo λ se mantiene con λ = 0.25 y 0.5 en las cuatro combinaciones (λ = 0.25:
  español 1.20 contra 0.93 sin ruido y 1.05 contra 0.90 con ruido; inglés 1.25 contra 1.09 y 1.22 contra 1.13). Con λ = 1 se achica,
  y en inglés con ruido Bellman queda por encima (1.51 contra 1.42). Las pruebas formales están en `exp/estadistica/`.
- **E5:** sin cambios (salto entre β = 12 y 16).

**Cómo se reporta el exploratorio E4 (20/11, decidido contigo):** como efecto **robusto sin ruido y parcial con ruido**, con sus
números: al bajar β sube la novedad en 12 de 12 casos sin ruido y 7 de 12 con ruido (19 de 24); frente a Bellman con el mismo λ,
la EFE da más novedad en 7 de 12 contrastes, ninguno en inglés con ruido. Se presenta como límite del exploratorio.

## Etiqueta de las figuras (23/11, `exp2_graficas.py`)

El eje de la adecuación ya no dice "R2+R3" sino "adecuación media (parte oculta de la red)", como en el artículo. Se cambió
en los dos notebooks (solo esa línea) y las figuras `exp2_curva.*` y `exp2_E4_curva_lambda.*` se regeneraron con
`exp2_graficas.py`, que repite el mismo código de graficación sobre `tables/exp2_resumen.csv` y
`tables/exp2_exploratorio_resumen.csv` (20 semillas), sin volver a simular. Los datos graficados no cambian.

Además (23/11), `exp2_graficas.py` genera versiones por idioma (`exp2_curva_en/_es.*`, `exp2_E4_curva_lambda_en/_es.*`, 1 × 2
paneles: sin ruido y ruido 0.5), porque el artículo deja el inglés en el cuerpo y el español en el anexo.
