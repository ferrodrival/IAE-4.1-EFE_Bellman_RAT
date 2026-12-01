# exp1: los agentes en el RAT

**Objetivo.** Comparar EFE-h1, EFE-DP, EFE sin término epistémico, Bellman, Q-learning y la
activación propagada (ancla) en el RAT: aciertos, sondeos, alternancia de pistas y semejanza con
las personas (H.1, H.2 y H6; ejercicios 1.1 a 1.5 del plan).

**Estado (19/11).** Solo el runOne del núcleo; exp1 propiamente dicho se corre después de la sesión
de revisión del código contigo. Bowden no se ha tocado con ningún agente.

## Núcleo (decidido contigo el 19/11)

- `src/pomdp_busqueda.py`: el POMDP de la sección 2.2. Estado de creencia n = (n1, n2, n3); sondear
  la pista i devuelve su siguiente asociado hacia adelante (SWOW-EN R123, por fuerza) y la prueba
  t(w); el episodio acaba en el primer t = 1, al rendirse o al agotar T (adivinanza de Schatz).
- **Creencia:** distribución conjunta empírica, estimada con los ítems de entrenamiento v4, del
  lugar de la **primera palabra que pasa la prueba** en cada lista (k) y de si es la solución (q).
  Se estima eso, y no el lugar de la solución, porque el agente solo ve t(w): así los falsos
  positivos entran de forma exacta.
- `src/agente_bellman.py`: Bellman exacto sobre n (horizonte T) y miope (horizonte 1).
- `src/agente_efe.py`: EFE-h1 con C_β ∝ exp(β R), R = 1 − c (acierto), −c (fallo o sigue), 0
  (rendirse); IG = entropía del resultado (ambigüedad 0); precisión 1024 al elegir.
- T = 10, c = 0.01; recuperación determinista (el ruido 0.5 viene después).

## Bitácora

**19/11, runOne del núcleo (`runOne_nucleo.ipynb`; solo ítems generados de prueba).**
- La creencia: el 71.1% de los ítems de entrenamiento tiene alguna palabra que pasa la prueba en
  los primeros 10 lugares de alguna lista; de esos aciertos, solo el **63.0% es la solución** (el
  resto son falsos positivos). En n = (0, 0, 0), h ≈ 0.08 por pista y p entre 0.50 y 0.62.
- **Cordura β → ∞: OK.** EFE-h1 elige una acción óptima del Bellman miope en el 100% de los 220
  estados.
- **Brecha por β (avance de PE1):** con el término epistémico, la coincidencia con el Bellman
  miope baja de forma gradual al bajar β: 0.995 (β = 16), 0.964 (8), 0.927 (4), 0.900 (2), 0.882
  (1) y 0.859 (0.5). Es la forma que predice H1.
- **Sin el término epistémico, EFE-h1 = Bellman miope para cualquier β** (100% en todos): sin IG,
  β solo escala G y no cambia el orden de las acciones. Es analítico y conviene decirlo en el
  artículo: en esta tarea, todo el efecto de β pasa por el término epistémico.
- **Problema del piloto:** con c = 0.01 **nadie se rinde antes de tiempo**. Bellman (T) sondea en
  los 220 estados; todos los agentes gastan el presupuesto cuando no aciertan. En los 408 ítems
  generados de prueba todos quedan casi iguales: acierto 0.33, 7.3 sondeos, recompensa 0.26. Con
  esta configuración, "menos sondeos" (H.2) solo puede salir de encontrar antes el acierto, no de
  rendirse antes.

**19/11, agentes que faltaban.** `src/agente_efe_dp.py` (EFE-DP: recursión de E9 con el término
epistémico; precisión 1 en la recursión y 1024 al elegir), `src/agente_qlearning_lineal.py` (rasgos
observables, entrenado con los ítems de entrenamiento v4), ruido de recuperación en
`EntornoRAT` (ruido nuevo en cada sondeo) y `src/metricas_estrategia.py` (ARC e índice de Smith).
- **Cordura de EFE-DP: OK.** Con β → ∞ coincide con el Bellman de horizonte T en el 100% de los
  estados (prueba en `test/test_nucleo.py`); con β = 1 se aparta en el 8 a 11% de los estados.
- **Q-learning lineal, error de diseño corregido:** con el rasgo log(fuerza) sin escalar (≈ −5)
  aprendía a rendirse casi siempre (acierto 0.7%); centrado y escalado, con 3 épocas y α = 0.01,
  rinde como Bellman con c = 0.01 (0.326 de acierto). Con más épocas empeora (límite del modelo
  lineal). Elegido con ítems generados, nunca con Bowden.

**19/11, piloto del costo (`piloto_costo.ipynb` v2; 408 ítems generados de prueba; c de 0.01 a
0.05, con y sin ruido 0.5).** Tablas en `tables/piloto_costo.csv`, figura en `figs/piloto_costo.pdf`.
- **Cuándo rendirse se vuelve una decisión real** (Bellman T se rinde antes de agotar T):
  determinista: nunca con c ≤ 0.02; en el 57% de los ítems con c = 0.03 y 0.04; desde el inicio
  con c = 0.05 (0 sondeos). Con ruido 0.5: nunca con c ≤ 0.03; en el 65% con c = 0.04; desde el
  inicio con 0.05.
- **β gradúa la persistencia:** EFE con β = 1 nunca se rinde (con cualquier c); con β = 16 se
  rinde cuando c ≥ 0.04 (determinista); con β = ∞ hace lo mismo que el Bellman miope.
- **Estrategia (ARC):** EFE-DP con β = 1 alterna fuerte en todos los costos (ARC ≈ −0.58 sin ruido
  y −0.42 con ruido); Bellman miope y EFE-h1 con β = ∞ se agrupan (ARC ≈ +0.5 sin ruido); Bellman
  (T) se agrupa con c ≤ 0.02 (+0.49) y alterna cuando se rinde (−0.14). Es la dirección de H.2,
  por ahora solo en ítems generados.
- **Q-learning lineal falla con c ≥ 0.03:** aprende a rendirse (acierto 0.19 con c = 0.03 sin
  ruido; 0 con c = 0.04, y 0 desde c = 0.03 con ruido).

## Prerregistro de exp1 (19/11, escrito ANTES de correr cualquier agente sobre Bowden)

**Configuración fija.** T = 10, **c = 0.04** (decisión 25), creencia = distribución conjunta empírica de
los ítems de entrenamiento v4 (una para recuperación determinista y otra para ruido 0.5); SWOW-EN
R123 en minúsculas; ítems: los 144 de Bowden y Jung-Beeman (2003) y el subconjunto de 101
cubiertos (las tres pistas con enlace a la solución). Dos versiones: recuperación determinista y
con ruido 0.5. 20 semillas (`SeedSequence(20261122).spawn(20)`); Q-learning se reentrena en cada
semilla con los ítems de entrenamiento v4.

**Agentes.** Bellman (T) y miope; EFE-h1 y EFE-DP con β ∈ {0.5, 1, 2, 4, 8, 16, ∞}; EFE-h1 y EFE-DP
con β = 1 sin término epistémico; Q-learning lineal con c = 0.04 y, como referencia, con c = 0.01;
ancla de Schatz con ruido 1.0 (5 y 9 intentos) y 0.5 (4 y 6 intentos), que no usa el entorno.

**Agentes foco** (la familia de las pruebas): EFE-DP β = 1, EFE-h1 β = 1, Bellman (T), Bellman
miope, EFE-h1 β = 1 sin IG, Q-learning lineal (c = 0.04) y el ancla (ruido 1.0, 9 intentos).

| Ejercicio | Medida y prueba | Se espera (plan) | Se espera por el piloto | Refuta |
|---|---|---|---|---|
| 1.1 Aciertos y costo | Acierto y sondeos por ítem; Wilcoxon + Holm (EFE-DP β = 1 y EFE-h1 β = 1 contra Bellman (T), Q-learning y el ancla: 6 pruebas por medida); A12 | EFE ≈ Bellman > Q-learning ≥ ancla en aciertos; **la EFE usa menos sondeos** (H.2) | Con β = 1 la EFE no se rinde: **acierta un poco más que Bellman y sondea más**; Q-learning (c = 0.04) acierta 0 con 0 sondeos | Q-learning igual o mejor; la EFE no usa menos sondeos que Bellman (H.2 se refuta en sondeos si la EFE sondea más) |
| 1.2 Estrategia | ARC por ítem contra 0 y Smith observado contra azar (Wilcoxon + Holm sobre los agentes foco) | **EFE con ARC < 0** (alterna); Q-learning y el ancla > 0 | EFE-DP β = 1: ARC ≈ −0.5; Bellman miope y EFE β = ∞: ≈ +0.5 | La EFE no alterna con ninguno de los dos índices |
| 1.3 Semejanza humana | R² y MSE por 12 grupos; Spearman por ítem con IC bootstrap, contra el % a 7 s y a 15 s | La EFE ≥ el ancla, dentro de r = 0.3 a 0.52 | Sin dato (el piloto no tiene personas) | La EFE acierta pero no correlaciona con las personas |
| 1.4 Brecha EFE–Bellman | M2 sobre los 220 estados (EFE-h1 contra miope, EFE-DP contra T) y sobre los estados visitados en Bowden | 100% con β → ∞; baja de forma gradual al bajar β | Igual (núcleo) | No coincide con β → ∞: error de implementación |
| Orden global | Friedman + Nemenyi sobre el acierto por ítem de los agentes foco | — | — | — |

α = 0.05 tras Holm. Lo que no está en esta tabla se reporta como exploratorio. El ejercicio 1.5
(español) va después, con los ítems generados de SWOW-RP.

## Resultados de exp1 (19/11, `exp1_rat.ipynb` v1; 10 min; tablas `tables/exp1_*.csv`, figuras `figs/exp1_*`)

Contra el prerregistro (144 ítems; los 101 dan lo mismo en dirección):
- **1.1 Aciertos.** Determinista: EFE-DP β = 1 41.2, EFE-h1 β = 1 41.5, Bellman (T) 39.6 (n. s.); con
  ruido 0.5 la EFE supera a Bellman (40.2 contra 31.2; p_Holm < 0.001; A12 = 0.63). Q-learning (c = 0.04)
  0 (se rinde siempre; con c = 0.01, 43.4). **El ancla (ruido 1.0, 9 intentos) es la que más acierta**
  (45.0; personas a 15 s: 44.2): n. s. contra la EFE sin ruido, mejor que la EFE con ruido (p_Holm =
  0.009). La predicción "EFE ≈ Bellman > Q-learning ≥ ancla" se cumple a medias: el ancla no es la peor.
- **1.1 Sondeos: H.2 ("menos sondeos") se refuta,** como anticipó el piloto. La EFE con β ≤ 8 nunca se
  rinde y sondea más que Bellman (8.2 contra 6.9 sin ruido; 8.3 contra 5.4 con ruido; A12 0.82 a 0.93)
  y que el ancla (7.3). Bellman (T) se rinde antes en el 69% (sin ruido) y el 77% (con ruido) de los ítems.
- **1.2 Estrategia.** EFE-DP β = 1 **alterna**: ARC −0.56 (sin ruido) y −0.43 (con ruido); Smith 4% a 6%
  contra 23% a 26% de azar (p_Holm < 0.001). EFE-h1 β = 1 **no alterna** (ARC +0.11 y ≈ 0). Bellman (T)
  alterna solo con ruido (−0.38); Bellman miope y EFE sin IG se agrupan (ARC +0.37 a +0.53). Ancla ≈
  azar (n. s.). Personas (Smith et al.): 42.8% contra 40.6%, levemente agrupado; ningún agente reproduce eso.
- **1.3 Semejanza humana.** Todos los agentes que aciertan algo tienen R² por grupos de 0.92 a 0.97 (15
  s) y Spearman de 0.48 a 0.64, por encima de la banda 0.30 a 0.52. El mejor es el ancla (ρ = 0.64 y
  MSE = 0.30 a 15 s); la EFE β = 1 da ρ = 0.58, con IC que se solapa con los demás. "EFE ≥ ancla" no
  se sostiene; lo más probable es que la dificultad la ponga la red (SWOW) y no la política.
- **1.4 Brecha EFE–Bellman.** Cordura β → ∞: 100% en las dos versiones. EFE-h1 contra miope baja de forma
  gradual (0.905 con β = 16 a 0.773 con β = 0.5, sin ruido). **EFE-DP contra T no es gradual:** se queda
  en 0.73 a 0.76 para todo β ≤ 16 y salta a 1.0 con β = ∞. En los estados visitados la coincidencia es
  menor (0.43 a 0.53 con β ≤ 8).
- **Orden global (Friedman + Nemenyi):** ancla < EFE-h1 ≈ EFE-DP < Bellman (T) < Bellman miope ≈ EFE sin IG
  < Q-learning (rango 1 = acierta más). Con ruido, la EFE está por encima de Bellman (T) más allá de la CD.
- **Inesperado:** EFE-DP β = 1 sin IG acierta menos que Bellman miope (28.6 y 20.4 contra 29.2 y 30.8):
  sin IG, la recursión con precisión 1 no equivale a Bellman (T) (M2 = 0.65). Avisos de "media de un
  corte vacío" vienen de Q-learning (sin sondeos) y son inofensivos. Las etiquetas de la figura acierto
  contra sondeos se enciman (cosmético).

## Prerregistro de 1.5, español (19/11, escrito ANTES de correr)

**Qué se compara.** El mismo procedimiento sobre dos redes: los ítems generados de prueba en inglés (408,
SWOW-EN R123) y en español rioplatense (393, SWOW-RP R123), ambos de exp0 v4 (misma estratificación P ×
NLF). Así lo único que cambia es la red y el idioma. En español no hay datos humanos, así que no hay
1.3. Cada idioma tiene su creencia (ítems de entrenamiento de su idioma) y su Q-learning. Sin ponderar
por `peso` (en español una sola celda quedó corta, peso 1.14).

**Agentes:** Bellman (T) y miope; EFE-h1 y EFE-DP con β = 1 y 16; EFE-h1 β = 1 sin IG; Q-learning lineal
(c = 0.04 y, de referencia, 0.01); el agente aleatorio; el ancla (ruido 1.0, 9 intentos) sobre la red
de cada idioma. T = 10, c = 0.04, sin ruido y con ruido 0.5, 20 semillas (`exp1_es`).

| Medida | Se espera (H6) | Refuta |
|---|---|---|
| Orden de los agentes por acierto (rangos medios de Friedman de los agentes foco + aleatorio) | Se mantiene: τ de Kendall entre los dos idiomas > 0 | τ ≤ 0 (el orden se invierte) |
| EFE (β = 1) contra Bellman (T), acierto | Misma dirección en los dos idiomas | La dirección se invierte con p_Holm < 0.05 en un idioma |
| EFE (β = 1) contra Bellman (T), sondeos | La EFE sondea más en los dos (como en Bowden) | Bellman sondea más con p_Holm < 0.05 |
| ARC de EFE-DP β = 1 | < 0 en los dos | ≥ 0 en un idioma |

Wilcoxon por ítem con Holm dentro de cada idioma y versión (4 pruebas: EFE-DP y EFE-h1 contra Bellman
(T), en acierto y en sondeos). Lo demás es descriptivo.

## Exploratorios de exp1 (19/11, `exp1_exploratorio.ipynb`; NO prerregistrados; otra semilla)

- **E1, qué pasó con H.2.** Bellman (T) se rinde siempre en el mismo punto: tras 8 sondeos sin ruido y
  tras 7 con ruido (con ruido la creencia es más pesimista hacia el final). Hasta ese punto la EFE y
  Bellman encuentran casi lo mismo (sin ruido, 33.1 contra 34.0 de 144 hasta el sondeo 8; con ruido, 31.4
  contra 30.9 hasta el 7). **Toda la ventaja de la EFE sale de los sondeos que Bellman no hace**: con
  ruido, +5.8 aciertos en los sondeos 8 a 10 y +1.6 en adivinanzas; sin ruido, +2.3 en los sondeos 9 y
  10. La EFE no busca mejor: **persiste**. Con c = 0.04 esa persistencia le cuesta recompensa (≈ −0.04
  contra ≈ 0 de Bellman), que es justo lo que Bellman optimiza.
- **E2, ARC por resuelto / no resuelto.** EFE-DP alterna en los dos (sin ruido: −0.68 resueltos y −0.52
  no resueltos; con ruido: −0.33 y −0.41). EFE-h1 β = 1: agrupa en los resueltos sin ruido (+0.33) y
  alterna en los resueltos con ruido (−0.41). El aleatorio queda en ≈ 0. Davelaar: en las personas ARC < 0
  en los ensayos resueltos; EFE-DP lo reproduce en las dos versiones, EFE-h1 solo con ruido.
- **E3, agente aleatorio (elige pista al azar y nunca se rinde): acierta tanto como la EFE** (42.1 y 40.8
  de 144, contra 41.4 y 41.9 de EFE-DP β = 1) y más que Bellman (39.7 y 34.1). Su ρ con las personas (0.57
  y 0.60 a 15 s) **no se distingue de ningún agente** (IC de la diferencia incluye 0), salvo el ancla, que
  queda apenas por encima a 15 s sin ruido (IC [0.001, 0.147]). El acierto por ítem del aleatorio
  correlaciona 0.84 a 0.95 con el de los demás agentes. **Conclusión exploratoria:** en esta tarea, con T
  = 10, qué pista sondear casi no importa (la creencia da h ≈ 0.08 parejo para las tres pistas); lo que
  decide el acierto es cuánto se persiste, y la semejanza con las personas la pone la red SWOW, no la
  política.

## Resultados de 1.5, español (19/11, `exp1_es.ipynb`; 10 min; `tables/exp1_es_*.csv`)

- **H6 se sostiene.** Orden de los agentes por acierto (rangos de Friedman): τ de Kendall entre inglés y
  español = **1.00** sin ruido (p = 5e-5) y **0.86** con ruido (p = 0.002). En los dos idiomas: ancla
  primero; EFE-h1 ≈ EFE-DP ≈ aleatorio; luego Bellman (T), Bellman miope y EFE sin IG; Q-learning último.
- **Las direcciones prerregistradas se mantienen** (todas con p_Holm ≤ 0.001): la EFE acierta más que
  Bellman (T) (sin ruido, 0.285 contra 0.244 en español y 0.333 contra 0.284 en inglés; con ruido, 0.263
  contra 0.184 y 0.304 contra 0.187) y sondea más (7.7 contra 5.1 a 6.4); el ARC de EFE-DP β = 1 es < 0
  en los dos (−0.58 a −0.59).
- En español todos aciertan unos 4 puntos menos que en inglés (la red RP es más chica).
- **Observación:** la estrategia de los agentes deterministas (Bellman, EFE-h1 con β alto) cambia mucho
  entre idiomas y entre corridas (p. ej., Bellman (T) con ruido: ARC = +1.00 en inglés generado, −0.97
  en español, −0.38 en Bowden). Como la creencia da h casi igual a las tres pistas, pequeñas diferencias
  en h deciden qué pista prefiere: su estrategia es frágil. La de EFE-DP es estable (−0.56 a −0.59 en
  todo). Q-learning (c = 0.04) en español sondea a veces (acierto 0.005).

## Robustez de la estrategia ante la creencia (19/11, `exp1_robustez.ipynb`; exploratorio)

K = 10 creencias por bootstrap de los ítems de entrenamiento (con ruido, además, cada una con su sorteo
de recuperaciones); 5 semillas por creencia; 144 ítems de Bowden.
- **EFE-DP β = 1 alterna con las 10 creencias, en las dos versiones** (ARC < 0 en 10/10; media −0.31 sin
  ruido y −0.43 con ruido; DE entre creencias 0.22 y 0.11). Con β = 16, 9/10 y 10/10.
- **La estrategia de Bellman depende de la creencia:** Bellman (T) da ARC entre −0.58 y +0.75 sin ruido
  (DE 0.46; < 0 en 3/10) y entre −0.10 y +1.00 con ruido (DE 0.42). Bellman miope, entre −1.04 y +1.00.
  Basta que h(0,0,0) cambie en el tercer decimal para que cambie la pista que prefiere en el inicio.
- **También el acierto es más estable en la EFE:** DE entre creencias de 0.008 a 0.019 (EFE β = 1)
  contra 0.032 a 0.035 (Bellman (T)) y 0.030 a 0.069 (Bellman miope y EFE sin IG).
- EFE-h1 (horizonte 1) no tiene una estrategia estable (ARC < 0 en 2/10 y 6/10 creencias): la
  alternancia estable es de la EFE que planifica varios pasos.

## Encuadre para el artículo (19/11, decidido contigo: la EFE es la aportación principal)

Lo que la EFE aporta, con la evidencia de exp1 (sin exagerar lo que no mostró):
1. **Un solo objetivo y un solo parámetro.** β lleva de Bellman (β → ∞; coincidencia del 100%, verificada
   en todas las versiones) a un buscador que persiste porque valora la información. No hace falta una
   regla de parada ad hoc: la persistencia sale del término epistémico, y la ablación lo confirma (sin IG,
   EFE-h1 = Bellman miope de forma analítica, y acierta 20 a 25% en vez de 28 a 29%).
2. **Una estrategia que sale del objetivo y es robusta.** EFE-DP alterna entre pistas en Bowden, en los
   ítems generados en inglés y en español, sin ruido y con ruido, y con las 10 creencias bootstrap. Es la
   primera derivación de la alternancia (Smith et al., 2013; Davelaar, 2015) a partir de un objetivo
   normativo (hueco de la tabla 2.1). La estrategia de Bellman, en cambio, es arbitraria: la decide el
   ruido de estimación de la creencia.
3. **Robustez ante el ruido de recuperación** (el caso realista, Schatz et al.): con ruido 0.5 la EFE
   mantiene el acierto (40 de 144) y Bellman cae (31), y el orden se repite en español (H6, τ = 1.00 y 0.86).
4. **Límites honestos:** la ventaja en aciertos es persistencia, no mejor búsqueda (el agente aleatorio
   que nunca se rinde acierta igual); la persistencia cuesta recompensa con c = 0.04 (Bellman es óptimo en
   su propio criterio); la semejanza con las personas la pone la red SWOW (todas las políticas dan ρ ≈ 0.6);
   H.2 "menos sondeos" se refutó.

## Variante: ¿puede importar qué pista sondear? (19/11, `exp1_variante.ipynb`; exploratorio)

Creencia con rasgo observable (`src/creencia_rasgo.py`: nivel de la fuerza del siguiente asociado, por
tercios por lugar) y presupuesto T = 5, por separado y juntos; determinista; Bowden y 408 generados; 20
semillas. Cordura β → ∞ verificada en `test/test_rasgo.py`.
- **Resultado nulo: ningún agente le gana al aleatorio en acierto** en ninguna de las 8 combinaciones
  (T = 10 o 5, con o sin rasgo, Bowden o generados; p_Holm ≥ 0.52 para la EFE). Con T = 5 nadie se
  rinde y todos aciertan ≈ 0.18 a 0.20.
- **Por qué:** el rasgo sí cambia h (0.070, 0.074 y 0.088 en n = 000 del nivel bajo al alto), pero p va
  al revés (0.78, 0.57 y 0.52): cuando el siguiente asociado es fuerte, es más probable que pase la prueba
  pero menos que sea la solución (falsos positivos). El producto h·p (lo que importa para acertar) queda
  casi igual entre niveles (0.054, 0.042 y 0.046).
- En recompensa, con T = 10 los que se rinden (Bellman, EFE-DP β = 16) superan al aleatorio, que paga
  todos los sondeos; con T = 5 nadie se distingue.
- Con el rasgo, la estrategia la decide el rasgo y EFE-DP deja de alternar (ARC ≈ 0); con la creencia
  aproximada (h depende solo de b_i), Bellman con rasgo rinde algo **menos** que sin rasgo en los generados.
- **Conclusión (refuerza E3):** en el RAT sobre SWOW, con la información que el agente puede observar, qué
  pista sondear no cambia el acierto. Lo que distingue a los agentes es cuándo parar y la forma de la
  búsqueda (alternar o agrupar).

## Barrido fino de β (19/11, `exp1_barrido_fino.ipynb`; exploratorio)

β ∈ {1, 4, 8, 10, 12, 14, 16, 20, 24, 32, ∞}; Bowden; 20 semillas.
- **En la regla de decisión, β gradúa de forma suave:** la fracción de estados en que la EFE elige parar
  crece poco a poco (sin ruido: 0 hasta β = 12, 1.4% con 14, 1.8% con 16 a 20, 3.2% con 24, 4.5% con 32 y 9 a
  10% con ∞) y M2 de EFE-h1 sube de 0.79 (β = 1) a 0.93 (β = 32) y 1.00 (∞).
- **En la conducta, el cambio es un salto:** la fracción de ítems en que se rinde pasa de 0 a 69% entre β =
  12 y 14 sin ruido, y entre 24 y 32 con ruido (EFE-DP: 0 → 69%; EFE-h1: 0 → 9%). Motivo: los estados en que
  conviene parar están al final del presupuesto (tras 7 u 8 sondeos fallidos), y casi todos los episodios
  que fallan pasan por ellos; basta que uno cambie de acción para que cambie la conducta en el 69% de los ítems.
- **El umbral depende del ruido:** con ruido la EFE persiste hasta β más altos (la creencia es más
  pesimista, pero el término epistémico también vale más).
- **El acierto casi no cambia con β finito** (0.27 a 0.29 sin ruido; 0.29 a 0.31 con ruido) y solo cae con
  β = ∞ (0.20 a 0.22): con c = 0.04 persistir rinde sobre todo con ruido.
- La alternancia de EFE-DP se mantiene en todo β finito (ARC −0.49 a −0.59 sin ruido; −0.37 a −0.47 con
  ruido) y desaparece con β = ∞.

## Q-learning mejorado: prerregistro (20/11, escrito ANTES de correr `exp1_ql_mejorado.ipynb`)

**Por qué.** Con c ≥ 0.03 el Q-learning lineal aprende a rendirse siempre. Se intenta una versión mejor, decidido
contigo: si no alcanza el criterio, se reporta como límite del RL lineal sin intentar más.
**Cambios** (`src/agente_qlearning_mejorado.py`): trazas de elegibilidad (Q(λ) de Watkins), más rasgos (sondeos
totales en un código uno-de-T, si la pista es la misma que la anterior, si la pista no se ha sondeado, interacción
fuerza × presupuesto restante), inicialización optimista del valor de sondear y α que decae.
**Selección sin fuga:** los hiperparámetros (λ de las trazas ∈ {0, 0.8}, inicialización ∈ {0, 0.5}, épocas ∈ {3, 10})
se eligen por la recompensa media (c = 0.04) en una **validación** formada por el 20% de los ítems de entrenamiento v4
(separados por solución), nunca con los de prueba ni con Bowden. Sin ruido y con ruido 0.5, por separado.
**Criterio de éxito (c = 0.04, 408 ítems generados de prueba, 20 semillas):** no rendirse siempre (fracción que se
rinde antes < 0.99) **y** acierto ≥ el de Bellman (T) − 0.03. Si lo cumple, se corre sobre Bowden; si no, queda como límite.

## Q-learning mejorado: resultados (20/11, `exp1_ql_mejorado.ipynb`; 4 min)

- **No cumple el criterio, en ninguna versión → queda como límite del RL lineal** (decidido contigo; no se corre sobre Bowden).
  Con c = 0.04, en los 408 generados: acierto 0.003 (sin ruido) y 0.000 (con ruido), contra 0.284 y 0.211 de Bellman (T);
  se rinde antes en el 99.5% y el 99.8% de los ítems.
- En la validación, 6 de las 8 configuraciones aprenden a rendirse siempre; solo con inicialización optimista (0.5) sondea
  algo (hasta 1.3 sondeos y 4% de acierto con trazas y 3 épocas), pero eso da **menos** recompensa que rendirse, así que la
  selección por recompensa elige rendirse (sin ruido) o casi (con ruido).
- **Por qué es difícil:** con c = 0.04 buscar vale muy poco más que rendirse incluso para el óptimo (recompensa de Bellman
  0.040 sin ruido y 0.013 con ruido, contra 0 de rendirse). Para un aprendiz sin modelo, con estimaciones ruidosas de un +1
  raro, la opción segura de valor 0 gana. La EFE no tiene ese problema porque valora la información.

## Variante con rasgo, CON ruido 0.5 (20/11, `exp1_variante_ruido.ipynb`; exploratorio)

Creencia con rasgo estimada simulando la recuperación ruidosa (`ModeloRasgoRuido`, 10 muestras por ítem); 20 semillas.
- **Con T = 10 la EFE le gana un poco al aleatorio en Bowden**, con o sin rasgo: 0.303 a 0.310 contra 0.283 (A12 0.57 a 0.60;
  p_Holm 0.002 a 0.04). En los generados, solo EFE-h1 con rasgo (0.319 contra 0.300; p_Holm 0.04). Con T = 5 nadie se distingue.
- **El rasgo casi no agrega acierto** (0.305 con rasgo contra 0.304 sin rasgo en EFE-DP, Bowden): como sin ruido, h sube con el
  nivel (0.061, 0.075, 0.086) pero p baja (0.68, 0.59, 0.55) y h·p queda casi igual.
- **El rasgo sí mejora la recompensa de Bellman** con ruido (Bowden: 0.019 contra −0.003; generados: 0.031 contra 0.008): le
  ayuda a decidir cuándo rendirse.
- **Hipótesis para la pequeña ventaja de la EFE con ruido** (que sin ruido no aparecía): la creencia con ruido hace que h_i(n)
  baje rápido con n_i, así que la EFE reparte los sondeos entre las pistas y aprovecha los primeros asociados de cada una; el
  aleatorio a veces insiste en una misma pista. Queda como hipótesis.

## S6: prueba beta-binomial de Schatz et al. contra el ancla (20/11, `exp1_s6.ipynb`; `tables/exp1_s6.csv`)

10,000 muestras humanas simuladas; p = fracción en que se invierte el orden por MSE (12 grupos); Holm por versión y tiempo.
- **El ancla siempre tiene menor MSE** que los agentes (es la única calibrada con personas: sus intentos se eligieron así).
- **A 7 s la diferencia es significativa** en casi todo (p_Holm ≤ 0.009; excepción: Bellman con ruido, p = 0.34). Ojo: a 7 s
  los agentes, con T = 10, aciertan bastante más que las personas (≈ 41 contra 32.9), y el MSE castiga ese nivel.
- **A 15 s (donde el nivel de los agentes coincide con el humano) no es significativa** tras Holm para la EFE ni para el
  aleatorio (p_Holm 0.06 a 0.17); sí para Bellman con ruido (p_Holm < 0.001: se rinde y acierta de menos).
- **Lectura:** con la prueba de Schatz et al., la EFE no se distingue del ancla a 15 s, pero tampoco la supera; consistente con
  1.3 y con E3 (la semejanza la pone la red).

**20/11, robustez v2 con 20 creencias (antes 10; decidido contigo). Reemplaza a la v1 y la confirma.** EFE-DP β = 1 alterna con
las **20 de 20** creencias en las dos versiones (ARC medio −0.33 sin ruido y −0.47 con ruido; DE 0.19 y 0.09). Bellman (T) alterna
solo con 7 de 20 (sin ruido) y 3 de 20 (con ruido), con ARC entre −0.58 y +1.00. El acierto de EFE-DP varía menos entre creencias
(DE 0.013 y 0.009) que el de Bellman (T) (0.033 y 0.035).

## 1.5 con la dificultad relativa como covariable (DESIGN 15): prerregistro (20/11, escrito ANTES de correr `exp1_es_covariable.ipynb`)

**Pregunta.** En 1.5 todos los agentes aciertan unos 4 puntos menos en español. ¿Se explica por dónde queda la solución en las
listas de asociados de las pistas (lo que el agente recorre), o es otra cosa de la red?
**Cómo.** Con los aciertos por ítem ya guardados de 1.5 (408 generados en inglés y 393 en español; promedio sobre 20 semillas),
por agente y versión: MCO acierto ~ español (0/1), sin y con covariables. Las covariables son el número de pistas con enlace hacia
adelante a la solución (`n_adelante`, 0 a 3) y su rango relativo medio en esas listas (`rango_rel_medio`; 1 si no hay enlace). IC 95%
del coeficiente de español por bootstrap de ítems dentro de cada idioma.
**Se espera:** como el rango relativo medio es casi igual en los dos idiomas (0.195 y 0.199), que el coeficiente de español **no
cambie mucho** al controlar (la diferencia no vendría del lugar de la solución). Si el coeficiente se acerca a 0 con las covariables,
la diferencia entre idiomas se explica por la dificultad relativa.

**Resultados (20/11, `exp1_es_covariable.ipynb`; `tables/exp1_es_covariable.csv`).**
- En los ítems de prueba, casi todas las pistas tienen enlace hacia adelante con la solución (n_adelante = 3 en 800 de 801 ítems), así
  que la covariable que cuenta es el rango relativo: 0.188 en inglés y 0.202 en español (la solución queda un poco más abajo en las listas
  en español).
- **La predicción se refuta: la covariable sí explica la diferencia.** Sin covariables, español da entre 3 y 5 puntos menos en los agentes
  que no se rinden (EFE −0.048 y −0.051; aleatorio −0.048; ancla −0.038, sin ruido). Con el rango relativo, el coeficiente baja a entre
  −0.008 y +0.003 (alrededor de 90% menos), en todos los agentes y versiones.
- **Matiz:** a nivel de ítem, la diferencia entre idiomas ya era incierta sin covariables (todos los IC incluyen 0, aunque por poco).
- **Lectura:** los agentes no rinden peor en español por el idioma en sí, sino porque en SWOW-RP la solución de los ítems generados queda
  algo más abajo en las listas que recorren. Cierra el pendiente de la decisión 15.

## Título de la figura acierto–sondeos (23/11, `exp1_graficas.py`)

El título de cada panel de `figs/exp1_acierto_sondeos.*` ya no dice "144 ítems" (pedido para el artículo). Se cambió esa
línea en `exp1_rat.ipynb` y la figura se regeneró con `exp1_graficas.py`, que repite el mismo código sobre
`tables/exp1_resumen.csv` (conjunto de los 144 ítems, 20 semillas), sin volver a simular. Los datos no cambian.
