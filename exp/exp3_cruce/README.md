# exp3: el cruce RAT–metáforas (H5)

**Pregunta (PE5).** ¿El β que mejor resuelve el RAT es el mismo que da metáforas más novedosas? En las personas
el RAT y las metáforas novedosas **se correlacionan de forma positiva** (Kenett et al., 2014).

## Prerregistro (19/11, escrito ANTES de correr exp3, pero DESPUÉS de ver exp1 y exp2)

**Diseño (decidido contigo el 19/11), primero en inglés (español pendiente):**
- **Individuos, a la manera de Kenett et al.:** cada individuo es un (β, k), con β ∈ {1, 4, 8, 10, 12, 14,
  16, 20, 24, 32, ∞} y k = 0..9 una "experiencia" distinta. Su creencia en el RAT sale de un remuestreo
  bootstrap de los ítems de entrenamiento, y la de metáforas, de un remuestreo de los pares de
  entrenamiento; la semilla de sus corridas también es propia. Son 110 individuos por familia (EFE-h1 y
  EFE-DP) y por versión (sin ruido y con ruido 0.5).
- **Medidas por individuo:** acierto en los 144 ítems de Bowden; novedad media (Ψm) en los 300 pares de
  prueba con λ = 0 (principal) y con λ = 0.25 (secundaria); también la adecuación (a₂₃ > 0).
- **Estadística:** Spearman entre individuos (acierto RAT contra Ψm), con IC 95% por bootstrap de
  individuos; también la correlación **dentro de β** (rangos residualizados por β), que separa las
  diferencias individuales del efecto de β; y el β que maximiza cada tarea.

| Medida | Se espera (H5 del plan) | Refuta |
|---|---|---|
| ρ(acierto RAT, Ψm) entre individuos | **Negativa:** compromiso en el modelo (tensión con Kenett et al.) | ρ ≥ 0 con IC que excluye valores negativos |
| β óptimo de cada tarea | Distinto | El mismo β (o la misma zona de β) maximiza las dos |

**Aviso de transparencia:** lo ya visto sugiere que la predicción del plan puede fallar: con ruido el acierto
en el RAT es mayor con β bajo, y con λ = 0.25 la novedad también. Se mantiene la predicción del plan y se
reporta lo que salga.

## Resultados (19/11, `exp3_cruce.ipynb` v1, inglés; 15 min; `tables/exp3_*.csv`, `figs/exp3_cruce.*`)

110 individuos (11 β × 10 experiencias) por familia y versión.
- **H5 se refuta: no hay compromiso.** Sin ruido, el acierto en el RAT y la novedad en metáforas se
  correlacionan **de forma positiva** entre individuos: ρ = 0.39 a 0.46 (IC 95% entre 0.22 y 0.59; con λ = 0 y
  con λ = 0.25, en EFE-h1 y EFE-DP). **Es la misma dirección que en las personas** (Kenett et al., 2014).
  - Dentro de un mismo β, la correlación es ≈ 0 en EFE-DP (0.03 y 0.04): ahí la asociación viene de β; en EFE-h1
    persiste (0.36 y 0.37): también hay diferencias individuales de experiencia que van juntas en las dos tareas.
- **Con ruido, indeterminado:** ρ ≈ 0 (IC de −0.20 a 0.24). Con ruido el acierto en el RAT casi no cambia entre
  β = 1 y 32 (la EFE persiste hasta β ≈ 32), mientras que la novedad cae entre β = 12 y 14: los saltos ocurren en
  sitios distintos.
- **El β óptimo está en la misma zona en las dos tareas:** el que más acierta es β = 8 a 14 y el que da más novedad es β =
  1 a 12; en las dos es la zona en que la EFE persiste. Persistir (β bajo) sirve para las dos tareas.
- **Lectura:** en el modelo, la misma perilla (la persistencia que da el término epistémico) mejora el RAT y la
  novedad a la vez; el compromiso que predecía el plan no aparece, y el modelo queda del lado de la evidencia humana.

## Español: prerregistro (19/11, escrito ANTES de correr `exp3_cruce_es.ipynb`)

Mismo diseño, con SWOW-RP: el RAT se mide en los 393 ítems generados de prueba en español (no hay Bowden ni
datos humanos en español) y las metáforas en los 300 pares de prueba en español. Mismas predicciones (H5:
ρ < 0); lo visto en inglés sugiere ρ > 0 sin ruido.

## Resultados en español (20/11, `exp3_cruce_es.ipynb`; 28 min; `tables/*_es.csv`)

- **Con λ = 0 aparece el compromiso que predecía H5** (sin ruido): ρ(acierto RAT, Ψm) = −0.49 (EFE-DP; IC −0.61 a
  −0.34) y −0.29 (EFE-h1; IC −0.48 a −0.09); con ruido, indeterminado (−0.13 y −0.16). Es lo esperable por exp2: en
  español, persistir (β bajo) mejora el RAT pero lleva a puentes **menos** novedosos.
- **Con λ = 0.25 no hay compromiso, en las 4 combinaciones:** ρ = 0.22 a 0.51 (IC que excluye 0), como en inglés y
  como en las personas (Kenett et al.).
- Dentro de un mismo β, ≈ 0 en todos los casos.
- **Lectura conjunta (inglés + español):** el compromiso solo aparece cuando la EFE no tiene ninguna preferencia por la
  novedad y la red hace que buscar más dé puentes más obvios (español, λ = 0). Con una preferencia pequeña por la
  novedad (λ = 0.25), la misma persistencia mejora las dos tareas en los dos idiomas. H5 se sostiene solo en 2 de 8
  casos en español y en 0 de 8 en inglés.

**20/11, exp3 v2 en inglés con 20 experiencias (220 individuos por familia y versión; antes 110). Reemplaza a la v1 y confirma
sus veredictos:** sin ruido, ρ positiva en los 4 casos (0.35 a 0.52; IC entre 0.24 y 0.61): sin compromiso. Con ruido,
indeterminado (ρ de −0.02 a 0.07). Cambia un matiz: dentro de un mismo β, EFE-h1 da 0.12 y 0.24 (antes 0.36 y 0.37) y EFE-DP ≈ 0;
la asociación viene sobre todo de β.

**20/11, exp3 v2 en español con 20 experiencias (220 individuos). Reemplaza a la v1; un caso cambia de veredicto.** Con λ = 0 el
compromiso sigue sin ruido (ρ = −0.39 y −0.22; IC que excluyen 0) y **ahora aparece también con ruido en EFE-h1** (ρ = −0.15; IC
−0.29 a −0.02; antes indeterminado con 110 individuos). EFE-DP con ruido sigue indeterminado (−0.10). Con λ = 0.25, positiva en los
4 casos (0.29 a 0.53). **Total: H5 se sostiene en 3 de 16 casos** (los 3 en español con λ = 0), no en 2.

## Figuras sin texto encimado (23/11, `exp3_graficas.py`)

`figs/exp3_cruce.*` y `figs/exp3_cruce_es.*` se regeneraron con `exp3_graficas.py` desde `tables/exp3_individuos*.csv`
(mismos datos que la celda [6/6] de los notebooks, sin volver a simular). Cambia solo la maquetación: títulos en la fila
de arriba, λ en la columna izquierda, etiquetas compartidas y "sin ruido" en lugar de "determinista".
