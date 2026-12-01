# exp4: ablaciones (H.4)

**Pregunta.** ¿Qué se pierde al quitar cada pieza? Si la diferencia entre la EFE y el RL se debe al término
epistémico (hipótesis H), al quitarlo la EFE debe comportarse como Bellman.

## Prerregistro (19/11, escrito ANTES de correr exp4; primero en inglés, español pendiente)

- **(a) Sin término epistémico (sin IG),** en el barrido β ∈ {1, 4, 8, 12, 16, 32, ∞}, EFE-h1 y EFE-DP, con y
  sin IG. RAT: Bowden, sin ruido y con ruido 0.5, 20 semillas. Metáforas: 300 pares de prueba, λ = 0 y 0.25,
  5 semillas.
- **(b) Sin fuerzas:** el ORDEN de recuperación de los agentes pasa a ser aleatorio (cada enlace de SWOW
  recibe una fuerza al azar, fija; la prueba t(w) y el valor percibido no cambian) y la creencia se rehace
  con ese orden. El ancla de Schatz usa el grafo sin pesos (todas las fuerzas iguales). RAT: Bellman (T),
  EFE-h1 y EFE-DP β = 1, aleatorio y ancla (ruido 1.0, 5 y 9 intentos), con y sin fuerzas, 20 semillas.
  Metáforas: Bellman (T) y EFE-DP β = 1 con λ = 0 y 0.25, aleatorio, con y sin fuerzas, 5 semillas.
- **(c) Sin control de frecuencia:** ya está en exp2 (2.2, con y sin NLF); solo se resume.

| Ablación | Se espera | Refuta |
|---|---|---|
| (a) Sin IG, RAT | La EFE se vuelve Bellman: deja de persistir (se rinde como Bellman), pierde la ventaja con ruido y la alternancia de EFE-DP desaparece | Sin IG la EFE sigue persistiendo y alternando como con IG |
| (a) Sin IG, metáforas (λ = 0.25) | Desaparece la amplificación de la novedad (Ψm de la EFE ≈ Bellman con el mismo λ) | La EFE sin IG sigue buscando más novedad que Bellman |
| (b) Sin fuerzas, ancla | Acierta **de más** respecto de las personas (Schatz et al.: 52 contra 34.5 a 7 s) | Acierta igual o menos que con fuerzas |
| (b) Sin fuerzas, agentes | Baja la semejanza con las personas (Spearman por ítem), porque la dificultad la pone el orden de SWOW | La semejanza no cambia |

## Resultados (19/11, `exp4_ablaciones.ipynb` v1, inglés; 12 min; `tables/exp4*.csv`)

**(a) Sin término epistémico, RAT (Bowden, 20 semillas).** Con β = 1, quitar el IG cambia todo con p_Holm
< 0.003:
- **Se pierde la persistencia:** sin IG la EFE se rinde antes en el 74 a 86% de los ítems (con IG, 0%) y
  sondea 3 a 5.5 veces en vez de 8.2.
- **Se pierde el acierto:** sin ruido de 0.28 a 0.20–0.22; con ruido de 0.29–0.30 a 0.13–0.19.
- EFE-h1 sin IG es exactamente Bellman miope (0.203 y 5.35 sondeos contra 0.204 y 5.35), como se esperaba. EFE-DP sin IG
  **no** es Bellman (T): con la precisión 1 de la recursión se rinde aún antes y acierta menos (0.20 contra 0.28).
- **Alternancia:** sin ruido se pierde casi toda (ARC de EFE-DP de −0.56 a −0.15), como se esperaba; con ruido
  **no**: sin IG el ARC es todavía más negativo (−0.52 y hasta −1.0), pero sobre secuencias muy cortas (≈ 3
  sondeos), donde el ARC es inestable. **Se cumple en parte.**

**(a) Sin IG, metáforas (5 semillas).** Con λ = 0.25 **desaparece la amplificación de la novedad:** EFE-DP β = 1
pasa de Ψm = 1.25 a 1.04 (sin ruido; Bellman 1.09) y de 1.23 a 1.10 (con ruido; Bellman 1.13), y deja de agotar
el presupuesto (4.6 sondeos, como Bellman). La adecuación también vuelve al nivel de Bellman. **Se cumple.**

**(b) Sin fuerzas (orden de recuperación aleatorio).**
- **Agentes en el RAT:** colapsan. Sin ruido aciertan 0 a 4.4 de 144 (Bellman se rinde sin sondear); con ruido,
  8 o menos. **La semejanza con las personas cae** de ρ ≈ 0.58 a ρ ≈ 0.07 a 0.13 (IC que incluye 0). **Se cumple:** la
  dificultad que comparten las personas y los agentes la pone el orden de SWOW.
- **Ancla sin pesos: acierta MENOS, no de más** (13.6 y 20.8 de 144 con 5 y 9 intentos, contra 31.9 y 45.0 con
  fuerzas), y su semejanza cae de ρ ≈ 0.65 a 0.30–0.39. **Se refuta** lo que esperábamos por Schatz et al. (52 contra 34.5). Causa
  probable: ellos usaron R1 (un grafo chico) y aquí es R123, donde cada pista tiene cientos de asociados y,
  sin pesos, la palabra puente queda empatada con muchas otras que se enlazan con dos pistas.
- **Metáforas:** sin fuerzas, la novedad sube mucho (Ψm de 1.0–1.1 a 1.7–1.9) y la adecuación baja (a₂₃ > 0 de
  0.61–0.65 a 0.36–0.44): el orden aleatorio llega a asociados débiles. Bellman busca más (6.7 sondeos).

**(c) Sin control de frecuencia:** en exp2 la frecuencia casi no explica la novedad (ρ(NLF, Ψm) ≈ 0.05), así que
controlarla no cambia los coeficientes de β (tabla de 2.2).

## Español: prerregistro (19/11, escrito ANTES de correr `exp4_ablaciones_es.ipynb`)

Mismas ablaciones con SWOW-RP: el RAT en los 393 ítems generados de prueba en español y las metáforas en los
300 pares de prueba en español. Mismas predicciones, salvo las de semejanza con las personas (no hay datos
humanos en español). Para el ancla sin pesos se mantiene lo prerregistrado (acierta de más), aunque en
inglés se refutó.

## Ancla sin pesos sobre R1 (19/11, `exp4_ancla_r1.ipynb`; exploratorio)

R1 alfabético (como Schatz et al. y B3), con y sin pesos, sin ruido (5 y 8 intentos) y con ruido 1.0 (5 y 9); 20 semillas.
- **Sin ruido se reproduce a Schatz et al.:** sin pesos el ancla acierta **de más**: 53.2 de 144 con 5 intentos (ellos:
  52), contra 41.1 con pesos (ellos: 34.5; la diferencia con pesos es la de B3 sin ruido, aún sin explicar).
- **Con ruido 1.0 se invierte:** sin pesos acierta menos (18.5 y 29.2 contra 30.7 y 44.0 con pesos). Sin pesos las
  activaciones de los candidatos difieren poco (solo por cuántas pistas los activan) y el ruido las borra.
- **Conclusión:** lo de exp4 no contradice a Schatz et al.: su resultado es sin ruido, y nuestra ancla usa ruido
  1.0. La causa es el ruido, no (solo) el grafo. Sin pesos, la semejanza con las personas baja en todos los
  casos (R² de 0.63 a 0.74 contra 0.84 a 0.94).

## Resultados en español (20/11, `exp4_ablaciones_es.ipynb`; 29 min; `tables/*_es.csv`; 393 ítems generados, sin datos humanos)

- **(a) Sin IG, RAT: igual que en inglés en persistencia y acierto** (p_Holm < 0.001): sin IG la EFE se rinde en el 67 a
  83% de los ítems y el acierto baja de 0.29 a 0.15–0.20 (sin ruido) y de 0.26 a 0.10–0.16 (con ruido). **La
  alternancia NO se pierde:** sin IG el ARC es todavía más negativo (−0.47 a −2.0), sobre secuencias cortas (2.5 a 5
  sondeos). En los dos idiomas, esta parte de la predicción se cumple solo en inglés sin ruido.
- **(a) Sin IG, metáforas (λ = 0.25): desaparece la amplificación de la novedad** (EFE-DP β = 1: Ψm de 1.20 a 0.90 sin
  ruido, Bellman 0.93; de 1.12 a 0.89 con ruido, Bellman 0.91), y deja de agotar el presupuesto. **Se cumple, como en inglés.**
- **(b) Sin fuerzas, agentes:** el acierto cae a la mitad (0.27–0.29 a 0.12–0.13) y Bellman se rinde sin sondear.
- **(b) Ancla sin pesos: en español SÍ acierta de más,** aun con ruido 1.0 (85 y 133 de 393 con 5 y 9 intentos, contra 77
  y 118 con pesos), como esperábamos por Schatz et al. Junto con R1 (inglés): sin pesos el ancla acierta de más cuando el
  grafo es chico (R1 en inglés, RP en español) o no hay ruido; en R123 en inglés con ruido 1.0, acierta menos.
- **(b) Metáforas sin fuerzas:** como en inglés, más novedad (Ψm 1.40 a 1.57 contra 0.81 a 0.95) y menos adecuación (0.31 a 0.33
  contra 0.48 a 0.54).
- **(c)** La frecuencia casi no explica la novedad en español (ρ ≈ 0.05).

**20/11, pruebas formales de (b) en el RAT** (`exp/estadistica_complementaria.ipynb`, Wilcoxon por ítem + Holm + A12): sin fuerzas, los
cuatro agentes aciertan menos en los dos idiomas y las dos versiones (p_Holm < 0.001) y sondean más (Bellman se rinde sin sondear). El
ancla sin pesos acierta menos en inglés (p_Holm < 0.001) y **más** en español (p_Holm 0.007 y 0.011), como se describió arriba.

## Gráficas (22/11, `exp4_graficas.py`)

El script lee los episodios guardados en `raw/` (inglés, 20 semillas) y genera, sin volver a correr las ablaciones:
- `figs/exp4a_sin_ig.*`: acierto, sondeos y ARC contra β, EFE-DP y EFE-h1 con y sin IG, sin ruido y con ruido 0.5
  (media ± DE entre semillas), con Bellman (T) de referencia.
- `figs/exp4b_sin_fuerzas.*`: con y sin fuerzas: acierto en el RAT (± DE), Spearman con las personas a 15 s (con el IC
  de `tables/exp4b_rat.csv`, calculado en el notebook) y adecuación contra novedad en metáforas (λ = 0, sin ruido).

También imprime los valores de la Tabla 5 del artículo. Comprobación del 22/11: coinciden con `tables/`; el ARC de EFE-DP
β = 1 sin IG es −0.156 como media de episodios (−0.147 como media por ítem, la que usa la prueba de Wilcoxon), así que la
tabla del artículo pasó de −0.15 a −0.16.
