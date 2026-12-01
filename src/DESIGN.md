# Decisiones de diseño

Cada decisión lleva su fecha, qué se decidió y por qué. Se actualiza en la misma sesión en que
cambia el diseño.

## Datos (19/11/2026)

1. **SWOW se lee partiendo por tabuladores, no con el módulo `csv`.**
   - El 12/11, el lector `csv` se "tragó" cientos de miles de líneas por dos comillas y la
     cobertura salió mal (61/144 en lugar de 101/144).
   - Hay una prueba de humo con una comilla (`test/test_datos.py`).
2. **Minúsculas; si dos variantes chocan, se queda la fuerza mayor.**
   - Los ítems de Bowden están en minúsculas.
   - Chocan 2,180 aristas en inglés y 2,549 en español: menos del 0.25%.
3. **R123 para los experimentos propios; R1 con solo palabras alfabéticas para B3.**
   - Es lo más parecido al SWOW-EN de Schatz et al. (2022): nuestra cobertura es 53/23 y la suya
     51/26.
4. **La prueba de candidato es la de Schatz:** un enlace en cualquier sentido con cada pista
   (E18).
5. **Ítems generados con la regla de comRAT-G** (E17), con la fuerza de SWOW en lugar de los
   2-gramas.
   - Se excluyen todas las palabras de Bowden, para que no haya fuga hacia la prueba.
   - La partición entrenamiento/prueba se hace por solución.
   - **v1 sin filtros de calidad**; los filtros están pendientes (ver la bitácora de exp0).
6. **Pares T–V:** sin enlace directo y con k ≥ 3 asociados comunes.
   - SWOW no tiene categoría gramatical, así que no hay filtro de sustantivos.
   - La revisión queda para exp2.
7. **El entorno virtual va fuera de carpetas sincronizadas en la nube**, con
   numpy < 2.3, porque NumPy 2.5 del Python global choca con SciPy.
8. **Filtros de calidad de los ítems generados (19/11, decididos contigo):**
   - **(a)** NLF de la solución entre los percentiles 10 y 90 de los 101 ítems de Bowden
     cubiertos;
   - **(b)** P_item ≥ su percentil 10;
   - **(c)** a lo sumo 3 alternativas;
   - para cada solución se prueban hasta 20 tríadas al azar.

   Los umbrales se calculan dentro del notebook a partir de Bowden, no se escriben a mano.
   **v2:** 2,500 ítems por idioma; la fuerza sigue siendo la tercera parte de la de Bowden
   (pendiente de decidir).
9. **exp1 se reporta sobre los 144 ítems de Bowden y sobre los 101 cubiertos (19/11, decidido
   contigo).** Los cubiertos son más fáciles para las personas: a 15 s, 29% frente a 22%
   (Mann-Whitney, p = 0.015).
10. **H.2 conserva una predicción con dirección sobre los sondeos (19/11, decidido contigo):**
    la EFE usa **menos** sondeos que Q-learning. Se sabe que podría fallar: en Friston et al.
    (2021) el agente que planifica más hondo explora más tiempo (pasa a explotar en el
    ensayo 16, frente al 10 con horizonte 1). Si sale al revés, se reporta como refutación.
11. **Los ítems generados se muestrean por estratos de P_item (19/11, decidido contigo, opción a)**
    para que su distribución de fuerza se parezca a la de los 101 ítems de Bowden cubiertos.
    **Hecho en exp0 v3 (19/11):** 2,000 ítems por idioma, 400 en cada quintil; cortes **absolutos**
    (los de Bowden) también en español, para que los dos idiomas se lean en la misma escala.
12. **Criterio de los benchmarks (19/11, decidido contigo tras B1 v1):** el criterio principal es
    un **número resumen** (por ejemplo, la media de todos los episodios de cada corrida) con el
    **IC 95% por bootstrap de la diferencia** (nuestra − publicada), que debe incluir el 0. Los
    episodios sueltos se reportan solo como descripción. Motivo: en B1 v1 el criterio por
    episodio rechazó 2 de 10 episodios de Q-learning aunque las corridas eran literalmente las
    suyas; con muchas comparaciones al 95% los rechazos por azar son esperables.
13. **Dos precisiones en la EFE, como Paul et al. (19/11, decidido contigo):** precisión **1
    dentro de la recursión** de la DPEFE (la softmax sobre las acciones futuras, E9) y **1024 al
    elegir la acción** (E8, casi determinista). β, la precisión de las preferencias (E5), sigue
    siendo la perilla del proyecto.
14. **Soluciones raras en los ítems generados (19/11, decidido contigo): se dejan como
    limitación.** Quedan plurales, formas verbales y nombres propios (SWOW no trae categoría
    gramatical y está en minúsculas). Se reporta en el artículo.
15. **Pendiente: la dificultad relativa para el agente (19/11, te interesa).** Los estratos usan
    cortes absolutos de P en los dos idiomas. Pero el agente sondea por orden de fuerza, así que
    su dificultad depende más del **lugar de la solución en la lista de cada pista** que de P.
    Pendiente: medir ese lugar como covariable (y, si hace falta, estratos relativos) al comparar
    idiomas (H6).
16. **Criterio de los benchmarks, ajustado (19/11, decidido contigo tras B2).** Además del número
    resumen con el IC de la diferencia (decisión 12), **la forma también debe coincidir**: las
    medias por tramo (o de la curva suavizada) tienen que caer dentro de sus IC. Motivo: en B2 el
    resumen del caso no estacionario coincidió por casualidad aunque las curvas eran distintas.
17. **B2 queda parcial (19/11, decidido contigo).** Pendiente: buscar por qué su Q-learning se
    recupera tan lento tras cada cambio de meta y qué programa de ε produjo su caso estacionario
    "que decae".
18. **exp0 v4: igualar fuerza y frecuencia a la vez (19/11, decidido contigo, A + C).**
    5 quintiles de P × 3 tercios de NLF de Bowden, con cuotas proporcionales a su tabla cruzada;
    (A) cada solución puede dar hasta 4 ítems con tríadas distintas (la partición sigue siendo
    por solución); (C) cada ítem lleva un `peso` = proporción buscada / proporción lograda de su
    celda, para corregir al entrenar si alguna celda se queda corta.
19. **B3 (19/11, decidido contigo):** el modelo de Schatz solo recupera palabras que reciben
    activación (nunca las pistas) y sortea el ruido en cada intento, como ACT-R. Pendientes: el
    barrido completo de 1 a 20 intentos y la diferencia sin ruido (acierta de más con 4 o más
    intentos). Dato útil: su SWOWEN probablemente respetaba mayúsculas (así salen sus 51 ítems
    completos).
20. **El ancla humana en exp1 se reporta con dos niveles de ruido (19/11, decidido contigo):**
    ruido 1.0 (5 intentos a 7 s, 9 a 15 s; nuestra réplica cumple forma y resumen) y ruido 0.5
    (4 y 6 intentos; el mejor de Schatz et al. a 15 s).
21. **SWOW en minúsculas en todo el proyecto, también para el ancla (19/11, decidido contigo).**
    Se reporta que con mayúsculas salen exactamente los 51 ítems completos de Schatz et al.
22. **Pendientes corridos (19/11):** (a) B2: sus series "Q 0.1" salen de ε que decae desde 0.1 con
    15 pasos por episodio; sus "Q decae", solo en parte; (b) B3: barrido de 1 a 20 hecho (elegimos
    casi los mismos intentos que ellos); la diferencia sin ruido sigue sin explicar; (c) dificultad
    relativa: el rango relativo de la solución es igual en inglés y en español (0.195 y 0.199).
23. **Núcleo (19/11, decidido contigo):** creencia = distribución conjunta empírica (ítems de
    entrenamiento v4) del lugar de la primera palabra que pasa la prueba en cada lista y de si es la
    solución; T = 10, c = 0.01; C_β ∝ exp(β R) con R = 1 − c, −c, −c y 0; primero recuperación
    determinista. Detalle: se estima la primera palabra con t = 1 y no el lugar de la solución,
    porque el agente solo observa t (así los falsos positivos entran de forma exacta).
24. **La sesión de revisión del código se hace al final (19/11, decidido contigo)**, no antes de
    exp1. El costo c se elige con un piloto en ítems generados (c = 0.01, 0.02 y 0.05) antes de
    tocar Bowden.
25. **Costo por sondeo c = 0.04 (19/11, decidido contigo tras el piloto en ítems generados).** Es el
    único valor en que rendirse es una decisión real con y sin ruido (Bellman se rinde antes en el
    57% y el 65% de los ítems generados) y en que β gradúa la conducta. Se fijó antes de tocar
    Bowden. Q-learning lineal con c = 0.04 aprende a rendirse siempre: **se reporta como resultado**
    (el RL sin modelo con rasgos lineales no aprende a buscar cuando la recompensa es rara y sondear
    cuesta; riesgo de la sección 6.8), y se reporta además Q-learning con c = 0.01 como referencia.
    **Pendiente:** intentar mejorarlo (más rasgos o trazas de elegibilidad).
26. **Estadística de exp1 (19/11, prerregistrada en `exp/exp1_rat/README.md` antes de tocar
    Bowden).** Valores por ítem = promedio sobre 20 semillas; Wilcoxon pareado de dos colas con Holm
    dentro de cada familia declarada; A12 pareado (P(X > Y) + ½ P(X = Y) por ítem); Friedman +
    Nemenyi (CD de Demšar, α = 0.05) sobre el acierto por ítem; Spearman con IC bootstrap de ítems.
    El ancla de Schatz recupera desde las tres pistas a la vez: para ARC y Smith cada palabra se
    atribuye a la pista que más activación le da (`pista_principal`).
27. **Encuadre y resultados de exp1–exp2 (19/11, decidido contigo).** La EFE es la aportación principal; H.2
    (menos sondeos) y H.3 (novedad con λ = 0) se reportan refutadas tal como están; los exploratorios (agente
    aleatorio, robustez, variante, EFE con λ, barrido fino) van marcados como tales.
28. **exp2 (19/11, decidido contigo):** memoria del agente R1 y adecuación evaluada en R2+R3; episodio "aceptar o
    seguir"; B4 omitido (sin datos de Roncero y de Almeida); pares v2 de 1,000 + 300 sin filtro gramatical
    (limitación); valor en percentiles; λ ∈ {0, 0.25, 0.5, 1}; Ψm como novedad principal.
29. **exp3 y exp4 (19/11, decidido contigo):** individuos a la manera de Kenett et al. (β × experiencia
    bootstrap), λ = 0 y 0.25; "sin fuerzas" = orden de recuperación aleatorio (y ancla sin pesos), también en
    metáforas. **Primero en inglés; pendiente: exp3 y exp4 en español.**
30. **Pendientes corridos (20/11, decidido contigo):** Q-learning mejorado no cumple el criterio → límite del RL lineal;
    variante con rasgo con ruido hecha; B2 "Q decae" = dos tasas distintas (parcial con causa); B3 sin ruido: la
    dirección de la prueba de solución explica la curva pero no el R² (parcial con causa; se mantiene la decisión 19);
    B4 omitido; hoja de calificación a ciegas (2.3) lista para que la califiques.
31. **Estadística complementaria y 20 semillas en todo (20/11, decidido contigo):** E4, ablación de P₀ y exp4 en metáforas pasan
    de 5 a 20 semillas (corrige "24 de 24" de E4 a 19 de 24); se añaden media (DE), Friedman + Nemenyi por indicador y agregado,
    y Wilcoxon + A12 entre agentes en metáforas (`exp/estadistica_complementaria.ipynb`). exp3 pasa a 20 experiencias × 11 β y la robustez a 20 creencias (20/11); H5 queda en 3 de 16 casos.
32. **Cierre de pendientes de la parte experimental (20/11, decidido contigo).** (a) Decisión 15: la dificultad relativa se usó como
    covariable en 1.5: el rango relativo de la solución explica casi toda la diferencia entre idiomas (`exp1_es_covariable.ipynb`).
    (b) Puntos 5 y 8 (filtros y fuerza de los ítems): resueltos por la v3 y la v4; la lista de exclusión de soluciones raras queda
    como limitación. (c) Decisiones 17, 19 y 22: B2 y B3 cerrados como parciales con causa (decisión 30); B1 cumplido con 100 × 50;
    B4 omitido. (d) exp4 (b) en el RAT con Wilcoxon + A12. Solo queda, de lo experimental, el análisis de la hoja 2.3.
