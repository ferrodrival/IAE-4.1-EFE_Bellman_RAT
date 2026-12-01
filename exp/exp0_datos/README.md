# exp0: los datos

**Notebook:** `exp0_datos.ipynb` (cada celda imprime `[k/11]`). Corre en unos 20 s.

## Objetivo

Dejar listos y revisados los datos que usarán todos los agentes:
- las redes SWOW-EN y SWOW-RP;
- la cobertura de los ítems de Bowden y Jung-Beeman (2003);
- los ítems del RAT generados con la regla de comRAT-G, en inglés y en español;
- los pares tópico–vehículo de las metáforas.

## Hipótesis (lo que se esperaba)

1. Leer partiendo por tabuladores da las 12,217 pistas de De Deyne et al. (2019).
2. La cobertura reproduce lo medido el 12/11: 101/144 (48 hacia adelante) en R123, y unas 51 en R1, como Schatz et al. (2022).
3. Los ítems generados se parecen a los de Bowden en fuerza, soluciones alternativas y enlaces entre pistas.

## Métodos

- `src/leer_swow.py`: minúsculas y fuerza máxima si dos variantes chocan.
- `src/cobertura_items.py`.
- `src/diagnosticar_item.py`.
- `src/generar_items.py`: la solución tiene de 3 a 100 pistas posibles; tres pistas al azar; se excluyen todas las palabras de Bowden.
- `src/generar_pares.py`: T y V sin enlace directo, con k ≥ 3 asociados comunes.
- `src/nlf.py`: −ln de la frecuencia de `wordfreq`.

La semilla viene de `exp/semillas.json` (`exp0`).

## Datos de entrada

- `SWOW-EN18` (R123, R1) y `SWOW-RP22` (R123);
- `Literatura/Datos_extraidos/bowden2003_items_RAT.csv`.

## Indicadores

| Indicador | Qué mide |
|---|---|
| Pistas, aristas, colisiones | La lectura |
| Ítems cubiertos y hacia adelante | La cobertura |
| Mann-Whitney del % humano, cubiertos contra no cubiertos | El sesgo del filtro |
| P_item | Más alto = asociación más fuerte |
| n_alternativas | Más bajo = solución más única |
| enlaces_entre_pistas | Más bajo = pistas más independientes |
| nlf_solucion | Más alto = palabra más rara |

## Salidas

- `tables/`: `resumen_grafos.csv`, `cobertura_bowden_EN_R123.csv`, `cobertura_bowden_EN_R1_alfa.csv` y `sesgo_dificultad.csv`.
- `figs/`: `dificultad_cubiertos.{pdf,png}`.
- `../../datos/`: `items_en_v1.csv`, `items_es_v1.csv`, `pares_en_v1.csv` y `pares_es_v1.csv`.

## Bitácora de hallazgos

### 19/11/2026, v1 (200 ítems y 50 pares por idioma)

**Qué se esperaba / qué salió / qué falló**

- **Lectura: salió como se esperaba.**
  - SWOW-EN: 1,389,711 filas y **12,217 pistas** (igual que De Deyne et al.).
  - SWOW-RP: 13,493 pistas; se fusionaron 5 por las minúsculas.
  - Al pasar a minúsculas chocan 2,180 aristas en inglés y 2,549 en español; se queda la fuerza mayor.
- **Cobertura: salió como se esperaba.**
  - R123: **101/144**, con 48 hacia adelante.
  - R1 alfabético: **53/144**, con 23 hacia adelante, frente a 51 y 26 de Schatz et al. La diferencia es pequeña y se debe al preprocesamiento.
- **Sesgo del filtro: se confirma.**
  - Los ítems cubiertos son algo más fáciles para las personas: a 15 s, mediana de 29% frente a 22% (Mann-Whitney, p = 0.015); a 7 s, 19% frente a 16% (p = 0.047).
  - **Implicación:** exp1 reporta los 144 y los 101 por separado.
- **Ítems generados: falló.** No se parecen a Bowden:
  - **la fuerza es 3 veces menor:** mediana de P_item 0.0046 frente a 0.0133;
  - **las soluciones son mucho más raras:** mediana de NLF 13.5 frente a 9.3 (*plinth*, *razz*, *fecund*, incluso *bk*);
  - las soluciones alternativas y los enlaces entre pistas sí se parecen (medianas de 1 y 0).
  - **Causa:** al elegir soluciones al azar entre las 27,958 candidatas dominan palabras raras con asociaciones que dio una sola persona.
  - **Implicación:** hacen falta filtros de calidad antes de subir a ~2,500 ítems (decisión pendiente contigo).
- **Pares tópico–vehículo: funcionan, pero son poco metafóricos.** Por ejemplo, *ear/designer → jewelry*.
  - SWOW no trae categoría gramatical, así que no se pudo filtrar por sustantivos.
  - Se revisa al llegar a las metáforas, como acordamos.

### 19/11/2026, v2 (filtros a + b + c, decididos contigo; 2,500 ítems por idioma)

Los umbrales salen de los 101 ítems de Bowden cubiertos (percentiles 10–90), no se ajustaron a mano:
- **(a)** NLF de la solución en [8.08, 11.10];
- **(b)** P_item ≥ 0.0023;
- **(c)** a lo sumo 3 alternativas.

La tabla de referencia está en `tables/diagnostico_bowden_cubiertos.csv`. Los ítems de la v1 se
conservan en `datos/items_*_v1.csv`.

**Qué se esperaba / qué salió / qué falló**

- **Se esperaba** que los generados se parecieran a Bowden en frecuencia y en fuerza.
- **Inglés:** de 27,958 candidatas, la frecuencia deja 3,003. Se descartan 12 soluciones porque
  ninguna de sus tríadas pasa (b) y (c). Quedan **2,500 ítems** (1,973 de entrenamiento y 527 de
  prueba).
- **Español:** 29,120 → 2,849 → 2,500 ítems.
- **Bien:** la frecuencia de la solución ya cae en el rango de Bowden (mediana NLF de 10.5 en
  inglés y 10.5 en español, frente a 9.3), y las alternativas se mantienen en cero.
- **Falló en parte:** la fuerza sigue lejos de Bowden. La mediana de P_item es **0.0047** en
  inglés (y 0.0079 en español) frente a **0.0133** en Bowden. El filtro (b) solo quita la cola
  débil; casi todas las tríadas al azar siguen siendo de asociaciones que dio una sola persona.
- **Quedan soluciones raras:** palabras de función (*extremely*, *éste*), formas flexionadas
  (*fits*) y nombres propios (*taylor*).
- **Implicación:** para que los ítems de entrenamiento de Q-learning se parezcan a los de prueba
  (Bowden), quizá haga falta igualar la distribución completa de la fuerza, no solo un umbral.
  Decisión pendiente contigo.
- **Umbrales en español:** salen de Bowden en inglés; la escala de `wordfreq` es comparable entre
  idiomas, pero es una aproximación.

**19/11, v3: muestreo por estratos de fuerza (decidido contigo: opción a, 2,000 ítems, cortes
absolutos en los dos idiomas, criterio = 20% en cada quintil).**
- **Cómo:** `src/generar_items_estratos.py`. Cinco estratos cortados en los quintiles de P_item de
  Bowden (0.0056, 0.0106, 0.0205, 0.0412); el más bajo empieza en P_min = 0.0023 (filtro b). Se
  llenan de arriba abajo, porque los ítems fuertes son los escasos. Para cada solución se calculan
  las P de todas sus tríadas y se elige al azar entre las que caen en el estrato (hasta 200
  intentos para pasar el filtro c). Cada solución se usa una sola vez.
- **Bien:** el criterio se cumple exactamente: 400 ítems (20%) en cada quintil, en inglés y en
  español. La mediana de P_item pasa de 0.0047 (v2) a **0.0125** en inglés y de 0.0079 a
  **0.0128** en español, frente a 0.0133 de Bowden. Las alternativas siguen en 0 o 1.
- **Lo que sigue distinto:** la frecuencia. La mediana de NLF de la solución es 10.4 en los dos
  idiomas, frente a 9.3 de Bowden: las soluciones generadas son unas 3 veces más raras. El filtro
  (a) solo recorta los extremos (percentiles 10 a 90).
- **Escasez en español:** en el estrato más débil solo 617 soluciones eran elegibles (en inglés,
  1,376): las fuerzas de SWOW-RP son en general más altas, así que los ítems débiles escasean.
- **Siguen las soluciones raras:** plurales (*departments*, *communities*, *azules*), nombres
  propios (*mendoza*) y formas verbales (*amo*). Pendiente: la lista de exclusión.
- Archivos: `datos/items_en_v3.csv` y `datos/items_es_v3.csv` (la v1 y la v2 se conservan).
- **Decidido después de v3 (19/11):** las soluciones raras quedan como limitación; la frecuencia
  (NLF) se igualará también (v4); la dificultad relativa para el agente queda pendiente
  (DESIGN.md, 15).

**19/11, v4: igualar fuerza y frecuencia a la vez (decidido contigo: A + C, hasta 4 ítems por
solución).**
- **Por qué:** en v3 las soluciones eran ~3 veces más raras que las de Bowden (NLF 10.4 frente a
  9.3). Pero solo había 172 soluciones candidatas en el tercio más frecuente de Bowden y hacían
  falta ~650, porque cada solución se usaba una vez (y las palabras frecuentes suelen tener más
  de 100 pistas, que la regla de comRAT-G excluye).
- **Cómo:** `src/generar_items_conjunto.py` (la v3 no se tocó). 15 celdas = 5 quintiles de P × 3
  tercios de NLF de Bowden, con cuotas proporcionales a su tabla cruzada; (A) hasta 4 tríadas
  distintas por solución; (C) `peso` por celda. La partición entrenamiento/prueba es por
  solución: todos los ítems de una solución van a la misma parte.
- **Resultado:** inglés, 2,000 ítems de 1,170 soluciones, las 15 celdas llenas y pesos = 1;
  español, 1,995 ítems de 1,150 soluciones: a la celda "más débil × más frecuente" le faltaron 5
  (35 de 40), y su peso es 1.14. Mediana de P: 0.0135 y 0.0133 (Bowden 0.0133); mediana de NLF:
  9.58 y 9.60 (Bowden 9.30, antes 10.4). Por tercio de NLF: 0.33, 0.33 y 0.35, como Bowden.
- **Costo:** menos variedad entre las soluciones frecuentes: 163 soluciones en inglés aparecen 4
  veces.
- Archivos: `datos/items_en_v4.csv` y `datos/items_es_v4.csv` (v1 a v3 se conservan).

**19/11, dificultad relativa para el agente (DESIGN.md, 15; celda 11).** `src/rango_solucion.py`:
lugar de la solución en la lista de asociados de cada pista (1 = el más fuerte).
- Rango relativo medio (lugar / asociados de la pista), mediana: **0.195 en inglés v4 y 0.199 en
  español v4**: con cortes absolutos de P, los dos idiomas quedan en el mismo lugar relativo. Buena
  noticia para comparar idiomas (H6).
- Bowden: 0.135, y una mediana de 2 pistas hacia adelante (los generados tienen 3 por
  construcción). En Bowden la solución está algo más arriba en las listas, pero solo desde 2
  pistas: la mitad de sus enlaces son hacia atrás.

### 19/11/2026, pares v2 para exp2 (`generar_pares_v2.py`)

1,000 pares de entrenamiento + 300 de prueba por idioma (`datos/pares_{en,es}_v2.csv`), generados en SWOW R1
(la memoria del agente en exp2): k ≥ 3 asociados comunes hacia adelante, sin enlace directo T ↔ V en R1 ni
en R123, y sin palabras compartidas entre particiones. De 2,600 candidatos quedaron 2,315 (EN) y 2,302
(ES) sin enlace en R123. Mediana de asociados comunes: 3. **Limitación aceptada contigo:** sin filtro
gramatical (salen pares como *with–she* o *rage–indignant*).

**Cierre de pendientes de exp0 (20/11).** Los "filtros de calidad pendientes" (v1) y la fuerza "pendiente de decidir" (v2) se
resolvieron con la v3 (estratos de fuerza) y la v4 (fuerza y frecuencia a la vez; decisión 18). La "lista de exclusión" de soluciones
raras (plurales, nombres propios, formas verbales) no se hizo: quedó como **limitación** (decidido contigo tras v3). La dificultad
relativa (decisión 15) se midió y se usó como covariable en 1.5 (`exp1_rat/exp1_es_covariable.ipynb`).
