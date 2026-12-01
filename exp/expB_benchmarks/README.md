# expB: benchmarks contra resultados publicados

Antes de los experimentos propios, cada agente se valida reproduciendo un resultado publicado
(tabla 6.5 del plan). Si un benchmark no se cumple, **se corrige el código antes de seguir**.

| Benchmark | Notebook | Estado |
|---|---|---|
| B1: Paul et al. (2024), rejilla de 100 estados | `expB1_paul.ipynb` | **cumplido** (20 × 10 y 100 × 50, idéntico bit a bit a su código; 19/11) |
| B2: Sajid et al. (2021), FrozenLake con contextos | `expB2_sajid.ipynb`, `b2_busqueda*.py` | **parcial con causa (20/11)**: "Q 0.1" explicadas (ε desde 0.1, tasa 0.001, 15 pasos); "Q decae" salen de dos tasas distintas (0.003 y 0.006) |
| B3: Schatz et al. (2022), activación propagada sobre R1 | `expB3_schatz.ipynb`, `b3_*.py` | **parcial con causa (20/11)**: con ruido cumple; sin ruido, la prueba "solo pista → palabra" con mayúsculas reproduce la curva pero no el R² |
| B4: Xiao et al. (2016) con Roncero y de Almeida (2014) | — | **omitido (20/11, decidido contigo):** no se consiguieron los datos |

## B1: Paul, Sajid, Da Costa y Razi (2024)

**Objetivo.** Comprobar que nuestra DPEFE (`src/agente_dpefe.py`, la recursión E9) y nuestro
Q-learning tabular (`src/agente_qlearning.py`, E11) reproducen los de Paul et al. en su rejilla
de 100 casillas (50 válidas), con la meta en el estado 37.

**Qué valida y qué no.** En esta rejilla todo se observa (A = identidad), así que la ambigüedad
vale 0. B1 valida la **planificación hacia atrás** y el **aprendizaje de B por conteos**, no el
término epistémico (se valida en el ejercicio 1.4, con β → ∞).

**Hipótesis (lo que se espera).**
1. Su código, corrido aquí, da sus mismos números (`data_ql.npy`, `data_dpefe.npy`).
2. Nuestro Q-learning, con su mismo protocolo de semillas, da **exactamente** sus episodios.
3. Nuestra DPEFE da **exactamente** lo mismo que su DPEFE con el mismo protocolo, y su media
   cae dentro del IC del 95% de sus datos guardados.

**Qué lo refutaría.** Episodios distintos con la misma semilla, o una media fuera del IC.

**Protocolo (el suyo, `trial_ql.py` y `trial_dpefe.py`).**
- Q-learning: ε = 0.1, α = 0.5, descuento 1; semilla = número de corrida.
- DPEFE: horizonte N = 80; precisión de la planificación 1 y de la acción 1024; C[meta] = 100
  antes de la softmax; B aprendida con Dirichlet desde conteos al azar; una sola semilla (10).
- Puntaje por episodio: +10 al llegar a la meta y −0.001 por paso; el entorno corta a los
  10,000 pasos.

**Configuración de esta corrida (decidida contigo el 19/11).** 20 corridas × 10 episodios
(ellos: 100 × 50). **Pendiente:** las 100 corridas y los 50 episodios.

**Indicadores.**
- Igualdad exacta, episodio por episodio, donde el protocolo de semillas lo permite.
- Media por episodio (1 a 10) e IC del 95% por bootstrap.
- Número resumen: la media de los 10 episodios de cada corrida.

## Bitácora

**19/11, runOne.**
- Su código corre sin cambios con numpy 2.2 (trae su propia versión de `pymdp`). Q-learning
  reproduce sus corridas 0 y 1 exactamente; DPEFE, sus 3 primeros episodios.
- Su DPEFE tarda unos 6 s por planificación (bucles en Python): 20 × 10 son unos 20 minutos.
- **Error nuestro, corregido:** la primera versión de `agente_dpefe.py` sumaba sobre el índice
  equivocado de B al predecir las observaciones (el estado actual en lugar del siguiente). Se
  vio porque las acciones diferían desde el primer paso aunque B inicial fuera idéntica.
  Corregido, G coincide con la suya a 10⁻¹¹ y los 10 primeros episodios son idénticos. Nuestra
  versión tarda 0.03 s por episodio.
- **Nota de diseño:** Paul et al. usan precisión **1 dentro de la recursión** y **1024 al
  elegir la acción**. El glosario (E8) decía solo "γ ≈ 1024"; hay que precisarlo antes del RAT.

**19/11, corrida 20 × 10 (`expB1_paul.ipynb`, 15 min, casi todo en su DPEFE).**
- **Igualdad exacta (la prueba fuerte):**
  - su Q-learning y el nuestro dan **exactamente** sus 20 primeras corridas guardadas;
  - nuestra DPEFE da **exactamente** lo mismo que la suya en los 200 episodios (diferencia 0);
  - su DPEFE corrida aquí reproduce exactamente su corrida 0 guardada (las demás no pueden
    coincidir: usaron una sola semilla para 100 × 50).
- **Estadística contra sus 100 corridas** (`tables/b1_comparacion.csv`, `figs/b1_curvas.pdf`):
  - número resumen (media de los episodios 1 a 10): Q-learning 9.745 frente a 9.741
    [9.736, 9.747]; DPEFE 9.177 frente a 9.195 [9.101, 9.277]. **Los dos dentro del IC.**
  - por episodio, el criterio (a) "nuestra media de 20 dentro de su IC de 100" falla en 2 de 10
    episodios de Q-learning y en 3 de 10 de DPEFE; el (b) "el IC de la diferencia incluye 0"
    falla en 1 de 10 en cada uno.
  - **Esas fallas son ruido de muestreo, no error:** las 20 corridas de Q-learning son
    literalmente sus datos y aun así el criterio (a) las rechaza en 2 episodios. Con 20
    comparaciones al 95% se esperan ~1 a 2 rechazos por azar. Lección para B2 y B3: el criterio
    por episodio, sin corrección, es demasiado estricto; conviene un número resumen con IC de la
    diferencia, y los episodios como descripción (o con Holm).
- **Veredicto B1 (20 × 10): se cumple.** Pendiente: 100 corridas × 50 episodios.

**19/11, v2 con 100 × 50 (2.3 min; su DPEFE completa queda pendiente).** Criterio nuevo (DESIGN.md, 12).
- Q-learning: nuestras 100 × 50 son **idénticas** a `data_ql.npy`. Resumen 9.904 frente a 9.904,
  IC de la diferencia [−0.001, 0.001]. **Cumple.**
- DPEFE: resumen 9.818 frente a 9.819, IC de la diferencia [−0.026, 0.024]. **Cumple.** Por
  episodio, 49 de 50 IC incluyen el 0 (descripción).
- **Inesperado:** nuestra DPEFE coincide exactamente con `data_dpefe.npy` solo en la corrida 0;
  desde la corrida 1 difiere desde el primer episodio.
- **Diagnóstico:** se corrió **su propio código** con 2 × 50 (`raw/b1_dpefe_paul_2x50.npy`). Su
  corrida 1 da **exactamente lo mismo que la nuestra** y **no** lo que guardaron. Así que sus datos
  guardados de las corridas 1 a 99 no salen del `trial_dpefe.py` publicado tal como está (otra
  versión del código o de sus dependencias; el repositorio solo trae el último commit). No es un
  error nuestro: es una limitación de reproducibilidad del benchmark, que se reporta.
- **Veredicto B1: se cumple.** Exacto contra su código; estadístico contra sus datos guardados.

## B2: Sajid, Ball, Parr y Friston (2021)

**Alcance (19/11, decidido contigo):** solo Q-learning, que se compara directo. Su inferencia
activa está en MATLAB (SPM): sus números se muestran como referencia, sin agente nuestro.

**Cómo.** Repositorio `referencias/dai` (commit db3ae57, sin licencia: solo consulta). Su entorno
depende de un gym de 2019 modificado, así que se reimplementó (`src/frozenlake_sajid.py`). Su
código no fija semillas: la comparación es estadística (decisión 12). Nuestro Q-learning ahora
desempata al azar, como su `argmaxrand` (`desempate="azar"`). Notebook `expB2_sajid.ipynb`
(200 × 500) y `expB2_sajid_20.ipynb` (la muestra chica, 20 × 500).

**19/11, resultados (200 ensayos × 500 episodios; la muestra de 20 dio lo mismo).**
- Sus archivos reproducen su tabla 1 (Q 0.1: 97.78 y 66.08; Q que decae: 80.44 y 65.13).
- **Su código no coincide con su tabla:** su `QLAgent` reinicia ε al programa que decae desde
  ~1 al terminar el episodio 0, así que su variante "ε = 0.1" solo usa 0.1 en el primer episodio.
  Se probaron tres programas: que decae desde 1, "0.1 según su código" y "0.1 fijo".
- **Estacionario, Q 0.1:** el nuestro con **ε = 0.1 fijo** da 98.00 frente a 97.78, IC de la
  diferencia [−0.07, 0.50]; **la curva también coincide**. **Cumple.**
- **Estacionario, Q que decae:** 69.26 frente a 80.44; **no cumple**. Ninguna tasa de decaimiento
  probada (0.001 a 0.01) ni ε fijo reproduce la forma de su curva: la suya empieza en ~44, por
  debajo del azar puro (~51), y termina en ~99.
- **No estacionario:** el resumen coincide con su código literal (65.73 frente a 66.08, y frente
  a 65.13), **pero la forma de las curvas no**: por tramos entre cambios de meta, su Q 0.1 da
  87.9, 60.8, 22.2, 75.4, 76.7 y 22.4, y el nuestro, 50.5, 56.9, 42.2, 67.3, 73.3 y 65.0. Su
  agente se recupera mucho más lento tras cada cambio. **La coincidencia del resumen es casual.**
- **Lección para el criterio (decisión 12):** el número resumen solo no basta; hay que mirar
  también la forma (medias por tramo o la curva suavizada).
- **Error nuestro, corregido:** el notebook guardaba dos programas con el mismo nombre de archivo
  en `raw/` y uno pisaba al otro (la tabla y la figura estaban bien). Se renombraron y se volvió
  a correr.
- **Veredicto B2: parcial.** Nuestro Q-learning reproduce su caso estacionario con ε = 0.1 (el
  de su tabla) en resumen y en forma. Los otros tres casos no salen de su código publicado ni de
  ninguna variante probada: como en B1, sus datos guardados no corresponden a su repositorio.
- **Decidido (19/11):** B2 queda parcial; la búsqueda de por qué no coinciden los otros tres casos
  queda pendiente (DESIGN.md, 17). El criterio ahora exige también la forma (DESIGN.md, 16).

## B3: Schatz, Jones y Laird (2022)

**Cómo.** `src/activacion_propagada.py` (ec. 1, p. 2, y ec. 2, p. 7, transcritas del PDF) y
`src/metricas_rat.py` (R² y MSE por grupos; prueba beta-binomial S6). Decidido contigo (19/11):
solo pueden recuperarse palabras que reciben activación, nunca las pistas; el ruido se sortea de
nuevo en cada intento, como en ACT-R; se corren sus configuraciones publicadas (tablas 11 y 13) y
el barrido de 1 a 20 intentos queda pendiente. Criterio fijado antes de correr: R² a ±0.05 y
aciertos a ±3 (resumen); cada punto de su tabla 11 a ±3 (forma). Notebooks `expB3_schatz.ipynb`
(100 corridas, 10,000 simulaciones) y `expB3_schatz_10.ipynb` (la muestra chica).

**19/11, resultados (100 corridas por configuración).**
- Los totales humanos del CSV de Bowden dan exactamente sus 32.92 y 44.25.
- **Forma (su tabla 11): 18 de 20 puntos a ±3.** Con ruido 0.5, 1.0 y 1.5 todos los puntos
  quedan a ±2.1. Con ruido 0, los de 4 y 5 intentos se pasan: 33.5 y 40.4 frente a 30.2 y 34.5.
- **Resumen (su tabla 13):** cumple con ruido 1.0 (R² 0.96 y 0.91 frente a 0.96 y 0.95) y con
  ruido 1.5 (0.93 y 0.91 frente a 0.94 y 0.95). Con ruido 0.5 los aciertos cumplen (29.9 y 40.3
  frente a 31.5 y 42.0) pero el R² se sale por 0.06 (0.96 frente a 0.90 a 7 s; 0.92 frente a 0.98
  a 15 s). **Con ruido 0 no cumple:** 40.4 aciertos frente a 34.5 y R² 0.87 frente a 0.97.
- Su tabla 7 (ruido 0): aciertos adivinados 17.4 y 20.6 (suyos 14.5 y 19.6); falsos positivos 1 y
  3 (suyos 2 y 4).
- **S6:** con su prueba, nuestro modelo con ruido 0.5 es mejor que con ruido 0 por MSE (7 s: 0.24
  frente a 1.38, p = 0.004; 15 s: 0.96 frente a 2.76, p = 0.003). En su artículo, el modelo sin
  ruido era el mejor a 7 s.
- **Diagnóstico de la diferencia sin ruido** (descartado): (1) leer SWOW respetando mayúsculas da
  **exactamente sus 51 ítems completos** (con minúsculas, 53), pero los aciertos casi no cambian
  (40.3 con 5 intentos); (2) dejar que las pistas se recuperen tampoco cambia nada (en 29 ítems
  alguna pista recibe activación de otra). Queda sin explicar; su SWOWEN tiene ~30,000 enlaces más
  que nuestro R1 (460,938 frente a 430,448 respetando mayúsculas).
- **Errores nuestros, corregidos:** (1) el notebook contaba como "adivinanzas" todas las
  adivinanzas (120) y no solo las que aciertan, que es lo que reporta su tabla 7; (2) una prueba de
  juguete esperaba un orden equivocado (el modelo estaba bien).
- **Veredicto B3: parcial.** Con ruido (0.5 a 1.5) el modelo reproduce la forma y, con ruido 1.0
  y 1.5, también el resumen. Sin ruido acierta de más con 4 o más intentos.

**19/11, pendientes de B2 y B3 (corridos todos de una vez, decidido contigo).**
- **B2, qué produjo sus datos** (`b2_busqueda.py`, `tables/b2_busqueda*.csv`). Búsqueda acotada
  (tope de pasos 100 o 15; ε fijo o que decae desde 1.0 o desde 0.1, tasas 0.001 a 0.01; α 0.5 o
  0.1) y confirmación con 200 ensayos:
  - **El tope de 15 pasos gana siempre** (su código dice 100; 15 es el horizonte que su artículo
    da a la inferencia activa).
  - **Sus dos series "Q 0.1" quedan explicadas** con ε que decae **desde 0.1** (no desde 1), tasa
    0.001, y 15 pasos: estacionario 98.08 frente a 97.78 (RMSE por tramos 0.51); no estacionario
    65.69 frente a 66.08, con tramos 87.4, 58.4, 20.3, 77.6, 75.8 y 23.0 frente a 87.9, 60.8,
    22.2, 75.4, 76.7 y 22.4 (RMSE 1.61). Cumple resumen y forma.
  - **Sus series "Q decae" solo en parte:** con 15 pasos, la tasa 0.003 explica el estacionario
    (81.04 frente a 80.44; RMSE 3.53), pero el no estacionario prefiere 0.006 (RMSE 5.94). No hay
    una sola tasa que explique las dos.
  - Es un protocolo **inferido a posteriori**, no el de su código; se reporta así.
- **B3, barrido de 1 a 20 intentos** (`b3_pendientes.py`, `tables/b3_barrido_1a20.csv`,
  `figs/b3_barrido_1a20.pdf`). Eligiendo por MSE, como ellos, nuestros mejores intentos son 4 y 6
  (ruido 0.5; los suyos, 4 y 6), 5 y 8 (ruido 1.0; los suyos, 5 y 9), 8 y 12 (ruido 1.5; los
  suyos, 8 y 12) y 4 y 6 sin ruido (los suyos, 5 y 8).
- **B3, diferencia sin ruido** (`tables/b3_hipotesis_sin_ruido.csv`): tampoco la explica usar las
  fuerzas sin renormalizar, ni combinarlo con mayúsculas (con 5 intentos, de 39.9 a 41.0 aciertos
  frente a sus 34.5). Queda sin explicar.

**19/11 (20:08), B1: corrida larga de SU código (DPEFE 100 × 50, `correr_dpefe_paul_completo.py`, 7.5 h con
punto de control).** Es **igual, bit a bit, a la nuestra** (las 100 × 50 recompensas), así que la media
es la misma: 9.818 contra 9.819 de sus datos guardados, IC 95% de la diferencia [−0.026, 0.024]. Como
con 20 × 10, solo la corrida 0 coincide con su `data_dpefe.npy`: sus corridas 1 a 99 guardadas no
salen del `trial_dpefe.py` publicado, pero estadísticamente son indistinguibles. Pendiente cerrado.

**20/11, B2: búsqueda amplia del programa de ε de sus series "Q decae" (`b2_busqueda_eps.py`; 16 min).** Su forma
(`ql.py`): ε = min + (max − min)·exp(−tasa·episodio). Se probaron 192 variantes (max ∈ {1, 0.5, 0.3, 0.2}, min ∈ {0, 0.01,
0.05}, 8 tasas de 0.002 a 0.02, tope de 15 o 100 pasos) con 40 ensayos, y las 5 mejores con 200.
- **Ninguna variante explica las dos series a la vez.** Gana siempre max = 1 con tope de 15 pasos. El estacionario pide tasa
  0.003 (media 81.2 contra 80.44; RMSE por tramos 3.5); el no estacionario pide 0.006 (68.6 contra 65.13; RMSE 5.9). Con la
  misma tasa, una de las dos se aparta (RMSE 11 a 13).
- La pieza que obliga a la tasa alta es el último tramo no estacionario (episodios 450 a 500, tras el cambio de meta): ellos
  caen a 10.7, lo que exige ε casi 0 al final; el estacionario, en cambio, exige aprender lento al principio (tasa baja).
- **Conclusión:** sus dos series "Q decae" salen, muy probablemente, de corridas con tasas distintas (0.003 y 0.006), o de un
  detalle que su código publicado no muestra. B2 queda **parcial con causa identificada**; el pendiente se cierra.

**20/11, B3: la diferencia sin ruido con SWOW CON mayúsculas (`b3_sin_ruido_mayusculas.py`).** Sobre la base con mayúsculas
(la que da sus 51 ítems completos) se cruzaron desempate (alfabético o al azar), prueba (cualquier sentido o solo pista →
palabra) y pistas recuperables (no o sí).
- **Con la prueba "solo pista → palabra" la curva sin ruido se reproduce:** 10.0, 14.0, 24.0, 30.0 y 35.0 aciertos con 1 a 5
  intentos, contra sus 11.0, 16.9, 23.7, 30.2 y 34.5: los 5 puntos a ±3 (criterio de forma de B3; diferencia máxima 2.9). Con
  la prueba "en cualquier sentido" (la nuestra) se acierta de más desde 4 intentos (36 y 39 contra 30.2 y 34.5).
- **Pero el resumen no:** con esa prueba, R² por grupos de 0.74 (7 s, 5 intentos) y 0.87 (15 s, 8 intentos) contra sus 0.97 y
  0.91, y 40 aciertos con 8 intentos contra sus 48.6. La prueba en cualquier sentido da mejor R² (0.89 y 0.82) y 52 aciertos.
- **Conclusión:** la diferencia sin ruido se explica en buena parte por la **dirección de la prueba de solución** (que su texto
  no fija); ninguna variante reproduce a la vez la curva y el R². Desempate y pistas recuperables cambian poco. Pendiente
  cerrado como parcial con causa probable; exp1 a exp4 siguen con la prueba en cualquier sentido (decisión 19), y se reporta.
