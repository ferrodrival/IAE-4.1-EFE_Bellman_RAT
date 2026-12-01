# Energía libre esperada contra Bellman en el RAT y las metáforas

Agentes de energía libre esperada (EFE-h1 y EFE-DP) contra agentes de aprendizaje por refuerzo (Bellman y Q-learning)
en la búsqueda de palabras puente sobre la red de asociación humana SWOW, en el test de asociados remotos (RAT,
pensamiento convergente) y en metáforas (pensamiento divergente), en inglés y en español. Experimentos 0 a 4, los
benchmarks y la robustez del español (bitácora, 4.1). Proyecto Final de Inteligencia Artificial Experimental
(IIMAS, UNAM).

## Resultados

- **Benchmarks:** la reproducción de Paul et al. (2024) es bit a bit (recompensa media de la DPEFE 9.818 contra 9.819
  y de Q-learning 9.904 contra 9.904). Sajid et al. (2021) y Schatz et al. (2022) se reproducen en parte.
- **Exp. 1, RAT:** la EFE no resuelve con menos sondeos que Bellman: con β = 1 nunca se rinde, sondea más (8.2 contra
  6.9) y por eso acierta un poco más (41.2 contra 39.6 de 144 sin ruido). Un agente aleatorio que nunca se rinde
  acierta 42.0: la dificultad la pone la red. Q-learning se rinde siempre y acierta 0.
- **Exp. 2, metáforas:** bajar β no vuelve más novedosa a la EFE; β gradúa la persistencia (adecuación de 0.650 con
  la EFE-DP contra 0.613 con Bellman).
- **Exp. 3, cruce:** en general no hay compromiso entre acierto y novedad en un mismo agente; sin ruido la correlación
  es positiva (ρ de 0.35 a 0.52).
- **Exp. 4, ablaciones:** sin el término epistémico la EFE-DP pierde persistencia (8.2 a 4.6 sondeos), acierto (0.28
  a 0.20) y novedad (1.25 a 1.05).
- **Robustez del español:** la tabla de estabilidad dice qué resultados se repiten en 5 muestras de ítems y pares.

Para verlos todos: `python ejecutar.py` (unos 30 s; ver «Cómo correrlo»). También se pueden leer aquí en GitHub
`articulo.ipynb` y los notebooks de `exp/`, con sus salidas guardadas.

![Exp. 1: acierto en el RAT contra sondeos de cada agente.](exp/exp1_rat/figs/exp1_acierto_sondeos.png)

*Exp. 1 en inglés: acierto en el RAT contra sondeos promedio de cada agente, sin ruido y con ruido 0.5.*

![Exp. 2: adecuación contra novedad.](exp/exp2_metaforas/figs/exp2_curva_en.png)

*Exp. 2 en inglés: adecuación contra novedad del puente elegido por cada agente y configuración.*

![Exp. 3: acierto en el RAT contra novedad por individuo simulado.](exp/exp3_cruce/figs/exp3_cruce.png)

*Exp. 3 en inglés: cada punto es un individuo simulado, con su acierto en el RAT y la novedad de sus metáforas.*

![Exp. 4: ablación del término epistémico.](exp/exp4_ablaciones/figs/exp4a_sin_ig.png)

*Exp. 4: acierto, sondeos y alternancia entre pistas con y sin ganancia de información, contra β.*

![Benchmark de Paul et al.](exp/expB_benchmarks/figs/b1_curvas.png)

*Reproducción de Paul et al. (2024): puntaje por episodio de Q-learning y de la DPEFE.*

Las tablas están en `exp/*/tables/`; las de robustez, en
[`exp/robustez_es/tables/`](exp/robustez_es/tables/).

## Estructura

- `ejecutar.py`: muestra todos los resultados (las cifras de la bitácora) desde lo guardado.
- `articulo.ipynb`: el notebook principal, que recorre los experimentos en orden y reconstruye cada tabla.
- `src/`: el POMDP de búsqueda, los agentes, las métricas y la estadística, con `DESIGN.md`.
- `exp/README.md`: el índice de experimentos. Cada `exp/expN_*/` tiene su `README.md` (objetivo, hipótesis,
  métodos, problemas, indicadores y bitácora de hallazgos), sus notebooks con salidas guardadas, `figs/` y `tables/`.
- `exp/runOne.py`: una corrida pequeña para ver el método paso a paso, aparte de los resultados (necesita los datos).
- `test/`: pruebas de `src/` (`python -m pytest test`); la de datos reales se salta si falta SWOW.

## Cómo correrlo

Python 3.12, con las versiones de `requirements.txt`:

```
pip install -r requirements.txt
python ejecutar.py
```

`ejecutar.py` corre `articulo.ipynb` de principio a fin desde los resultados guardados, imprime cada tabla, dice dónde
está cada figura y agrega la robustez del español, la verificación independiente y la variante con rasgo. No necesita
SWOW ni Jupyter. Para abrir el notebook con las figuras en pantalla: `jupyter notebook articulo.ipynb`.

## Volver a correr los experimentos

### Datos externos (no se incluyen)

- **SWOW** (licencia Creative Commons Atribución-NoComercial-SinDerivadas 3.0, que no permite redistribuirlo):
  descárgalo de https://smallworldofwords.org/en/project/research (inglés, 2018) y
  https://smallworldofwords.org/es/project/research (español rioplatense, 2022), y deja en `datos/`:
  `SWOW-EN18/strength.SWOW-EN.R1.20180827.csv`, `SWOW-EN18/strength.SWOW-EN.R123.20180827.csv`,
  `SWOW-RP22/strength.SWOWRP.R1.20220426.csv` y `SWOW-RP22/strength.SWOWRP.R123.20220426.csv`.
- **Ítems de Bowden y Jung-Beeman (2003)**: la tabla normativa del apéndice del artículo
  (https://doi.org/10.3758/BF03195543, PDF en https://link.springer.com/content/pdf/10.3758/BF03195543.pdf), en
  `datos/bowden2003_items_RAT.csv` con las columnas `pista1, pista2, pista3, solucion, pct_2s, pct_7s, media_7s,
  sd_7s, pct_15s, media_15s, sd_15s, pct_30s, media_30s, sd_30s, solo_eeg_30s, item_cambiado_30s, usado_30s`.
- **Código de los autores, para los benchmarks:**
  ```
  git clone https://github.com/aswinpaul/dpefe_2023.git referencias/dpefe_2023
  git clone https://github.com/ucbtns/dai.git referencias/dai
  ```

### Ítems y pares generados

Los ítems del RAT (`datos/items_*_v4.csv`) y los pares de metáforas (`datos/pares_*_v2.csv`) llevan fuerzas de SWOW,
así que tampoco se incluyen. Se generan con el mismo código y las mismas semillas, ya con los datos externos en
`datos/`: corre `exp/exp0_datos/exp0_datos.ipynb` (unos 20 s) y después, desde `exp/exp0_datos/`,
`python generar_pares_v2.py`.

### Los experimentos

En `articulo.ipynb`, pon `REEJECUTAR = True`: antes de cada sección corre sus notebooks y scripts en orden (unas 3
horas). `REEJECUTAR_B1_LARGO = True` corre además la réplica larga de la DPEFE de Paul et al. (unas 7.5 horas; su
salida ya está guardada en `exp/expB_benchmarks/raw/`). La robustez del español corre aparte, desde la raíz:
`python exp/robustez_es/correr_robustez.py` (unas 7 horas para las 4 muestras) y `python exp/robustez_es/resumen_robustez.py`. La verificación
independiente: `python exp/verificar_datos_modelos.py` y, desde `exp/`, `python verificar_tablas.py`.

## Licencia

El código se publica con licencia MIT (ver `LICENSE`). SWOW, la tabla de Bowden y Jung-Beeman y el código de los
autores de los benchmarks conservan sus propias licencias y no forman parte de este repositorio.
