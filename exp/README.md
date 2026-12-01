# Índice de experimentos

Cada carpeta tiene su `README.md` con objetivo, hipótesis, métodos, problemas, indicadores y la bitácora de hallazgos.
`articulo.ipynb` (en la raíz) los recorre en orden y `ejecutar.py` lo corre desde la terminal.

| Experimento | Qué responde | Qué alimenta | Estado |
|---|---|---|---|
| `exp0_datos/` | Lectura de SWOW, cobertura de Bowden (101 de 144 ítems), ítems generados con la regla de comRAT-G y pares de metáforas | Datos de todos los experimentos | cerrado |
| `expB_benchmarks/` | ¿El código reproduce a Paul et al. (2024), Sajid et al. (2021) y Schatz et al. (2022)? | Validación (bitácora 4.1, benchmarks) | cerrado: Paul bit a bit; Sajid y Schatz en parte |
| `exp1_rat/` | ¿La EFE resuelve el RAT con menos sondeos que Bellman? (incluye el piloto del costo c y los exploratorios) | Bitácora 4.1, Exp. 1 | cerrado: refutada |
| `exp2_metaforas/` | ¿Bajar β vuelve a la EFE más novedosa en metáforas? | Bitácora 4.1, Exp. 2 | cerrado: refutada; β gradúa la persistencia |
| `exp3_cruce/` | ¿Hay compromiso entre acierto en el RAT y novedad en un mismo agente? (inglés y español) | Bitácora 4.1, Exp. 3 | cerrado: refutada en general |
| `exp4_ablaciones/` | ¿Qué se pierde sin ganancia de información y sin las fuerzas de SWOW? | Bitácora 4.1, Exp. 4 | cerrado |
| `robustez_es/` | ¿Los resultados en español se repiten en 4 muestras nuevas de ítems y pares? | Bitácora 4.1, robustez | cerrado |
| `estadistica_complementaria.ipynb` | Media (DE), Friedman + Nemenyi y Wilcoxon + A12 con Holm sobre los `raw/` | Tablas de media ± DE | cerrado |
| `verificar_tablas.py`, `verificar_datos_modelos.py` | Verificación independiente, sin el código de `src/` (8 de 8 números de tablas; 58 de 58 comprobaciones de datos y modelos) | Verificación | cerrado |

**Semillas:** `semillas.json` es el manifiesto; cada experimento lee la suya. Se usan 20 semillas por configuración.
