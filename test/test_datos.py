"""Pruebas de humo de la lectura de SWOW, la cobertura y la generación de ítems.
Correr desde Proyecto Final/Código con:  <python del venv> -m pytest test -q"""
import pandas as pd
import pytest

from src.leer_swow import leer_swow
from src.invertir_grafo import invertir_grafo
from src.cobertura_items import cobertura_items
from src.generar_items import generar_items
from src import rutas

JUGUETE = (
    "cue\tresponse\tR123\tN\tR123.Strength\n"
    "cottage\tcheese\t10\t100\t0.10\n"
    "swiss\tcheese\t30\t100\t0.30\n"
    "cake\tcheese\t5\t100\t0.05\n"
    'quote\t"odd\t1\t100\t0.01\n'          # una comilla sin cerrar: el módulo csv se rompe aquí
    "cheese\tcake\t2\t100\t0.02\n"
    "Swiss\tcheese\t40\t100\t0.40\n"        # otra grafía de una PISTA ya existente: desde el 24/11 queda separada
    "cake\tCheese\t8\t100\t0.08\n"          # colisión de RESPUESTAS al pasar a minúsculas: se queda la mayor
    "a\tb\t1\t100\t0.01\n"
)


@pytest.fixture
def archivo_juguete(tmp_path):
    p = tmp_path / "juguete.csv"
    p.write_text(JUGUETE, encoding="utf-8")
    return p


def test_lectura_por_tabuladores_resiste_comillas(archivo_juguete):
    fuerza, info = leer_swow(archivo_juguete)
    assert info["filas_leidas"] == 8          # con csv se perdían líneas después de la comilla
    assert fuerza["a"]["b"] == 0.01            # la línea posterior a la comilla sí se leyó
    assert info["colisiones"] == 1 and fuerza["cake"]["cheese"] == 0.08


def test_grafias_de_pista_separadas(archivo_juguete):
    fuerza, info = leer_swow(archivo_juguete)
    assert info["separadas"] == ["Swiss"]
    assert fuerza["swiss"]["cheese"] == 0.30 and fuerza["Swiss"]["cheese"] == 0.40


def test_solo_alfabeticas(archivo_juguete):
    _, info = leer_swow(archivo_juguete, solo_alfabeticas=True)
    assert info["descartadas"] == 1           # '"odd' no es alfabética


def test_cobertura_juguete(archivo_juguete):
    fuerza, _ = leer_swow(archivo_juguete)
    items = pd.DataFrame([dict(pista1="cottage", pista2="swiss", pista3="cake", solucion="cheese")])
    c = cobertura_items(fuerza, items).iloc[0]
    assert (c.n_cualquier, c.n_adelante, c.n_atras) == (3, 3, 1) and bool(c.cubierto)


def test_linea_mal_formada_falla(tmp_path):
    p = tmp_path / "malo.csv"
    p.write_text("cue\tresponse\tR123\tN\tR123.Strength\nx\ty\t1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        leer_swow(p)


def test_generar_items_falla_si_no_hay_candidatas(archivo_juguete):
    fuerza, _ = leer_swow(archivo_juguete)
    with pytest.raises(ValueError):
        generar_items(fuerza, invertir_grafo(fuerza), n_items=5, semilla=0)


@pytest.mark.skipif(not rutas.SWOW_EN_R123.exists(), reason="falta SWOW en datos/ (ver README.md)")
def test_swow_en_real_coincide_con_de_deyne():
    """Con los datos reales: 12,217 pistas (De Deyne et al., 2019, GR123) y 1,389,711 filas."""
    rutas.comprobar_rutas()
    fuerza, info = leer_swow(rutas.SWOW_EN_R123)
    assert info["filas_leidas"] == 1_389_711
    assert len(fuerza) <= 12_217              # minúsculas pueden fusionar alguna pista
    assert len(fuerza) >= 12_100


def test_generar_items_estratos_juguete():
    """Dos estratos ([0, 0.1) y [0.1, inf)), un ítem en cada uno; cada P_item cae en su estrato."""
    from src.generar_items_estratos import generar_items_estratos
    fuerza = {}
    for w, fs in {"cheese": [0.3, 0.3, 0.3, 0.01], "bread": [0.02, 0.03, 0.04, 0.05]}.items():
        for i, f in enumerate(fs):
            fuerza.setdefault(f"pista{w}{'abcd'[i]}", {})[w] = f
    entrantes = invertir_grafo(fuerza)
    filtro = dict(idioma="en", nlf_min=0, nlf_max=100, P_min=0.0, max_alternativas=3)
    items, conteos = generar_items_estratos(fuerza, entrantes, 2, 0, [0.1], filtro)
    assert sorted(items.estrato) == [1, 2]
    alto = items[items.estrato == 2].iloc[0]
    assert alto.solucion == "cheese" and alto.P_item >= 0.1
    assert items[items.estrato == 1].P_item.iloc[0] < 0.1


def test_cuotas_suman_y_respetan_proporciones():
    import numpy as np
    from src.generar_items_conjunto import _cuotas
    c = _cuotas(np.array([[2, 7, 11], [8, 8, 4]]), 101)
    assert c.sum() == 101 and c.shape == (2, 3) and c[0, 2] == c.max()


def test_rango_solucion():
    from src.rango_solucion import rango_solucion
    f = {"a": {"w": 0.1, "x": 0.5, "y": 0.2}, "b": {"w": 0.9}, "c": {"z": 1.0}}
    r = rango_solucion("a", "b", "c", "w", f)
    assert r["rango_min"] == 1 and r["n_adelante"] == 2 and r["rango_medio"] == 2.0   # a: lugar 3; b: lugar 1
    assert abs(r["rango_rel_medio"] - (3 / 3 + 1 / 1) / 2) < 1e-12
