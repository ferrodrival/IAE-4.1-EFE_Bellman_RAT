"""Default pastel palette of ci-diagramas for matplotlib figures (same colours as estilos_ci.tex).

Import it from a plotting script:
    import sys; sys.path.insert(0, r"<skill>")
    import paleta
    paleta.aplicar()                       # sans-serif font, PDF fonts, pastel colour cycle
    ax.bar(x, y, color=paleta.medio[0], edgecolor=paleta.borde[0])
    paleta.guardar(fig, "Figuras/mi_grafica")   # mi_grafica.pdf + mi_grafica.png (fondo blanco)

Or run it to preview the palette:  python paleta.py --muestra muestra.png

Tones per colour (priority order: naranja, morado, amarillo, verde, rosa, rojo, café,
celeste, azul, gris):
    pastel  very light, for backgrounds, bands and large areas
    medio   pastel mid-tone, for bars, boxes, markers and lines (visible on white)
    borde   dark tone of the same hue, for edges, line outlines and text
"""
NOMBRES = ["naranja", "morado", "amarillo", "verde", "rosa", "rojo", "café", "celeste", "azul", "gris"]
BASE = ["#EC7A1C", "#7E3FA6", "#F2C12E", "#8DC63F", "#E26FA8",
        "#D64545", "#8B5E3C", "#4FB3D9", "#2E64B0", "#6E6E6E"]


def _mezcla(hexa, con, t):
    """Mix colour `hexa` with `con` (hex), t = share of `hexa`."""
    a = [int(hexa[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(con[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(t * x + (1 - t) * y):02X}" for x, y in zip(a, b))


pastel = [_mezcla(c, "#FFFFFF", 0.22) for c in BASE]
medio = [_mezcla(c, "#FFFFFF", 0.62) for c in BASE]
borde = [_mezcla(c, "#000000", 0.78) for c in BASE]


def _latin_modern_sans():
    """Register Latin Modern Sans (the sans serif of a default LaTeX document, i.e. of the
    thesis TikZ figures) from the TeX installation. Returns the family name or None."""
    import glob, os
    from matplotlib import font_manager
    raices = [os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "MiKTeX"),
              r"C:\Program Files\MiKTeX", r"C:\texlive", "/usr/share/texmf", "/usr/share/texlive",
              "/usr/local/texlive", "/Library/TeX"]
    for raiz in raices:
        archivos = glob.glob(os.path.join(raiz, "**", "lmsans10-*.otf"), recursive=True)
        if archivos:
            for a in archivos:
                font_manager.fontManager.addfont(a)
            return font_manager.FontProperties(fname=archivos[0]).get_name()
    return None


def aplicar(tamano=8, fuente="latex"):
    """Set matplotlib defaults: sans-serif, editable PDF text, pastel cycle with dark edges.

    fuente="latex" uses Latin Modern Sans for text and symbols, so plots match the TikZ
    figures of a LaTeX document; if it is not installed, it falls back to DejaVu Sans and
    says so. fuente="dejavu" forces the matplotlib default."""
    import matplotlib as mpl
    from cycler import cycler
    familia = _latin_modern_sans() if fuente == "latex" else None
    if fuente == "latex" and familia is None:
        print("paleta: Latin Modern Sans not found in the TeX installation; using DejaVu Sans")
    texto = {"font.family": familia, "mathtext.fontset": "custom", "mathtext.rm": familia,
             "mathtext.it": f"{familia}:oblique", "mathtext.bf": f"{familia}:bold",
             "mathtext.sf": familia} if familia else {
             "font.family": "sans-serif", "mathtext.fontset": "dejavusans"}
    mpl.rcParams.update(texto)
    mpl.rcParams.update({
        "font.size": tamano,
        "axes.unicode_minus": False,        # Latin Modern has no U+2212 in every weight
        "pdf.fonttype": 42,
        "axes.prop_cycle": cycler(color=medio),
        "axes.edgecolor": "#444444",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "patch.edgecolor": "#444444",
        "lines.linewidth": 1.6,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "savefig.transparent": False,       # fondo blanco: en el tema oscuro de GitHub un PNG transparente
        "savefig.facecolor": "white",       # se ve negro y los ejes y textos oscuros no se leen
    })


def guardar(fig, ruta, dpi=300):
    """Save a figure as <ruta>.pdf (for the document, transparent) and <ruta>.png with a white
    background, so it reads in any viewer theme. `ruta` has no extension. Returns the two paths."""
    from pathlib import Path
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    pdf, png = ruta.with_suffix(".pdf"), ruta.with_suffix(".png")
    fig.savefig(pdf, transparent=True)
    fig.savefig(png, dpi=dpi, transparent=False, facecolor="white")
    return pdf, png


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--muestra", help="write a preview PNG of the palette")
    a = ap.parse_args()
    for i, n in enumerate(NOMBRES):
        print(f"{i + 1:>2} {n:<9} base {BASE[i]}  pastel {pastel[i]}  medio {medio[i]}  borde {borde[i]}")
    if a.muestra:
        import matplotlib.pyplot as plt
        aplicar()
        fig, ax = plt.subplots(figsize=(7, 1.6))
        for i, n in enumerate(NOMBRES):
            for j, (tono, et) in enumerate([(pastel, "pastel"), (medio, "medio"), (borde, "borde")]):
                ax.add_patch(plt.Rectangle((i, 2 - j), 0.9, 0.9, color=tono[i]))
            ax.text(i + 0.45, -0.25, n, ha="center", fontsize=7)
        ax.set_xlim(0, 10); ax.set_ylim(-0.5, 3); ax.axis("off")
        fig.savefig(a.muestra, dpi=200)
        print("preview:", a.muestra)
