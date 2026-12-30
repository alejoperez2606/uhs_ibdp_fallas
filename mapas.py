"""Elementos de mapa base sin conexión: barra de escala, flecha de norte y mapa de ubicación.

Capas de Natural Earth (dominio público) en datos/basemap/, descargadas del repositorio
github.com/nvkelso/natural-earth-vector: ne_50m_admin_1_states_provinces, ne_50m_admin_0_countries y ne_10m_land.
"""
import json
import os
import numpy as np
from matplotlib.patches import Rectangle, Polygon as MplPolygon

BM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datos", "basemap")


def _poligonos(geom):
    t = geom["type"]
    cs = geom["coordinates"]
    if t == "Polygon":
        return [cs]
    if t == "MultiPolygon":
        return cs
    return []


def capa(nombre, filtro=None):
    """Devuelve una lista de (propiedades, [anillos exteriores como arrays lon/lat])."""
    with open(os.path.join(BM, nombre + ".geojson"), encoding="utf-8") as f:
        gj = json.load(f)
    out = []
    for ft in gj["features"]:
        p = ft["properties"]
        if filtro and not filtro(p):
            continue
        out.append((p, [np.array(pl[0]) for pl in _poligonos(ft["geometry"])]))
    return out


def dibujar_capa(ax, elementos, fc="0.92", ec="0.55", lw=0.4, resaltar=None, fc_res="0.75"):
    for p, anillos in elementos:
        es = resaltar(p) if resaltar else False
        for a in anillos:
            ax.add_patch(MplPolygon(a, closed=True, fc=fc_res if es else fc, ec=ec, lw=lw))


def escala(ax, x0, y0, largo_km, unidad=1.0, alto=None, texto=None):
    """Barra de escala en coordenadas del eje (unidad = km por unidad del eje)."""
    L = largo_km / unidad
    h = alto if alto is not None else L * 0.06
    for i in range(2):
        ax.add_patch(Rectangle((x0 + i * L / 2, y0), L / 2, h, fc="k" if i == 0 else "w", ec="k", lw=0.6, zorder=6))
    ax.text(x0, y0 + h * 1.6, "0", ha="center", fontsize=7, zorder=6)
    ax.text(x0 + L, y0 + h * 1.6, texto or f"{largo_km:g} km".replace(".", ","), ha="center", fontsize=7, zorder=6)


def norte(ax, x, y, tam):
    ax.annotate("", xy=(x, y + tam), xytext=(x, y), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2), zorder=6)
    ax.text(x, y + tam * 1.15, "N", ha="center", va="bottom", fontsize=9, fontweight="bold", zorder=6)


def recuadro_ubicacion(fig, rect, extent, capas, punto, etiqueta=None, caja=None):
    """Mapa de ubicación en lon/lat. capas: lista de (elementos, kwargs de dibujar_capa)."""
    ax = fig.add_axes(rect)
    for el, kw in capas:
        dibujar_capa(ax, el, **kw)
    ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
    ax.set_aspect(1 / np.cos(np.radians((extent[2] + extent[3]) / 2)))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_facecolor("#dbe9f4")
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(0.8)
    if caja is not None:
        ax.add_patch(Rectangle((caja[0], caja[2]), caja[1] - caja[0], caja[3] - caja[2], fc="none", ec="r", lw=1.2, zorder=5))
    ax.plot(*punto, "r*", ms=9, mec="k", mew=0.5, zorder=6)
    if etiqueta:
        ax.text(punto[0], punto[1], "  " + etiqueta, fontsize=6.5, va="center", zorder=6)
    return ax
