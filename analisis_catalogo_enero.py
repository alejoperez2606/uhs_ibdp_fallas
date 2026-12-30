"""
analisis_catalogo_enero.py
Primer análisis del catálogo sísmico real de IBDP (se ejecuta cuando el archivo esté en datos/).

Uso:
    python analisis_catalogo_enero.py datos/<archivo_del_catalogo>.csv

Produce: magnitud de completitud (Mc), valor b, distribución temporal y en profundidad,
y guarda figuras en figuras/ y tablas en tablas/.
"""
import sys, os
import numpy as np
import matplotlib.pyplot as plt
import ibdp_articulo as ia

ruta = sys.argv[1] if len(sys.argv) > 1 else None
if not ruta or not os.path.exists(ruta):
    sys.exit("Indique la ruta del catálogo: python analisis_catalogo_enero.py datos/catalogo.csv")
cat = ia.leer_catalogo(ruta)
mc = ia.mc_maxima_curvatura(cat.mag)
b, sb, n = ia.valor_b(cat.mag, mc)
print(f"Mc = {mc:.2f}; b = {b:.2f} ± {sb:.2f} con {n} eventos sobre Mc")
os.makedirs("figuras", exist_ok=True)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
m = np.sort(cat.mag.values)
ax[0].semilogy(m[::-1], np.arange(1, len(m) + 1), "k.", ms=2)
ax[0].axvline(mc, color="C3"); ax[0].set_xlabel("Magnitud"); ax[0].set_ylabel("N acumulado (≥ M)")
ax[0].set_title(f"Gutenberg-Richter: Mc = {mc:.1f}, b = {b:.2f}")
ax[1].hist(cat.tiempo, bins=80, color="0.5"); ax[1].set_title("Eventos en el tiempo")
if "prof_m" in cat:
    ax[2].hist(cat.prof_m / 1000, bins=60, orientation="horizontal", color="0.5"); ax[2].invert_yaxis()
    ax[2].set_ylabel("Profundidad (km)"); ax[2].set_title("Distribución en profundidad")
fig.tight_layout(); fig.savefig("figuras/C1_catalogo_IBDP.png", dpi=200)
