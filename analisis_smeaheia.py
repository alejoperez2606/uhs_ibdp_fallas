"""S8. Smeaheia: estado de esfuerzos y susceptibilidad de las fallas que cierran la trampa.

Datos (CO2DataShare, DOI 10.11582/2021.00012; Smeaheia Dataset License, Gassnova y Equinor):
  - Smeaheia stress model March 2017.las (PP, SHMIN, OBG en gravedad específica; TVD desde la mesa rotaria, 24 m).
  - Smeaheia pressure and temperature info.docx; Rock mechanical data for Smeaheia studies.docx.
  - fault_Sticks_GN1101_2012 (ED50 UTM 31N; Z en metros de profundidad, supuesto).
  - well_tops_TK(Gassnova): tope Sognefjord en 32/4-1 a 1214 m b.n.m.
Colocar los ZIP descomprimidos en datos/smeaheia/.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import ibdp_articulo as ia

AQUI = os.path.dirname(os.path.abspath(__file__)); os.chdir(AQUI)
DS = os.path.join("datos", "smeaheia")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
coma = lambda x, n=2: f"{x:.{n}f}".replace(".", ",")
G, KB, Z_SOG = 0.00980665, 24.0, 1214.0          # MPa/m por sg; mesa rotaria; tope Sognefjord (m b.n.m.)

# ---------------- perfil de esfuerzos
f = os.path.join(DS, "Geomechanical_Stress_Temperature_and_Pressure_Data", "data", "Smeaheia stress model March 2017.las")
txt = open(f).read().split("~ASCII")[1].splitlines()[1:]
a = np.array([[float(x) for x in l.split()] for l in txt if l.strip()])
L = pd.DataFrame(a, columns="TVD FG OBG PP SFG0 SFG30 SFG60 SHMIN".split()).replace(-999.25, np.nan)
for c in ["OBG", "PP", "SHMIN", "FG"]:
    L[c + "_MPa"] = L[c] * G * L.TVD
L["z_msl"] = L.TVD - KB
r = L.iloc[(L.z_msl - Z_SOG).abs().argmin()]
Sv, Pp, Sh = r.OBG_MPa, r.PP_MPa, r.SHMIN_MPa
print(f"Tope Sognefjord ({Z_SOG:.0f} m b.n.m.): Sv {Sv:.2f}, Pp {Pp:.2f}, Shmin {Sh:.2f} MPa; Shmin/Sv {Sh/Sv:.2f}")

# ---------------- fallas: rumbo y buzamiento por varilla (stick), mediana por falla
rows = []
for ln in open(os.path.join(DS, "Fault_Sticks", "data", "fault_Sticks_GN1101_2012"), encoding="latin-1"):
    p = ln.split()
    if len(p) >= 8:
        rows.append([float(p[3]), float(p[4]), float(p[5]), p[6].replace("Ã\x98", "Ø"), int(p[7])])
S = pd.DataFrame(rows, columns=["x", "y", "z", "falla", "stick"])
# Las varillas se interpretan sobre líneas sísmicas (azimut 065/245), así que su inclinación es un buzamiento
# aparente. El rumbo se obtiene de la traza de la falla (punto de cada varilla a la profundidad media) y el
# buzamiento real con tan(δa) = tan(δ)·|sen(α − rumbo)|.
fal = []
for nom, g in S.groupby("falla"):
    pts, dap, alf, zz = [], [], [], []
    for _, h in g.groupby("stick"):
        if len(h) < 3:
            continue
        P = h.sort_values("z")[["x", "y", "z"]].values
        v = P[-1] - P[0]
        if np.hypot(v[0], v[1]) < 1:
            continue
        dap.append(np.arctan2(v[2], np.hypot(v[0], v[1])))
        alf.append(np.arctan2(v[0], v[1]))
        zz.append((P[0, 2], P[-1, 2]))
        zm = np.clip(Z_SOG, P[0, 2], P[-1, 2])
        pts.append([np.interp(zm, P[:, 2], P[:, 0]), np.interp(zm, P[:, 2], P[:, 1])])
    if len(dap) < 8:
        continue
    zz = np.array(zz)
    if not ((zz[:, 0] < Z_SOG + 150).any() and (zz[:, 1] > Z_SOG - 150).any()):
        continue
    pts = np.array(pts); c = pts - pts.mean(0)
    w = np.linalg.svd(c, full_matrices=False)[2][0]
    rumbo = np.degrees(np.arctan2(w[0], w[1])) % 180
    largo = np.ptp(c @ w) / 1000
    ang = np.abs(np.sin(np.array(alf) - np.radians(rumbo)))
    dreal = np.degrees(np.arctan(np.tan(np.array(dap)) / np.maximum(ang, 0.2)))
    # sentido del buzamiento: hacia donde baja la falla en la dirección de la línea sísmica
    dirb = np.degrees(np.angle(np.mean(np.exp(1j * np.array(alf))))) % 360
    if np.cos(np.radians(dirb - (rumbo + 90))) < 0:
        rumbo = (rumbo + 180) % 360
    fal.append(dict(falla=nom, n_sticks=len(dap), buzamiento=float(np.median(dreal)), rumbo=rumbo,
                    buz_aparente=float(np.degrees(np.median(dap))), largo_km=largo, x=pts[:, 0].mean(), y=pts[:, 1].mean()))
fal = pd.DataFrame(fal).sort_values("n_sticks", ascending=False).reset_index(drop=True)
fal = fal[fal.largo_km >= 1.0].reset_index(drop=True)
print(f"Fallas que cortan el tope Sognefjord (≥8 varillas, ≥1 km): {len(fal)}")

# ---------------- Monte Carlo en régimen normal (Sh ≤ SHmax ≤ Sv; azimut desconocido)
rng = np.random.default_rng(3)
N = 20000
esc = pd.DataFrame({"Sv": rng.normal(Sv, 0.05 * Sv, N), "Pp": rng.normal(Pp, 0.2, N), "Sh": rng.normal(Sh, 0.05 * Sh, N),
                    "az": rng.uniform(0, 180, N), "mu": np.clip(rng.normal(0.6, 0.1, N), 0.3, 0.9)})
esc["SH"] = esc.Sh + rng.uniform(0, 1, N) * np.maximum(esc.Sv - esc.Sh, 0)
dpc = ia.dp_critico_fallas(fal, esc)
fal["dpc_P10"], fal["dpc_P50"], fal["dpc_P90"] = np.percentile(dpc, [10, 50, 90], axis=0)
for dp in (1.0, 2.0, 3.0):
    fal[f"P_{int(dp)}MPa"] = (dpc <= dp).mean(0)
fal.to_csv("tablas/S8_fallas_Smeaheia.csv", index=False)
print(fal[["falla", "n_sticks", "rumbo", "buz_aparente", "buzamiento", "largo_km", "dpc_P10", "dpc_P50", "P_1MPa", "P_2MPa", "P_3MPa"]].round(2).head(15).to_string())
# Mohr-Coulomb con los parámetros de roca del paquete (Sognefjord: c = 5 MPa, φ = 15°) en la falla óptima normal
mu_r, c_r = np.tan(np.radians(15)), 5.0
th = np.radians(45 + 15 / 2)
s1, s3 = Sv, Sh
sn = (s1 + s3) / 2 + (s1 - s3) / 2 * np.cos(2 * th); tau = (s1 - s3) / 2 * np.sin(2 * th)
print(f"Roca intacta Sognefjord (c=5 MPa, φ=15°): ΔP crítico ≈ {sn - Pp - (tau - c_r) / mu_r:.2f} MPa")

# ---------------- figura
import mapas
from pyproj import Transformer
from matplotlib import cm, colors
fig = plt.figure(figsize=(12.5, 5.4))
ax = fig.add_axes([0.05, 0.11, 0.20, 0.80])
m = L.z_msl > 300
for c, lab, col in [("OBG_MPa", "Sv", "k"), ("SHMIN_MPa", "Shmin", "C0"), ("PP_MPa", "Pp (hidrostática)", "C2"), ("FG_MPa", "Gradiente de fractura", "C3")]:
    ax.plot(L[c][m], L.z_msl[m], color=col, label=lab, lw=1.3)
ax.axhline(Z_SOG, color="0.4", ls="--", lw=0.8); ax.text(1, Z_SOG - 25, "tope Sognefjord (32/4-1)", fontsize=8)
ax.invert_yaxis(); ax.set_xlabel("MPa"); ax.set_ylabel("Profundidad (m b.n.m.)"); ax.legend(frameon=False, fontsize=8)
ax.set_title("Modelo de esfuerzos (Statoil, 2017)", fontsize=10)
ax2 = fig.add_axes([0.31, 0.11, 0.36, 0.80])
norm = colors.Normalize(2.5, 5.5); cmap = plt.get_cmap("RdYlBu")
dpc_map = dict(zip(fal.falla, fal.dpc_P50))
for nom, g in S.groupby("falla"):
    near = g[(g.z > Z_SOG - 100) & (g.z < Z_SOG + 100)]
    if nom in dpc_map:
        ax2.plot(near.x / 1000, near.y / 1000, ".", ms=2.2, color=cmap(norm(dpc_map[nom])), zorder=3)
    else:
        ax2.plot(near.x / 1000, near.y / 1000, ".", ms=1, color="0.75", zorder=2)
ax2.text(558.6, 6720.6, "Vette", fontsize=8.5, ha="center", fontweight="bold", zorder=6)
ax2.annotate("Øygarden", xy=(575.4, 6734.5), xytext=(566.2, 6735.2), fontsize=8.5, fontweight="bold", arrowprops=dict(arrowstyle="->", lw=0.8), zorder=6)
ax2.plot(558.757, 6732.480, "k^", ms=8, mfc="w", zorder=5); ax2.text(558.95, 6732.65, "32/4-1", fontsize=8, zorder=5)
ax2.set_aspect("equal"); ax2.set_xlabel("Este (km, ED50 UTM 31N)"); ax2.set_ylabel("Norte (km)")
ax2.set_facecolor("#eef4f8")
x0, x1 = ax2.get_xlim(); y0, y1 = ax2.get_ylim()
mapas.escala(ax2, x0 + 0.6, y1 - 1.6, 5.0, alto=0.25)
mapas.norte(ax2, x0 + 9.0, y1 - 3.2, 1.8)
sm = cm.ScalarMappable(norm=norm, cmap=cmap)
fig.canvas.draw(); pos = ax2.get_position()
cax = fig.add_axes([pos.x1 + 0.01, pos.y0, 0.011, pos.height * 0.6])
fig.colorbar(sm, cax=cax, label="ΔP crítico P50 (MPa)")
ax2.set_title("Fallas al nivel del tope Sognefjord (±100 m)", fontsize=10)
tr = Transformer.from_crs("EPSG:23031", "EPSG:4326", always_xy=True)
lon, lat = tr.transform(558757, 6732480)
tierra = mapas.capa("ne_10m_land")
mapas.recuadro_ubicacion(fig, [pos.x0 + pos.width * 0.60, pos.y0 + 0.005, 0.095, 0.27], (1.5, 9.5, 57.8, 63.2),
                         [(tierra, dict(fc="0.88", ec="0.5", lw=0.3))], (lon, lat), "Smeaheia")
ax3 = fig.add_axes([pos.x1 + 0.12, 0.11, 0.97 - pos.x1 - 0.12, 0.80])
top = fal.head(10)
y = np.arange(len(top))
ax3.barh(y, top.dpc_P50, xerr=[top.dpc_P50 - top.dpc_P10, top.dpc_P90 - top.dpc_P50], color=[cmap(norm(v)) for v in top.dpc_P50], ecolor="0.4", capsize=2, edgecolor="0.3", lw=0.5)
ax3.set_yticks(y); ax3.set_yticklabels([n.replace("Fault_interpretation_", "FI ").replace("Main_fault_west", "Vette").replace("_", " ") for n in top.falla], fontsize=8)
ax3.invert_yaxis(); ax3.axvline(0, color="k", lw=0.8); ax3.set_xlabel("ΔP crítico (MPa), P10–P50–P90")
ax3.set_title("Presión crítica de las fallas mayores", fontsize=10)
fig.savefig("figuras/S8_Smeaheia_esfuerzos_fallas.png", bbox_inches="tight", dpi=200); plt.close(fig)
