"""Primeros resultados del artículo con los datos reales de IBDP.

Entradas (carpeta datos/, CO2DataShare, DOI 10.11582/2022.00017):
  - Catálogo ISGS (5397 eventos localizados) y catálogo relocalizado (Dando et al., 2021; 4293 eventos).
  - 28 superficies de falla y los horizontes del modelo Petrel 2021.

Salidas: figuras/R1–R5 y tablas/R*.csv
  R1 Catálogo: mapa, profundidad respecto al tope del Precámbrico y evolución temporal.
  R2 Magnitud de completitud y valor b (inyección de CCS1 y poscierre).
  R3 Fallas mapeadas: geometría, eventos asociados y presión estimada en cada una.
  R4 Calibración ABC con el catálogo real y validación (dejar-una-fuera y temporal).
  R5 Proyección a 10 ciclos de H2 con los parámetros calibrados.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from scipy.optimize import brentq
import CoolProp.CoolProp as CP
import ibdp_articulo as ia
from datos_ibdp import (catalogo_isgs, catalogo_dd, leer_fallas, leer_horizonte,
                        distancia_a_superficie, CCS1_XY)

AQUI = os.path.dirname(os.path.abspath(__file__))
os.chdir(AQUI)
os.makedirs("figuras", exist_ok=True); os.makedirs("tablas", exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
coma = lambda x, n=2: f"{x:.{n}f}".replace(".", ",")
def guardar(fig, nombre):
    fig.tight_layout(); fig.savefig(os.path.join("figuras", nombre), bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ constantes publicadas
INI, FIN = pd.Timestamp("2011-11-17"), pd.Timestamp("2014-11-26")   # inyección de CCS1
CCS2_INI = pd.Timestamp("2017-04-07")                              # inicio de CCS2 (fin de la ventana)
T1 = pd.Timestamp("2012-09-30")                                     # corte de la validación temporal
MASA_T, Z_EV, PP0, ISIP, DP_VW1 = 999_215, 1.95, 20.0, 31.6, 1.14
# Distancia CCS1–VW1 en el Mt. Simon a partir de los topes de Petrel (Well Information): 315 m
R_VW1 = float(np.hypot(342840.31 - 342819.27, 1169576.51 - 1170609.74) * 0.3048)
# Inyección mensual de CCS1 (kt), digitalizada de la figura 8-1 del informe final (ISGS, 2021),
# de noviembre de 2011 a noviembre de 2014, escalada al total de 999 215 t
INY_MENSUAL_KT = [6.8, 27.0, 29.3, 27.3, 23.4, 29.2, 25.2, 28.9, 29.8, 31.8, 23.7, 23.2, 29.7, 24.6, 31.6, 28.5,
                  17.4, 31.1, 28.3, 21.3, 27.2, 30.1, 28.4, 25.7, 29.5, 35.5, 31.0, 20.1, 25.9, 28.3, 32.2, 28.4,
                  31.0, 30.6, 30.4, 17.8, 26.1]
# Régimen: el informe geomecánico de fase 4 indica régimen normal con intervalos de transición a
# rumbo-deslizante en el Mt. Simon inferior, por lo que SHmax se muestrea entre Shmin y el límite friccional
REGIMEN_AMPLIO = True
D_ACT, N_ACT, R_MIN = 50.0, 10, 150.0       # criterio de activación y radio mínimo del modelo de presión
mD, h, phi, mu_b, ct = 0.987e-15, 60.0, 0.20, 0.7e-3, 9e-10
salida = []
def log(*a):
    s = " ".join(str(x) for x in a); print(s); salida.append(s)

# ================================================================== R1 catálogo
I, D = catalogo_isgs(), catalogo_dd()
I = I[I.tiempo < CCS2_INI].reset_index(drop=True)
D = D[D.tiempo < CCS2_INI].reset_index(drop=True)
vpc, _ = leer_horizonte("PreCambrian"); vms, _ = leer_horizonte("Mt_Simon")
zpc_ev = -griddata(vpc[:, :2], vpc[:, 2], D[["x", "y"]].values, method="linear")
D["rel_pc"] = D.prof - zpc_ev
log(f"Catálogo ISGS hasta el inicio de CCS2: {len(I)} eventos; relocalizado: {len(D)}")
log(f"Profundidad (bajo el nivel del mar): mediana {coma(D.prof.median()/1000)} km; "
    f"{coma(100*np.nanmean(D.rel_pc > 0), 0)} % bajo el tope del Precámbrico")
F = leer_fallas()

import mapas
from pyproj import Transformer
FT_ = 0.3048
POZOS = {"CCS1": (342840.31, 1169576.51), "VW1": (342819.27, 1170609.74), "CCS2": (344297.78, 1172918.46),
         "VW2": (343014.58, 1175049.18)}   # topes del Mt. Simon A (Petrel, NAD27 Illinois Este, ft)
fig = plt.figure(figsize=(12, 5.6))
ax = fig.add_axes([0.06, 0.09, 0.55, 0.84])
# fondo: elevación del tope del Precámbrico (modelo Petrel 2020) en relieve sombreado
xs = np.linspace(min(D.x.min(), vpc[:, 0].min()) - 200, max(D.x.max(), vpc[:, 0].max()) + 200, 320); ys = np.linspace(min(D.y.min(), vpc[:, 1].min()) - 200, max(D.y.max(), vpc[:, 1].max()) + 200, 320)
XX, YY = np.meshgrid(xs, ys)
ZZ = -griddata(vpc[:, :2], vpc[:, 2], (XX, YY), method="linear")
from matplotlib.colors import LightSource
ls = LightSource(azdeg=315, altdeg=40)
Zm = np.ma.masked_invalid(ZZ)
cf = ax.contourf(XX / 1000, YY / 1000, Zm, levels=np.arange(1900, 2080, 10), cmap="YlOrBr", alpha=0.55, zorder=0)
ax.contour(XX / 1000, YY / 1000, Zm, levels=np.arange(1900, 2080, 20), colors="0.55", linewidths=0.4, zorder=1)
ax.set_facecolor("0.93")
from scipy.spatial import ConvexHull
hull = ConvexHull(vpc[:, :2]); hp = vpc[hull.vertices, :2] / 1000
ax.plot(np.r_[hp[:, 0], hp[0, 0]], np.r_[hp[:, 1], hp[0, 1]], "--", color="0.35", lw=0.9, zorder=1)
ax.text(hp[:, 0].min() + 0.03, hp[:, 1].max() - 0.12, "límite del modelo\nPetrel 2020", fontsize=7, color="0.3", zorder=4)
for k, (v, t) in F.items():
    m = (-v[:, 2] > 1900) & (-v[:, 2] < 2100)
    ax.plot(v[m, 0] / 1000, v[m, 1] / 1000, ".", ms=0.7, color="0.25", zorder=2)
sc = ax.scatter(D.x / 1000, D.y / 1000, c=D.mag, s=2.5, cmap="viridis", vmin=-1.8, vmax=0.5, zorder=3)
for nom, (px, py) in POZOS.items():
    ax.plot(px * FT_ / 1000, py * FT_ / 1000, "^" if nom.startswith("VW") else "*", ms=8 if nom.startswith("VW") else 13,
            color="w" if nom.startswith("VW") else ("r" if nom == "CCS1" else "orange"), mec="k", zorder=5)
    ax.text(px * FT_ / 1000 + 0.06, py * FT_ / 1000 + 0.05, nom, fontsize=8, fontweight="bold", zorder=5)
ax.set_aspect("equal", adjustable="box", anchor="W"); ax.set_xlabel("Este (km, NAD27 Illinois Este)"); ax.set_ylabel("Norte (km)")
x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim(); fig.canvas.draw()
mapas.escala(ax, x1 - 1.35, y0 + 0.15, 1.0, alto=0.06)
mapas.norte(ax, x0 + 0.25, y1 - 0.75, 0.4)
pos = ax.get_position()
cax1 = fig.add_axes([pos.x1 + 0.012, pos.y0 + pos.height * 0.54, 0.012, pos.height * 0.44]); cax2 = fig.add_axes([pos.x1 + 0.012, pos.y0, 0.012, pos.height * 0.44])
fig.colorbar(sc, cax=cax1, label="Mw"); fig.colorbar(cf, cax=cax2, label="Tope del Precámbrico (m b.n.m.)")
ax.set_title("Eventos relocalizados, fallas mapeadas (1,9–2,1 km) y tope del Precámbrico", fontsize=10)
tr = Transformer.from_crs("EPSG:26771", "EPSG:4326", always_xy=True)
lon, lat = tr.transform(*POZOS["CCS1"])
est = mapas.capa("ne_50m_admin_1_states_provinces", lambda p: p.get("admin") == "United States of America")
mapas.recuadro_ubicacion(fig, [pos.x0 + 0.004, pos.y0 + 0.006, 0.14, 0.25], (-97.5, -80.5, 33.5, 46.5),
                         [(est, dict(fc="0.93", ec="0.6", lw=0.3, resaltar=lambda p: p.get("name") == "Illinois", fc_res="0.78"))],
                         (lon, lat), "Decatur")
ax2 = fig.add_axes([pos.x1 + 0.17, 0.09, 0.98 - pos.x1 - 0.17, 0.84])
ax2.hist(D.rel_pc.dropna(), bins=np.arange(-250, 400, 20), orientation="horizontal", color="C0")
ax2.axhline(0, color="k", lw=1); ax2.invert_yaxis()
ax2.text(ax2.get_xlim()[1] * 0.35, -15, "tope del Precámbrico", fontsize=8)
ax2.set_ylabel("Profundidad respecto al tope del Precámbrico (m)"); ax2.set_xlabel("Eventos")
ax2.set_title("Profundidad de los eventos", fontsize=10)
fig.savefig(os.path.join("figuras", "R1_catalogo_mapa_profundidad.png"), bbox_inches="tight"); plt.close(fig)

# ================================================================== R2 Mc y valor b
def fmd(ax, mag, etiqueta, c):
    mc = ia.mc_maxima_curvatura(mag.values)
    b, sb, n = ia.valor_b(mag.values, mc)
    bins = np.arange(-2.3, 1.4, 0.1)
    cnt = np.array([(mag >= x - 1e-9).sum() for x in bins])
    ax.semilogy(bins, cnt, "o", ms=3, color=c, label=f"{etiqueta}: Mc = {coma(mc, 1)}, b = {coma(b)} ± {coma(sb)}")
    a = np.log10(n) + b * mc
    xx = np.linspace(mc, 1.2, 10); ax.semilogy(xx, 10 ** (a - b * xx), "-", color=c, lw=1)
    return mc, b, sb, n
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
I_iny = I[(I.tiempo >= INI) & (I.tiempo <= FIN)]; I_pos = I[I.tiempo > FIN]
r_iny = fmd(axs[0], I_iny.mag, "Inyección CCS1", "C0")
r_pos = fmd(axs[0], I_pos.mag, "Poscierre", "C3")
r_tot = (ia.mc_maxima_curvatura(I.mag.values),) + ia.valor_b(I.mag.values, ia.mc_maxima_curvatura(I.mag.values))
axs[0].set_xlabel("Magnitud (Mw)"); axs[0].set_ylabel("N(≥ M)"); axs[0].legend(frameon=False, fontsize=8)
axs[0].set_title("Distribución frecuencia–magnitud")
mens = I.set_index("tiempo").mag.resample("MS").count()
axs[1].bar(mens.index, mens.values, width=25, color="C0")
axs[1].axvspan(INI, FIN, color="0.9", zorder=0); axs[1].text(INI + pd.Timedelta(days=60), mens.max() * 0.92, "inyección CCS1", fontsize=8)
mc_t = ia.mc_maxima_curvatura(I.mag.values)
mens_c = I[I.mag >= mc_t].set_index("tiempo").mag.resample("MS").count()
axs[1].plot(mens_c.index, mens_c.values, "k-", lw=1, label=f"M ≥ Mc ({coma(mc_t, 1)})")
axs[1].set_ylabel("Eventos por mes"); axs[1].legend(frameon=False, fontsize=8); axs[1].set_title("Tasa mensual de eventos localizados")
guardar(fig, "R2_Mc_valor_b_tasa.png")
tabla_b = pd.DataFrame([["Inyección CCS1 (nov 2011 – nov 2014)", *r_iny], ["Poscierre (nov 2014 – abr 2017)", *r_pos], ["Total", *r_tot]],
                       columns=["periodo", "Mc", "b", "sigma_b", "n_sobre_Mc"])
tabla_b.to_csv("tablas/R2_valor_b.csv", index=False)
log(tabla_b.round(2).to_string())
log(f"Fracción de eventos durante la inyección: {coma(100*len(I_iny)/len(I), 0)} %")

# ================================================================== R3 fallas
dias = (FIN - INI).days
rho = CP.PropsSI("D", "T", 50 + 273.15, "P", 21.1e6, "CarbonDioxide")
Q = MASA_T / dias * 1000 / rho / 86400
meses = pd.date_range("2011-11-01", periods=len(INY_MENSUAL_KT), freq="MS")
ini_m = [max(m, INI) for m in meses]; fin_m = [min(m + pd.offsets.MonthBegin(1), FIN) for m in meses]
dur = np.array([(b - a).days for a, b in zip(ini_m, fin_m)], float)
masa = np.array(INY_MENSUAL_KT) / np.sum(INY_MENSUAL_KT) * MASA_T
q_m = masa * 1000 / rho / (dur * 86400)                       # m3/s en el reservorio
tc = np.array([(a - INI).days * 86400.0 for a in ini_m] + [dias * 86400.0])
qq = np.r_[q_m, 0.0]
log(f"Caudal medio {coma(Q*86400, 0)} m3/d; mensual entre {coma(q_m.min()*86400, 0)} y {coma(q_m.max()*86400, 0)} m3/d")
def dp_theis(r, t_s, k):
    return ia.theis_superposicion(max(r, R_MIN), [t_s], tc, qq, k, h, phi, mu_b, ct)[0] / 1e6
# permeabilidad que reproduce el máximo medido en VW1 (1,14 MPa a ~305 m al final de la inyección)
k_cal = brentq(lambda kk: dp_theis(R_VW1, dias * 86400.0 - 1, kk * mD) - DP_VW1, 10, 1000)
log(f"k que reproduce VW1 ({coma(R_VW1, 0)} m): {coma(k_cal, 0)} mD (k·h = {coma(k_cal*h/1000, 1)} D·m); densidad CO2 {coma(rho, 0)} kg/m3")
log(f"k·h/μ del modelo: {coma(k_cal*h/0.3048/(mu_b*1e3), 0)} mD·ft/cP (pruebas de caída de presión en CCS1: 9531 en 2012 y 60 939 en 2013)")
K = k_cal * mD
P = np.c_[D.x, D.y, D.prof]
filas = []
for nom, (v, t) in F.items():
    vv = v.copy(); vv[:, 2] = -vv[:, 2]
    s, b, c = ia.plano_desde_puntos(vv)
    dmin = float(np.min(np.hypot(vv[:, 0] - CCS1_XY[0], vv[:, 1] - CCS1_XY[1])))
    d = distancia_a_superficie(P, vv, t)
    cerca = D.tiempo[d <= D_ACT].sort_values()
    t_act = cerca.iloc[N_ACT - 1] if len(cerca) >= N_ACT else pd.NaT
    filas.append(dict(falla=nom, rumbo=s % 360, buzamiento=b, dist_m=dmin, z_min=vv[:, 2].min(), z_max=vv[:, 2].max(),
                      n_eventos=len(cerca), t_activacion=t_act, activa=len(cerca) >= N_ACT,
                      activa_T1=bool(pd.notna(t_act) and t_act <= T1),
                      dp_fin=dp_theis(dmin, dias * 86400.0 - 1, K),
                      dp_T1=dp_theis(dmin, (T1 - INI).days * 86400.0, K)))
fal = pd.DataFrame(filas).sort_values("dist_m").reset_index(drop=True)
fal.to_csv("tablas/R3_fallas_IBDP.csv", index=False)
log(f"Fallas: {len(fal)}; activas (≥{N_ACT} eventos a ≤{D_ACT:.0f} m antes de CCS2): {fal.activa.sum()}; activas al {T1.date()}: {fal.activa_T1.sum()}")
log(fal[["falla", "rumbo", "buzamiento", "dist_m", "n_eventos", "activa", "activa_T1", "dp_fin"]].round(2).to_string())

# ================================================================== R4 calibración
def act_het(fallas, dp, esc, seed):
    """Deslizamiento con fricción propia de cada falla: mu_ij = mu_i + sig_i · z_ij."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((len(esc), len(fallas)))
    out = np.empty((len(esc), len(fallas)), bool)
    for j, f in enumerate(fallas.itertuples()):
        sn, tau = ia.esfuerzos_en_plano(esc.SH.values, esc.Sh.values, esc.Sv.values, esc.az.values, f.rumbo, f.buzamiento)
        mu_j = np.clip(esc.mu.values + esc.sig.values * z[:, j], 0.2, 1.0)
        out[:, j] = (sn - esc.Pp.values - tau / mu_j) <= esc.eta.values * dp[j]
    return out
def muestrear(n, seed):
    rng = np.random.default_rng(seed)
    e = ia.muestrear_parametros(n, prior, rng)
    if REGIMEN_AMPLIO:
        lim = ia.limite_friccional(e.Pp.values, e.Sh.values, e.mu.values)
        e["SH"] = e.Sh + e.frac_SH * np.clip(lim - e.Sh, 0, None)
    e["sig"] = rng.uniform(0, 0.15, n)
    return e
def calibrar(fallas, dp, ob, n, seed, aceptar=0.02):
    esc = muestrear(n, seed)
    act = act_het(fallas, dp, esc, seed + 1)
    dist = (act != np.asarray(ob, bool)[None, :]).sum(axis=1)
    ok = dist <= np.quantile(dist, aceptar)
    return dict(esc=esc, aceptados=esc[ok].reset_index(drop=True), p_prior=act.mean(0), p_post=act[ok].mean(0),
                umbral=np.quantile(dist, aceptar))
def prob(fallas, dp, esc, seed=999):
    return act_het(fallas, dp, esc, seed).mean(0)
prior = dict(z_km=Z_EV, Sv_g=(23.4, 0.3), Pp=(PP0, 0.2), Sh=(28.4, 34.8), az=(70, 10),
             mu=(0.6, 0.12, 0.3, 0.9), frac_SH=(0, 1), eta=(0.05, 1.0))
obs = fal.activa.values
NS = 30000
cal = calibrar(fal, fal.dp_fin.values, obs, NS, 7)
post = cal["aceptados"]
p_pri = prob(fal, fal.dp_fin.values, cal["esc"], seed=8)
p_pos = prob(fal, fal.dp_fin.values, post, seed=8)  # fricción por falla nueva: evita el sesgo de selección
m_dist = -fal.dist_m.values  # modelo nulo: solo distancia (rango)
res = [["Solo distancia (referencia)", ia.auc(m_dist, obs), np.nan],
       ["Prior (sin calibrar)", ia.auc(p_pri, obs), ia.brier(p_pri, obs)],
       ["Posterior (calibrado, mismas fallas)", ia.auc(p_pos, obs), ia.brier(p_pos, obs)]]
# validación dejar-una-fuera
p_loo = np.zeros(len(fal)); p_loo_pri = np.zeros(len(fal))
for j in range(len(fal)):
    m = np.arange(len(fal)) != j
    cj = calibrar(fal[m].reset_index(drop=True), fal.dp_fin.values[m], obs[m], 15000, 100 + j)
    p_loo[j] = prob(fal.iloc[[j]], fal.dp_fin.values[[j]], cj["aceptados"])[0]
    p_loo_pri[j] = prob(fal.iloc[[j]], fal.dp_fin.values[[j]], cj["esc"])[0]
res.append(["Dejar-una-fuera: prior", ia.auc(p_loo_pri, obs), ia.brier(p_loo_pri, obs)])
res.append(["Dejar-una-fuera: calibrado", ia.auc(p_loo, obs), ia.brier(p_loo, obs)])
# validación temporal: se calibra con el estado al corte T1 y se predice el estado final
cal_t = calibrar(fal, fal.dp_T1.values, fal.activa_T1.values, NS, 11)
p_t_pri = prob(fal, fal.dp_fin.values, cal_t["esc"])
p_t_pos = prob(fal, fal.dp_fin.values, cal_t["aceptados"])
nuevas = ~fal.activa_T1.values
res.append([f"Temporal (calibrado al {T1.strftime('%d/%m/%Y')}): prior", ia.auc(p_t_pri, obs), ia.brier(p_t_pri, obs)])
res.append(["Temporal: calibrado", ia.auc(p_t_pos, obs), ia.brier(p_t_pos, obs)])
res.append(["Temporal, solo fallas aún inactivas en el corte: prior", ia.auc(p_t_pri[nuevas], obs[nuevas]), ia.brier(p_t_pri[nuevas], obs[nuevas])])
res.append(["Temporal, solo fallas aún inactivas en el corte: calibrado", ia.auc(p_t_pos[nuevas], obs[nuevas]), ia.brier(p_t_pos[nuevas], obs[nuevas])])
met = pd.DataFrame(res, columns=["modelo", "AUC", "Brier"])
met.to_csv("tablas/R4_metricas.csv", index=False)
log(met.round(3).to_string())
par = ["mu", "Sh", "frac_SH", "eta", "SH", "az", "sig"]
resumen = pd.DataFrame({p: [cal["esc"][p].median(), post[p].quantile(0.1), post[p].median(), post[p].quantile(0.9)] for p in par},
                       index=["mediana prior", "P10 post", "P50 post", "P90 post"]).T
resumen.to_csv("tablas/R4_posterior.csv")
log(resumen.round(3).to_string())
log(f"Escenarios aceptados: {len(post)} de {NS}; umbral de discrepancia: {cal['umbral']:.0f} fallas mal clasificadas")
fal["p_prior"], fal["p_post"], fal["p_loo"] = p_pri, p_pos, p_loo

fig, axs = plt.subplots(1, 3, figsize=(12, 4.0), gridspec_kw=dict(width_ratios=[1.5, 1, 1]))
o = np.argsort(fal.dist_m.values)
x = np.arange(len(fal))
axs[0].bar(x - 0.2, p_pri[o], 0.4, color="0.75", label="prior")
axs[0].bar(x + 0.2, p_pos[o], 0.4, color="C0", label="calibrado")
for i, j in enumerate(o):
    if obs[j]:
        axs[0].plot(i, 1.04, "v", color="C3", ms=5)
axs[0].set_xticks(x); axs[0].set_xticklabels(fal.falla.values[o], rotation=90, fontsize=6.5)
axs[0].set_ylabel("Probabilidad de deslizamiento"); axs[0].set_ylim(0, 1.1)
axs[0].legend(frameon=False, fontsize=8, loc="center right"); axs[0].set_title("Fallas ordenadas por distancia a CCS1 (▼ = activa)", fontsize=9)
for ax, p, nombre, lim in [(axs[1], "mu", "Fricción μ", (0.3, 0.9)), (axs[2], "eta", "Transmisión al basamento η", (0, 1))]:
    ax.hist(cal["esc"][p], bins=30, range=lim, density=True, color="0.8", label="prior")
    ax.hist(post[p], bins=30, range=lim, density=True, color="C0", alpha=0.8, label="posterior")
    ax.set_xlabel(nombre); ax.set_yticks([]); ax.legend(frameon=False, fontsize=8)
guardar(fig, "R4_calibracion_catalogo_real.png")

# ================================================================== R5 proyección a H2
Qd = Q * 86400
tc_h, q_h = ia.calendario_h2(Qd, ciclos=10)
t_h = np.linspace(1, tc_h[-1] / 86400 + 60, 2500) * 86400
dp_h_max = np.array([ia.theis_superposicion(max(r, R_MIN), t_h, tc_h, q_h, K, h, phi, mu_b, ct).max() / 1e6 for r in fal.dist_m])
p_h = prob(fal, dp_h_max, post, seed=8)
fal["dp_h2_max"], fal["p_h2"] = dp_h_max, p_h
fal.to_csv("tablas/R3_fallas_IBDP.csv", index=False)
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
r_ej = [300.0, 1000.0, 2000.0]
for r, c in zip(r_ej, ["C3", "C1", "C0"]):
    axs[0].plot(t_h / 86400 / 365.25, ia.theis_superposicion(r, t_h, tc_h, q_h, K, h, phi, mu_b, ct) / 1e6, color=c, lw=1,
                label=f"{coma(r/1000, 1)} km")
axs[0].set_xlabel("Años"); axs[0].set_ylabel("ΔP (MPa)"); axs[0].legend(frameon=False, title="Distancia", fontsize=8)
axs[0].set_title("ΔP con 10 ciclos de H₂ (mismo caudal en reservorio)")
axs[1].scatter(fal.p_post, p_h, c=np.where(obs, "C3", "0.5"), s=25)
for _, f in fal.iterrows():
    if abs(f.p_h2 - f.p_post) > 0.04:
        axs[1].annotate(f.falla.replace("_", " "), (f.p_post, f.p_h2), fontsize=6.5, xytext=(3, 2), textcoords="offset points")
axs[1].plot([0, 1], [0, 1], "k:", lw=0.8)
axs[1].set_xlabel("P(desl.) con la inyección de CO₂ (calibrada)"); axs[1].set_ylabel("P(desl.) con 10 ciclos de H₂")
axs[1].set_title("Probabilidad por falla: CO₂ frente a H₂")
guardar(fig, "R5_proyeccion_H2.png")
log("Proyección H2: ΔP máximo y probabilidad por falla")
log(fal[["falla", "dist_m", "dp_fin", "dp_h2_max", "p_post", "p_h2"]].round(2).to_string())
with open("tablas/salida_resultados.txt", "w") as f:
    f.write("\n".join(salida))
