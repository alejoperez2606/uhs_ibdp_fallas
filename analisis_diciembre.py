"""
analisis_diciembre.py
Análisis de diciembre de 2026 con valores publicados de IBDP (sin el catálogo ni las fallas
del paquete de CO2DataShare, que se integran en enero):

  D1  Reconciliación con Guo et al. (2025): espacio SHmax–ISIP–fricción compatible con la
      sismicidad observada.
  S2b Presión con la historia real de inyección de IBDP (2011–2014) y sensibilidad a la
      transmisividad.
  S3b Susceptibilidad por orientación a la profundidad de la sismicidad (1,95 km) con las
      restricciones publicadas.
  S7b Sensibilidad de la presión crítica incluyendo la ISIP.
  S5b Ventana microbiana con Smeaheia (temperatura estimada) y Frio.
  V1  Verificación del método de calibración con un caso sintético.

Ejecutar desde esta carpeta:  python analisis_diciembre.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import CoolProp.CoolProp as CP
import ibdp_articulo as ia

os.makedirs("figuras", exist_ok=True)
os.makedirs("tablas", exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
coma = lambda v, d=2: f"{v:.{d}f}".replace(".", ",")


def guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(os.path.join("figuras", nombre))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Valores publicados (fuente entre paréntesis)
# ---------------------------------------------------------------------------
Z_EV = 1.95          # km, profundidad media de la sismicidad del cúmulo norte (Guo et al., 2025)
SV_G = 23.0          # MPa/km usado por Guo et al. (2025); Bauer et al. (2016): 23,75
PP0 = 20.0           # MPa, presión de poro inicial (Guo et al., 2025)
ISIP = 31.6          # MPa, Shmin por ISIP (Bauer et al., 2016)
DP_VW1 = 1.14        # MPa, máximo aumento de presión medido en VW1 (Guo et al., 2025)
DP_INY = 23.0 - PP0  # MPa, presión de inyección media de fondo (23 MPa) menos la inicial
SH_INV = {"Conjunto 1 (Guo et al., 2025)": 50.0, "Conjunto 2 (Guo et al., 2025)": 88.0}
MASA_T = 999_215     # t de CO2, nov 2011 – nov 2014 (Guo et al., 2025)
FECHA_INI, FECHA_FIN = pd.Timestamp("2011-11-17"), pd.Timestamp("2014-11-26")


def dpcrit_optimo(SH, Sh, mu, Sv, Pp, az=70.0, buz=90.0):
    """ΔPcrit mínimo entre las fallas verticales (todas las direcciones) para un estado de esfuerzos."""
    rumbos = np.arange(0, 180, 1.0)
    vals = [ia.esfuerzos_en_plano(SH, Sh, Sv, az, r, buz) for r in rumbos]
    return np.min([sn - Pp - t / mu for sn, t in vals], axis=0)


# =========================================================================== D1
Sv_ev = SV_G * Z_EV
SHs = np.linspace(46, 92, 93)
Shs = np.linspace(27.0, 35.0, 81)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
filas_d1 = []
for ax, mu in zip(axs, (0.6, 0.4)):
    M = np.array([[dpcrit_optimo(SH, Sh, mu, Sv_ev, PP0) for SH in SHs] for Sh in Shs])
    cf = ax.contourf(SHs, Shs, M, levels=np.arange(-12, 13, 1.5), cmap="RdYlBu", extend="both")
    cs = ax.contour(SHs, Shs, M, levels=[0, DP_VW1, DP_INY], colors=["k", "k", "k"], linestyles=["-", "--", ":"], linewidths=1.2)
    ax.clabel(cs, fmt={0: "0", DP_VW1: "1,14 MPa (VW1)", DP_INY: "3 MPa (inyección)"}, fontsize=7)
    ax.plot(SHs, np.interp(SHs, ia.limite_friccional(PP0, Shs, mu), Shs, left=np.nan, right=np.nan), color="0.3", lw=0.8)
    for lab, sh in SH_INV.items():
        ax.plot(sh, ISIP, "k*", ms=11)
        ax.annotate(lab.split(" (")[0], (sh, ISIP), xytext=(-10, -16), textcoords="offset points", fontsize=8)
    ax.axhline(ISIP, color="0.4", lw=0.6, ls="-.")
    ax.set_xlabel("SHmax (MPa) a 1,95 km")
    ax.set_title(f"μ = {coma(mu, 1)}")
    for SH in (50, 56, 70):
        for Sh in (28.5, 31.6):
            filas_d1.append([mu, SH, Sh, round(float(dpcrit_optimo(SH, Sh, mu, Sv_ev, PP0)), 2)])
axs[0].set_ylabel("Shmin = ISIP (MPa)")
fig.colorbar(cf, ax=axs, label="ΔP crítico de la falla vertical mejor orientada (MPa)", shrink=0.9)
fig.suptitle("La sismicidad con ΔP ≤ 1,14 MPa exige ISIP baja, SHmax cerca del límite friccional o fricción < 0,6", fontsize=10)
fig.savefig("figuras/D1_reconciliacion_Guo2025.png", bbox_inches="tight"); plt.close(fig)
d1 = pd.DataFrame(filas_d1, columns=["mu", "SHmax_MPa", "ISIP_MPa", "dPcrit_optimo_MPa"])
d1.to_csv("tablas/D1_reconciliacion.csv", index=False)

# =========================================================================== S2b
T_K, P_Pa = 50 + 273.15, 21.1e6
rho_co2 = CP.PropsSI("D", "T", T_K, "P", P_Pa, "CarbonDioxide")
dias = (FECHA_FIN - FECHA_INI).days
masa_d = MASA_T / dias
Q = masa_d * 1000 / rho_co2 / 86400            # m3/s
mu_b, ct, phi, h = 0.7e-3, 9e-10, 0.20, 60.0
mD = 0.987e-15
t = np.linspace(1, dias + 2 * 365, 3000) * 86400
tc, qq = np.array([0.0, dias * 86400.0]), np.array([Q, 0.0])
ks = [50, 100, 200, 400]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.0))
r = np.linspace(100, 6000, 200)
filas_s2 = []
for kk, c in zip(ks, ["C3", "C1", "C0", "C2"]):
    k = kk * mD
    dp_r = np.array([ia.theis_superposicion(ri, [dias * 86400.0 - 1], tc, qq, k, h, phi, mu_b, ct)[0] for ri in r]) / 1e6
    axs[0].plot(r / 1000, dp_r, color=c, label=f"k·h = {kk * h / 1000:.0f} D·m".replace(".", ","))
    dp_t = ia.theis_superposicion(2000.0, t, tc, qq, k, h, phi, mu_b, ct) / 1e6
    axs[1].plot(t / 86400 / 365.25, dp_t, color=c)
    dp2m = ia.theis_superposicion(2000.0, [60 * 86400.0], tc, qq, k, h, phi, mu_b, ct)[0] / 1e6
    filas_s2.append([kk, kk * h / 1000, round(float(np.interp(300, r, dp_r)), 2), round(float(np.interp(1000, r, dp_r)), 2),
                     round(float(np.interp(2000, r, dp_r)), 2), round(float(dp2m), 2)])
axs[0].axhline(DP_VW1, color="k", ls="--", lw=1)
axs[0].text(4.0, DP_VW1 + 0.05, "máx. medido en VW1: 1,14 MPa", fontsize=8)
axs[0].axvspan(1.6, 2.4, color="0.9")
axs[0].text(2.0, axs[0].get_ylim()[1] * 0.9 if axs[0].get_ylim()[1] > 0 else 1, "cluster", ha="center", fontsize=8)
axs[0].set_xlabel("Distancia a CCS1 (km)"); axs[0].set_ylabel("ΔP al final de la inyección (MPa)")
axs[0].legend(frameon=False, fontsize=8); axs[0].set_title("Perfil de presión (nov 2014)")
axs[1].axvspan(0, dias / 365.25, color="0.93")
axs[1].axvline(60 / 365.25, color="k", lw=0.8, ls=":")
axs[1].text(60 / 365.25 + 0.03, axs[1].get_ylim()[1] * 0.85, "primeros eventos\nlocalizados (~2 meses)", fontsize=7)
axs[1].set_xlabel("Años desde el inicio de la inyección"); axs[1].set_ylabel("ΔP a 2 km (MPa)")
axs[1].set_title("Presión en el cluster (2 km)")
fig.suptitle(f"Inyección real de IBDP (999 215 t en {dias} días, {coma(masa_d / 1000, 2)} kt/d): la presión que llega a 2 km depende de la transmisividad", fontsize=10)
guardar(fig, "S2b_presion_inyeccion_IBDP.png")
s2b = pd.DataFrame(filas_s2, columns=["k_mD", "kh_Dm", "dP_0.3km", "dP_1km", "dP_2km", "dP_2km_a_2meses"])
s2b.to_csv("tablas/S2b_presion_IBDP.csv", index=False)
DP_2KM = float(s2b.loc[s2b.k_mD == 100, "dP_2km"].iloc[0])

# =========================================================================== S3b
rng = np.random.default_rng(42)
N = 3000
prior_pub = dict(z_km=Z_EV, Sv_g=(23.4, 0.6), Pp=(PP0, 0.3), Sh=(ISIP * 0.9, ISIP * 1.1), az=(70, 5),
                 mu=(0.6, 0.1, 0.3, 0.9), frac_SH=(0, 1), eta=(1, 1))
esc = ia.muestrear_parametros(N, prior_pub, rng)
rumbos = np.arange(0, 180, 5); buzs = np.arange(30, 91, 5)
grid = pd.DataFrame([(r_, b_) for b_ in buzs for r_ in rumbos], columns=["rumbo", "buzamiento"])
dpc = ia.dp_critico_fallas(grid, esc)
med = np.median(dpc, axis=0).reshape(len(buzs), len(rumbos))
p_vw1 = (dpc <= DP_VW1).mean(axis=0).reshape(len(buzs), len(rumbos))
p_2km = (dpc <= DP_2KM).mean(axis=0).reshape(len(buzs), len(rumbos))
fig, axs = plt.subplots(1, 3, figsize=(13, 4.0))
for ax, Z, cm, tt, lab in [(axs[0], med, "viridis_r", "ΔP crítico mediano", "MPa"),
                           (axs[1], p_vw1, "magma_r", f"P(desl.) con ΔP = {coma(DP_VW1)} MPa (VW1)", "probabilidad"),
                           (axs[2], p_2km, "magma_r", f"P(desl.) con ΔP = {coma(DP_2KM)} MPa (2 km)", "probabilidad")]:
    im = ax.pcolormesh(rumbos, buzs, Z, cmap=cm, shading="nearest", vmin=0, vmax=(None if cm == "viridis_r" else 1))
    fig.colorbar(im, ax=ax, label=lab)
    ax.set_xlabel("Rumbo (°)"); ax.set_title(tt, fontsize=9)
    for a in (40, 100):
        ax.axvline(a, color="w", ls=":", lw=1)
axs[0].set_ylabel("Buzamiento (°)")
fig.suptitle("A 1,95 km y con las restricciones publicadas, las fallas subverticales a ~30° de SHmax (N70°E) siguen siendo las más susceptibles", fontsize=10)
guardar(fig, "S3b_susceptibilidad_1p95km.png")
idx = np.argsort(med.ravel())[:5]
s3b = pd.DataFrame([[rumbos[i % len(rumbos)], buzs[i // len(rumbos)], med.ravel()[i], p_vw1.ravel()[i], p_2km.ravel()[i]] for i in idx],
                   columns=["rumbo", "buzamiento", "dPcrit_mediano", "P_VW1", "P_2km"]).round(2)
s3b.to_csv("tablas/S3b_orientaciones.csv", index=False)

# =========================================================================== S7b
def dp_n40(Sv_g, Pp, Sh, mu, frac, az):
    Sv = Sv_g * Z_EV
    SH = Sv + frac * np.clip(ia.limite_friccional(Pp, Sh, mu) - Sv, 0, None)
    sn, tau = ia.esfuerzos_en_plano(SH, Sh, Sv, az, 40.0, 90.0)
    return sn - Pp - tau / mu

rangos = {"Fricción μ": ("mu", 0.47, 0.6, 0.73), "Magnitud de SHmax (fracción)": ("frac", 0.1, 0.5, 0.9),
          "ISIP / Shmin (MPa)": ("Sh", 29.0, 31.6, 34.2), "Azimut de SHmax (°)": ("az", 63.6, 70, 76.4),
          "Gradiente de Sv (MPa/km)": ("Sv_g", 22.6, 23.4, 24.2), "Presión de poro (MPa)": ("Pp", 19.6, 20.0, 20.4)}
base = {v[0]: v[2] for v in rangos.values()}
b0 = float(dp_n40(**base))
filas = []
for nom, (key, lo, me, hi) in rangos.items():
    a = dict(base); a[key] = lo; vlo = float(dp_n40(**a)); a[key] = hi; vhi = float(dp_n40(**a))
    filas.append([nom, lo, hi, vlo, vhi, abs(vhi - vlo)])
s7b = pd.DataFrame(filas, columns=["parametro", "P10", "P90", "dP_P10", "dP_P90", "variacion"]).sort_values("variacion")
rng7 = np.random.default_rng(7)
n7 = 5000
smp = dict(mu=np.clip(rng7.normal(0.6, 0.1, n7), 0.3, 0.9), frac=rng7.uniform(0, 1, n7), Sh=rng7.uniform(28.4, 34.8, n7),
           az=rng7.normal(70, 5, n7), Sv_g=rng7.normal(23.4, 0.6, n7), Pp=rng7.normal(20, 0.3, n7))
dmc = dp_n40(**smp)
s7b["rho_spearman"] = [round(spearmanr(smp[rangos[p][0]], dmc)[0], 2) for p in s7b.parametro]
fig, ax = plt.subplots(figsize=(8.5, 3.8))
for i, rr in enumerate(s7b.itertuples()):
    lo_, hi_ = min(rr.dP_P10, rr.dP_P90, b0), max(rr.dP_P10, rr.dP_P90, b0)
    ax.barh(i, hi_ - lo_, left=lo_, color="0.85")
    ax.plot(rr.dP_P10, i, "o", color="C0", label="parámetro en P10" if i == 0 else None)
    ax.plot(rr.dP_P90, i, "o", color="C3", label="parámetro en P90" if i == 0 else None)
ax.set_yticks(range(len(s7b))); ax.set_yticklabels(s7b.parametro, fontsize=8)
ax.axvline(b0, color="k", lw=1); ax.axvline(0, color="C3", ls=":", lw=1); ax.axvline(DP_VW1, color="k", ls="--", lw=0.8)
ax.text(DP_VW1 + 0.05, len(s7b) - 0.6, "1,14 MPa", fontsize=7)
ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.set_xlabel("ΔP crítico (MPa), falla vertical N40°E a 1,95 km")
ax.set_title(f"Con la ISIP como incógnita, la fricción, SHmax y la ISIP controlan el resultado (caso base {coma(b0, 1)} MPa)", fontsize=9)
guardar(fig, "S7b_sensibilidad_ISIP.png")
s7b.round(2).to_csv("tablas/S7b_sensibilidad.csv", index=False)
p10, p50, p90 = np.percentile(dmc, [10, 50, 90])

# =========================================================================== S5b
# Smeaheia: gradientes del paquete de datos (Statoil, marzo de 2018), tope Sognefjord en 32/4-1 a 1214 m b.n.m.
#   estudio de factibilidad: 6 °C a 82 m y 37 °C a 1020 m; selección de concepto: 51,5 °C a 1200 m y 62,6 °C a 1500 m
Z_SOG = 1214.0
T_fact = 6 + (37 - 6) / (1020 - 82) * (Z_SOG - 82)
T_conc = 51.5 + (62.6 - 51.5) / 300 * (Z_SOG - 1200)
T_sm = (T_fact + T_conc) / 2
grad_sm = (62.6 - 51.5) / 300
# Salinidad de Smeaheia estimada con registros del pozo 32/4-1 (ley de Archie, Sw = 1, a = 1, n = 2) en arenas limpias
# saturadas de agua de la Fm Sognefjord (1238–1400 m MD, GR < 45 API, PHIT > 0,22); Rw llevado a 75 °F con Arps (1953)
# y convertido a NaCl equivalente con la aproximación de Bateman y Konen (1977). m = 1,8 / 2,0 / 2,2.
def salinidad_smeaheia():
    import lasio
    ruta = os.path.join("datos", "smeaheia", "Well_Logs", "data", "32 4-1")
    if not os.path.exists(ruta):
        return None
    d = lasio.read(ruta, ignore_header_errors=True).df().reset_index()
    s_ = d[(d.DEPT >= 1238) & (d.DEPT <= 1400) & (d.GR < 45) & (d.PHIT > 0.22) & (d.HRD > 0)].dropna(subset=["HRD", "PHIT"])
    TF = T_sm * 9 / 5 + 32
    res = {}
    for m_ in (1.8, 2.0, 2.2):
        rw = s_.HRD * s_.PHIT ** m_
        rw75 = rw * (TF + 6.77) / (75 + 6.77)
        res[m_] = float(np.median(10 ** ((3.562 - np.log10(rw75 - 0.0123)) / 0.955) / 1000))
    return res, len(s_)
_sal = salinidad_smeaheia()
SAL_SM = (_sal[0][1.8], _sal[0][2.0], _sal[0][2.2]) if _sal else (35, 67.5, 100)
print("Salinidad Smeaheia (g/L, m = 1,8/2,0/2,2):", [round(v) for v in SAL_SM], "muestras:", _sal[1] if _sal else 0)
sitios = pd.DataFrame([
    ["IBDP (Mt. Simon)", 50, 180, 180, 200],
    ["Frio (Frio C)", 53, 93, 93, 93],
    ["Smeaheia (Sognefjord; salinidad por registros)", T_sm, SAL_SM[1], SAL_SM[0], SAL_SM[2]],
    ["Pleasant Bayou (referencia)", 153, 131, 131, 131],
], columns=["sitio", "T_C", "sal", "sal_min", "sal_max"])
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.axvspan(0, 90, color="#f4cccc", alpha=0.6, lw=0); ax.axvspan(90, 122, color="#fde9c9", alpha=0.7, lw=0)
ax.axvspan(122, 180, color="#d9ead3", alpha=0.7, lw=0); ax.axhspan(257, 320, color="#d9ead3", alpha=0.7, lw=0)
ax.text(55, 232, "Riesgo microbiano alto", ha="center", fontsize=9); ax.text(106, 225, "Riesgo\nbajo", ha="center", fontsize=9)
ax.text(151, 225, "Sin vida\n(>122 °C)", ha="center", fontsize=9)
ax.text(100, 285, "Sin vida por salinidad (>4,4 M NaCl ≈ 257 g/L)", ha="center", fontsize=9)
for _, s in sitios.iterrows():
    y = s.sal if s.sal is not None and not pd.isna(s.sal) else (s.sal_min + s.sal_max) / 2
    xe = [[T_sm - T_fact], [T_conc - T_sm]] if s.sitio.startswith("Smeaheia") else None
    ax.errorbar(s.T_C, y, xerr=xe, yerr=[[y - s.sal_min], [s.sal_max - y]], fmt="o", color="k", capsize=3, ms=5)
    ax.annotate(s.sitio, (s.T_C, y), xytext=(7, 5), textcoords="offset points", fontsize=8)
ax.set_xlim(20, 180); ax.set_ylim(0, 320)
ax.set_xlabel("Temperatura del reservorio (°C)"); ax.set_ylabel("Salinidad (g/L)")
ax.set_title("Los tres acuíferos del estudio están en la ventana de riesgo microbiano alto", fontsize=10)
guardar(fig, "S5b_ventana_microbiana_3sitios.png")
sitios.round(1).to_csv("tablas/S5b_ventana.csv", index=False)

# =========================================================================== V1
# Caso sintético: 60 fallas con orientaciones y distancias aleatorias; parámetros "verdaderos"
# conocidos; se generan las fallas "activas" y se comprueba que la calibración los recupera.
rs = np.random.default_rng(2026)
nf = 80
fallas = pd.DataFrame(dict(rumbo=rs.uniform(0, 180, nf), buzamiento=rs.uniform(55, 90, nf), dist_m=rs.uniform(500, 5000, nf)))
k_s = 150 * mD
dp_f = np.array([ia.theis_superposicion(d, [dias * 86400.0 - 1], tc, qq, k_s, h, phi, mu_b, ct)[0] for d in fallas.dist_m]) / 1e6
verdad = dict(mu=0.45, frac_SH=0.55, eta=0.6, Sh=30.5)
prior_v = dict(z_km=Z_EV, Sv_g=(23.4, 0.3), Pp=(PP0, 0.2), Sh=(28.4, 34.8), az=(70, 3),
               mu=(0.6, 0.12, 0.3, 0.9), frac_SH=(0, 1), eta=(0.1, 1.0))
esc_v = pd.DataFrame([dict(mu=verdad["mu"], Sv=23.4 * Z_EV, Pp=PP0, Sh=verdad["Sh"], az=70.0, frac_SH=verdad["frac_SH"],
                           eta=verdad["eta"])])
esc_v["SH"] = esc_v.Sv + esc_v.frac_SH * np.clip(ia.limite_friccional(esc_v.Pp, esc_v.Sh, esc_v.mu) - esc_v.Sv, 0, None)
# heterogeneidad: cada falla real tiene su propia fricción alrededor del valor medio verdadero
mu_i = verdad["mu"] + rs.normal(0, 0.04, nf)
def obs_con(dp):
    out = np.zeros(nf, bool)
    for j in range(nf):
        e = esc_v.copy(); e["mu"] = mu_i[j]
        e["SH"] = e.Sv + e.frac_SH * np.clip(ia.limite_friccional(e.Pp, e.Sh, verdad["mu"]) - e.Sv, 0, None)
        out[j] = ia.activadas(ia.dp_critico_fallas(fallas.iloc[[j]], e), dp[[j]], e.eta.values)[0, 0]
    return out
obs = obs_con(dp_f)
# validación cruzada espacial: se calibra con la mitad de las fallas y se evalúa en la otra mitad
perm = rs.permutation(nf); ent, pru = perm[: nf // 2], perm[nf // 2:]
cal = ia.calibrar_abc(fallas.iloc[ent].reset_index(drop=True), dp_f[ent], obs[ent], prior_v, n=20000, aceptar=0.02, seed=3)
f_pru = fallas.iloc[pru].reset_index(drop=True)
p_prior_fin = ia.probabilidad_con(f_pru, dp_f[pru], cal["esc"])
p_post_fin = ia.probabilidad_con(f_pru, dp_f[pru], cal["aceptados"])
o_pru = obs[pru]
met = pd.DataFrame([
    ["Sin calibrar (prior)", ia.auc(p_prior_fin, o_pru), ia.brier(p_prior_fin, o_pru)],
    ["Calibrado (ABC)", ia.auc(p_post_fin, o_pru), ia.brier(p_post_fin, o_pru)],
], columns=["modelo", "AUC", "Brier"]).round(3)
met.to_csv("tablas/V1_metricas_sinteticas.csv", index=False)
fig, axs = plt.subplots(1, 3, figsize=(11, 3.3))
for ax, (par, nom) in zip(axs, [("mu", "Fricción μ"), ("frac_SH", "Magnitud de SHmax (fracción)"), ("eta", "Transmisión η")]):
    ax.hist(cal["esc"][par], bins=30, density=True, color="0.8", label="prior")
    ax.hist(cal["aceptados"][par], bins=30, density=True, color="C0", alpha=0.8, label="posterior")
    ax.axvline(verdad[par], color="C3", lw=2, label="valor verdadero")
    ax.set_title(nom, fontsize=9); ax.set_yticks([])
axs[0].legend(frameon=False, fontsize=7)
fig.suptitle("Verificación con datos sintéticos: la calibración recupera la fricción; SHmax y η no se separan sin datos adicionales", fontsize=10)
guardar(fig, "V1_verificacion_calibracion.png")

# ---------------------------------------------------------------------------
print("rho_CO2 (kg/m3):", round(rho_co2, 1), "| masa diaria (t/d):", round(masa_d), "| caudal (m3/d):", round(Q * 86400))
print("\nD1\n", d1.to_string(index=False))
print("\nS2b\n", s2b.to_string(index=False))
print("\nS3b\n", s3b.to_string(index=False), "\nfracción P_VW1>0,1:", round(float((p_vw1 > 0.1).mean()), 2))
print("\nS7b\n", s7b.round(2).to_string(index=False), f"\ncaso base {b0:.2f}; MC P10/P50/P90 {p10:.2f}/{p50:.2f}/{p90:.2f}")
print("\nS5b Smeaheia T en el tope Sognefjord:", round(T_fact, 1), "a", round(T_conc, 1), "°C")
print("\nV1 activas total:", int(obs.sum()), "entrenamiento:", int(obs[ent].sum()), "prueba:", int(o_pru.sum()), "\n", met.to_string(index=False))
print("posterior mediana:", cal["aceptados"][["mu", "frac_SH", "eta"]].median().round(2).to_dict())
