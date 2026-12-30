"""Sensibilidad de los resultados R3–R4 a los supuestos (tabla R6).

Varía: criterio de activación (distancia 30/50/100 m y 5/10/20 eventos), régimen de esfuerzos del prior
(solo rumbo-deslizante o normal a rumbo-deslizante), permeabilidad (k que reproduce VW1 × 0,5 y × 2) y
radio mínimo del modelo de presión (75 y 300 m). Métricas en validación dejar-una-fuera.
Requiere haber ejecutado antes analisis_resultados_ibdp.py (usa tablas/R3_fallas_IBDP.csv para la geometría).
"""
import os
import numpy as np
import pandas as pd
import ibdp_articulo as ia
from datos_ibdp import catalogo_dd, leer_fallas, distancia_a_superficie

AQUI = os.path.dirname(os.path.abspath(__file__)); os.chdir(AQUI)
CCS2_INI = pd.Timestamp("2017-04-07")
base = pd.read_csv("tablas/R3_fallas_IBDP.csv")
D = catalogo_dd(); D = D[D.tiempo < CCS2_INI].reset_index(drop=True)
F = leer_fallas(); P = np.c_[D.x, D.y, D.prof]
dist_ev = {}
for nom, (v, t) in F.items():
    vv = v.copy(); vv[:, 2] = -vv[:, 2]
    dist_ev[nom] = distancia_a_superficie(P, vv, t)
prior = dict(z_km=1.95, Sv_g=(23.4, 0.3), Pp=(20.0, 0.2), Sh=(28.4, 34.8), az=(70, 10),
             mu=(0.6, 0.12, 0.3, 0.9), frac_SH=(0, 1), eta=(0.05, 1.0))

def act_het(fallas, dp, esc, seed):
    rng = np.random.default_rng(seed); z = rng.standard_normal((len(esc), len(fallas)))
    out = np.empty((len(esc), len(fallas)), bool)
    for j, f in enumerate(fallas.itertuples()):
        sn, tau = ia.esfuerzos_en_plano(esc.SH.values, esc.Sh.values, esc.Sv.values, esc.az.values, f.rumbo, f.buzamiento)
        mu_j = np.clip(esc.mu.values + esc.sig.values * z[:, j], 0.2, 1.0)
        out[:, j] = (sn - esc.Pp.values - tau / mu_j) <= esc.eta.values * dp[j]
    return out

def muestrear(n, seed, amplio):
    rng = np.random.default_rng(seed); e = ia.muestrear_parametros(n, prior, rng)
    e["sig"] = rng.uniform(0, 0.15, n)
    if amplio:
        lim = ia.limite_friccional(e.Pp.values, e.Sh.values, e.mu.values)
        e["SH"] = e.Sh + e.frac_SH * np.clip(lim - e.Sh, 0, None)
    return e

def loo(fal, dp, ob, amplio, n=8000):
    p_pri, p_pos = np.zeros(len(fal)), np.zeros(len(fal))
    for j in range(len(fal)):
        m = np.arange(len(fal)) != j
        esc = muestrear(n, 100 + j, amplio)
        act = act_het(fal[m].reset_index(drop=True), dp[m], esc, 200 + j)
        d = (act != ob[m][None, :]).sum(1); ok = d <= np.quantile(d, 0.02)
        a1 = act_het(fal.iloc[[j]], dp[[j]], esc, 300 + j)[:, 0]
        p_pri[j], p_pos[j] = a1.mean(), a1[ok].mean()
    return ia.auc(p_pri, ob), ia.brier(p_pri, ob), ia.auc(p_pos, ob), ia.brier(p_pos, ob)

# presión: se reescala la de la tabla base (Theis es lineal en el caudal; para k y R_MIN se usa la aproximación
# logarítmica de Jacob, ΔP ∝ ln(2,25·D·t/r²)/k, con D y t de la corrida base)
dp0 = base.dp_fin.values
filas = []
def caso(nombre, d_act=50, n_act=10, amplio=True, dp=dp0):
    ob = np.array([(dist_ev[f] <= d_act).sum() >= n_act for f in base.falla])
    r = loo(base, dp, ob, amplio)
    filas.append([nombre, int(ob.sum()), ia.auc(-base.dist_m.values, ob), *r])
    print(filas[-1])

caso("Base (50 m, 10 eventos; normal a rumbo-deslizante)")
for d_act, n_act in [(30, 5), (30, 10), (50, 5), (50, 20), (100, 10), (100, 20)]:
    caso(f"Criterio {d_act} m, {n_act} eventos", d_act, n_act)
caso("Prior solo rumbo-deslizante (SHmax ≥ Sv)", amplio=False)
# permeabilidad ×0,5 y ×2 y radio mínimo: escalado con Jacob
mD, h, phi, mu_b, ct = 0.987e-15, 60.0, 0.20, 0.7e-3, 9e-10
k0 = 83 * mD; t = 1105 * 86400.0
def jacob_scale(k_f, rmin):
    k = k0 * k_f; Dh = k / (phi * mu_b * ct); r = np.maximum(base.dist_m.values, rmin)
    r0 = np.maximum(base.dist_m.values, 150.0); D0 = k0 / (phi * mu_b * ct)
    return dp0 * (np.log(2.25 * Dh * t / r ** 2) / k_f) / np.log(2.25 * D0 * t / r0 ** 2)
caso("k × 0,5 (mayor presión)", dp=jacob_scale(0.5, 150))
caso("k × 2 (menor presión)", dp=jacob_scale(2.0, 150))
caso("Radio mínimo 75 m", dp=jacob_scale(1.0, 75))
caso("Radio mínimo 300 m", dp=jacob_scale(1.0, 300))
T = pd.DataFrame(filas, columns=["caso", "fallas_activas", "AUC_distancia", "AUC_prior", "Brier_prior", "AUC_calibrado", "Brier_calibrado"])
T.to_csv("tablas/R6_sensibilidad.csv", index=False)
print(T.round(2).to_string())
