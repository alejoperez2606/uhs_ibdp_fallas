"""
ibdp_articulo.py
Flujo de trabajo del artículo: evaluación probabilística de la reactivación de fallas
calibrada con la microsismicidad del Illinois Basin–Decatur Project (IBDP) y proyectada
a ciclos de almacenamiento subterráneo de hidrógeno.

Módulos (en un solo archivo para facilitar su uso):
  1. Lectura y control de calidad del catálogo sísmico
  2. Magnitud de completitud (Mc) y valor b
  3. Geometría de fallas a partir de nubes de puntos (ajuste de planos)
  4. Presión de poro: Theis con superposición y caudales diarios; transmisión al basamento (eta)
  5. Probabilidad de deslizamiento por falla (Monte Carlo de Mohr-Coulomb)
  6. Calibración ABC por rechazo y métricas de desempeño (AUC, Brier)
  7. Proyección a ciclos de H2

Unidades SI salvo indicación. Distancias en m, presiones en MPa dentro de la geomecánica.
"""
from __future__ import annotations
import re
import numpy as np
import pandas as pd
from scipy.special import exp1

# ===========================================================================
# 1. Catálogo sísmico
# ===========================================================================
_PATRONES = {
    "tiempo": r"(origin.?time|datetime|date.?time|time|fecha)",
    "x": r"^(x|easting|utm.?x|este)$",
    "y": r"^(y|northing|utm.?y|norte)$",
    "lat": r"(lat)",
    "lon": r"(lon)",
    "prof": r"(depth|prof|z_?m|elev|tvd)",
    "mag": r"(mw|magnitude|mag|ml)",
}


def detectar_columnas(df: pd.DataFrame) -> dict:
    """Asocia columnas del catálogo a variables estándar por nombre."""
    out = {}
    for var, pat in _PATRONES.items():
        for c in df.columns:
            if re.search(pat, str(c).strip().lower()) and c not in out.values():
                out[var] = c
                break
    return out


def leer_catalogo(ruta: str, **kw) -> pd.DataFrame:
    """Lee un catálogo en CSV/TXT/XLSX y devuelve columnas estándar:
    tiempo, x, y (o lat, lon), prof_m, mag. Imprime un resumen de control de calidad."""
    if ruta.lower().endswith((".xls", ".xlsx")):
        df = pd.read_excel(ruta, **kw)
    else:
        df = pd.read_csv(ruta, sep=None, engine="python", **kw)
    cols = detectar_columnas(df)
    std = pd.DataFrame()
    if "tiempo" in cols:
        std["tiempo"] = pd.to_datetime(df[cols["tiempo"]], errors="coerce")
    for k in ("x", "y", "lat", "lon"):
        if k in cols:
            std[k] = pd.to_numeric(df[cols[k]], errors="coerce")
    if "prof" in cols:
        std["prof_m"] = pd.to_numeric(df[cols["prof"]], errors="coerce").abs()
    if "mag" in cols:
        std["mag"] = pd.to_numeric(df[cols["mag"]], errors="coerce")
    n0 = len(std)
    std = std.dropna(subset=[c for c in ("tiempo", "mag") if c in std]).drop_duplicates()
    print(f"Catálogo: {n0} filas leídas, {len(std)} válidas. Columnas detectadas: {cols}")
    return std.reset_index(drop=True)


# ===========================================================================
# 2. Magnitud de completitud y valor b
# ===========================================================================
def mc_maxima_curvatura(mag, dm=0.1, correccion=0.2):
    """Mc por máxima curvatura (Wiemer y Wyss, 2000) más una corrección empírica."""
    m = np.round(np.asarray(mag) / dm) * dm
    bins = np.arange(m.min(), m.max() + dm, dm)
    cuenta = np.array([(np.abs(m - b) < dm / 2).sum() for b in bins])
    return float(bins[np.argmax(cuenta)] + correccion)


def valor_b(mag, mc, dm=0.1):
    """Valor b por máxima verosimilitud (Aki, 1965; corrección de Utsu, 1966) e
    incertidumbre de Shi y Bolt (1982)."""
    m = np.asarray(mag)
    m = m[m >= mc - dm / 2]
    n = len(m)
    b = np.log10(np.e) / (m.mean() - (mc - dm / 2))
    sb = 2.3 * b ** 2 * np.sqrt(((m - m.mean()) ** 2).sum() / (n * (n - 1)))
    return float(b), float(sb), n


# ===========================================================================
# 3. Geometría de fallas
# ===========================================================================
def plano_desde_puntos(xyz: np.ndarray):
    """Ajusta un plano a una nube de puntos (x=Este, y=Norte, z=profundidad positiva hacia abajo).
    Devuelve rumbo (°, regla de la mano derecha), buzamiento (°) y centroide."""
    c = xyz.mean(axis=0)
    _, _, vt = np.linalg.svd(xyz - c)
    n = vt[-1]
    if n[2] < 0:
        n = -n                                   # normal apuntando hacia abajo
    buz = np.degrees(np.arccos(np.clip(n[2], -1, 1)))
    # dirección de buzamiento = proyección horizontal de la normal hacia abajo, opuesta
    az_buz = (np.degrees(np.arctan2(-n[0], -n[1])) + 360) % 360
    rumbo = (az_buz - 90) % 360
    return float(rumbo), float(buz), c


def tabla_fallas(nubes: dict, pozo_xy=(0.0, 0.0)) -> pd.DataFrame:
    """nubes: {nombre: array Nx3}. Devuelve rumbo, buzamiento, centroide y distancia al pozo."""
    filas = []
    for nombre, xyz in nubes.items():
        r, b, c = plano_desde_puntos(np.asarray(xyz, float))
        d = float(np.hypot(c[0] - pozo_xy[0], c[1] - pozo_xy[1]))
        filas.append([nombre, r, b, c[0], c[1], c[2], d])
    return pd.DataFrame(filas, columns=["falla", "rumbo", "buzamiento", "x", "y", "z", "dist_m"])


# ===========================================================================
# 4. Presión de poro
# ===========================================================================
def theis_superposicion(r, t, t_cambio, q, k, h, phi, mu, ct):
    """ΔP (Pa) a la distancia r (m) para caudales q (m3/s) que empiezan en t_cambio (s)."""
    t = np.atleast_1d(np.asarray(t, float))
    D = k / (phi * mu * ct)
    dq = np.diff(np.concatenate([[0.0], np.asarray(q, float)]))
    out = np.zeros_like(t)
    for ti, dqi in zip(t_cambio, dq):
        if dqi == 0:
            continue
        m = t > ti
        out[m] += dqi * mu / (4 * np.pi * k * h) * exp1(r ** 2 / (4 * D * (t[m] - ti)))
    return out


def caudales_diarios_a_cambios(fechas, masa_t_d, rho_kg_m3):
    """Convierte una serie diaria de masa inyectada (t/d) en tiempos de cambio (s) y caudales (m3/s)."""
    fechas = pd.to_datetime(pd.Series(fechas)).reset_index(drop=True)
    q = np.asarray(masa_t_d, float) * 1000 / rho_kg_m3 / 86400
    t0 = fechas.iloc[0]
    t = (fechas - t0).dt.total_seconds().to_numpy()
    cambio = np.r_[True, np.abs(np.diff(q)) > 1e-12]
    return t[cambio], q[cambio], t0


# ===========================================================================
# 5. Geomecánica y probabilidad de deslizamiento
# ===========================================================================
def normal_plano(rumbo, buz):
    s, d = np.deg2rad(rumbo), np.deg2rad(buz)
    return np.array([-np.sin(d) * np.sin(s), np.sin(d) * np.cos(s), np.cos(d)])


def esfuerzos_en_plano(SH, Sh, Sv, az, rumbo, buz):
    n = normal_plano(rumbo, buz)
    a = np.deg2rad(az)
    ca, sa = np.cos(a), np.sin(a)
    sxx = SH * ca ** 2 + Sh * sa ** 2
    syy = SH * sa ** 2 + Sh * ca ** 2
    sxy = (SH - Sh) * ca * sa
    tx = sxx * n[0] + sxy * n[1]
    ty = sxy * n[0] + syy * n[1]
    tz = Sv * n[2]
    sn = tx * n[0] + ty * n[1] + tz * n[2]
    tau = np.sqrt(np.maximum(tx ** 2 + ty ** 2 + tz ** 2 - sn ** 2, 0))
    return sn, tau


def limite_friccional(Pp, Sh, mu):
    return Pp + (np.sqrt(mu ** 2 + 1) + mu) ** 2 * (Sh - Pp)


def muestrear_parametros(n, prior: dict, rng):
    """prior: diccionario con rangos. Devuelve un DataFrame de n escenarios."""
    p = prior
    mu = np.clip(rng.normal(p["mu"][0], p["mu"][1], n), p["mu"][2], p["mu"][3])
    Sv_g = rng.normal(*p["Sv_g"], n)
    Pp = rng.normal(*p["Pp"], n)
    Sh = rng.uniform(*p["Sh"], n)
    az = rng.normal(*p["az"], n)
    frac = rng.uniform(*p["frac_SH"], n)
    eta = rng.uniform(*p["eta"], n)
    Sv = Sv_g * p["z_km"]
    SH = Sv + frac * np.clip(limite_friccional(Pp, Sh, mu) - Sv, 0, None)
    return pd.DataFrame(dict(mu=mu, Sv=Sv, Pp=Pp, Sh=Sh, SH=SH, az=az, frac_SH=frac, eta=eta))


def dp_critico_fallas(fallas: pd.DataFrame, esc: pd.DataFrame) -> np.ndarray:
    """Matriz (n_escenarios × n_fallas) con la presión crítica (MPa) de Coulomb sin cohesión."""
    out = np.empty((len(esc), len(fallas)))
    for j, f in enumerate(fallas.itertuples()):
        sn, tau = esfuerzos_en_plano(esc.SH.values, esc.Sh.values, esc.Sv.values, esc.az.values, f.rumbo, f.buzamiento)
        out[:, j] = sn - esc.Pp.values - tau / esc.mu.values
    return out


def activadas(dpc, dp_falla, eta):
    """Indicador de deslizamiento: ΔPcrit <= eta × ΔP en la falla (eta = transmisión al basamento)."""
    return dpc <= np.outer(eta, dp_falla)


# ===========================================================================
# 6. Calibración y métricas
# ===========================================================================
def auc(prob, obs):
    """Área bajo la curva ROC por la estadística de Mann-Whitney (empates = 0,5)."""
    prob, obs = np.asarray(prob, float), np.asarray(obs, bool)
    pos, neg = prob[obs], prob[~obs]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    comp = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(comp / (len(pos) * len(neg)))


def brier(prob, obs):
    return float(np.mean((np.asarray(prob, float) - np.asarray(obs, float)) ** 2))


def calibrar_abc(fallas, dp_falla, obs, prior, n=20000, aceptar=0.02, seed=1):
    """ABC por rechazo: muestrea el prior, predice qué fallas deslizan y acepta los escenarios
    con menor discrepancia (número de fallas mal clasificadas) frente a lo observado.
    Devuelve: escenarios del prior, aceptados, probabilidad prior y posterior por falla."""
    rng = np.random.default_rng(seed)
    esc = muestrear_parametros(n, prior, rng)
    dpc = dp_critico_fallas(fallas, esc)
    act = activadas(dpc, dp_falla, esc.eta.values)
    dist = (act != np.asarray(obs, bool)[None, :]).sum(axis=1)
    umbral = np.quantile(dist, aceptar)
    ok = dist <= umbral
    return dict(esc=esc, aceptados=esc[ok].reset_index(drop=True), p_prior=act.mean(axis=0),
                p_post=act[ok].mean(axis=0), dist=dist, umbral=umbral)


def probabilidad_con(fallas, dp_falla, esc):
    """Probabilidad por falla para un conjunto dado de escenarios (p. ej., el posterior)."""
    dpc = dp_critico_fallas(fallas, esc)
    return activadas(dpc, dp_falla, esc.eta.values).mean(axis=0)


# ===========================================================================
# 7. Proyección a ciclos de H2
# ===========================================================================
def calendario_h2(Q_m3_d, ciclos=10, colchon_d=365, cierre0_d=30, iny_d=150, c1_d=30, prod_d=150, c2_d=35):
    day = 86400.0
    Q = Q_m3_d / day
    s = [(0.0, Q), (colchon_d * day, 0.0)]
    for c in range(ciclos):
        b = (colchon_d + cierre0_d + c * (iny_d + c1_d + prod_d + c2_d)) * day
        s += [(b, Q), (b + iny_d * day, 0.0), (b + (iny_d + c1_d) * day, -Q), (b + (iny_d + c1_d + prod_d) * day, 0.0)]
    return np.array([a for a, _ in s]), np.array([b for _, b in s])
