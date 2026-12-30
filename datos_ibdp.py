"""Lectura de los datos reales de IBDP (CO2DataShare, DOI 10.11582/2022.00017).

- Catálogo ISGS (EventRates20180702.xlsx, hoja Located): coordenadas State Plane Illinois East
  1201 NAD27 en pies; profundidad en pies.
- Catálogo relocalizado por doble diferencia (Dando et al., 2021), con regiones A–G.
- Superficies GOCAD (.ts) de horizontes y fallas del modelo Petrel 2021, en metros (State Plane)
  con Z como elevación.
"""
import glob
import os
import numpy as np
import pandas as pd

FT = 0.3048
RAIZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datos")
CAT = os.path.join(RAIZ, "Seismic Event Catalog", "data")
GEO = os.path.join(RAIZ, "IBDP_Horizons-Faults_Petrel_2021", "data")

# Punto de referencia de la hoja "Azimuth" (azimut de los eventos respecto a CCS1):
# XOFF = EAST − 342839,16 ft; YOFF = NORTH − 1169568,32 ft
CCS1_XY = np.array([342839.16, 1169568.32]) * FT


def leer_ts(ruta):
    """Lee una superficie GOCAD TSurf: vértices (N×3) y triángulos (M×3)."""
    v, t, idx = [], [], {}
    with open(ruta, errors="ignore") as f:
        for ln in f:
            p = ln.split()
            if not p:
                continue
            if p[0] in ("VRTX", "PVRTX"):
                idx[int(p[1])] = len(v)
                v.append([float(p[2]), float(p[3]), float(p[4])])
            elif p[0] == "ATOM":
                idx[int(p[1])] = idx[int(p[2])]
            elif p[0] == "TRGL":
                t.append([idx[int(p[1])], idx[int(p[2])], idx[int(p[3])]])
    return np.array(v), np.array(t, dtype=int)


def leer_fallas():
    return {os.path.basename(r)[:-3]: leer_ts(r) for r in sorted(glob.glob(os.path.join(GEO, "Faults", "*.ts")))}


def leer_horizonte(nombre):
    return leer_ts(os.path.join(GEO, nombre + ".ts"))


def catalogo_isgs():
    L = pd.read_excel(os.path.join(CAT, "EventRates20180702.xlsx"), "Located")
    d = pd.DataFrame({
        "tiempo": pd.to_datetime(L["Date"]),
        "x": L["EAST"].astype(float) * FT,
        "y": L["NORTH"].astype(float) * FT,
        "prof": L["DEPTH"].astype(float) * FT,
        "mag": L["Magnitude"].astype(float),
    }).dropna()
    return d.sort_values("tiempo").reset_index(drop=True)


def catalogo_dd():
    D = pd.read_excel(os.path.join(CAT, "DD_relocations_catalogue_20200428_regionletters_95pcnt_confidence.xlsx"), "SLB_crs_feet")
    d = pd.DataFrame({
        "tiempo": pd.to_datetime(D["Relocated origin time"]),
        "x": D["Relocated easting (ft)"].astype(float) * FT,
        "y": D["Relocated northing  (ft)"].astype(float) * FT,
        "prof": D["Relocated depth (ft)"].astype(float) * FT,
        "mag": D["SLB magnitude (Mw)"].astype(float),
        "region": D["NORSAR_Region"].astype(str),
    }).dropna()
    return d.sort_values("tiempo").reset_index(drop=True)


def distancia_a_superficie(p, v, t):
    """Distancia mínima (m) de puntos p (N×3) a una superficie triangulada (aproximada por los
    centroides de los triángulos y sus vértices, suficiente para mallas de ~20–50 m)."""
    from scipy.spatial import cKDTree
    c = v[t].mean(axis=1) if len(t) else v
    pts = np.vstack([v, c])
    return cKDTree(pts).query(p)[0]
