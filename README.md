# uhs_ibdp_fallas — Artículo IBDP: código y figuras (diciembre 2026)

DOI (Zenodo): [10.5281/zenodo.25775582](https://doi.org/10.5281/zenodo.25775582)

Título de trabajo: *Evaluación probabilística de la reactivación de fallas para el almacenamiento cíclico de hidrógeno calibrada con microsismicidad: prueba retrospectiva en el Illinois Basin–Decatur Project.*

## Contenido
- `ibdp_articulo.py`: funciones (catálogo, Mc y valor b, plano de falla por SVD, Theis con caudales, Mohr-Coulomb, Monte Carlo, calibración ABC, AUC, Brier, calendario H2).
- `analisis_diciembre.py`: genera las figuras D1, S2b, S3b, S5b, S7b y V1 (`figuras/`) y sus tablas (`tablas/`). ~15 s.
- `analisis_catalogo_enero.py`: análisis del catálogo real. Uso: `python analisis_catalogo_enero.py ruta/al/catalogo.csv`.
- `metadatos_base_datos_v0.csv`: conjuntos de datos, licencias y prioridad de descarga.

## Instalación
`pip install -r requirements.txt`

## Datos (no incluidos)
IBDP: CO2DataShare, DOI 10.11582/2022.00017. Descargar solo "Seismic Event Catalog" (9 MiB) y "Horizons and faults from Petrel" (7,3 MiB) en `datos/`.
Atribución requerida: ISGS, MGSC y U.S. DOE (acuerdo DE-FC26-05NT42588).

## Resultados con datos reales (29 dic 2026)
- `datos_ibdp.py`: lectura del catálogo ISGS, del catálogo relocalizado (Dando et al., 2021) y de las superficies GOCAD.
- `analisis_resultados_ibdp.py`: figuras R1–R5 y tablas R2–R4 (~10 s). Espera los datos descomprimidos en `datos/`.
- Los datos de IBDP no se incluyen en el zip (licencia: atribución y no venta; descargarlos desde CO2DataShare).
- `analisis_smeaheia.py`: figura S8 (modelo de esfuerzos y fallas de Smeaheia). Espera los ZIP de Smeaheia descomprimidos en `datos/smeaheia/`.
- `analisis_sensibilidad.py`: tabla R6, sensibilidad de la calibración al criterio de activación, al régimen de esfuerzos, a la permeabilidad y al radio mínimo (~10 s).

## Datos verificados con los informes de IBDP (Well Information y Reports)
- Ubicación de CCS1 (X = 342 848,58 ft, Y = 1 169 545 ft, NAD27 Illinois Este) y distancia CCS1–VW1 en el Mt. Simon: 315 m (topes de Petrel).
- Profundidades del catálogo y de las superficies referidas al nivel del mar (topes de Petrel en pies b.n.m.; KB de CCS1 = 690 ft).
- Inyección mensual de CCS1 digitalizada de la figura 8-1 del informe final (ISGS, 2021).
- k·h/μ de las pruebas de caída de presión de CCS1: 9531 (2012) y 60 939 (2013) mD·ft/cP.
- Las fallas del modelo Petrel 2020 se interpretaron con ayuda de la tendencia de la microsismicidad (informe del modelo estático, 2021).
- `mapas.py`: barra de escala, flecha de norte y mapas de ubicación sin conexión para las figuras R1 y S8. Requiere las capas de Natural Earth (dominio público) en `datos/basemap/`: `ne_50m_admin_1_states_provinces`, `ne_50m_admin_0_countries` y `ne_10m_land` (GeoJSON de github.com/nvkelso/natural-earth-vector).
