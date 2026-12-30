# uhs_ibdp_fallas — Artículo IBDP: código y figuras (diciembre 2026)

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
