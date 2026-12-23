"""
Radiomics Resampling (`radiomics_resampling`)
======================================

Paquete modular y reproducible para el estudio confirmatorio a gran escala
sobre el orden de ejecución computacional (Ruta E1 vs. Ruta E2) entre
selección de características y remuestreo de balanceo en radiómica biomédica.

Módulos principales:
- loaders: Carga de datasets estandarizados, auditorías de cohort_family y StratifiedGroupKFold.
- preprocessing: Imputación, estandarización y selectores de variables (E1) con trazas Jaccard.
- samplers: Remuestreadores geométricos (E2) instrumentados (psutil/tracemalloc) sin fallbacks silenciosos.
- models: Clasificadores base e inner-CV tuning de hiperparámetros.
- calibration: Utilidades standalone de calibración post-score (Platt / Isotonic) con protección para n_pos < 30; H1 v4 opera en modo CALIBRATION_FREE (calibración omitida).
- evaluation: Discriminación OOF ponderada por pliegue y bootstrap dentro de pliegue por repetición, diagnósticos radiómicos y utilidades TOST (NO_TOST_FOR_H1).
- utils: Instrumentación HPC, cachés criptográficas SHA256 y recolección de logs Slurm.
"""

__version__ = "2.0.0.dev0"
