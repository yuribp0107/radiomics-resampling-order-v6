"""
Módulo de instrumentación de recursos HPC para Radiomics Resampling.
Aísla el tiempo, el pico incremental de memoria Python rastreada y el cambio
de RSS durante llamadas críticas de preprocesamiento y síntesis (fit_resample).
"""

import time
import tracemalloc
import psutil
import os
from contextlib import contextmanager
from typing import Dict, Any

@contextmanager
def measure_hpc_resources(*, track_memory: bool = True):
    """
    Context manager de alta precisión para medir tiempo de ejecución (ms)
    y memoria exclusivamente dentro del bloque envuelto.

    `tracemalloc` mide el incremento pico de memoria Python rastreada. `psutil`
    aporta RSS al inicio y al final, no un pico RSS transitorio.
    """
    if not track_memory:
        t_start = time.perf_counter_ns()
        c_start = time.process_time_ns()
        metrics = {
            "duration_ms": 0.0,
            "cpu_duration_ms": 0.0,
            "python_alloc_peak_delta_bytes": 0,
            "rss_start_bytes": 0,
            "rss_end_bytes": 0,
            "rss_delta_bytes": 0,
            "memory_measurement": "DISABLED_TIMING_ONLY",
        }
        try:
            yield metrics
        finally:
            t_end = time.perf_counter_ns()
            c_end = time.process_time_ns()
            metrics["duration_ms"] = round((t_end - t_start) / 1e6, 4)
            metrics["cpu_duration_ms"] = round((c_end - c_start) / 1e6, 4)
        return

    process = psutil.Process(os.getpid())
    ram_start = process.memory_info().rss

    tracing_was_active = tracemalloc.is_tracing()
    if not tracing_was_active:
        tracemalloc.start()
        tracemalloc.reset_peak()
    trace_start, peak_before = tracemalloc.get_traced_memory()
    t_start = time.perf_counter_ns()
    c_start = time.process_time_ns()

    metrics = {
        "duration_ms": 0.0,
        "cpu_duration_ms": 0.0,
        "python_alloc_peak_delta_bytes": 0,
        "rss_start_bytes": int(ram_start),
        "rss_end_bytes": int(ram_start),
        "rss_delta_bytes": 0,
        "memory_measurement": "tracemalloc_python_peak_delta_and_endpoint_rss"
    }

    try:
        yield metrics
    finally:
        t_end = time.perf_counter_ns()
        c_end = time.process_time_ns()
        trace_end, peak_trace = tracemalloc.get_traced_memory()
        if not tracing_was_active:
            tracemalloc.stop()

        ram_end = process.memory_info().rss
        duration_ms = (t_end - t_start) / 1e6
        cpu_duration_ms = (c_end - c_start) / 1e6

        if tracing_was_active:
            peak_delta = int(max(0, trace_end - trace_start, peak_trace - peak_before))
        else:
            peak_delta = int(max(0, peak_trace - trace_start))

        metrics["duration_ms"] = round(duration_ms, 4)
        metrics["cpu_duration_ms"] = round(cpu_duration_ms, 4)
        metrics["python_alloc_peak_delta_bytes"] = peak_delta
        metrics["rss_end_bytes"] = int(ram_end)
        metrics["rss_delta_bytes"] = int(ram_end - ram_start)


class GeometricResamplingError(Exception):
    """
    Excepción lanzada cuando un algoritmo de remuestreo geométrico (SMOTE, ADASYN)
    falla por falta de vecinos o condiciones degeneradas de geometría espacial.

    NOTA CRÍTICA: Capturar esta excepción para sustituir por ROS queda rigurosamente
    PROHIBIDO por la regla del 'No Silent ROS Fallback'.
    """
    pass


class IsotonicForbiddenError(Exception):
    """
    Excepción lanzada o manejada cuando se intenta aplicar regresión isotónica
    en pliegues o cohortes donde el número de muestras positivas es menor a 30 (n_pos < 30).
    """
    pass
