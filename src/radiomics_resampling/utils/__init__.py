"""
Módulo utilitario raíz para re-exportar clases y funciones de soporte.
"""

from .checksum import compute_sha256, verify_dataset_checksums


def __getattr__(name: str):
    """Load HPC instrumentation lazily so manifest audit does not require psutil."""
    if name in {
        "measure_hpc_resources",
        "GeometricResamplingError",
        "IsotonicForbiddenError",
    }:
        from . import hpc_logger

        return getattr(hpc_logger, name)
    raise AttributeError(name)

__all__ = [
    "measure_hpc_resources",
    "GeometricResamplingError",
    "IsotonicForbiddenError",
    "compute_sha256",
    "verify_dataset_checksums",
]
