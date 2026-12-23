"""
Módulo de verificación criptográfica SHA-256 para datasets de Radiomics Resampling.
Garantiza la inmutabilidad de la caché de datos pre-ejecución en Slurm.
"""

import hashlib
import os
import re
from pathlib import Path
from typing import Dict, Optional, Tuple


_SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")

def compute_sha256(filepath: str, chunk_size: int = 65536) -> str:
    """Calcula el hash SHA-256 hexadecimal de un archivo local."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Archivo no encontrado para hash: {filepath}")

    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(chunk_size):
            sha256.update(chunk)
    return sha256.hexdigest()


def verify_dataset_checksums(
    manifest_path: str, cache_dir: str, dataset_id: Optional[str] = None
) -> Dict[str, Tuple[bool, str]]:
    """
    Verifica que todos los archivos presentes en el manifiesto coincidan con su hash SHA-256.
    Retorna un diccionario: {dataset_id: (is_valid, message)}
    """
    import pandas as pd
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Manifiesto no encontrado: {manifest_path}")

    try:
        df = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    except (pd.errors.ParserError, UnicodeError) as exc:
        raise ValueError(f"El manifiesto no es un CSV válido: {manifest_path}") from exc
    if "dataset_id" not in df.columns or "sha256_checksum" not in df.columns:
        raise ValueError("El manifiesto no contiene dataset_id y sha256_checksum.")
    if dataset_id is not None:
        selected = df[df["dataset_id"] == dataset_id]
        if selected.empty:
            raise KeyError(f"Dataset '{dataset_id}' no está registrado en el manifiesto.")
        if len(selected) > 1:
            raise ValueError(f"Dataset '{dataset_id}' aparece duplicado en el manifiesto.")
        df = selected
    results = {}

    for _, row in df.iterrows():
        ds_id = row["dataset_id"]
        expected_hash = str(row.get("sha256_checksum", "")).strip()
        declared = str(row.get("expected_file_path", "")).strip()
        cache_root = Path(cache_dir).resolve()
        if declared:
            relative = Path(declared)
            if relative.is_absolute() or ".." in relative.parts:
                results[ds_id] = (False, "expected_file_path no es una ruta relativa segura")
                continue
            resolved = (cache_root / relative).resolve()
            if cache_root not in resolved.parents:
                results[ds_id] = (False, "expected_file_path escapa de cache_dir")
                continue
            file_path = str(resolved)
        else:
            file_path = os.path.join(cache_dir, f"{ds_id}.csv.gz")
            if not os.path.exists(file_path):
                file_path = os.path.join(cache_dir, f"{ds_id}.csv")

        if not os.path.exists(file_path):
            results[ds_id] = (False, f"Archivo faltante en caché: {file_path}")
            continue

        if not _SHA256_PATTERN.fullmatch(expected_hash):
            results[ds_id] = (
                False,
                "SHA-256 ausente, PENDING o malformado; la ejecución queda bloqueada",
            )
            continue

        actual_hash = compute_sha256(file_path)
        if actual_hash.lower() == expected_hash.lower():
            results[ds_id] = (True, "SHA-256 VÁLIDO")
        else:
            results[ds_id] = (False, f"MISMATCH SHA-256: esperado {expected_hash}, obtenido {actual_hash}")

    return results
