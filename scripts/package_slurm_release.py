"""Deterministic, LF-enforced, self-contained Slurm release tarball packager (v5.2)."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _p in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from radiomics_resampling.configuration import (
    canonical_config_sha256,
    confirmatory_configuration_issues,
    load_experiment_config,
)
from radiomics_resampling.utils import compute_sha256
from scripts import freeze_radmlbench_manifest
from scripts.run_confirmatory_experiment import build_task_grid

_INCLUDED_ROOT_FILES = (".gitignore", "LICENSE", "pyproject.toml", "README.md")
_INCLUDED_TOP_DIRS = ("configs", "scripts", "src", "tests", "docs/manifests")
_EXCLUDED_DIR_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".venv",
    "venv",
    "ENV",
    ".git",
    "build",
    "dist",
    "sandbox_runs",
    "engineering_runs",
    "confirmatory_runs",
    "data",
}
_LF_STRICT_SUFFIXES = {".sbatch", ".sh", ".yaml", ".yml", ".json", ".csv", ".md"}
_EXECUTABLE_SUFFIXES = {".sh", ".sbatch"}


def _is_excluded(rel: Path) -> bool:
    for part in rel.parts:
        if part in _EXCLUDED_DIR_NAMES or part.endswith(".egg-info") or part.startswith("smoke_runs"):
            return True
    if rel.name.startswith(".colab_"):
        return True
    if rel.suffix in {".pyc", ".pyo"}:
        return True
    if rel.name.startswith("slurm_") and rel.suffix in {".out", ".err"}:
        return True
    return False


def _enforce_lf_if_required(path: Path, rel_posix: str) -> None:
    if path.suffix.lower() in _LF_STRICT_SUFFIXES:
        raw = path.read_bytes()
        if b"\r" in raw:
            raise ValueError(f"CRLF line endings prohibited in release asset: {rel_posix}")


def _collect_release_files(
    *,
    repo_root: Path,
    include_cache: bool,
    manifest_csv: Path,
    cache_dir: Path,
) -> Tuple[List[Tuple[Path, str]], int]:
    """Collect clean repository files and optionally SHA-256-verified cached datasets."""
    files: List[Tuple[Path, str]] = []
    seen_arcnames: set[str] = set()

    def _add(src: Path, rel_posix: str) -> None:
        if rel_posix in seen_arcnames:
            return
        _enforce_lf_if_required(src, rel_posix)
        files.append((src, rel_posix))
        seen_arcnames.add(rel_posix)

    for root_file in _INCLUDED_ROOT_FILES:
        candidate = repo_root / root_file
        if candidate.is_file():
            _add(candidate, root_file)

    for top_dir in _INCLUDED_TOP_DIRS:
        base = repo_root / top_dir
        if not base.is_dir():
            continue
        for item in sorted(base.rglob("*")):
            if not item.is_file():
                continue
            rel = item.relative_to(repo_root)
            if _is_excluded(rel):
                continue
            _add(item, rel.as_posix())

    n_cached = 0
    if include_cache:
        if not manifest_csv.is_file():
            raise FileNotFoundError(f"Manifiesto ausente para caché Slurm: {manifest_csv}")
        df_man = pd.read_csv(manifest_csv, dtype=str, keep_default_na=False)
        for _, row in df_man.iterrows():
            ds_id = str(row["dataset_id"]).strip()
            rel_cached = str(row["expected_file_path"]).strip()
            expected_sha = str(row["sha256_checksum"]).strip().lower()
            gz_path = (cache_dir / rel_cached).resolve()
            if not gz_path.is_file():
                raise FileNotFoundError(f"Archivo de caché faltante para {ds_id}: {gz_path}")
            actual_sha = compute_sha256(str(gz_path)).lower()
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"SHA-256 mismatch en caché para {ds_id}: esperado {expected_sha}, actual {actual_sha}"
                )
            _add(gz_path, f"data/radMLBench_cache/{rel_cached}")
            n_cached += 1

    files.sort(key=lambda pair: pair[1])
    return files, n_cached


def build_slurm_release_tarball(
    *,
    repo_root: Path,
    output_path: Path,
    include_cache: bool = True,
    verify_preflight: bool = True,
) -> Dict[str, Any]:
    """Package deterministic .tar.gz release bundle under radiomics-resampling/ with .sha256 & RELEASE_MANIFEST.json."""
    root = Path(repo_root).resolve()
    out_tar = Path(output_path).resolve()
    out_tar.parent.mkdir(parents=True, exist_ok=True)

    config_path = root / "configs" / "confirmatory_experiment.yaml"
    manifest_csv = root / "docs" / "manifests" / "dataset_sampling_manifest.csv"
    frozen_json = root / "docs" / "manifests" / "frozen_candidates.json"
    cache_dir = root / "data" / "radMLBench_cache"

    config = load_experiment_config(str(config_path))
    if verify_preflight:
        cfg_issues = confirmatory_configuration_issues(config, str(root))
        if cfg_issues:
            raise RuntimeError(f"Configuración inválida para empaquetado: {cfg_issues}")
        freeze_radmlbench_manifest.verify_existing_manifest(
            config_path=config_path,
            project_root=root,
            manifest_dir=manifest_csv.parent,
            cache_dir=cache_dir,
            local_radmlbench_dir=None,
        )

    files, n_cached = _collect_release_files(
        repo_root=root,
        include_cache=include_cache,
        manifest_csv=manifest_csv,
        cache_dir=cache_dir,
    )

    tmp_tar = out_tar.with_name(f".{out_tar.name}.tmp")
    archive_prefix = "radiomics-resampling"
    try:
        with tmp_tar.open("wb") as raw_out:
            with gzip.GzipFile(
                filename="",
                mode="wb",
                fileobj=raw_out,
                mtime=0,
                compresslevel=6,
            ) as gz_out:
                with tarfile.open(fileobj=gz_out, mode="w") as tf:
                    for src_path, rel_posix in files:
                        ti = tarfile.TarInfo(name=f"{archive_prefix}/{rel_posix}")
                        ti.size = src_path.stat().st_size
                        ti.mtime = 0
                        ti.uid = 0
                        ti.gid = 0
                        ti.uname = "root"
                        ti.gname = "root"
                        ti.mode = (
                            0o755
                            if src_path.suffix.lower() in _EXECUTABLE_SUFFIXES
                            else 0o644
                        )
                        with src_path.open("rb") as src_fh:
                            tf.addfile(ti, src_fh)
        tmp_tar.replace(out_tar)
    finally:
        tmp_tar.unlink(missing_ok=True)

    archive_sha = compute_sha256(str(out_tar))
    archive_bytes = int(out_tar.stat().st_size)

    sha_file = out_tar.with_name(f"{out_tar.name}.sha256")
    sha_file.write_text(f"{archive_sha}  {out_tar.name}\n", encoding="utf-8", newline="\n")

    probe_indices: Dict[str, Optional[int]] = {}
    if frozen_json.is_file():
        frozen_payload = json.loads(frozen_json.read_text(encoding="utf-8"))
        tasks = build_task_grid(config, frozen_payload)
        for ds_id in ("PI-CAI", "UCSF-PDGM", "UPENN-GBM", "Fusco2022"):
            hit = next(
                (
                    int(t["task_index"])
                    for t in tasks
                    if t["dataset_id"] == ds_id
                    and t["context"]
                    == {"sampler": "SMOTE", "selector": "ELASTICNET", "k": 16, "classifier": "RF"}
                ),
                None,
            )
            probe_indices[ds_id] = hit
        n_tasks_total = len(tasks)
    else:
        n_tasks_total = 0

    release_manifest = {
        "schema_version": 1,
        "protocol_version": str(config["protocol_version"]),
        "archive_filename": out_tar.name,
        "archive_path": str(out_tar),
        "archive_sha256": archive_sha,
        "archive_bytes": archive_bytes,
        "include_cache": bool(include_cache),
        "n_files": int(len(files)),
        "n_cached_datasets": int(n_cached),
        "configuration_sha256": canonical_config_sha256(config),
        "manifest_sha256": compute_sha256(str(manifest_csv)) if manifest_csv.is_file() else None,
        "n_tasks_144_grid": int(n_tasks_total),
        "probe_task_indices_smote_elasticnet_k16_rf": probe_indices,
    }
    manifest_json = out_tar.parent / "RELEASE_MANIFEST.json"
    manifest_json.write_text(
        json.dumps(release_manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return release_manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build clean, deterministic, LF-only v6.0 Slurm release .tar.gz bundle."
    )
    parser.add_argument("--repo-root", default=str(_REPO_ROOT))
    parser.add_argument(
        "--output",
        default="dist/radiomics_resampling_v60_slurm_release.tar.gz",
    )
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--skip-preflight", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    root = Path(args.repo_root).resolve()
    out_p = Path(args.output)
    if not out_p.is_absolute():
        out_p = (root / out_p).resolve()

    summary = build_slurm_release_tarball(
        repo_root=root,
        output_path=out_p,
        include_cache=not bool(args.no_cache),
        verify_preflight=not bool(args.skip_preflight),
    )
    print("PACKAGED_OK")
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
