import hashlib

import pandas as pd
import pytest
import numpy as np

from radiomics_resampling.loaders import DatasetLoader
from radiomics_resampling.training import build_inner_splits
from radiomics_resampling.utils import verify_dataset_checksums


def _write_manifest(path, checksum, requires_group="FALSE"):
    pd.DataFrame(
        [
            {
                "dataset_id": "example",
                "patient_id_column": "patient_id",
                "requires_group_kfold": requires_group,
                "sha256_checksum": checksum,
            }
        ]
    ).to_csv(path, index=False)


def test_checksum_pending_and_malformed_are_blocking(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "example.csv").write_bytes(b"target\n0\n")
    manifest = tmp_path / "manifest.csv"

    for invalid_checksum in ("PENDING", "", "abc123"):
        _write_manifest(manifest, invalid_checksum)
        result = verify_dataset_checksums(str(manifest), str(cache_dir))["example"]
        assert result[0] is False


def test_checksum_exact_hash_is_verified(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    dataset = cache_dir / "example.csv"
    content = b"target\n0\n"
    dataset.write_bytes(content)
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, hashlib.sha256(content).hexdigest().upper())

    result = verify_dataset_checksums(str(manifest), str(cache_dir))["example"]
    assert result == (True, "SHA-256 VÁLIDO")


def test_grouped_dataset_rejects_any_missing_patient_id(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    pd.DataFrame(
        {
            "patient_id": ["P1", None, "P3", "P4"],
            "feature": [0.1, 0.2, 0.3, 0.4],
            "target": [0, 1, 0, 1],
        }
    ).to_csv(cache_dir / "example.csv", index=False)
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, "0" * 64, requires_group="TRUE")

    loader = DatasetLoader(manifest_path=str(manifest), cache_dir=str(cache_dir))
    with pytest.raises(ValueError, match="filas no tienen"):
        loader.load_dataset("example")


def test_manifest_rejects_duplicate_dataset_id(tmp_path):
    manifest = tmp_path / "manifest.csv"
    row = {
        "dataset_id": "example",
        "patient_id_column": "patient_id",
        "requires_group_kfold": "FALSE",
        "sha256_checksum": "0" * 64,
    }
    pd.DataFrame([row, row]).to_csv(manifest, index=False)

    loader = DatasetLoader(manifest_path=str(manifest), cache_dir=str(tmp_path))
    with pytest.raises(ValueError, match="duplicado"):
        loader.get_dataset_metadata("example")


def test_grouped_outer_splits_keep_patients_disjoint():
    X = pd.DataFrame({"feature": np.arange(20)})
    y = np.array([0, 0, 1, 1] * 5)
    groups = np.repeat([f"P{i}" for i in range(10)], 2)

    splits = DatasetLoader.get_outer_cv_splits(
        X, y, groups=groups, n_splits=2, n_repeats=2, random_state=42
    )
    for _, _, train_idx, test_idx in splits:
        assert set(groups[train_idx]).isdisjoint(groups[test_idx])


def test_loader_blocks_repeated_patients_declared_ungrouped(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    pd.DataFrame(
        {
            "patient_id": ["P1", "P1", "P2", "P3"],
            "feature": [0.1, 0.2, 0.3, 0.4],
            "target": [0, 0, 1, 1],
        }
    ).to_csv(cache_dir / "example.csv", index=False)
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, "0" * 64, requires_group="FALSE")
    loader = DatasetLoader(str(manifest), str(cache_dir))
    with pytest.raises(ValueError, match="patient_id repetidos"):
        loader.load_dataset("example")


def test_loader_never_truncates_nonbinary_target_to_integer(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    pd.DataFrame(
        {
            "feature": [0.1, 0.2, 0.3, 0.4],
            "target": [0.0, 0.9, 1.0, 0.0],
        }
    ).to_csv(cache_dir / "example.csv", index=False)
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, "0" * 64)
    loader = DatasetLoader(str(manifest), str(cache_dir))
    with pytest.raises(ValueError, match="exactamente como 0/1"):
        loader.load_dataset("example")


def test_audit_surrogates_are_keyed_stable_and_do_not_export_raw_groups():
    groups = np.array(["PATIENT-001", "PATIENT-001", "PATIENT-002"])
    key_a = b"a" * 32
    key_b = b"b" * 32
    samples_a, groups_a = DatasetLoader.make_audit_surrogates(
        "dataset", "0" * 64, 3, groups, key_a
    )
    samples_repeat, groups_repeat = DatasetLoader.make_audit_surrogates(
        "dataset", "0" * 64, 3, groups, key_a
    )
    samples_b, _ = DatasetLoader.make_audit_surrogates(
        "dataset", "0" * 64, 3, groups, key_b
    )
    assert np.array_equal(samples_a, samples_repeat)
    assert np.array_equal(groups_a, groups_repeat)
    assert groups_a[0] == groups_a[1]
    assert groups_a[0] != groups_a[2]
    assert not np.array_equal(samples_a, samples_b)
    assert not set(groups).intersection(samples_a) and not set(groups).intersection(groups_a)


def test_grouped_splits_preserve_stratification_and_vary_across_seeds():
    X = pd.DataFrame({"feature": np.arange(20)})
    y = np.array([0, 0, 1, 1] * 5)
    groups = np.repeat([f"P{i}" for i in range(10)], 2)

    splits = list(
        DatasetLoader.get_outer_cv_splits(
            X, y, groups=groups, n_splits=2, n_repeats=5, random_state=42
        )
    )
    for _, _, train_idx, test_idx in splits:
        assert set(groups[train_idx]).isdisjoint(groups[test_idx])
        assert int(np.sum(y[test_idx])) in {4, 6}

    outer_partitions = {
        frozenset(frozenset(test.tolist()) for r2, _, _, test in splits if r2 == r)
        for r in range(5)
    }
    assert len(outer_partitions) >= 2

    inner_partitions = set()
    for seed in range(20):
        inner = build_inner_splits(y, groups, n_splits=2, random_state=seed)
        for train_idx, val_idx in inner:
            assert set(groups[train_idx]).isdisjoint(groups[val_idx])
            assert int(np.sum(y[val_idx])) in {4, 6}
        inner_partitions.add(frozenset(frozenset(val.tolist()) for _, val in inner))
    assert len(inner_partitions) >= 2
