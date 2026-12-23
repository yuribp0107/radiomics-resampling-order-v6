"""Synthetic-only provenance fixtures; these confer no approval on real H1."""
import copy
import importlib.util
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from radiomics_resampling.analysis import h1_provenance as p
from radiomics_resampling.scientific_contract import H1_INCLUDED_SELECTORS
from tests.unit.test_confirmatory_frame import synthetic_manifest

REVISION = dict(git_object_format="sha1", git_commit="a" * 40,
                git_tree_hash="b" * 40, git_tags_at_head=["synthetic-test"],
                git_worktree_status="CLEAN")


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return {"path": str(path), "sha256": p.compute_sha256(str(path))}


@pytest.fixture
def frozen_fixture(tmp_path, monkeypatch):
    manifest, _ = synthetic_manifest(tmp_path, 42)
    lock = tmp_path / "lock.json"
    lock.write_text("synthetic")
    ids = [f"D{i:03}" for i in range(42)]
    selection = dict(schema_version=1, dataset_ids=ids, failure_policy=p.FAILURE_POLICY,
                     calibration_mode="CALIBRATION_FREE")
    approval = dict(schema_version=1, status="APPROVED", approver_roles=["SYNTHETIC"],
                    approved_at_utc="2026-01-01T00:00:00Z", calibration_mode="CALIBRATION_FREE",
                    selection_sha256=p.json_sha256(selection))
    approval_path = tmp_path / "approval.json"
    dump(approval_path, {"h1_freeze": approval})
    config = dict(governance=dict(approval_record_path="approval.json",
                                 approval_record_sha256=p.compute_sha256(str(approval_path)),
                                 approver_roles=approval["approver_roles"], approved_at_utc=approval["approved_at_utc"]),
                  failure_policy=p.FAILURE_POLICY,
                  calibration=dict(mode="CALIBRATION_FREE", enabled=False, endpoint_role="OMITTED"),
                  inference=dict(failed_dataset_policy="FAIL_DATASET_ADVANCE_FROZEN_LIST"),
                  reproducibility=dict(dependency_lock="lock.json", dependency_lock_sha256=p.compute_sha256(str(lock))))
    bindings = dict(schema_version=1, configuration_sha256=p.canonical_config_sha256(config),
                    manifest_sha256=p.compute_sha256(str(manifest)), source_revision_sha256=p.source_revision_sha256(REVISION))
    frozen = {**selection, **bindings}
    frozen_path = tmp_path / "frozen.json"
    dump(frozen_path, frozen)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    executions = []
    for ds, sampler, selector, k, classifier in itertools.product(ids[:40], p.H1_SAMPLERS,
                   H1_INCLUDED_SELECTORS, (2, 4, 8, 16), ("LR", "RF", "SVM")):
        executions.append(dict(dataset_id=ds, context=dict(sampler=sampler, selector=selector, k=k,
                    classifier=classifier), run_id="synthetic", attempt_id="label",
                    config_id=f"{ds}_{sampler}_{selector}_{k}_{classifier}", terminal_status="PENDING"))
    index = {**bindings, "frozen_candidates_sha256": p.compute_sha256(str(frozen_path)),
             "artifacts_root": "artifacts", "executions": executions}
    index_path = tmp_path / "index.json"
    def validate(entry, **kw):
        if entry["terminal_status"] == "FAILED":
            if entry.get("authentic_failure"):
                return None
            raise p.H1ProvenanceError("false failure")
        if entry.get("synthetic_complete"):
            return dict(
                dataset_id=entry["dataset_id"],
                cohort_family=kw["dataset"]["cohort_family"],
                **{k: entry["context"][k] for k in p.CONTEXT_FIELDS},
                Delta_AUPRC=0.1,
                status="SUCCESS",
                experimental_unit="dataset",
                baseline_digest_sha256="0" * 64,
            )
        raise p.H1ProvenanceError("pending")
    monkeypatch.setattr(p, "validate_execution", validate)
    def load():
        dump(index_path, index)
        return p.load_h1_provenance(frozen_path, index_path, config=config, manifest_path=manifest,
                                   cache_dir=tmp_path, project_root=tmp_path, expected_source_revision=REVISION)
    return SimpleNamespace(load=load, index=index, config=config, frozen=frozen,
                           frozen_path=frozen_path, root=tmp_path)


def complete(f):
    for entry in f.index["executions"]:
        entry["synthetic_complete"] = True


def test_first40_complete_and_unused_reserves(frozen_fixture):
    f = frozen_fixture
    complete(f)
    result = f.load()
    assert result.selected_dataset_ids == tuple(f"D{i:03}" for i in range(40))
    assert len(result.context_effects) == 40 * 144
    assert result.audit["calibration_mode"] == "CALIBRATION_FREE"


@pytest.mark.parametrize("defect", ["pending", "missing", "duplicate", "identity", "calibrator", "outside", "hash"])
def test_freeze_rejects_defects(frozen_fixture, defect):
    f = frozen_fixture
    complete(f)
    entry = f.index["executions"][0]
    if defect == "pending":
        entry.pop("synthetic_complete")
    elif defect == "missing":
        f.index["executions"].pop(0)
    elif defect == "duplicate":
        f.index["executions"].append(copy.deepcopy(entry))
    elif defect == "identity":
        f.index["executions"][1]["config_id"] = entry["config_id"]
    elif defect == "calibrator":
        entry["context"]["calibrator"] = "isotonic"
    elif defect == "outside":
        f.index["artifacts_root"] = "../outside"
    else:
        f.index["frozen_candidates_sha256"] = "0" * 64
    with pytest.raises(p.H1ProvenanceError):
        f.load()


def test_unapproved_calibrator_blocks(frozen_fixture):
    f = frozen_fixture
    complete(f)
    f.frozen.pop("calibration_mode")
    dump(f.frozen_path, f.frozen)
    f.index["frozen_candidates_sha256"] = p.compute_sha256(str(f.frozen_path))
    with pytest.raises(p.H1ProvenanceError, match="calibration_mode"):
        f.load()


def test_authentic_failure_advances_before_pending_contexts(frozen_fixture):
    f = frozen_fixture
    complete(f)
    original = copy.deepcopy([e for e in f.index["executions"] if e["dataset_id"] == "D039"])
    for entry in original:
        entry["dataset_id"] = "D040"
        entry["config_id"] = entry["config_id"].replace("D039", "D040")
    f.index["executions"].extend(original)
    entry = f.index["executions"][0]
    terminal = f.root / "artifacts" / "failed.json"
    dump(terminal, {})
    entry.update(terminal_status="FAILED", authentic_failure=True,
                 terminal=dict(path="failed.json", sha256=p.compute_sha256(str(terminal))))
    f.index["executions"][1].pop("synthetic_complete")
    result = f.load()
    assert result.failed_dataset_ids == ("D000",)
    assert result.selected_dataset_ids == tuple(f"D{i:03}" for i in range(1, 41))
    entry["authentic_failure"] = False
    with pytest.raises(p.H1ProvenanceError, match="false failure"):
        f.load()


def test_oof_incomplete_and_degenerate_geometry():
    rows = []
    for route, repeat, sample in itertools.product(p.ROUTES, range(2), range(4)):
        rows.append(dict(route=route, repeat=repeat, outer_fold=sample // 2, sample_id=str(sample),
                         y_true=sample % 2, raw_prediction=sample / 4,
                         group_surrogate=str(sample)))
    frame = pd.DataFrame(rows)
    p._oof_geometry(frame, dict(outer_repeats=2, outer_splits=2), 4)
    for bad in (frame.iloc[:-1], pd.concat([frame, frame.iloc[:1]]), frame.assign(y_true=0),
                frame.assign(outer_fold=frame["repeat"]), frame.assign(outer_fold=frame["y_true"]),
                frame.assign(group_surrogate=""), frame.assign(group_surrogate="one-group")):
        with pytest.raises(p.H1ProvenanceError):
            p._oof_geometry(bad, dict(outer_repeats=2, outer_splits=2), 4)


def native_execution(tmp_path):
    context = dict(sampler="SMOTE", selector="ANOVA", k=8, classifier="LR")
    design = dict(outer_splits=2, outer_repeats=2, inner_splits=2, master_seed=17)
    config = dict(validation=design, reproducibility=dict(dependency_lock_sha256="c" * 64))
    bindings = dict(configuration_sha256="d" * 64, manifest_sha256="e" * 64)
    dataset = dict(sha256_checksum="f" * 64, cohort_family="SYNTHETIC", n_samples="4")
    cid = "confirmatory_D000_ANOVA_k8_SMOTE_LR_seed17_cv2x2_inner2"
    entry = dict(context=context, dataset_id="D000", config_id=cid, run_id="native", attempt_id="index-label", terminal_status="SUCCESS")
    expected = dict(**bindings, config_id=cid, run_id="native", dataset_id="D000", study_phase="confirmatory",
                    run_status="SUCCESS", dataset_sha256=dataset["sha256_checksum"],
                    dependency_lock_sha256="c" * 64, execution_scope="CONFIRMATORY", configuration_status="APPROVED")
    identity = {k: expected[k] for k in ("run_id", "configuration_sha256", "manifest_sha256", "dataset_sha256", "dependency_lock_sha256")}
    traces = pd.DataFrame([dict(**identity, **context, dataset="D000", study_phase="confirmatory", cohort_family="SYNTHETIC",
                               repeat=r, fold=f, bundle_status="SUCCESS", **{f"status_{route.lower()}": "SUCCESS" for route in p.ROUTES})
                           for r, f in itertools.product(range(2), range(2))])
    oof = pd.DataFrame([dict(**identity, dataset_id="D000", sampler_bundle="SMOTE", route=route, repeat=r,
                            outer_fold=i // 2, sample_id=str(i), y_true=i % 2, raw_prediction=(i % 2 if route == "E2" else 1-i % 2),
                            group_surrogate=str(i))
                        for route, r, i in itertools.product(p.ROUTES, range(2), range(4))])
    raw = tmp_path / "raw"
    raw.mkdir()
    trace_path = raw / f"traces_{cid}.tsv"
    oof_path = raw / f"oof_predictions_{cid}.tsv"
    traces.to_csv(trace_path, sep="\t", index=False)
    oof.to_csv(oof_path, sep="\t", index=False)
    summary = dict(**expected, **context, design=design, cohort_family="SYNTHETIC", route_bundle=list(p.ROUTES),
                   primary_endpoint="AUPRC_PRECAL_FOLD_WEIGHTED_OOF", calibration_mode="CALIBRATION_FREE",
                   failed_folds_count=0, source_revision=REVISION,
                   oof_predictions_path=str(oof_path), n_samples=4, oof_expected_row_count=32, Delta_AUPRC=0.5)
    summary_path = tmp_path / "summary" / f"summary_{cid}.json"
    marker = dict(**expected, source_revision=REVISION, oof_row_count=32)
    terminal = tmp_path / "logs" / f"status_{cid}.SUCCESS.json"
    def refresh():
        dump(summary_path, summary)
        for label, path in (("summary", summary_path), ("traces", trace_path), ("oof", oof_path)):
            marker[f"{label}_path"] = str(path)
            marker[f"{label}_sha256"] = p.compute_sha256(str(path))
        dump(terminal, marker)
        entry["terminal"] = dict(path=str(terminal.relative_to(tmp_path)), sha256=p.compute_sha256(str(terminal)))
    refresh()
    return SimpleNamespace(entry=entry, marker=marker, summary=summary, refresh=refresh, oof=oof, oof_path=oof_path,
                           validate=lambda: p.validate_execution(entry, artifacts_root=tmp_path, config=config,
                             bindings=bindings, expected_source_revision=REVISION, dataset=dataset))


@pytest.mark.parametrize("defect", [None, "delta", "identity", "oof", "corruption", "escape"])
def test_native_execution_recomputes_effect_even_with_coherent_hashes(tmp_path, defect):
    f = native_execution(tmp_path)
    if defect == "delta":
        f.summary["Delta_AUPRC"] = 0.4
    elif defect == "identity":
        f.marker["run_id"] = "other"
    elif defect == "oof":
        f.oof.iloc[:-1].to_csv(f.oof_path, sep="\t", index=False)
    elif defect == "escape":
        f.summary["oof_predictions_path"] = str(tmp_path.parent / "outside.tsv")
    f.refresh()
    if defect == "corruption":
        f.oof_path.write_text("corrupted")
    if defect is None:
        assert f.validate()["Delta_AUPRC"] == 0.5
    else:
        with pytest.raises(p.H1ProvenanceError):
            f.validate()


@pytest.mark.parametrize("defect", [None, "stage", "identity", "undocumented"])
def test_native_terminal_failure_is_authenticated(tmp_path, defect):
    f = native_execution(tmp_path)
    marker = {key: value for key, value in f.marker.items()
              if not key.endswith(("_path", "_sha256")) or key in
              ("configuration_sha256", "manifest_sha256", "dataset_sha256", "dependency_lock_sha256")}
    marker.update(run_status="FAILED", failure_stage="OUTER_SPLIT", failure_type="SyntheticFailure", error="synthetic")
    if defect == "stage":
        marker["failure_stage"] = "UNKNOWN"
    elif defect == "identity":
        marker["run_id"] = "other"
    elif defect == "undocumented":
        marker.pop("error")
    f.entry["terminal_status"] = "FAILED"
    terminal = tmp_path / "logs" / f"status_{f.entry['config_id']}.FAILED.json"
    dump(terminal, marker)
    f.entry["terminal"] = dict(path=str(terminal.relative_to(tmp_path)), sha256=p.compute_sha256(str(terminal)))
    if defect is None:
        assert f.validate() is None
    else:
        with pytest.raises(p.H1ProvenanceError):
            f.validate()


def test_optional_tsv_cannot_override_authenticated_effects(frozen_fixture):
    f = frozen_fixture
    complete(f)
    frame = f.load().context_effects
    p.crosscheck_context_effects(frame, frame.sample(frac=1, random_state=1))
    changed = frame.copy()
    changed.loc[0, "Delta_AUPRC"] += 0.01
    with pytest.raises(p.H1ProvenanceError, match="TSV differs"):
        p.crosscheck_context_effects(frame, changed)


def test_native_effect_averages_repetitions_without_pooling(tmp_path):
    """Repetition scales preserve per-repeat ranks but change pooled AP."""
    from sklearn.metrics import average_precision_score
    f = native_execution(tmp_path)
    frame = f.oof.copy()
    second = frame["repeat"].eq(1)
    frame.loc[second, "raw_prediction"] = frame.loc[second, "raw_prediction"] * 10 + 20
    deltas = []
    for repeat in (0, 1):
        scores = []
        for route in ("E1", "E2"):
            rows = frame.loc[frame["repeat"].eq(repeat) & frame["route"].eq(route)]
            scores.append(average_precision_score(rows["y_true"], rows["raw_prediction"]))
        deltas.append(scores[1] - scores[0])
    expected = sum(deltas) / len(deltas)
    pooled = []
    for route in ("E1", "E2"):
        rows = frame.loc[frame["route"].eq(route)]
        pooled.append(average_precision_score(rows["y_true"], rows["raw_prediction"]))
    assert abs((pooled[1] - pooled[0]) - expected) > 0.01
    frame.to_csv(f.oof_path, sep="\t", index=False)
    f.summary["Delta_AUPRC"] = expected
    f.refresh()
    assert f.validate()["Delta_AUPRC"] == expected == 0.5
