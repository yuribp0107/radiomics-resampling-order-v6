import hashlib

import numpy as np
import pandas as pd
import pytest

from radiomics_resampling.evaluation import audit_radiomics_table_diagnostics
from radiomics_resampling.loaders import DatasetLoader, SplitGeometryError
from radiomics_resampling.models import ClassifierFactory, InnerCVTuner, UnsafeLegacyTunerError
from radiomics_resampling.preprocessing import RadiomicsPreprocessor
from radiomics_resampling.samplers import ResamplingEngine
from radiomics_resampling.training import (
    InvalidNestedCVError,
    RouteAwareNestedEstimator,
    build_inner_splits,
)


def _grouped_fixture(n_groups=30):
    rng = np.random.default_rng(91)
    groups = np.repeat([f"P{i:03d}" for i in range(n_groups)], 2)
    group_labels = np.arange(n_groups) % 2
    y = np.repeat(group_labels, 2)
    X = pd.DataFrame(
        rng.normal(size=(len(y), 8)), columns=[f"f{i}" for i in range(8)]
    )
    X.loc[0, "f0"] = np.nan
    X.index = np.arange(1000, 1000 + len(X))
    ids = np.array([f"sample-{i}" for i in range(len(y))])
    return X, y, groups, ids


def test_grouped_inner_splits_are_isolated_and_complete():
    _, y, groups, _ = _grouped_fixture()
    splits = build_inner_splits(y, groups, n_splits=3, random_state=42)
    validation = []
    for train, val in splits:
        assert set(groups[train]).isdisjoint(groups[val])
        assert set(np.unique(y[train])) == {0, 1}
        assert set(np.unique(y[val])) == {0, 1}
        validation.extend(val.tolist())
    assert sorted(validation) == list(range(len(y)))


def test_grouped_inner_cv_fails_closed_without_enough_groups():
    y = np.array([0, 0, 1, 1])
    groups = np.array(["A", "A", "B", "B"])
    with pytest.raises(InvalidNestedCVError, match="grupos"):
        build_inner_splits(y, groups, n_splits=3, random_state=42)


@pytest.mark.parametrize(
    "route,expected_order",
    [
        ("R0_NONE", ["preprocess", "select", "fit_unweighted_classifier"]),
        ("R0_CW", ["preprocess", "select", "fit_class_weighted_classifier"]),
        ("E1", ["preprocess", "select", "resample", "fit_classifier"]),
        ("E2", ["preprocess", "resample", "select", "fit_classifier"]),
    ],
)
def test_route_order_and_training_only_fit(route, expected_order):
    X, y, groups, ids = _grouped_fixture()
    splits = build_inner_splits(y, groups, n_splits=3, random_state=42)
    estimator = RouteAwareNestedEstimator(
        route=route,
        selector="ANOVA",
        k=4,
        sampler="NONE" if route.startswith("R0_") else "RUS",
        classifier="LR",
        random_state=42,
        param_grid={"C": [1.0]},
    ).fit(X, y, groups, splits, ids)

    assert len(estimator.search_audit_) == len(splits)
    for audit, (train, validation) in zip(estimator.audit_, splits):
        assert audit["operation_order"] == expected_order
        assert audit["preprocessor_fit_indices"] == train.tolist()
        assert audit["selector_fit_source_indices"] == train.tolist()
        assert audit["sampler_fit_source_indices"] == train.tolist()
        assert set(audit["sampler_fit_source_indices"]).isdisjoint(validation)
        assert audit["preprocessor_fit_sample_ids"] == ids[train].tolist()
        expected_digest = hashlib.sha256("\n".join(ids[train]).encode("utf-8")).hexdigest()
        assert audit["sampler_fit_sample_ids"] == expected_digest
        assert set(audit["preprocessor_fit_sample_ids"]).isdisjoint(ids[validation])
        assert audit["selector_fit_population"] == (
            "RESAMPLED_FROM_INNER_TRAIN" if route == "E2" else "ORIGINAL_INNER_TRAIN"
        )
        assert audit["sampler_metrics"]["source_sample_count"] == len(train)


def test_all_four_routes_share_inner_splits_and_cw_is_fold_local(monkeypatch):
    X, y, groups, ids = _grouped_fixture()
    splits = build_inner_splits(y, groups, n_splits=3, random_state=13)
    observed = []
    original = ClassifierFactory.get_classifier

    def recording_factory(name, class_weight_mode=False, random_state=42):
        observed.append((bool(class_weight_mode), int(random_state)))
        return original(name, class_weight_mode, random_state)

    monkeypatch.setattr(ClassifierFactory, "get_classifier", recording_factory)
    models = []
    for route in ("R0_NONE", "R0_CW", "E1", "E2"):
        sampler = "NONE" if route.startswith("R0_") else "RUS"
        models.append(
            RouteAwareNestedEstimator(
                route, "ANOVA", 4, sampler, "LR", 13, {"C": [1.0]}
            ).fit(X, y, groups, splits, ids)
        )
    assert len({model.inner_split_hash_ for model in models}) == 1
    # One inner fit per fold plus one outer refit for each route.
    fits_per_route = len(splits) + 1
    assert [mode for mode, _ in observed].count(True) == fits_per_route
    assert [mode for mode, _ in observed].count(False) == 3 * fits_per_route


def test_paired_routes_reuse_identical_inner_splits_and_outer_train_ids():
    X, y, groups, ids = _grouped_fixture()
    outer_test = np.arange(0, 8)
    outer_train = np.arange(8, len(y))
    X_train, y_train = X.iloc[outer_train], y[outer_train]
    groups_train, ids_train = groups[outer_train], ids[outer_train]
    splits = build_inner_splits(y_train, groups_train, n_splits=3, random_state=7)
    fitted = []
    for route in ("E1", "E2"):
        model = RouteAwareNestedEstimator(
            route, "ANOVA", 4, "RUS", "LR", 7, {"C": [1.0]}
        ).fit(X_train, y_train, groups_train, splits, ids_train)
        fitted.append(model)
        assert set(model.fitted_route_.preprocessor.fit_sample_ids_) == set(ids_train)
        assert set(model.fitted_route_.preprocessor.fit_sample_ids_).isdisjoint(ids[outer_test])
        for audit in model.audit_:
            assert set(audit["preprocessor_fit_sample_ids"]).isdisjoint(ids[outer_test])
        scores = model.predict_scores(X.iloc[outer_test])
        assert scores.shape == (len(outer_test),)
        assert np.all(np.isfinite(scores))
    assert fitted[0].inner_split_hash_ == fitted[1].inner_split_hash_


def test_unknown_sampler_never_falls_back():
    X, y, groups, ids = _grouped_fixture()
    splits = build_inner_splits(y, groups, 3, 2)
    estimator = RouteAwareNestedEstimator(
        "E1", "ANOVA", 4, "UNKNOWN", "LR", 2, {"C": [1.0]}
    )
    with pytest.raises(ValueError, match="no reconocido"):
        estimator.fit(X, y, groups, splits, ids)


def test_route_estimator_requires_explicit_ros_authorization():
    X, y, groups, ids = _grouped_fixture()
    splits = build_inner_splits(y, groups, 3, 2)
    estimator = RouteAwareNestedEstimator(
        "E1", "ANOVA", 4, "ROS", "LR", 2, {"C": [1.0]}
    )
    with pytest.raises(ValueError, match="allow_explicit_ros"):
        estimator.fit(X, y, groups, splits, ids)


def test_legacy_tuner_has_no_ungrouped_or_reduced_validation_fallback():
    with pytest.raises(UnsafeLegacyTunerError, match="retirado"):
        InnerCVTuner().fit(np.ones((8, 2)), np.array([0, 1] * 4))


def test_svc_does_not_launch_hidden_probability_cv():
    estimator = ClassifierFactory.get_classifier("SVM")
    assert estimator.probability in {False, "deprecated"}
    estimator.fit(
        np.array([[0.0, 1.0], [1.0, 0.0], [0.2, 0.8], [0.8, 0.2]]),
        np.array([0, 1, 0, 1]),
    )
    assert not hasattr(estimator, "predict_proba")


def test_outer_refit_classifier_receives_only_outer_training_labels_and_ids(monkeypatch):
    X, y, groups, ids = _grouped_fixture()
    outer_test = np.arange(0, 8)
    outer_train = np.arange(8, len(y))
    splits = build_inner_splits(y[outer_train], groups[outer_train], 3, 11)
    captured = []
    original_fit_route = RouteAwareNestedEstimator._fit_route

    def recording_fit(self, X_train, y_train, *args, **kwargs):
        captured.append(len(y_train))
        return original_fit_route(self, X_train, y_train, *args, **kwargs)

    monkeypatch.setattr(RouteAwareNestedEstimator, "_fit_route", recording_fit)
    est = RouteAwareNestedEstimator(
        "E1", "ANOVA", 4, "RUS", "LR", 11, {"C": [1.0]}
    ).fit(
        X.iloc[outer_train],
        y[outer_train],
        groups[outer_train],
        splits,
        ids[outer_train],
    )
    assert len(est.best_inner_models_) == 0
    assert est.n_inner_splits_ == len(splits)
    assert set(est.fitted_route_.preprocessor.fit_sample_ids_) == set(ids[outer_train])
    assert set(est.fitted_route_.preprocessor.fit_sample_ids_).isdisjoint(ids[outer_test])
    assert captured[-1] == len(outer_train)


@pytest.mark.parametrize("classifier,param_grid", [
    ("LR", {"C": [0.1, 1.0, 10.0]}),
    ("RF", {"n_estimators": [30], "max_depth": [3, 6], "min_samples_leaf": [3, 1]}),
    ("SVM", {"C": [0.1, 1.0], "kernel": ["linear", "rbf"]}),
])
@pytest.mark.parametrize("route,sampler", [("E1", "SMOTE"), ("E2", "RUS")])
def test_cache_inner_fold_prep_bit_exact_parity(classifier, param_grid, route, sampler):
    X, y, groups, ids = _grouped_fixture()
    train_idx = np.arange(8, len(y))
    test_idx = np.arange(0, 8)
    splits = build_inner_splits(
        y[train_idx], groups[train_idx], n_splits=3, random_state=42, dataset_id="PARITY"
    )
    est_cached = RouteAwareNestedEstimator(
        route, "ANOVA", 4, sampler, classifier, 42, param_grid,
        dataset_id="PARITY", repeat_idx=0, outer_fold_idx=0,
        track_memory=False, cache_inner_fold_prep=True,
    ).fit(X.iloc[train_idx], y[train_idx], groups[train_idx], splits, ids[train_idx])
    est_uncached = RouteAwareNestedEstimator(
        route, "ANOVA", 4, sampler, classifier, 42, param_grid,
        dataset_id="PARITY", repeat_idx=0, outer_fold_idx=0,
        track_memory=False, cache_inner_fold_prep=False,
    ).fit(X.iloc[train_idx], y[train_idx], groups[train_idx], splits, ids[train_idx])

    scores_cached = est_cached.predict_scores(X.iloc[test_idx])
    scores_uncached = est_uncached.predict_scores(X.iloc[test_idx])
    assert np.array_equal(scores_cached, scores_uncached)
    assert est_cached.selected_indices_ == est_uncached.selected_indices_
    assert est_cached.best_params_ == est_uncached.best_params_
    assert [(tuple(sorted(r["candidate_params"].items())), r["fold"]) for r in est_cached.search_audit_] == [
        (tuple(sorted(r["candidate_params"].items())), r["fold"]) for r in est_uncached.search_audit_
    ]
    assert est_cached.audit_[0]["timing"]["preprocess_ms"] >= 0.0
    assert est_cached.timing_["inner_prep_total_ms"] >= 0.0
    assert any(row.get("prep_cache_hit") is True for row in est_cached.search_audit_)
    assert all(row.get("prep_cache_hit") is False for row in est_uncached.search_audit_)


def test_dataframe_column_schema_and_order_guards():
    X, y, groups, ids = _grouped_fixture()
    train_idx = np.arange(8, len(y))
    test_idx = np.arange(0, 8)
    splits = build_inner_splits(y[train_idx], groups[train_idx], n_splits=3, random_state=42)
    est = RouteAwareNestedEstimator(
        "R0_NONE", "ANOVA", 4, "NONE", "LR", 42, {"C": [1.0]}
    ).fit(X.iloc[train_idx], y[train_idx], groups[train_idx], splits, ids[train_idx])

    reordered = X.iloc[test_idx][list(reversed(X.columns.tolist()))]
    with pytest.raises((ValueError, InvalidNestedCVError)):
        est.predict_scores(reordered)

    renamed = X.iloc[test_idx].copy()
    renamed.columns = [f"bad_{i}" for i in range(renamed.shape[1])]
    with pytest.raises((ValueError, InvalidNestedCVError)):
        est.predict_scores(renamed)

    prep = RadiomicsPreprocessor().fit(X.iloc[train_idx], sample_ids=ids[train_idx])
    with pytest.raises(ValueError, match="esquema|columnas|orden"):
        prep.transform(reordered)
    with pytest.raises(ValueError, match="esquema|columnas|orden"):
        prep.transform(renamed)


def test_tie_break_by_roc_auc_and_deterministic_grid_order(monkeypatch):
    # Positives at ranks (1, 3, 9) and (1, 4, 6) out of 10 have identical AUPRC=2/3,
    # while ranks (1, 4, 6) give higher ROC-AUC (16/21 vs 14/21).
    rng = np.random.default_rng(7)
    y_val = np.array([1, 1, 1] + [0] * 7, dtype=int)
    y = np.tile(y_val, 3)
    X = pd.DataFrame(rng.normal(size=(len(y), 5)), columns=[f"f{i}" for i in range(5)])
    ids = np.array([f"T_{i}" for i in range(len(y))])
    fold_len = len(y_val)
    splits = [
        (np.setdiff1d(np.arange(len(y)), np.arange(i * fold_len, (i + 1) * fold_len)),
         np.arange(i * fold_len, (i + 1) * fold_len))
        for i in range(3)
    ]

    scores_ranks_1_3_9 = np.array([10.0, 8.0, 2.0, 9.0, 7.0, 6.0, 5.0, 4.0, 3.0, 1.0])
    scores_ranks_1_4_6 = np.array([10.0, 7.0, 5.0, 9.0, 8.0, 6.0, 4.0, 3.0, 2.0, 1.0])

    def fake_transform_and_score(self, fitted, X_eval):
        c_val = float(fitted.classifier.C)
        base = scores_ranks_1_4_6 if c_val > 0.5 else scores_ranks_1_3_9
        return base[: len(X_eval)]

    monkeypatch.setattr(RouteAwareNestedEstimator, "_transform_and_score", fake_transform_and_score)

    est_roc = RouteAwareNestedEstimator(
        "R0_NONE", "ANOVA", 3, "NONE", "LR", 42, {"C": [0.1, 1.0]},
        tie_break_by_roc_auc=True, cache_inner_fold_prep=False,
    ).fit(X, y, None, splits, ids)
    est_grid = RouteAwareNestedEstimator(
        "R0_NONE", "ANOVA", 3, "NONE", "LR", 42, {"C": [0.1, 1.0]},
        tie_break_by_roc_auc=False, cache_inner_fold_prep=False,
    ).fit(X, y, None, splits, ids)

    assert est_roc.best_params_ == {"C": 1.0}
    assert est_grid.best_params_ == {"C": 0.1}


def test_track_memory_disabled_k_neighbors_int_and_bool_rejected():
    X, y, groups, ids = _grouped_fixture()
    splits = build_inner_splits(y, groups, n_splits=3, random_state=42)
    est = RouteAwareNestedEstimator(
        "E1", "ANOVA", 4, "SMOTE", "LR", 42, {"C": [1.0]}, track_memory=False
    ).fit(X, y, groups, splits, ids)
    assert est.sampler_metrics_["memory_measurement"] == "DISABLED_TIMING_ONLY"
    assert type(est.sampler_metrics_["k_neighbors_used"]) is int

    with pytest.raises(ValueError, match="k_neighbors_default"):
        ResamplingEngine("SMOTE", random_state=42, k_neighbors_default=True)
    with pytest.raises(ValueError, match="k_neighbors_default"):
        RouteAwareNestedEstimator(
            "E1", "ANOVA", 4, "SMOTE", "LR", 42, {"C": [1.0]}, k_neighbors_default=True
        )


def test_non_missing_id_and_group_guards_reject_object_na():
    X, y, groups, ids = _grouped_fixture(n_groups=12)
    bad_ids = np.array(ids, dtype=object)
    bad_ids[1] = None
    with pytest.raises(ValueError):
        RadiomicsPreprocessor().fit(X, sample_ids=bad_ids)

    bad_sampler_ids = np.array(ids, dtype=object)
    bad_sampler_ids[2] = pd.NA
    X_prep = RadiomicsPreprocessor().fit_transform(X, y, sample_ids=ids)
    with pytest.raises(ValueError):
        ResamplingEngine("RUS", random_state=42).fit_resample(
            X_prep, y, source_sample_ids=bad_sampler_ids
        )

    bad_groups = np.array(groups, dtype=object)
    bad_groups[3] = np.nan
    with pytest.raises(SplitGeometryError):
        list(DatasetLoader.get_outer_cv_splits(X, y, groups=bad_groups, n_splits=2, n_repeats=1))
    with pytest.raises(ValueError):
        audit_radiomics_table_diagnostics(
            X, y, groups=bad_groups, k_values=(2, 4), outer_splits=2, inner_splits=2
        )
