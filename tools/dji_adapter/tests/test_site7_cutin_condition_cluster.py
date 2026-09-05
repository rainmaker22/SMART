import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tools.dji_adapter import site7_cutin_condition_cluster as cluster_module
from tools.dji_adapter.site7_cutin_cluster_features import FEATURE_COLUMNS
from tools.dji_adapter.site7_cutin_condition_cluster import (
    bootstrap_stability,
    fit_baselines,
    scan_hdbscan,
)


def make_three_cluster_matrix(
    seed: int = 5,
    samples_per_cluster: int = 30,
    dimensions: int = 20,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = (-6.0, 0.0, 6.0)
    return np.vstack(
        [
            rng.normal(
                loc=np.full(dimensions, center),
                scale=0.22,
                size=(samples_per_cluster, dimensions),
            )
            for center in centers
        ]
    )


def test_hdbscan_noise_rows_are_preserved() -> None:
    matrix = np.array(
        [[0, 0], [0.1, 0], [10, 10], [10.1, 10], [100, -100]],
        dtype=float,
    )

    metrics, assignments = scan_hdbscan(
        matrix,
        [f"e{i}" for i in range(len(matrix))],
        parameter_grid=[{"min_cluster_size": 2, "min_samples": 1}],
    )

    row = metrics.iloc[0]
    assert row["assignment_key"] == "hdbscan_mcs2_ms1"
    assert row["probability_key"] == "hdbscan_mcs2_ms1__probability"
    labels = assignments[row["assignment_key"]]
    probabilities = assignments[row["probability_key"]]
    assert len(labels) == len(matrix)
    assert probabilities.shape == (len(matrix),)
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))
    assert labels[-1] == -1
    assert probabilities[-1] == 0.0
    assert metrics.iloc[0]["n_events"] == len(matrix)
    assert metrics.iloc[0]["n_noise"] == 1


@pytest.mark.parametrize(
    "event_ids",
    [
        ["e0", "e1", "e2", "e3"],
        ["e0", "e1", "e1", "e3", "e4"],
    ],
)
def test_hdbscan_rejects_untraceable_event_ids(event_ids: list[str]) -> None:
    matrix = np.arange(10, dtype=float).reshape(5, 2)

    with pytest.raises(ValueError, match="event_ids"):
        scan_hdbscan(
            matrix,
            event_ids,
            parameter_grid=[{"min_cluster_size": 2, "min_samples": 1}],
        )


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("runner", ["scan", "bootstrap", "baselines"])
def test_cluster_runners_reject_non_finite_matrix(
    bad_value: float,
    runner: str,
) -> None:
    matrix = np.arange(20, dtype=float).reshape(10, 2)
    matrix[0, 0] = bad_value

    with pytest.raises(ValueError, match="finite"):
        if runner == "scan":
            scan_hdbscan(
                matrix,
                [f"e{i}" for i in range(len(matrix))],
                parameter_grid=[{"min_cluster_size": 2, "min_samples": 1}],
            )
        elif runner == "bootstrap":
            bootstrap_stability(
                matrix,
                {"min_cluster_size": 2, "min_samples": 1},
            )
        else:
            fit_baselines(matrix, candidate_k=[2])


@pytest.mark.parametrize(
    "parameter_grid",
    [
        [],
        [{"min_cluster_size": 1, "min_samples": 1}],
        [{"min_cluster_size": 2, "min_samples": 0}],
        [{"min_cluster_size": 2, "min_samples": 1, "extra": 3}],
        [
            {"min_cluster_size": 2, "min_samples": 1},
            {"min_cluster_size": 2, "min_samples": 1},
        ],
    ],
)
def test_hdbscan_rejects_invalid_parameter_grid(parameter_grid) -> None:
    matrix = np.arange(20, dtype=float).reshape(10, 2)

    with pytest.raises(ValueError, match="parameter_grid"):
        scan_hdbscan(
            matrix,
            [f"e{i}" for i in range(len(matrix))],
            parameter_grid=parameter_grid,
        )


def test_all_noise_has_explicit_metrics_and_no_silhouette() -> None:
    matrix = np.arange(12, dtype=float).reshape(6, 2)

    metrics, assignments = scan_hdbscan(
        matrix,
        [f"e{i}" for i in range(len(matrix))],
        parameter_grid=[{"min_cluster_size": 2, "min_samples": 1}],
    )

    assert metrics.loc[0, "n_clusters"] == 0
    assert metrics.loc[0, "smallest_cluster"] == 0
    assert metrics.loc[0, "largest_cluster"] == 0
    assert np.isnan(metrics.loc[0, "silhouette"])
    assert np.all(next(iter(assignments.values())) == -1)


def test_single_cluster_has_no_silhouette(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SingleClusterHDBSCAN:
        def __init__(self, **kwargs) -> None:
            self.cluster_persistence_ = np.array([0.75], dtype=float)

        def fit_predict(self, matrix: np.ndarray) -> np.ndarray:
            self.probabilities_ = np.ones(len(matrix), dtype=float)
            return np.zeros(len(matrix), dtype=np.int64)

    monkeypatch.setattr(cluster_module.hdbscan, "HDBSCAN", SingleClusterHDBSCAN)
    matrix = np.arange(12, dtype=float).reshape(6, 2)

    metrics, assignments = scan_hdbscan(
        matrix,
        [f"e{i}" for i in range(len(matrix))],
        parameter_grid=[{"min_cluster_size": 2, "min_samples": 1}],
    )

    assert metrics.loc[0, "n_clusters"] == 1
    assert np.isnan(metrics.loc[0, "silhouette"])
    assert len(next(iter(assignments.values()))) == len(matrix)


def test_no_gate_pass_emits_explicit_continuous_spectrum_status() -> None:
    matrix = np.array(
        [[0, 0], [0.1, 0], [10, 10], [10.1, 10], [100, -100]],
        dtype=float,
    )

    metrics, _ = scan_hdbscan(
        matrix,
        [f"e{i}" for i in range(len(matrix))],
        parameter_grid=[{"min_cluster_size": 2, "min_samples": 1}],
    )

    assert set(metrics["selection_status"]) == {"no_stable_discrete_solution"}
    assert not metrics["eligible"].any()
    assert not metrics["is_selected"].any()


@pytest.fixture(scope="module")
def declared_grid_scan() -> tuple[pd.DataFrame, dict[str, np.ndarray], np.ndarray]:
    matrix = make_three_cluster_matrix(samples_per_cluster=90)
    metrics, assignments = scan_hdbscan(
        matrix,
        [f"e{i}" for i in range(len(matrix))],
        seed=20260905,
    )
    return metrics, assignments, matrix


def test_default_hdbscan_grid_is_exactly_the_frozen_twelve_points(
    declared_grid_scan,
) -> None:
    metrics, assignments, matrix = declared_grid_scan
    expected = [
        (min_cluster_size, min_samples)
        for min_cluster_size in (50, 100, 200, 400)
        for min_samples in (10, 20, 50)
    ]

    assert list(zip(metrics["min_cluster_size"], metrics["min_samples"])) == expected
    expected_label_keys = metrics["assignment_key"].tolist()
    expected_probability_keys = metrics["probability_key"].tolist()
    assert set(assignments) == set(expected_label_keys + expected_probability_keys)
    assert all(len(values) == len(matrix) for values in assignments.values())
    assert all(
        np.all((assignments[key] >= 0.0) & (assignments[key] <= 1.0))
        for key in expected_probability_keys
    )


def test_declared_grid_finds_and_selects_stable_three_cluster_structure(
    declared_grid_scan,
) -> None:
    metrics, _, _ = declared_grid_scan

    assert (metrics["n_clusters"] == 3).any()
    eligible = metrics.loc[metrics["eligible"]]
    bootstrapped = metrics.loc[metrics["bootstrap_pair_count"].gt(0)]
    expected_bootstrap_ids = set(
        eligible.sort_values(
            ["mean_persistence", "coverage", "grid_order"],
            ascending=[False, False, True],
            na_position="last",
        )
        .head(3)["configuration_id"]
        .tolist()
    )
    assert set(bootstrapped["configuration_id"]) == expected_bootstrap_ids

    expected_selected_id = (
        bootstrapped.sort_values(
            [
                "bootstrap_mean_ari",
                "mean_persistence",
                "coverage",
                "grid_order",
            ],
            ascending=[False, False, False, True],
            na_position="last",
        )
        .iloc[0]["configuration_id"]
    )
    selected = metrics.loc[metrics["is_selected"]]
    assert selected["configuration_id"].tolist() == [expected_selected_id]
    assert set(metrics["selection_status"]) == {"selected_stable_solution"}


def test_hdbscan_seed_is_reproducible() -> None:
    matrix = make_three_cluster_matrix(samples_per_cluster=15)
    event_ids = [f"e{i}" for i in range(len(matrix))]
    grid = [{"min_cluster_size": 5, "min_samples": 2}]

    first, first_labels = scan_hdbscan(
        matrix,
        event_ids,
        seed=17,
        parameter_grid=grid,
    )
    second, second_labels = scan_hdbscan(
        matrix,
        event_ids,
        seed=17,
        parameter_grid=grid,
    )

    pd.testing.assert_frame_equal(first, second)
    assert first_labels.keys() == second_labels.keys()
    assert all(
        np.array_equal(first_labels[key], second_labels[key])
        for key in first_labels
    )


def test_bootstrap_overlap_and_ari_are_deterministic() -> None:
    matrix = make_three_cluster_matrix(samples_per_cluster=45)
    params = {"min_cluster_size": 10, "min_samples": 3}

    first = bootstrap_stability(matrix, params, seed=23)
    second = bootstrap_stability(matrix, params, seed=23)

    assert first == second
    assert first["bootstrap_repeats"] == 5.0
    assert first["bootstrap_valid_refit_count"] == 5.0
    assert first["bootstrap_is_valid"] == 1.0
    assert first["bootstrap_pair_count"] == 10.0
    assert first["bootstrap_min_overlap"] >= 2.0
    assert first["bootstrap_mean_ari"] > 0.9


def test_all_noise_bootstrap_refits_cannot_select_a_stable_solution() -> None:
    matrix = np.vstack([np.zeros((50, 2)), np.full((50, 2), 10.0)])

    metrics, _ = scan_hdbscan(
        matrix,
        [f"e{i}" for i in range(len(matrix))],
        parameter_grid=[{"min_cluster_size": 50, "min_samples": 1}],
    )

    row = metrics.iloc[0]
    assert row["eligible"]
    assert row["bootstrap_valid_refit_count"] == 0.0
    assert row["bootstrap_status"] == "invalid_refit"
    assert np.isnan(row["bootstrap_mean_ari"])
    assert not row["stable_eligible"]
    assert not row["is_selected"]
    assert row["selection_status"] == "no_stable_discrete_solution"


def test_single_cluster_bootstrap_refits_are_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SingleClusterHDBSCAN:
        def __init__(self, **kwargs) -> None:
            self.cluster_persistence_ = np.array([0.8], dtype=float)

        def fit_predict(self, matrix: np.ndarray) -> np.ndarray:
            self.probabilities_ = np.ones(len(matrix), dtype=float)
            return np.zeros(len(matrix), dtype=np.int64)

    monkeypatch.setattr(cluster_module.hdbscan, "HDBSCAN", SingleClusterHDBSCAN)
    matrix = np.arange(200, dtype=float).reshape(100, 2)

    stability = bootstrap_stability(
        matrix,
        {"min_cluster_size": 10, "min_samples": 1},
    )

    assert stability["bootstrap_valid_refit_count"] == 0.0
    assert stability["bootstrap_is_valid"] == 0.0
    assert stability["bootstrap_pair_count"] == 0.0
    assert np.isnan(stability["bootstrap_mean_ari"])
    assert all(stability[f"bootstrap_refit_{index}_valid"] == 0.0 for index in range(5))


def test_bootstrap_ari_penalizes_noise_cluster_flips_on_full_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class NoiseFlippingHDBSCAN:
        next_refit = 0

        def __init__(self, **kwargs) -> None:
            self.refit_index = self.next_refit
            type(self).next_refit += 1
            self.cluster_persistence_ = np.array([0.8, 0.8], dtype=float)

        def fit_predict(self, matrix: np.ndarray) -> np.ndarray:
            event_indices = matrix[:, 0].astype(np.int64)
            labels = (event_indices >= 100).astype(np.int64)
            noise = (
                (event_indices * 13 + self.refit_index * 29) % 97
            ) < 24
            labels[noise] = -1
            self.probabilities_ = np.where(noise, 0.0, 1.0)
            return labels

    monkeypatch.setattr(cluster_module.hdbscan, "HDBSCAN", NoiseFlippingHDBSCAN)
    matrix = np.column_stack(
        [np.arange(200, dtype=float), np.zeros(200, dtype=float)]
    )

    stability = bootstrap_stability(
        matrix,
        {"min_cluster_size": 10, "min_samples": 1},
        seed=20260905,
    )

    assert stability["bootstrap_valid_refit_count"] == 5.0
    assert stability["bootstrap_pair_count"] == 10.0
    assert stability["bootstrap_is_valid"] == 1.0
    assert stability["bootstrap_mean_ari"] == pytest.approx(
        0.3566536505,
        abs=1e-9,
    )
    assert stability["bootstrap_min_ari"] == pytest.approx(
        0.2786037722,
        abs=1e-9,
    )
    assert stability["bootstrap_mean_noise_agreement"] == pytest.approx(
        0.5791197193,
        abs=1e-9,
    )
    assert stability["bootstrap_mean_noise_flip_rate"] == pytest.approx(
        0.4208802807,
        abs=1e-9,
    )


def test_baselines_are_reproducible() -> None:
    matrix = make_three_cluster_matrix(seed=5, samples_per_cluster=120)

    first, first_labels = fit_baselines(matrix, candidate_k=[2, 3, 4], seed=11)
    second, second_labels = fit_baselines(matrix, candidate_k=[2, 3, 4], seed=11)

    pd.testing.assert_frame_equal(first, second)
    assert first_labels.keys() == second_labels.keys()
    assert all(
        np.array_equal(first_labels[key], second_labels[key])
        for key in first_labels
    )
    assert all(len(labels) == len(matrix) for labels in first_labels.values())
    selected_gmm = first.loc[
        first["algorithm"].eq("gmm") & first["is_selected"]
    ]
    assert selected_gmm["k"].tolist() == [3]
    assert first.loc[first["algorithm"].eq("kmeans"), "k"].tolist() == [3]
    assert not first["can_replace_hdbscan"].any()


def test_gmm_outputs_posterior_and_max_membership_probability() -> None:
    matrix = make_three_cluster_matrix(seed=37, samples_per_cluster=120)

    metrics, assignments = fit_baselines(matrix, candidate_k=[2, 3, 4], seed=31)

    for row in metrics.loc[metrics["algorithm"].eq("gmm")].itertuples(index=False):
        labels = assignments[row.assignment_key]
        probabilities = assignments[row.probability_key]
        posterior = assignments[row.posterior_key]
        assert labels.shape == (len(matrix),)
        assert probabilities.shape == (len(matrix),)
        assert posterior.shape == (len(matrix), row.k)
        assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))
        assert np.all((posterior >= 0.0) & (posterior <= 1.0))
        assert np.allclose(posterior.sum(axis=1), 1.0)
        assert np.allclose(probabilities, posterior.max(axis=1))


def test_baselines_add_distinct_selected_hdbscan_kmeans_validation() -> None:
    matrix = make_three_cluster_matrix(seed=7, samples_per_cluster=120)

    metrics, assignments = fit_baselines(
        matrix,
        candidate_k=[2, 3, 4],
        seed=13,
        selected_hdbscan_k=2,
    )

    assert metrics.loc[metrics["algorithm"].eq("kmeans"), "k"].tolist() == [3, 2]
    assert "kmeans_k2" in assignments
    assert len(assignments["kmeans_k2"]) == len(matrix)


def test_hdbscan_kmeans_runs_even_when_every_gmm_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingGMM:
        def __init__(self, **kwargs) -> None:
            pass

        def fit_predict(self, matrix: np.ndarray) -> np.ndarray:
            raise ValueError("forced GMM failure")

    monkeypatch.setattr(cluster_module, "GaussianMixture", FailingGMM)
    matrix = np.vstack([np.zeros((10, 2)), np.full((10, 2), 10.0)])

    metrics, assignments = fit_baselines(
        matrix,
        candidate_k=[2],
        seed=29,
        selected_hdbscan_k=2,
    )

    assert metrics[["algorithm", "fit_status"]].to_dict(orient="records") == [
        {"algorithm": "gmm", "fit_status": "error"},
        {"algorithm": "kmeans", "fit_status": "ok"},
    ]
    assert "kmeans_k2" in assignments
    assert metrics.loc[metrics["algorithm"].eq("kmeans"), "is_selected"].all()


def test_degenerate_baselines_are_explicit_and_never_selected() -> None:
    matrix = np.zeros((4, 2), dtype=float)

    metrics, assignments = fit_baselines(
        matrix,
        candidate_k=[2],
        selected_hdbscan_k=2,
    )

    assert metrics["algorithm"].tolist() == ["gmm", "kmeans"]
    assert metrics["fit_status"].tolist() == ["degenerate", "degenerate"]
    assert metrics["n_clusters"].tolist() == [1, 1]
    assert not metrics["is_selected"].any()
    assert metrics["silhouette"].isna().all()
    assert all(len(values) == len(matrix) for values in assignments.values())


def test_non_converged_gmm_is_not_a_bic_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class NonConvergedGMM:
        converged_ = False

        def __init__(self, n_components: int, **kwargs) -> None:
            self.n_components = n_components

        def fit_predict(self, matrix: np.ndarray) -> np.ndarray:
            return np.arange(len(matrix), dtype=np.int64) % self.n_components

        def predict_proba(self, matrix: np.ndarray) -> np.ndarray:
            return np.full(
                (len(matrix), self.n_components),
                1.0 / self.n_components,
            )

        def bic(self, matrix: np.ndarray) -> float:
            return -100.0

    monkeypatch.setattr(cluster_module, "GaussianMixture", NonConvergedGMM)
    matrix = np.arange(20, dtype=float).reshape(10, 2)

    metrics, _ = fit_baselines(matrix, candidate_k=[2])

    assert metrics["algorithm"].tolist() == ["gmm"]
    assert metrics.loc[0, "fit_status"] == "not_converged"
    assert not metrics.loc[0, "is_selected"]


def test_baselines_reject_candidate_equal_to_event_count() -> None:
    matrix = np.array([[0, 0], [0, 2], [2, 0], [2, 2]], dtype=float)

    with pytest.raises(ValueError, match="candidate_k"):
        fit_baselines(matrix, candidate_k=[4], seed=29)


@pytest.mark.parametrize("candidate_k", [[], [1], [13], [2, 2], [4]])
def test_baselines_reject_invalid_or_impossible_candidate_k(candidate_k) -> None:
    matrix = np.arange(6, dtype=float).reshape(3, 2)

    with pytest.raises(ValueError, match="candidate_k"):
        fit_baselines(matrix, candidate_k=candidate_k)


def _orchestration_events(row_count: int = 50) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for index in range(row_count):
        row: dict[str, object] = {
            "event_id": f"event-{index}",
            "membership_status": "pass",
            "qc_status": "pass",
            "clip_id": f"clip-{index % 3}",
            "prev_lane_id": index % 2,
            "new_lane_id": index % 2 + 1,
            "target_side": "left" if index % 2 else "right",
            "d_Tcross": float(index),
            "d_T5": float(index + 1),
        }
        for role in ("OL", "OF", "TL", "TF"):
            row[f"{role}_status"] = "present"
        rows.append(row)
    return pd.DataFrame(rows)


def _orchestration_features(events: pd.DataFrame) -> pd.DataFrame:
    features = pd.DataFrame({"event_id": events["event_id"]})
    for feature_index, column in enumerate(FEATURE_COLUMNS):
        if column.endswith("_present"):
            features[column] = 1
        else:
            features[column] = (
                np.arange(len(events), dtype=float) / 10.0 + feature_index
            )
    return features


def test_smoke_cli_uses_metric_assignment_keys_and_winner_k(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = _orchestration_events()
    events_path = tmp_path / "events.csv"
    output_dir = tmp_path / "output"
    (tmp_path / "tracks").mkdir()
    events.to_csv(events_path, index=False)
    raw_features = _orchestration_features(events)
    hdbscan_labels = np.array([0] * 20 + [1] * 20 + [-1] * 10, dtype=int)
    hdbscan_probabilities = np.where(hdbscan_labels == -1, 0.0, 0.85)
    observed_selected_k: list[int | None] = []

    def fake_build_condition_features(frame, tracks_root):
        return raw_features.copy(), {"selected_event_count": len(frame)}

    def fake_scan_hdbscan(matrix, event_ids, seed=20260905):
        metrics = pd.DataFrame(
            [
                {
                    "grid_order": 0,
                    "configuration_id": "winner",
                    "assignment_key": "labels-from-metrics",
                    "probability_key": "probabilities-from-metrics",
                    "min_cluster_size": 50,
                    "min_samples": 10,
                    "n_clusters": 2,
                    "n_noise": 10,
                    "coverage": 0.8,
                    "bootstrap_mean_ari": 0.9,
                    "selection_status": "selected_stable_solution",
                    "is_selected": True,
                }
            ]
        )
        return metrics, {
            "labels-from-metrics": hdbscan_labels,
            "probabilities-from-metrics": hdbscan_probabilities,
        }

    def fake_fit_baselines(
        matrix,
        candidate_k,
        seed=20260905,
        *,
        selected_hdbscan_k=None,
    ):
        observed_selected_k.append(selected_hdbscan_k)
        labels = np.arange(len(matrix), dtype=int) % 2
        posterior = np.column_stack(
            [np.where(labels == 0, 0.9, 0.1), np.where(labels == 1, 0.9, 0.1)]
        )
        metrics = pd.DataFrame(
            [
                {
                    "algorithm": "gmm",
                    "k": 2,
                    "assignment_key": "gmm-picked-labels",
                    "probability_key": "gmm-picked-probability",
                    "posterior_key": "gmm-picked-posterior",
                    "fit_status": "ok",
                    "selection_basis": "lowest_bic",
                    "is_selected": True,
                },
                {
                    "algorithm": "kmeans",
                    "k": 2,
                    "assignment_key": "kmeans-picked-labels",
                    "probability_key": "",
                    "posterior_key": "",
                    "fit_status": "ok",
                    "selection_basis": "hdbscan_selected_k",
                    "is_selected": True,
                },
            ]
        )
        return metrics, {
            "gmm-picked-labels": labels,
            "gmm-picked-probability": posterior.max(axis=1),
            "gmm-picked-posterior": posterior,
            "kmeans-picked-labels": 1 - labels,
        }

    monkeypatch.setattr(
        cluster_module,
        "build_condition_features",
        fake_build_condition_features,
        raising=False,
    )
    monkeypatch.setattr(cluster_module, "scan_hdbscan", fake_scan_hdbscan)
    monkeypatch.setattr(cluster_module, "fit_baselines", fake_fit_baselines)

    assert cluster_module.main(
        [
            "--events-csv",
            str(events_path),
            "--tracks-root",
            str(tmp_path / "tracks"),
            "--output-dir",
            str(output_dir),
            "--limit",
            "50",
            "--smoke",
        ]
    ) == 0

    assert observed_selected_k == [2]
    assignments = pd.read_csv(output_dir / "assignments.csv")
    assert assignments["hdbscan_cluster"].tolist() == hdbscan_labels.tolist()
    assert assignments["membership_probability"].tolist() == pytest.approx(
        hdbscan_probabilities.tolist()
    )
    assert assignments["noise"].tolist() == (hdbscan_labels == -1).tolist()
    assert assignments["hdbscan_configuration_id"].unique().tolist() == ["winner"]
    assert assignments["hdbscan_assignment_role"].unique().tolist() == [
        "smoke_diagnostic_not_final"
    ]
    assert assignments["gmm_cluster"].tolist() == (
        np.arange(50) % 2
    ).tolist()
    assert "gmm_membership_probability" in assignments
    assert "kmeans_k2_cluster" in assignments
    posterior = np.load(output_dir / "gmm_selected_posterior.npz")
    assert posterior["posterior"].shape == (50, 2)
    summary = json.loads((output_dir / "summary.json").read_text())
    assert summary["run_mode"] == "smoke"
    assert summary["non_inferential"] is True
    assert summary["selected_hdbscan"] is None
    assert summary["assignment_provenance"] == {
        "configuration_id": "winner",
        "role": "smoke_diagnostic_not_final",
    }


def test_no_solution_assignment_uses_recorded_diagnostic_keys_without_refit(
    tmp_path: Path,
) -> None:
    event_ids = ["a", "b", "c", "d"]
    labels = np.array([0, 0, 1, -1], dtype=int)
    probabilities = np.array([0.8, 0.7, 0.9, 0.0])
    metrics = pd.DataFrame(
        [
            {
                "grid_order": 0,
                "configuration_id": "diagnostic",
                "assignment_key": "diagnostic-label-key",
                "probability_key": "diagnostic-probability-key",
                "fit_status": "ok",
                "coverage": 0.75,
                "mean_persistence": 0.5,
                "selection_status": "no_stable_discrete_solution",
                "is_selected": False,
            }
        ]
    )

    assignments = cluster_module._assemble_event_assignments(
        event_ids,
        metrics,
        {
            "diagnostic-label-key": labels,
            "diagnostic-probability-key": probabilities,
        },
        pd.DataFrame(columns=["algorithm", "is_selected"]),
        {},
        tmp_path,
        run_mode="full",
    )

    assert assignments["hdbscan_cluster"].tolist() == labels.tolist()
    assert assignments["membership_probability"].tolist() == probabilities.tolist()
    assert assignments["hdbscan_configuration_id"].unique().tolist() == [
        "diagnostic"
    ]
    assert assignments["hdbscan_assignment_role"].unique().tolist() == [
        "diagnostic_reference_not_selected"
    ]


def test_cli_does_not_expose_parameter_grid_override(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        cluster_module.main(
            [
                "--events-csv",
                str(tmp_path / "events.csv"),
                "--tracks-root",
                str(tmp_path / "tracks"),
                "--output-dir",
                str(tmp_path / "output"),
                "--smoke",
                "--limit",
                "50",
                "--parameter-grid",
                "[]",
            ]
        )


@pytest.mark.parametrize(
    "arguments",
    [
        ["--smoke", "--limit", "49"],
        ["--limit", "50"],
    ],
)
def test_cli_rejects_non_50_smoke_or_inferential_limit(
    tmp_path: Path,
    arguments: list[str],
) -> None:
    with pytest.raises(ValueError, match="50|smoke"):
        cluster_module.main(
            [
                "--events-csv",
                str(tmp_path / "events.csv"),
                "--tracks-root",
                str(tmp_path / "tracks"),
                "--output-dir",
                str(tmp_path / "output"),
                *arguments,
            ]
        )
