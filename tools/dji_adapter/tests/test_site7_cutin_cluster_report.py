from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tools.dji_adapter import site7_cutin_cluster_report as report_module
from tools.dji_adapter.site7_cutin_cluster_features import (
    FEATURE_COLUMNS,
    ROLE_OBSERVATION_STATUS_SEMANTICS,
)
from tools.dji_adapter.site7_cutin_cluster_preprocess import (
    fit_condition_preprocessor,
    save_preprocessor,
)
from tools.dji_adapter.site7_cutin_cluster_report import (
    OUTCOME_COLUMNS,
    audit_feature_names,
    build_bias_audits,
    build_cluster_profiles,
    main,
    verify_report_output,
    write_cluster_report,
)


def _report_fixture_with_noise() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    for index, cluster in enumerate((0, 0, 1, -1)):
        row: dict[str, object] = {
            "event_id": f"event-{index}",
        }
        row.update(
            {
                column: float(index + outcome_index)
                for outcome_index, column in enumerate(OUTCOME_COLUMNS)
            }
        )
        row.update(
            {
                column: float(index + feature_index)
                for feature_index, column in enumerate(FEATURE_COLUMNS)
            }
        )
        for role in ("OL", "OF", "TL", "TF"):
            row[f"{role}_present"] = 1.0
        rows.append(row)
    events = pd.DataFrame(rows)
    assignments = pd.DataFrame(
        {
            "event_id": [f"event-{index}" for index in range(4)],
            "hdbscan_cluster": [0, 0, 1, -1],
            "membership_probability": [0.95, 0.8, 0.7, 0.0],
            "noise": [False, False, False, True],
            "hdbscan_configuration_id": ["hdbscan_mcs50_ms10"] * 4,
            "hdbscan_assignment_role": ["smoke_diagnostic_not_final"] * 4,
        }
    )
    return events, assignments


def test_every_event_appears_once_in_assignments_and_profiles() -> None:
    events, assignments = _report_fixture_with_noise()

    condition, outcome = build_cluster_profiles(
        events,
        assignments,
        FEATURE_COLUMNS,
    )

    assert assignments["event_id"].is_unique
    assert set(assignments["event_id"]) == set(events["event_id"])
    assert -1 in set(assignments["hdbscan_cluster"])
    assert condition.groupby("cluster")["n"].first().sum() == len(events)
    assert set(condition["feature"]) == set(FEATURE_COLUMNS)
    assert set(outcome["outcome"]) == set(OUTCOME_COLUMNS)


def test_leakage_audit_rejects_post_t1_columns() -> None:
    with pytest.raises(ValueError, match="post-T1"):
        audit_feature_names((*FEATURE_COLUMNS, "d_Tcross"))


def test_bias_audit_warns_only_when_clip_or_lane_pair_exceeds_half() -> None:
    events, assignments = _report_fixture_with_noise()
    events["clip_id"] = ["clip-a", "clip-a", "clip-b", "clip-c"]
    events["prev_lane_id"] = [1, 1, 2, 3]
    events["new_lane_id"] = [2, 2, 3, 4]
    events["target_side"] = ["left", "right", "left", "right"]
    audit = pd.DataFrame(
        {
            "event_id": ["event-0", "event-2"],
            "note_category": ["routine", "complex"],
        }
    )

    crosstabs, bias = build_bias_audits(events, assignments, audit)

    assert set(crosstabs["dimension"]) == {
        "clip_id",
        "lane_pair",
        "target_side",
        "audit_note_category",
    }
    assert bias["audited_event_count"] == 2
    assert bias["unmatched_audit_event_count"] == 0
    assert {
        (warning["cluster"], warning["dimension"], warning["category"])
        for warning in bias["concentration_warnings"]
    } == {
        (-1, "clip_id", "clip-c"),
        (-1, "lane_pair", "3|4"),
        (0, "clip_id", "clip-a"),
        (0, "lane_pair", "1|2"),
        (1, "clip_id", "clip-b"),
        (1, "lane_pair", "2|3"),
    }


def _write_algorithm_artifacts(
    output_dir: Path,
    *,
    n_events: int = 4,
    selected: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    hdbscan = pd.DataFrame(
        [
            {
                "grid_order": grid_order,
                "configuration_id": f"hdbscan_mcs{min_cluster_size}_ms{min_samples}",
                "assignment_key": f"hdbscan_mcs{min_cluster_size}_ms{min_samples}",
                "probability_key": (
                    f"hdbscan_mcs{min_cluster_size}_ms{min_samples}__probability"
                ),
                "min_cluster_size": min_cluster_size,
                "min_samples": min_samples,
                "n_events": n_events,
                "n_clusters": 2 if (not selected or grid_order == 0) else 0,
                "n_noise": 0 if selected and grid_order == 0 else (
                    n_events if selected else 1
                ),
                "noise_fraction": 0.0 if selected and grid_order == 0 else (
                    1.0 if selected else 0.25
                ),
                "coverage": 1.0 if selected and grid_order == 0 else (
                    0.0 if selected else 0.75
                ),
                "smallest_cluster": 50 if selected and grid_order == 0 else (
                    0 if selected else 1
                ),
                "largest_cluster": 50 if selected and grid_order == 0 else (
                    0 if selected else 2
                ),
                "mean_persistence": 0.4,
                "fit_status": "ok",
                "eligible": selected and grid_order == 0,
                "bootstrap_repeats": 5 if selected and grid_order == 0 else 0,
                "bootstrap_mean_ari": 0.9 if selected and grid_order == 0 else np.nan,
                "bootstrap_is_valid": selected and grid_order == 0,
                "bootstrap_status": (
                    "valid" if selected and grid_order == 0 else "not_evaluated"
                ),
                "stable_eligible": selected and grid_order == 0,
                "selection_status": (
                    "selected_stable_solution"
                    if selected
                    else "no_stable_discrete_solution"
                ),
                "is_selected": selected and grid_order == 0,
            }
            for grid_order, (min_cluster_size, min_samples) in enumerate(
                (mcs, ms)
                for mcs in (50, 100, 200, 400)
                for ms in (10, 20, 50)
            )
        ]
    )
    baselines = pd.DataFrame(
        [
            {
                "algorithm": "gmm",
                "k": 2,
                "assignment_key": "gmm_k2",
                "probability_key": "gmm_k2__probability",
                "posterior_key": "gmm_k2__posterior",
                "seed": 20260905,
                "n_events": n_events,
                "n_clusters": 2,
                "inertia": np.nan,
                "silhouette": 0.1,
                "cluster_sizes": '{"0":2,"1":2}',
                "fit_status": "ok",
                "error_message": "",
                "selection_basis": "bic_candidate",
                "is_selected": False,
                "can_replace_hdbscan": False,
                "bic": 12.0,
            }
        ]
    )
    hdbscan.to_csv(output_dir / "hdbscan_grid.csv", index=False)
    hdbscan.loc[
        :,
        [
            "configuration_id",
            "min_cluster_size",
            "min_samples",
            "eligible",
            "stable_eligible",
            "selection_status",
            "is_selected",
            "bootstrap_repeats",
            "bootstrap_mean_ari",
            "bootstrap_is_valid",
            "bootstrap_status",
        ],
    ].to_csv(
        output_dir / "bootstrap_stability.csv", index=False
    )
    baselines.to_csv(output_dir / "baselines.csv", index=False)
    return hdbscan, baselines


def _write_feature_contract_artifacts(
    output_dir: Path,
    raw: pd.DataFrame,
    observation_status: pd.DataFrame,
) -> dict[str, object]:
    state = fit_condition_preprocessor(
        observation_status.merge(raw, on="event_id", validate="one_to_one")
    )
    save_preprocessor(state, output_dir / "preprocessor.json")
    role_counts = {
        role: {
            str(status): int(count)
            for status, count in observation_status[f"{role}_status"]
            .value_counts()
            .items()
        }
        for role in ("OL", "OF", "TL", "TF")
    }
    non_finite_counts = {
        column: int(
            (~np.isfinite(pd.to_numeric(raw[column], errors="coerce"))).sum()
        )
        for column in FEATURE_COLUMNS
    }
    history_missing = non_finite_counts["cv_a_lon_pre1s_median"]
    audit = {
        "selected_event_count": len(raw),
        "duplicate_event_id_count": 0,
        "pre_history_status_counts": {
            "complete": len(raw) - history_missing,
            "partial": 0,
            "missing": history_missing,
        },
        "pre_history_reason_counts": {
            "available": len(raw) - history_missing,
            "insufficient_finite_frames": history_missing,
        },
        "pre_history_duplicate_row_count": 0,
        "pre_history_duplicate_frame_policy": (
            "median_within_frame_then_median_across_frames"
        ),
        "non_finite_counts": non_finite_counts,
        "role_status_counts": {
            role: {
                (
                    "present"
                    if status == "observed-present"
                    else status
                ): count
                for status, count in counts.items()
            }
            for role, counts in role_counts.items()
        },
        "role_observation_status_counts": role_counts,
        "role_observation_status_semantics": ROLE_OBSERVATION_STATUS_SEMANTICS,
        "feature_count": len(FEATURE_COLUMNS),
    }
    (output_dir / "condition_features_audit.json").write_text(
        json.dumps(audit) + "\n"
    )
    return state.to_dict()


def test_static_report_is_local_and_smoke_is_non_inferential(tmp_path: Path) -> None:
    events, assignments = _report_fixture_with_noise()
    events["clip_id"] = ["clip-a", "clip-a", "clip-b", "clip-c"]
    events["prev_lane_id"] = [1, 1, 2, 3]
    events["new_lane_id"] = [2, 2, 3, 4]
    events["target_side"] = ["left", "right", "left", "right"]
    hdbscan, baselines = _write_algorithm_artifacts(tmp_path)

    summary = write_cluster_report(
        tmp_path,
        events=events,
        raw_features=events.loc[:, ["event_id", *FEATURE_COLUMNS]],
        scaled_matrix=np.arange(80, dtype=float).reshape(4, 20),
        assignments=assignments,
        hdbscan_metrics=hdbscan,
        baselines=baselines,
        preprocessor={"feature_columns": list(FEATURE_COLUMNS)},
        run_mode="smoke",
    )

    assert summary["run_mode"] == "smoke"
    assert summary["non_inferential"] is True
    assert summary["selection_status"] == "non_inferential_smoke"
    assert summary["selected_hdbscan"] is None
    assert summary["noise_count"] == 1
    assert len(summary["rejected_hdbscan_configs"]) == 12
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "http://" not in html
    assert "https://" not in html
    assert "src=\"assets/" in html
    assert len(list((tmp_path / "assets").glob("*.png"))) >= 4


def test_verify_checks_event_ids_features_summary_and_local_assets(
    tmp_path: Path,
) -> None:
    events, assignments = _report_fixture_with_noise()
    events["clip_id"] = ["clip-a", "clip-a", "clip-b", "clip-c"]
    events["prev_lane_id"] = [1, 1, 2, 3]
    events["new_lane_id"] = [2, 2, 3, 4]
    events["target_side"] = ["left", "right", "left", "right"]
    raw = events.loc[:, ["event_id", *FEATURE_COLUMNS]]
    raw.to_csv(tmp_path / "feature_matrix_raw.csv", index=False)
    assignments.to_csv(tmp_path / "assignments.csv", index=False)
    observation_status = pd.DataFrame(
        {
            "event_id": events["event_id"],
            **{
                f"{role}_status": ["observed-present"] * len(events)
                for role in ("OL", "OF", "TL", "TF")
            },
        }
    )
    observation_status.to_csv(
        tmp_path / "feature_observation_status.csv", index=False
    )
    preprocessor = _write_feature_contract_artifacts(
        tmp_path, raw, observation_status
    )
    hdbscan, baselines = _write_algorithm_artifacts(tmp_path)
    write_cluster_report(
        tmp_path,
        events=events,
        raw_features=raw,
        scaled_matrix=np.arange(80, dtype=float).reshape(4, 20),
        assignments=assignments,
        hdbscan_metrics=hdbscan,
        baselines=baselines,
        preprocessor=preprocessor,
        run_mode="smoke",
    )

    result = verify_report_output(tmp_path, expected_rows=4, expected_mode="smoke")

    assert result == {
        "status": "pass",
        "run_mode": "smoke",
        "event_count": 4,
        "feature_count": 20,
        "noise_count": 1,
        "leakage_feature_count": 0,
    }

    assignments.loc[0, "event_id"] = "wrong-id"
    assignments.to_csv(tmp_path / "assignments.csv", index=False)
    with pytest.raises(ValueError, match="event ID set"):
        verify_report_output(tmp_path, expected_rows=4, expected_mode="smoke")


def _write_valid_verifier_bundle(
    output_dir: Path,
    *,
    run_mode: str = "smoke",
) -> None:
    events, assignments = _report_fixture_with_noise()
    if run_mode == "full":
        assignments["hdbscan_assignment_role"] = (
            "diagnostic_reference_not_selected"
        )
    events["clip_id"] = ["clip-a", "clip-a", "clip-b", "clip-c"]
    events["prev_lane_id"] = [1, 1, 2, 3]
    events["new_lane_id"] = [2, 2, 3, 4]
    events["target_side"] = ["left", "right", "left", "right"]
    raw = events.loc[:, ["event_id", *FEATURE_COLUMNS]]
    raw.to_csv(output_dir / "feature_matrix_raw.csv", index=False)
    assignments.to_csv(output_dir / "assignments.csv", index=False)
    observation_status = pd.DataFrame(
        {
            "event_id": events["event_id"],
            **{
                f"{role}_status": ["observed-present"] * len(events)
                for role in ("OL", "OF", "TL", "TF")
            },
        }
    )
    observation_status.to_csv(
        output_dir / "feature_observation_status.csv", index=False
    )
    preprocessor = _write_feature_contract_artifacts(
        output_dir, raw, observation_status
    )
    hdbscan, baselines = _write_algorithm_artifacts(output_dir)
    write_cluster_report(
        output_dir,
        events=events,
        raw_features=raw,
        scaled_matrix=np.arange(80, dtype=float).reshape(4, 20),
        assignments=assignments,
        hdbscan_metrics=hdbscan,
        baselines=baselines,
        preprocessor=preprocessor,
        run_mode=run_mode,
    )


@pytest.fixture(scope="module")
def canonical_verifier_bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    output_dir = tmp_path_factory.mktemp("canonical-verifier-bundle")
    _write_valid_verifier_bundle(output_dir)
    return output_dir


@pytest.fixture
def verifier_bundle(
    tmp_path: Path,
    canonical_verifier_bundle: Path,
) -> Path:
    shutil.copytree(canonical_verifier_bundle, tmp_path, dirs_exist_ok=True)
    return tmp_path


def test_verify_rejects_selected_summary_without_selected_grid_row(
    verifier_bundle: Path,
) -> None:
    tmp_path = verifier_bundle
    summary_path = tmp_path / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["run_mode"] = "full"
    summary["non_inferential"] = False
    summary["selection_status"] = "selected_stable_solution"
    summary["selected_hdbscan"] = None
    summary_path.write_text(json.dumps(summary) + "\n")

    with pytest.raises(ValueError, match="selected_hdbscan"):
        verify_report_output(tmp_path, expected_rows=4, expected_mode="full")


@pytest.mark.parametrize(
    "missing_column",
    ["hdbscan_configuration_id", "hdbscan_assignment_role"],
)
def test_verify_rejects_missing_assignment_provenance(
    verifier_bundle: Path,
    missing_column: str,
) -> None:
    tmp_path = verifier_bundle
    assignments_path = tmp_path / "assignments.csv"
    assignments = pd.read_csv(assignments_path).drop(columns=[missing_column])
    assignments.to_csv(assignments_path, index=False)

    with pytest.raises(ValueError, match="assignments missing required columns"):
        verify_report_output(tmp_path, expected_rows=4, expected_mode="smoke")


@pytest.mark.parametrize(
    ("column", "bad_value"),
    [
        ("hdbscan_configuration_id", "not-in-grid"),
        ("hdbscan_assignment_role", "selected_stable_solution"),
    ],
)
def test_verify_rejects_inconsistent_assignment_provenance(
    verifier_bundle: Path,
    column: str,
    bad_value: str,
) -> None:
    tmp_path = verifier_bundle
    assignments_path = tmp_path / "assignments.csv"
    assignments = pd.read_csv(assignments_path)
    assignments[column] = bad_value
    assignments.to_csv(assignments_path, index=False)

    with pytest.raises(ValueError, match="provenance|configuration|role"):
        verify_report_output(tmp_path, expected_rows=4, expected_mode="smoke")


def test_verify_rejects_tampered_frozen_hdbscan_grid(verifier_bundle: Path) -> None:
    tmp_path = verifier_bundle
    grid_path = tmp_path / "hdbscan_grid.csv"
    grid = pd.read_csv(grid_path).iloc[:-1]
    grid.to_csv(grid_path, index=False)

    with pytest.raises(ValueError, match="12 frozen configurations"):
        verify_report_output(tmp_path, expected_rows=4, expected_mode="smoke")


@pytest.mark.parametrize(
    ("filename", "column", "bad_value", "message"),
    [
        (
            "bootstrap_stability.csv",
            "configuration_id",
            "not-in-grid",
            "bootstrap.*configuration",
        ),
        ("baselines.csv", "n_events", 999, "baseline.*event count"),
    ],
)
def test_verify_reads_algorithm_audit_tables(
    verifier_bundle: Path,
    filename: str,
    column: str,
    bad_value: object,
    message: str,
) -> None:
    tmp_path = verifier_bundle
    artifact_path = tmp_path / filename
    artifact = pd.read_csv(artifact_path)
    artifact.loc[0, column] = bad_value
    artifact.to_csv(artifact_path, index=False)

    with pytest.raises(ValueError, match=message):
        verify_report_output(tmp_path, expected_rows=4, expected_mode="smoke")


@pytest.mark.parametrize(
    ("filename", "column", "bad_value", "message"),
    [
        ("condition_profiles.csv", "feature", "tampered", "20 frozen features"),
        ("outcome_profiles.csv", "n", 999, "cluster counts"),
    ],
)
def test_verify_rejects_tampered_profiles(
    verifier_bundle: Path,
    filename: str,
    column: str,
    bad_value: object,
    message: str,
) -> None:
    tmp_path = verifier_bundle
    profile_path = tmp_path / filename
    profile = pd.read_csv(profile_path)
    profile.loc[0, column] = bad_value
    profile.to_csv(profile_path, index=False)

    with pytest.raises(ValueError, match=message):
        verify_report_output(tmp_path, expected_rows=4, expected_mode="smoke")


def test_cli_verifier_rejects_nonproduction_smoke_size(
    tmp_path: Path,
) -> None:
    _write_valid_verifier_bundle(tmp_path)

    with pytest.raises(ValueError, match="32704"):
        main(["--verify", str(tmp_path)])
    with pytest.raises(ValueError, match="50"):
        main(["--verify", str(tmp_path), "--verify-mode", "smoke"])


def _dual_k_baseline_fixture(
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    event_ids = [f"baseline-{index}" for index in range(6)]
    gmm_labels = np.array([0, 1, 2, 0, 1, 2])
    posterior = np.full((6, 3), 0.1)
    posterior[np.arange(6), gmm_labels] = 0.8
    assignments = pd.DataFrame(
        {
            "event_id": event_ids,
            "gmm_cluster": gmm_labels,
            "gmm_membership_probability": posterior.max(axis=1),
            "kmeans_k2_cluster": [0, 1, 0, 1, 0, 1],
            "kmeans_k3_cluster": [0, 1, 2, 0, 1, 2],
        }
    )
    baselines = pd.DataFrame(
        [
            {
                "algorithm": "gmm",
                "k": 3,
                "assignment_key": "gmm_k3",
                "probability_key": "gmm_k3__probability",
                "posterior_key": "gmm_k3__posterior",
                "seed": 20260905,
                "n_events": 6,
                "n_clusters": 3,
                "bic": 10.0,
                "inertia": np.nan,
                "silhouette": 0.2,
                "cluster_sizes": '{"0":2,"1":2,"2":2}',
                "fit_status": "ok",
                "error_message": "",
                "selection_basis": "lowest_bic",
                "is_selected": True,
                "can_replace_hdbscan": False,
            },
            {
                "algorithm": "kmeans",
                "k": 3,
                "assignment_key": "kmeans_k3",
                "probability_key": "",
                "posterior_key": "",
                "seed": 20260905,
                "n_events": 6,
                "n_clusters": 3,
                "bic": np.nan,
                "inertia": 8.0,
                "silhouette": 0.3,
                "cluster_sizes": '{"0":2,"1":2,"2":2}',
                "fit_status": "ok",
                "error_message": "",
                "selection_basis": "gmm_bic_selected_k",
                "is_selected": True,
                "can_replace_hdbscan": False,
            },
            {
                "algorithm": "kmeans",
                "k": 2,
                "assignment_key": "kmeans_k2",
                "probability_key": "",
                "posterior_key": "",
                "seed": 20260905,
                "n_events": 6,
                "n_clusters": 2,
                "bic": np.nan,
                "inertia": 9.0,
                "silhouette": 0.25,
                "cluster_sizes": '{"0":3,"1":3}',
                "fit_status": "ok",
                "error_message": "",
                "selection_basis": "hdbscan_selected_k",
                "is_selected": True,
                "can_replace_hdbscan": False,
            },
        ]
    )
    np.savez_compressed(
        output_dir / "gmm_selected_posterior.npz",
        event_id=np.asarray(event_ids),
        posterior=posterior,
        assignment_key=np.asarray(["gmm_k3"]),
        probability_key=np.asarray(["gmm_k3__probability"]),
        posterior_key=np.asarray(["gmm_k3__posterior"]),
    )
    summary: dict[str, object] = {
        "selected_hdbscan": {"n_clusters": 2},
        "baseline_metrics": [
            {
                key: None if pd.isna(value) else value
                for key, value in row.items()
            }
            for row in baselines.to_dict(orient="records")
        ],
    }
    return baselines, assignments, summary


def test_verify_accepts_gmm_k_and_distinct_hdbscan_k_kmeans_rows(
    tmp_path: Path,
) -> None:
    baselines, assignments, summary = _dual_k_baseline_fixture(tmp_path)

    report_module._verify_baselines(
        baselines,
        assignments,
        summary,
        tmp_path,
        expected_rows=6,
    )


@pytest.mark.parametrize(("mutation", "expected_message"), [
    ("missing", "selected K set"),
    ("extra", "selected K set"),
])
def test_verify_rejects_missing_or_extra_selected_kmeans_k(
    tmp_path: Path,
    mutation: str,
    expected_message: str,
) -> None:
    baselines, assignments, summary = _dual_k_baseline_fixture(tmp_path)
    if mutation == "missing":
        baselines.loc[
            baselines["assignment_key"].eq("kmeans_k2"), "is_selected"
        ] = False
    else:
        extra = baselines.loc[baselines["assignment_key"].eq("kmeans_k2")].copy()
        extra["k"] = 4
        extra["assignment_key"] = "kmeans_k4"
        extra["n_clusters"] = 4
        extra["selection_basis"] = "unexpected_extra_k"
        baselines = pd.concat([baselines, extra], ignore_index=True)
        assignments["kmeans_k4_cluster"] = [0, 1, 2, 3, 0, 1]
    summary["baseline_metrics"] = [
        {
            key: None if pd.isna(value) else value
            for key, value in row.items()
        }
        for row in baselines.to_dict(orient="records")
    ]

    with pytest.raises(ValueError, match=expected_message):
        report_module._verify_baselines(
            baselines,
            assignments,
            summary,
            tmp_path,
            expected_rows=6,
        )


@pytest.mark.parametrize(
    ("summary_path", "field", "bad_value", "message"),
    [
        (("baseline_metrics", 0), "bic", 123456789.0, "baseline metrics"),
        (("rejected_hdbscan_configs", 0), "coverage", 0.999, "HDBSCAN"),
    ],
)
def test_verify_rejects_summary_metric_drift(
    verifier_bundle: Path,
    summary_path: tuple[str, int],
    field: str,
    bad_value: float,
    message: str,
) -> None:
    path = verifier_bundle / "summary.json"
    summary = json.loads(path.read_text())
    summary[summary_path[0]][summary_path[1]][field] = bad_value
    path.write_text(json.dumps(summary) + "\n")

    with pytest.raises(ValueError, match=message):
        verify_report_output(
            verifier_bundle,
            expected_rows=4,
            expected_mode="smoke",
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("illegal", "role status"),
        ("contradiction", "conflicts|requires"),
    ],
)
def test_verify_rejects_invalid_or_contradictory_role_status(
    verifier_bundle: Path,
    mutation: str,
    message: str,
) -> None:
    path = verifier_bundle / "feature_observation_status.csv"
    status = pd.read_csv(path)
    status.loc[0, "OL_status"] = (
        "invalid-status" if mutation == "illegal" else "observed-absent"
    )
    status.to_csv(path, index=False)

    with pytest.raises(ValueError, match=message):
        verify_report_output(
            verifier_bundle,
            expected_rows=4,
            expected_mode="smoke",
        )


@pytest.mark.parametrize(
    ("field", "mutate", "message"),
    [
        ("weights", "cv_speed_T1", "preprocessor|weights"),
        ("fit_event_count", None, "fit_event_count"),
    ],
)
def test_verify_rejects_tampered_preprocessor_state(
    verifier_bundle: Path,
    field: str,
    mutate: str | None,
    message: str,
) -> None:
    path = verifier_bundle / "preprocessor.json"
    state = json.loads(path.read_text())
    if mutate is None:
        state[field] = 999
    else:
        state[field][mutate] *= 2.0
    path.write_text(json.dumps(state) + "\n")

    with pytest.raises(ValueError, match=message):
        verify_report_output(
            verifier_bundle,
            expected_rows=4,
            expected_mode="smoke",
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("empty", "feature audit"),
        ("count", "selected_event_count"),
    ],
)
def test_verify_rejects_empty_or_inconsistent_feature_audit(
    verifier_bundle: Path,
    mutation: str,
    message: str,
) -> None:
    path = verifier_bundle / "condition_features_audit.json"
    audit = {} if mutation == "empty" else json.loads(path.read_text())
    if mutation == "count":
        audit["selected_event_count"] = 999
    path.write_text(json.dumps(audit) + "\n")

    with pytest.raises(ValueError, match=message):
        verify_report_output(
            verifier_bundle,
            expected_rows=4,
            expected_mode="smoke",
        )


@pytest.mark.parametrize(
    ("column", "bad_value", "message"),
    [
        ("share", 0.123, "bias.*share"),
        ("cluster_total", 999, "bias.*total"),
    ],
)
def test_verify_rejects_tampered_bias_crosstabs(
    verifier_bundle: Path,
    column: str,
    bad_value: object,
    message: str,
) -> None:
    path = verifier_bundle / "bias_crosstabs.csv"
    bias = pd.read_csv(path)
    bias.loc[0, column] = bad_value
    bias.to_csv(path, index=False)

    with pytest.raises(ValueError, match=message):
        verify_report_output(
            verifier_bundle,
            expected_rows=4,
            expected_mode="smoke",
        )


def test_verify_accepts_one_bootstrap_valid_selected_solution(tmp_path: Path) -> None:
    n_events = 100
    events = pd.DataFrame(
        {
            "event_id": [f"selected-{index}" for index in range(n_events)],
            **{column: np.arange(n_events, dtype=float) for column in FEATURE_COLUMNS},
            **{column: np.arange(n_events, dtype=float) for column in OUTCOME_COLUMNS},
        }
    )
    events["clip_id"] = "clip-a"
    events["prev_lane_id"] = 1
    events["new_lane_id"] = 2
    events["target_side"] = "left"
    for role in ("OL", "OF", "TL", "TF"):
        events[f"{role}_present"] = 1.0
    assignments = pd.DataFrame(
        {
            "event_id": events["event_id"],
            "hdbscan_cluster": [0] * 50 + [1] * 50,
            "membership_probability": [0.8] * n_events,
            "noise": [False] * n_events,
            "hdbscan_configuration_id": ["hdbscan_mcs50_ms10"] * n_events,
            "hdbscan_assignment_role": ["selected_stable_solution"] * n_events,
        }
    )
    raw = events.loc[:, ["event_id", *FEATURE_COLUMNS]]
    raw.to_csv(tmp_path / "feature_matrix_raw.csv", index=False)
    assignments.to_csv(tmp_path / "assignments.csv", index=False)
    observation_status = pd.DataFrame(
        {
            "event_id": events["event_id"],
            **{
                f"{role}_status": ["observed-present"] * n_events
                for role in ("OL", "OF", "TL", "TF")
            },
        }
    )
    observation_status.to_csv(
        tmp_path / "feature_observation_status.csv", index=False
    )
    preprocessor = _write_feature_contract_artifacts(
        tmp_path, raw, observation_status
    )
    hdbscan, baselines = _write_algorithm_artifacts(
        tmp_path,
        n_events=n_events,
        selected=True,
    )
    assignments["kmeans_k2_cluster"] = [0] * 50 + [1] * 50
    assignments.to_csv(tmp_path / "assignments.csv", index=False)
    baselines = pd.concat(
        [
            baselines,
            pd.DataFrame(
                [
                    {
                        "algorithm": "kmeans",
                        "k": 2,
                        "assignment_key": "kmeans_k2",
                        "probability_key": "",
                        "posterior_key": "",
                        "seed": 20260905,
                        "n_events": n_events,
                        "n_clusters": 2,
                        "bic": np.nan,
                        "inertia": 8.0,
                        "silhouette": 0.3,
                        "cluster_sizes": '{"0":50,"1":50}',
                        "fit_status": "ok",
                        "error_message": "",
                        "selection_basis": "hdbscan_selected_k",
                        "is_selected": True,
                        "can_replace_hdbscan": False,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    baselines.to_csv(tmp_path / "baselines.csv", index=False)
    write_cluster_report(
        tmp_path,
        events=events,
        raw_features=raw,
        scaled_matrix=np.arange(
            n_events * len(FEATURE_COLUMNS), dtype=float
        ).reshape(n_events, len(FEATURE_COLUMNS)),
        assignments=assignments,
        hdbscan_metrics=hdbscan,
        baselines=baselines,
        preprocessor=preprocessor,
        run_mode="full",
    )

    result = verify_report_output(tmp_path, expected_rows=100, expected_mode="full")

    assert result["status"] == "pass"
    assert result["noise_count"] == 0
