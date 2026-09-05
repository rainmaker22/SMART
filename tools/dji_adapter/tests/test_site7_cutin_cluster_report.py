from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tools.dji_adapter.site7_cutin_cluster_features import FEATURE_COLUMNS
from tools.dji_adapter.site7_cutin_cluster_report import (
    OUTCOME_COLUMNS,
    audit_feature_names,
    build_bias_audits,
    build_cluster_profiles,
    verify_report_output,
    write_cluster_report,
)


def _report_fixture_with_noise() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    for index, cluster in enumerate((0, 0, 1, -1)):
        row: dict[str, object] = {
            "event_id": f"event-{index}",
            "d_Tcross": float(index + 1),
            "d_T5": float(index + 2),
        }
        row.update(
            {
                column: float(index + feature_index)
                for feature_index, column in enumerate(FEATURE_COLUMNS)
            }
        )
        rows.append(row)
    events = pd.DataFrame(rows)
    assignments = pd.DataFrame(
        {
            "event_id": [f"event-{index}" for index in range(4)],
            "hdbscan_cluster": [0, 0, 1, -1],
            "membership_probability": [0.95, 0.8, 0.7, 0.0],
            "noise": [False, False, False, True],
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
    assert set(outcome["outcome"]) == {"d_Tcross", "d_T5"}
    assert set(outcome["outcome"]).issubset(OUTCOME_COLUMNS)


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


def _write_algorithm_artifacts(output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    hdbscan = pd.DataFrame(
        [
            {
                "configuration_id": "hdbscan_mcs50_ms10",
                "assignment_key": "hdbscan_mcs50_ms10",
                "probability_key": "hdbscan_mcs50_ms10__probability",
                "min_cluster_size": 50,
                "min_samples": 10,
                "n_clusters": 2,
                "n_noise": 1,
                "coverage": 0.75,
                "mean_persistence": 0.8,
                "bootstrap_mean_ari": 0.9,
                "selection_status": "selected_stable_solution",
                "is_selected": True,
            },
            {
                "configuration_id": "hdbscan_mcs100_ms20",
                "assignment_key": "hdbscan_mcs100_ms20",
                "probability_key": "hdbscan_mcs100_ms20__probability",
                "min_cluster_size": 100,
                "min_samples": 20,
                "n_clusters": 1,
                "n_noise": 2,
                "coverage": 0.5,
                "mean_persistence": 0.4,
                "bootstrap_mean_ari": np.nan,
                "selection_status": "selected_stable_solution",
                "is_selected": False,
            },
        ]
    )
    baselines = pd.DataFrame(
        [
            {
                "algorithm": "gmm",
                "k": 2,
                "fit_status": "ok",
                "is_selected": True,
                "bic": 12.0,
            }
        ]
    )
    hdbscan.to_csv(output_dir / "hdbscan_grid.csv", index=False)
    hdbscan.loc[:, ["configuration_id", "bootstrap_mean_ari"]].to_csv(
        output_dir / "bootstrap_stability.csv", index=False
    )
    baselines.to_csv(output_dir / "baselines.csv", index=False)
    return hdbscan, baselines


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
    assert len(summary["rejected_hdbscan_configs"]) == 2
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
    pd.DataFrame(
        {
            "event_id": events["event_id"],
            **{
                f"{role}_status": ["observed-present"] * len(events)
                for role in ("OL", "OF", "TL", "TF")
            },
        }
    ).to_csv(tmp_path / "feature_observation_status.csv", index=False)
    (tmp_path / "condition_features_audit.json").write_text("{}\n")
    preprocessor = {"feature_columns": list(FEATURE_COLUMNS)}
    (tmp_path / "preprocessor.json").write_text(json.dumps(preprocessor) + "\n")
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
