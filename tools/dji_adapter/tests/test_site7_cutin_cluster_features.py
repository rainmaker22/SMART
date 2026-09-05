import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tools.dji_adapter import site7_cutin_cluster_features as cluster_features
from tools.dji_adapter.site7_cutin_cluster_features import (
    FEATURE_COLUMNS,
    build_condition_features,
    pre_t1_acceleration,
    select_cluster_events,
)


def test_selection_ignores_manual_and_routine_labels():
    events = pd.DataFrame([
        {"event_id": "keep", "membership_status": "pass", "qc_status": "pass",
         "manual_notes": "复杂", "routine_context_status": "exclude"},
        {"event_id": "drop", "membership_status": "fail", "qc_status": "reject",
         "manual_notes": "", "routine_context_status": "pass"},
    ])
    assert select_cluster_events(events)["event_id"].tolist() == ["keep"]


def test_selection_rejects_duplicate_event_ids() -> None:
    events = pd.DataFrame(
        [
            {"event_id": "duplicate", "membership_status": "pass", "qc_status": "pass"},
            {"event_id": "duplicate", "membership_status": "fail", "qc_status": "reject"},
        ]
    )

    with pytest.raises(ValueError, match="Duplicate event_id"):
        select_cluster_events(events)


def test_pre_t1_acceleration_never_reads_t1_or_future():
    track = pd.DataFrame({"frame": [68, 69, 70, 71],
                          "lonAcceleration": [1.0, 3.0, 999.0, 999.0]})
    result = pre_t1_acceleration(track, t1=70, fps=2.0, window_s=1.0)
    assert result["cv_a_lon_pre1s_median"] == 2.0
    assert result["pre_history_last_frame"] == 69


@pytest.mark.parametrize(
    ("sample_count", "expected_status", "expected_median"),
    [
        (30, "complete", 14.5),
        (29, "partial", 14.0),
        (15, "partial", 7.0),
        (14, "missing", np.nan),
    ],
)
def test_pre_t1_acceleration_classifies_default_30hz_history(
    sample_count: int,
    expected_status: str,
    expected_median: float,
) -> None:
    track = pd.DataFrame(
        {
            "frame": np.arange(100 - sample_count, 100),
            "lonAcceleration": np.arange(sample_count, dtype=float),
        }
    )

    result = pre_t1_acceleration(track, t1=100)

    assert result["pre_history_status"] == expected_status
    assert result["pre_history_finite_samples"] == sample_count
    if np.isnan(expected_median):
        assert np.isnan(result["cv_a_lon_pre1s_median"])
    else:
        assert result["cv_a_lon_pre1s_median"] == expected_median


def test_pre_t1_acceleration_counts_unique_frames_and_medians_duplicates() -> None:
    track = pd.DataFrame(
        {
            "frame": [96, 96, 97, 97],
            "lonAcceleration": [1.0, 3.0, 5.0, 7.0],
        }
    )

    result = pre_t1_acceleration(track, t1=100, fps=4.0, window_s=1.0)

    assert result["pre_history_status"] == "partial"
    assert result["pre_history_finite_samples"] == 2
    assert result["pre_history_duplicate_rows"] == 2
    assert result["cv_a_lon_pre1s_median"] == 4.0


def test_feature_contract_has_twenty_unique_inputs_without_tf_duplicates():
    assert len(FEATURE_COLUMNS) == len(set(FEATURE_COLUMNS)) == 20
    assert "d_T1" not in FEATURE_COLUMNS
    assert "closing_T1" not in FEATURE_COLUMNS
    assert "invTTC_T1" not in FEATURE_COLUMNS


def _event(event_id: str, t1: int) -> dict[str, object]:
    event: dict[str, object] = {
        "event_id": event_id,
        "clip_id": "clip-1",
        "cv_track_id": 7,
        "T1_30hz": t1,
        "membership_status": "pass",
        "qc_status": "pass",
        "cv_speed_T1": 12.0,
        "tf_speed_T1": 10.0,
        "local_density_100m_T1": 4.0,
    }
    for role in ("OL", "OF", "TL", "TF"):
        event.update(
            {
                f"{role}_status": "present",
                f"{role}_clearance_T1": 20.0,
                f"{role}_closing_speed_T1": 2.0,
                f"{role}_inv_ttc_T1": 0.1,
            }
        )
    return event


def _write_track(tracks_root: Path) -> Path:
    track_path = tracks_root / "clip-1" / "Tracksfiles" / "clip-1_STD_TRK.csv"
    track_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "id": [7] * 50 + [8] * 50,
            "frame": list(range(50)) * 2,
            "lonAcceleration": list(range(50)) + [999.0] * 50,
        }
    ).to_csv(track_path, index=False)
    return track_path


def _run_cli(tmp_path: Path, events: pd.DataFrame) -> Path:
    events_path = tmp_path / "events.csv"
    tracks_root = tmp_path / "tracks"
    output_dir = tmp_path / "output"
    events.to_csv(events_path, index=False)
    _write_track(tracks_root)
    assert cluster_features.main(
        [
            "--events-csv",
            str(events_path),
            "--tracks-root",
            str(tracks_root),
            "--output-dir",
            str(output_dir),
        ]
    ) == 0
    return output_dir


def test_cli_writes_task4_feature_matrix_filename(tmp_path: Path) -> None:
    output_dir = _run_cli(tmp_path, pd.DataFrame([_event("event-1", 40)]))

    assert (output_dir / "feature_matrix_raw.csv").is_file()
    assert not (output_dir / "condition_features_raw.csv").exists()


def test_cli_writes_conservative_per_event_observation_status_sidecar(
    tmp_path: Path,
) -> None:
    event = _event("status-event", 40)
    event.update(
        {
            "OL_status": "present",
            "OF_status": "observed-absent",
            "TL_status": "unobservable",
            "TF_status": None,
            "manual_notes": "must not affect observation status",
            "routine_context_status": "exclude",
        }
    )

    output_dir = _run_cli(tmp_path, pd.DataFrame([event]))

    status = pd.read_csv(output_dir / "feature_observation_status.csv")
    assert status.to_dict(orient="records") == [
        {
            "event_id": "status-event",
            "OL_status": "observed-present",
            "OF_status": "observed-absent",
            "TL_status": "unobservable",
            "TF_status": "unobservable",
        }
    ]
    audit = json.loads((output_dir / "condition_features_audit.json").read_text())
    assert audit["role_observation_status_counts"]["TF"] == {"unobservable": 1}
    assert audit["role_observation_status_semantics"]["basis"] == "input_role_status_at_T1"
    assert audit["role_observation_status_semantics"]["unknown_or_missing"] == "unobservable"


def test_build_condition_features_reads_each_clip_once_and_emits_audit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    track_path = _write_track(tmp_path)
    events = pd.DataFrame([_event("complete", 40), _event("partial", 20)])
    read_calls: list[tuple[Path, object]] = []
    real_read_csv = pd.read_csv

    def recording_read_csv(path: Path, *args: object, **kwargs: object) -> pd.DataFrame:
        read_calls.append((Path(path), kwargs.get("usecols")))
        return real_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(cluster_features.pd, "read_csv", recording_read_csv)

    features, audit = build_condition_features(events, tmp_path)

    assert [call[0] for call in read_calls] == [track_path]
    assert read_calls[0][1] == ["id", "frame", "lonAcceleration"]
    assert features.columns.tolist() == ["event_id", *FEATURE_COLUMNS]
    assert features["event_id"].tolist() == ["complete", "partial"]
    assert features["cv_a_lon_pre1s_median"].tolist() == [24.5, 9.5]
    assert features["OL_present"].tolist() == [1, 1]
    assert audit["selected_event_count"] == 2
    assert audit["duplicate_event_id_count"] == 0
    assert audit["pre_history_status_counts"] == {
        "complete": 1,
        "partial": 1,
        "missing": 0,
    }
    assert audit["non_finite_counts"] == {column: 0 for column in FEATURE_COLUMNS}
    assert audit["role_status_counts"]["TF"] == {"present": 2}


def test_build_condition_features_keeps_missing_group_identities_in_history_audit(
    tmp_path: Path,
) -> None:
    _write_track(tmp_path)
    missing_clip = _event("missing-clip", 40)
    missing_clip["clip_id"] = None
    missing_cv = _event("missing-cv", 40)
    missing_cv["cv_track_id"] = None

    features, audit = build_condition_features(
        pd.DataFrame([missing_clip, missing_cv]),
        tmp_path,
    )

    assert features["event_id"].tolist() == ["missing-clip", "missing-cv"]
    assert features["cv_a_lon_pre1s_median"].isna().all()
    assert audit["pre_history_status_counts"] == {
        "complete": 0,
        "partial": 0,
        "missing": 2,
    }
    assert sum(audit["pre_history_status_counts"].values()) == audit["selected_event_count"]
