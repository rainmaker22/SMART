#!/usr/bin/env python3
"""Build leakage-safe pre-``T1`` features for site7 cut-in clustering."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


BASE_FEATURES = (
    "cv_speed_T1", "tf_speed_T1", "cv_a_lon_pre1s_median",
    "local_density_100m_T1",
)
ROLE_FEATURES = tuple(
    f"{role}_{suffix}"
    for role in ("OL", "OF", "TL", "TF")
    for suffix in ("present", "clearance_T1", "closing_speed_T1", "inv_ttc_T1")
)
FEATURE_COLUMNS: tuple[str, ...] = BASE_FEATURES + ROLE_FEATURES

ROLES = ("OL", "OF", "TL", "TF")
FEATURE_MATRIX_FILENAME = "feature_matrix_raw.csv"
OBSERVATION_STATUS_FILENAME = "feature_observation_status.csv"
OBSERVATION_STATUS_COLUMNS = ("event_id", *(f"{role}_status" for role in ROLES))
ROLE_OBSERVATION_STATUS_MAP = {
    "present": "observed-present",
    "observed-present": "observed-present",
    "observed-absent": "observed-absent",
    "unobservable": "unobservable",
}
ROLE_OBSERVATION_STATUS_SEMANTICS = {
    "basis": "input_role_status_at_T1",
    **ROLE_OBSERVATION_STATUS_MAP,
    "unknown_or_missing": "unobservable",
}
TRACK_COLUMNS = ["id", "frame", "lonAcceleration"]
SELECTION_COLUMNS = ("event_id", "membership_status", "qc_status")
EVENT_IDENTITY_COLUMNS = ("clip_id", "cv_track_id", "T1_30hz")
EVENT_VALUE_COLUMNS = (
    "cv_speed_T1",
    "tf_speed_T1",
    "local_density_100m_T1",
    *(
        f"{role}_{suffix}"
        for role in ROLES
        for suffix in (
            "status",
            "clearance_T1",
            "closing_speed_T1",
            "inv_ttc_T1",
        )
    ),
)


def _require_columns(frame: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing {label} columns: {missing}")


def select_cluster_events(events: pd.DataFrame) -> pd.DataFrame:
    """Select extractor/QC pass events without consulting downstream labels."""
    _require_columns(events, SELECTION_COLUMNS, "event")
    if events["event_id"].isna().any():
        raise ValueError("event_id must be non-null")
    duplicate_mask = events["event_id"].duplicated(keep=False)
    if duplicate_mask.any():
        duplicate_ids = events.loc[duplicate_mask, "event_id"].astype(str).unique().tolist()
        raise ValueError(f"Duplicate event_id values: {duplicate_ids[:5]}")
    selected = events["membership_status"].eq("pass") & events["qc_status"].eq("pass")
    return events.loc[selected].copy()


def pre_t1_acceleration(
    track: pd.DataFrame,
    t1: int,
    fps: float = 30.0,
    window_s: float = 1.0,
) -> dict[str, object]:
    """Summarize pre-``t1`` acceleration after median aggregation per frame."""
    _require_columns(track, ("frame", "lonAcceleration"), "track")
    if not math.isfinite(float(fps)) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    if not math.isfinite(float(window_s)) or window_s <= 0:
        raise ValueError("window_s must be finite and positive")
    t1_value = float(t1)
    if not math.isfinite(t1_value) or not t1_value.is_integer():
        raise ValueError("t1 must be a finite integer frame")
    t1_frame = int(t1_value)
    expected_samples = int(round(float(fps) * float(window_s)))
    if expected_samples < 1:
        raise ValueError("fps * window_s must cover at least one frame")

    frames = pd.to_numeric(track["frame"], errors="coerce")
    accelerations = pd.to_numeric(track["lonAcceleration"], errors="coerce")
    in_window = frames.ge(t1_frame - expected_samples) & frames.lt(t1_frame)
    window_frames = frames.loc[in_window]
    finite_rows = pd.DataFrame(
        {
            "frame": frames.loc[in_window],
            "lonAcceleration": accelerations.loc[in_window],
        }
    ).loc[lambda rows: np.isfinite(rows["frame"]) & np.isfinite(rows["lonAcceleration"])]
    per_frame_acceleration = finite_rows.groupby("frame", sort=True)[
        "lonAcceleration"
    ].median()
    finite_samples = int(len(per_frame_acceleration))
    duplicate_rows = int(len(finite_rows) - finite_samples)
    partial_threshold = int(math.ceil(expected_samples / 2.0))

    if finite_samples >= expected_samples:
        status = "complete"
    elif finite_samples >= partial_threshold:
        status = "partial"
    else:
        status = "missing"
    median = (
        float(per_frame_acceleration.median())
        if status != "missing"
        else float("nan")
    )
    last_frame: object = None
    finite_window_frames = window_frames.loc[np.isfinite(window_frames)]
    if not finite_window_frames.empty:
        frame_value = float(finite_window_frames.max())
        last_frame = int(frame_value) if frame_value.is_integer() else frame_value

    return {
        "cv_a_lon_pre1s_median": median,
        "pre_history_status": status,
        "pre_history_finite_samples": finite_samples,
        "pre_history_duplicate_rows": duplicate_rows,
        "pre_history_last_frame": last_frame,
    }


def _std_track_path(tracks_root: Path, clip_id: object) -> Path:
    clip = str(clip_id)
    return tracks_root / clip / "Tracksfiles" / f"{clip}_STD_TRK.csv"


def _missing_history_summary(reason: str) -> dict[str, object]:
    return {
        "cv_a_lon_pre1s_median": float("nan"),
        "pre_history_status": "missing",
        "pre_history_finite_samples": 0,
        "pre_history_duplicate_rows": 0,
        "pre_history_last_frame": None,
        "pre_history_reason": reason,
    }


def _history_counts(enriched: pd.DataFrame) -> dict[str, int]:
    counts = enriched["pre_history_status"].value_counts().to_dict()
    return {
        status: int(counts.get(status, 0))
        for status in ("complete", "partial", "missing")
    }


def _history_reason_counts(enriched: pd.DataFrame) -> dict[str, int]:
    counts = enriched["pre_history_reason"].value_counts().to_dict()
    return {str(reason): int(count) for reason, count in counts.items()}


def _role_status_counts(selected: pd.DataFrame) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for role in ROLES:
        counts = (
            selected[f"{role}_status"]
            .fillna("<missing>")
            .astype(str)
            .value_counts(sort=False)
        )
        result[role] = {str(status): int(count) for status, count in counts.items()}
    return result


def _normalize_observation_status(value: object) -> str:
    if pd.isna(value):
        return "unobservable"
    status = str(value).strip()
    return ROLE_OBSERVATION_STATUS_MAP.get(status, "unobservable")


def _build_observation_status(selected: pd.DataFrame) -> pd.DataFrame:
    _require_columns(selected, tuple(f"{role}_status" for role in ROLES), "role status")
    result = pd.DataFrame({"event_id": selected["event_id"].to_numpy(copy=True)})
    for role in ROLES:
        result[f"{role}_status"] = selected[f"{role}_status"].map(
            _normalize_observation_status
        ).to_numpy()
    return result.loc[:, list(OBSERVATION_STATUS_COLUMNS)]


def _observation_status_counts(
    observation_status: pd.DataFrame,
) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for role in ROLES:
        counts = observation_status[f"{role}_status"].value_counts(sort=False)
        result[role] = {str(status): int(count) for status, count in counts.items()}
    return result


def _non_finite_counts(features: pd.DataFrame) -> dict[str, int]:
    return {
        column: int(
            (~np.isfinite(pd.to_numeric(features[column], errors="coerce").to_numpy(dtype=float)))
            .sum()
        )
        for column in FEATURE_COLUMNS
    }


def build_condition_features(
    events: pd.DataFrame,
    tracks_root: Path,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Build the raw 20-column clustering matrix and its extraction audit."""
    selected = select_cluster_events(events).reset_index(drop=True)
    _require_columns(
        selected,
        (*EVENT_IDENTITY_COLUMNS, *EVENT_VALUE_COLUMNS),
        "selected event",
    )
    selected["_event_order"] = np.arange(len(selected), dtype=np.int64)
    selected["_clip_key"] = selected["clip_id"].astype("string").str.strip()
    selected.loc[selected["_clip_key"].eq(""), "_clip_key"] = pd.NA
    selected["_cv_key"] = pd.to_numeric(selected["cv_track_id"], errors="coerce")
    acceleration_records: list[dict[str, object]] = []

    missing_clip = selected["_clip_key"].isna()
    missing_cv = ~np.isfinite(selected["_cv_key"])
    missing_identity = missing_clip | missing_cv
    for _, event in selected.loc[missing_identity].iterrows():
        reasons = []
        if pd.isna(event["_clip_key"]):
            reasons.append("missing_clip_id")
        if not np.isfinite(event["_cv_key"]):
            reasons.append("missing_cv_track_id")
        acceleration_records.append(
            {
                "event_id": event["event_id"],
                **_missing_history_summary("|".join(reasons)),
            }
        )

    valid_events = selected.loc[~missing_identity]
    for clip_id, clip_events in valid_events.groupby("_clip_key", sort=False):
        track_path = _std_track_path(Path(tracks_root), clip_id)
        tracks = pd.read_csv(track_path, usecols=TRACK_COLUMNS)
        _require_columns(tracks, TRACK_COLUMNS, "STD_TRK")
        tracks = tracks.copy()
        tracks["_cv_key"] = pd.to_numeric(tracks["id"], errors="coerce")

        for cv_key, cv_events in clip_events.groupby("_cv_key", sort=False):
            cv_track = tracks.loc[
                tracks["_cv_key"].eq(cv_key), ["frame", "lonAcceleration"]
            ]
            for event in cv_events.itertuples(index=False):
                summary = pre_t1_acceleration(cv_track, t1=getattr(event, "T1_30hz"))
                summary["pre_history_reason"] = (
                    "insufficient_finite_frames"
                    if summary["pre_history_status"] == "missing"
                    else "available"
                )
                acceleration_records.append(
                    {"event_id": getattr(event, "event_id"), **summary}
                )

    acceleration_columns = [
        "event_id",
        "cv_a_lon_pre1s_median",
        "pre_history_status",
        "pre_history_finite_samples",
        "pre_history_duplicate_rows",
        "pre_history_last_frame",
        "pre_history_reason",
    ]
    accelerations = pd.DataFrame(acceleration_records, columns=acceleration_columns)
    enriched = selected.merge(
        accelerations,
        on="event_id",
        how="left",
        validate="one_to_one",
        sort=False,
    ).sort_values("_event_order", kind="stable")
    observation_status = _build_observation_status(enriched)

    features = pd.DataFrame({"event_id": enriched["event_id"].to_numpy(copy=True)})
    for column in ("cv_speed_T1", "tf_speed_T1", "local_density_100m_T1"):
        features[column] = pd.to_numeric(enriched[column], errors="coerce").to_numpy()
    features["cv_a_lon_pre1s_median"] = pd.to_numeric(
        enriched["cv_a_lon_pre1s_median"], errors="coerce"
    ).to_numpy()
    for role in ROLES:
        present = observation_status[f"{role}_status"].eq("observed-present")
        features[f"{role}_present"] = present.astype(np.int8).to_numpy()
        for suffix in ("clearance_T1", "closing_speed_T1", "inv_ttc_T1"):
            source = f"{role}_{suffix}"
            features[source] = pd.to_numeric(enriched[source], errors="coerce").to_numpy()
    features = features.loc[:, ["event_id", *FEATURE_COLUMNS]]

    audit: dict[str, object] = {
        "selected_event_count": int(len(selected)),
        "duplicate_event_id_count": int(selected["event_id"].duplicated().sum()),
        "pre_history_status_counts": _history_counts(enriched),
        "pre_history_reason_counts": _history_reason_counts(enriched),
        "pre_history_duplicate_row_count": int(
            enriched["pre_history_duplicate_rows"].fillna(0).sum()
        ),
        "pre_history_duplicate_frame_policy": (
            "median_within_frame_then_median_across_frames"
        ),
        "non_finite_counts": _non_finite_counts(features),
        "role_status_counts": _role_status_counts(selected),
        "role_observation_status_counts": _observation_status_counts(
            observation_status
        ),
        "role_observation_status_semantics": ROLE_OBSERVATION_STATUS_SEMANTICS,
        "feature_count": len(FEATURE_COLUMNS),
    }
    return features, audit


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build leakage-safe raw features for site7 cut-in condition clustering "
            f"and write {FEATURE_MATRIX_FILENAME} plus "
            f"{OBSERVATION_STATUS_FILENAME}."
        )
    )
    parser.add_argument("--events-csv", type=Path, required=True)
    parser.add_argument("--tracks-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.limit is not None and args.limit < 0:
        raise ValueError("--limit must be non-negative")
    events = pd.read_csv(args.events_csv, low_memory=False)
    selected = select_cluster_events(events)
    if args.limit is not None:
        selected = selected.head(args.limit).copy()
    features, audit = build_condition_features(selected, args.tracks_root)
    observation_status = _build_observation_status(selected)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    features_path = args.output_dir / FEATURE_MATRIX_FILENAME
    observation_status_path = args.output_dir / OBSERVATION_STATUS_FILENAME
    audit_path = args.output_dir / "condition_features_audit.json"
    features.to_csv(features_path, index=False)
    observation_status.to_csv(observation_status_path, index=False)
    audit_path.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "features": str(features_path),
                "observation_status": str(observation_status_path),
                "audit": str(audit_path),
                "rows": len(features),
                "feature_count": len(FEATURE_COLUMNS),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
