#!/usr/bin/env python3
"""Auditable profiles and static reporting for site7 condition clusters."""

from __future__ import annotations

import argparse
import html
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from tools.dji_adapter.site7_cutin_cluster_features import (
    FEATURE_COLUMNS,
    OBSERVATION_STATUS_COLUMNS,
    ROLE_OBSERVATION_STATUS_MAP,
    ROLE_OBSERVATION_STATUS_SEMANTICS,
    ROLES,
)
from tools.dji_adapter.site7_cutin_cluster_preprocess import (
    ROLE_STATUSES,
    fit_condition_preprocessor,
    load_preprocessor,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


OUTCOME_COLUMNS: tuple[str, ...] = (
    "d_Tcross",
    "d_T5",
    "t_cutin_s",
    "phase1_s",
    "phase2_s",
    "cv_p1_a_lon_min",
    "cv_p1_a_lon_max",
    "cv_p1_a_lon_mean",
    "cv_p1_a_lon_rms",
    "cv_p1_a_lat_abs_peak",
    "cv_p1_jerk_lon_rms",
    "cv_p1_jerk_lat_rms",
    "cv_p2_a_lon_min",
    "cv_p2_a_lon_max",
    "cv_p2_a_lon_mean",
    "cv_p2_a_lon_rms",
    "cv_p2_a_lat_abs_peak",
    "cv_p2_jerk_lon_rms",
    "cv_p2_jerk_lat_rms",
    "tf_response_latency_s",
    "tf_a_lon_min",
    "tf_jerk_lon_rms",
    "tf_speed_loss",
    "rear_min_clearance",
    "rear_min_thw",
    "rear_min_ttc",
    "rear_max_inv_ttc",
    "rear_max_drac",
    "rear_tet_ttc3_s",
    "rear_tit_inv_ttc_excess",
)


PROFILE_COLUMNS: tuple[str, ...] = (
    "cluster",
    "feature",
    "n",
    "finite_n",
    "median",
    "q25",
    "q75",
    "iqr",
    "population_median",
    "population_iqr",
    "robust_standardized_difference",
)
OUTCOME_PROFILE_COLUMNS: tuple[str, ...] = (
    "cluster",
    "outcome",
    "n",
    "finite_n",
    "median",
    "q25",
    "q75",
    "iqr",
)
BIAS_COLUMNS: tuple[str, ...] = (
    "scope",
    "dimension",
    "cluster",
    "category",
    "n",
    "cluster_total",
    "share",
)
PLOT_OUTCOME_COLUMNS: tuple[str, ...] = (
    "d_Tcross",
    "d_T5",
    "t_cutin_s",
    "cv_p1_a_lon_mean",
    "cv_p1_a_lat_abs_peak",
    "tf_response_latency_s",
    "tf_a_lon_min",
    "rear_min_ttc",
    "rear_max_drac",
)
TRANSFORM_STEPS: tuple[str, ...] = (
    "validate units, finite values, role status, and relation consistency",
    "log1p(max(clearance, 0)) for role clearance features",
    "P1-P99 clipping for non-invTTC continuous features and P99 clipping for invTTC",
    "median/IQR robust scaling using the fitted events only",
    "scaled-space zero imputation for absent or unobservable role relations",
    "six frozen semantic-group weights with 1/sqrt(group size) per feature",
)
REQUIRED_REPORT_FILES: tuple[str, ...] = (
    "feature_matrix_raw.csv",
    "feature_observation_status.csv",
    "condition_features_audit.json",
    "preprocessor.json",
    "hdbscan_grid.csv",
    "bootstrap_stability.csv",
    "baselines.csv",
    "assignments.csv",
    "condition_profiles.csv",
    "outcome_profiles.csv",
    "bias_crosstabs.csv",
    "summary.json",
    "index.html",
)
REQUIRED_PLOT_FILES: tuple[str, ...] = (
    "pca_diagnostic.png",
    "cluster_sizes.png",
    "membership_probability.png",
    "condition_profile_heatmap.png",
    "outcome_distributions.png",
)
FROZEN_HDBSCAN_GRID: tuple[tuple[int, int], ...] = tuple(
    (min_cluster_size, min_samples)
    for min_cluster_size in (50, 100, 200, 400)
    for min_samples in (10, 20, 50)
)
BASELINE_COLUMNS: tuple[str, ...] = (
    "algorithm",
    "k",
    "assignment_key",
    "probability_key",
    "posterior_key",
    "seed",
    "n_events",
    "n_clusters",
    "bic",
    "inertia",
    "silhouette",
    "cluster_sizes",
    "fit_status",
    "error_message",
    "selection_basis",
    "is_selected",
    "can_replace_hdbscan",
)


def audit_feature_names(feature_columns: Sequence[str]) -> dict[str, object]:
    """Reject any clustering input outside the frozen pre-``T1`` contract."""
    if isinstance(feature_columns, (str, bytes)):
        raise ValueError("feature columns must be a sequence")
    columns = tuple(feature_columns)
    if any(not isinstance(column, str) or not column for column in columns):
        raise ValueError("feature columns must contain non-empty strings")

    violations: dict[str, list[str]] = {
        "post_t1": [],
        "identifier": [],
        "manual_label": [],
        "location": [],
        "duplicate_derived": [],
        "duplicate_name": [],
        "unexpected": [],
    }
    duplicate_names = sorted(
        {column for column in columns if columns.count(column) > 1}
    )
    violations["duplicate_name"].extend(duplicate_names)
    expected = set(FEATURE_COLUMNS)
    duplicate_derived = {
        "d_T1",
        "closing_T1",
        "THW_T1",
        "TTC_T1",
        "invTTC_T1",
        "DRAC_T1",
        "cv_speed_stratum",
        "tf_speed_stratum",
        "speed_cell",
    }
    location_columns = {
        "prev_lane_id",
        "new_lane_id",
        "prev_lane",
        "new_lane",
        "target_side",
    }
    for column in columns:
        lowered = column.lower()
        if column in OUTCOME_COLUMNS or any(
            token in lowered
            for token in (
                "tcross",
                "t5",
                "phase1",
                "phase2",
                "response_latency",
                "speed_loss",
                "rear_min",
                "rear_max",
                "rear_tet",
                "rear_tit",
            )
        ):
            violations["post_t1"].append(column)
        elif column in duplicate_derived:
            violations["duplicate_derived"].append(column)
        elif (
            column == "event_id"
            or column == "clip_id"
            or column.endswith("_track_id")
            or column.endswith("_vehicle_id")
        ):
            violations["identifier"].append(column)
        elif any(token in lowered for token in ("manual", "note", "audit", "label")):
            violations["manual_label"].append(column)
        elif column in location_columns or lowered in {"x", "y", "position"}:
            violations["location"].append(column)
        elif column not in expected:
            violations["unexpected"].append(column)

    populated = {name: values for name, values in violations.items() if values}
    if populated:
        labels = {
            "post_t1": "post-T1",
            "identifier": "ID",
            "manual_label": "manual-label",
            "location": "location",
            "duplicate_derived": "duplicate-derived",
            "duplicate_name": "duplicate-name",
            "unexpected": "unexpected",
        }
        details = "; ".join(
            f"{labels[name]}={values}" for name, values in populated.items()
        )
        raise ValueError(f"Clustering feature leakage audit failed: {details}")
    if columns != FEATURE_COLUMNS:
        missing = [column for column in FEATURE_COLUMNS if column not in columns]
        raise ValueError(
            "Clustering features must exactly match the frozen 20-column order; "
            f"missing={missing}"
        )
    return {
        "feature_count": len(columns),
        "feature_columns": list(columns),
        "leakage_feature_count": 0,
        "violations": violations,
        "status": "pass",
    }


def _validate_event_join(
    events: pd.DataFrame,
    assignments: pd.DataFrame,
) -> pd.DataFrame:
    for label, frame in (("events", events), ("assignments", assignments)):
        if "event_id" not in frame.columns:
            raise ValueError(f"{label} must contain event_id")
        if frame["event_id"].isna().any():
            raise ValueError(f"{label} event_id must be non-null")
        if frame["event_id"].duplicated().any():
            raise ValueError(f"{label} event_id must be unique")
    if "hdbscan_cluster" not in assignments.columns:
        raise ValueError("assignments must contain hdbscan_cluster")
    event_ids = set(events["event_id"])
    assignment_ids = set(assignments["event_id"])
    if event_ids != assignment_ids:
        raise ValueError(
            "events and assignments must contain exactly the same event_id set"
        )
    return events.merge(
        assignments.loc[:, ["event_id", "hdbscan_cluster"]],
        on="event_id",
        how="inner",
        validate="one_to_one",
        sort=False,
    )


def _numeric_summary(values: pd.Series) -> dict[str, object]:
    numeric = pd.to_numeric(values, errors="coerce").astype(float)
    finite = numeric.loc[np.isfinite(numeric.to_numpy(dtype=float))]
    if finite.empty:
        return {
            "finite_n": 0,
            "median": float("nan"),
            "q25": float("nan"),
            "q75": float("nan"),
            "iqr": float("nan"),
        }
    q25 = float(finite.quantile(0.25))
    q75 = float(finite.quantile(0.75))
    return {
        "finite_n": int(len(finite)),
        "median": float(finite.median()),
        "q25": q25,
        "q75": q75,
        "iqr": q75 - q25,
    }


def build_cluster_profiles(
    events: pd.DataFrame,
    assignments: pd.DataFrame,
    feature_columns: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build tidy condition and frozen-outcome profiles, retaining noise."""
    audit_feature_names(feature_columns)
    missing_features = sorted(set(feature_columns) - set(events.columns))
    if missing_features:
        raise ValueError(f"events missing condition features: {missing_features}")
    merged = _validate_event_join(events, assignments)
    clusters = sorted(
        pd.to_numeric(merged["hdbscan_cluster"], errors="raise")
        .astype(int)
        .unique()
        .tolist()
    )

    population = {
        feature: _numeric_summary(merged[feature]) for feature in feature_columns
    }
    condition_rows: list[dict[str, object]] = []
    for cluster in clusters:
        group = merged.loc[merged["hdbscan_cluster"].eq(cluster)]
        for feature in feature_columns:
            summary = _numeric_summary(group[feature])
            population_iqr = float(population[feature]["iqr"])
            difference = float("nan")
            if np.isfinite(population_iqr) and population_iqr > 0.0:
                difference = (
                    float(summary["median"])
                    - float(population[feature]["median"])
                ) / population_iqr
            elif (
                np.isfinite(float(summary["median"]))
                and float(summary["median"])
                == float(population[feature]["median"])
            ):
                difference = 0.0
            condition_rows.append(
                {
                    "cluster": int(cluster),
                    "feature": feature,
                    "n": int(len(group)),
                    **summary,
                    "population_median": population[feature]["median"],
                    "population_iqr": population[feature]["iqr"],
                    "robust_standardized_difference": difference,
                }
            )

    available_outcomes = [
        outcome for outcome in OUTCOME_COLUMNS if outcome in merged.columns
    ]
    outcome_rows: list[dict[str, object]] = []
    for cluster in clusters:
        group = merged.loc[merged["hdbscan_cluster"].eq(cluster)]
        for outcome in available_outcomes:
            outcome_rows.append(
                {
                    "cluster": int(cluster),
                    "outcome": outcome,
                    "n": int(len(group)),
                    **_numeric_summary(group[outcome]),
                }
            )

    condition_profile = pd.DataFrame(condition_rows, columns=PROFILE_COLUMNS)
    outcome_profile = pd.DataFrame(
        outcome_rows,
        columns=OUTCOME_PROFILE_COLUMNS,
    )
    return condition_profile, outcome_profile


def _category_string(value: object) -> str:
    if pd.isna(value):
        return "<missing>"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    text = str(value).strip()
    return text or "<missing>"


def _crosstab_rows(
    frame: pd.DataFrame,
    *,
    dimension: str,
    category_column: str,
    scope: str,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for cluster, group in frame.groupby("hdbscan_cluster", sort=True):
        categories = group[category_column].map(_category_string)
        counts = categories.value_counts(sort=False)
        cluster_total = int(len(group))
        for category, count in sorted(counts.items(), key=lambda item: item[0]):
            rows.append(
                {
                    "scope": scope,
                    "dimension": dimension,
                    "cluster": int(cluster),
                    "category": category,
                    "n": int(count),
                    "cluster_total": cluster_total,
                    "share": float(count / cluster_total),
                }
            )
    return rows


def build_bias_audits(
    events: pd.DataFrame,
    assignments: pd.DataFrame,
    audit_events: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Cross-audit clusters against collection context and manual note categories."""
    required = {"clip_id", "prev_lane_id", "new_lane_id", "target_side"}
    missing = sorted(required - set(events.columns))
    if missing:
        raise ValueError(f"events missing bias-audit columns: {missing}")
    merged = _validate_event_join(events, assignments)
    merged = merged.copy()
    merged["lane_pair"] = (
        merged["prev_lane_id"].map(_category_string)
        + "|"
        + merged["new_lane_id"].map(_category_string)
    )
    rows: list[dict[str, object]] = []
    for dimension, column in (
        ("clip_id", "clip_id"),
        ("lane_pair", "lane_pair"),
        ("target_side", "target_side"),
    ):
        rows.extend(
            _crosstab_rows(
                merged,
                dimension=dimension,
                category_column=column,
                scope="all_events",
            )
        )

    audited_event_count = 0
    unmatched_audit_event_count = 0
    if audit_events is not None:
        missing_audit_columns = sorted(
            {"event_id", "note_category"} - set(audit_events.columns)
        )
        if missing_audit_columns:
            raise ValueError(
                f"audit events missing required columns: {missing_audit_columns}"
            )
        if audit_events["event_id"].isna().any():
            raise ValueError("audit event_id must be non-null")
        if audit_events["event_id"].duplicated().any():
            raise ValueError("audit event_id must be unique")
        unmatched_audit_event_count = int(
            (~audit_events["event_id"].isin(merged["event_id"])).sum()
        )
        audited = merged.loc[:, ["event_id", "hdbscan_cluster"]].merge(
            audit_events.loc[:, ["event_id", "note_category"]],
            on="event_id",
            how="inner",
            validate="one_to_one",
            sort=False,
        )
        audited_event_count = int(len(audited))
        rows.extend(
            _crosstab_rows(
                audited,
                dimension="audit_note_category",
                category_column="note_category",
                scope="audit_subset",
            )
        )

    crosstabs = pd.DataFrame(rows, columns=BIAS_COLUMNS)
    concentration_warnings: list[dict[str, object]] = []
    warning_rows = crosstabs.loc[
        crosstabs["dimension"].isin(("clip_id", "lane_pair"))
        & crosstabs["share"].gt(0.50)
    ]
    for row in warning_rows.itertuples(index=False):
        concentration_warnings.append(
            {
                "cluster": int(row.cluster),
                "dimension": str(row.dimension),
                "category": str(row.category),
                "n": int(row.n),
                "cluster_total": int(row.cluster_total),
                "share": float(row.share),
                "warning": "category accounts for more than 50% of the cluster",
            }
        )
    bias = {
        "audited_event_count": audited_event_count,
        "unmatched_audit_event_count": unmatched_audit_event_count,
        "concentration_threshold": 0.50,
        "concentration_warnings": concentration_warnings,
        "dimensions": [
            "clip_id",
            "lane_pair",
            "target_side",
            "audit_note_category",
        ],
        "notes_used_for_clustering": False,
    }
    return crosstabs, bias


def _plot_placeholder(axis: plt.Axes, message: str) -> None:
    axis.text(0.5, 0.5, message, ha="center", va="center")
    axis.set_axis_off()


def _plot_pca(
    path: Path,
    scaled_matrix: np.ndarray,
    assignments: pd.DataFrame,
) -> None:
    values = np.asarray(scaled_matrix, dtype=float)
    figure, axis = plt.subplots(figsize=(8, 6), constrained_layout=True)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 2:
        _plot_placeholder(axis, "PCA unavailable")
    else:
        coordinates = PCA(n_components=2, random_state=20260905).fit_transform(values)
        labels = assignments["hdbscan_cluster"].to_numpy(dtype=int)
        for label in sorted(np.unique(labels)):
            mask = labels == label
            name = "noise (-1)" if label == -1 else f"cluster {label}"
            axis.scatter(
                coordinates[mask, 0],
                coordinates[mask, 1],
                s=8 if label != -1 else 10,
                alpha=0.45,
                marker="x" if label == -1 else "o",
                label=name,
            )
        axis.set_xlabel("PCA 1")
        axis.set_ylabel("PCA 2")
        axis.set_title("Pre-T1 condition space (noise retained)")
        axis.legend(loc="best", fontsize=8)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _plot_cluster_sizes(path: Path, assignments: pd.DataFrame) -> None:
    counts = assignments["hdbscan_cluster"].value_counts().sort_index()
    figure, axis = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    axis.bar([str(int(label)) for label in counts.index], counts.to_numpy())
    axis.set_xlabel("HDBSCAN cluster (-1 = noise)")
    axis.set_ylabel("Events")
    axis.set_title("Cluster sizes")
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _plot_membership_probability(path: Path, assignments: pd.DataFrame) -> None:
    figure, axis = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    for cluster, group in assignments.groupby("hdbscan_cluster", sort=True):
        values = pd.to_numeric(
            group["membership_probability"], errors="coerce"
        ).dropna()
        if values.empty:
            continue
        name = "noise (-1)" if int(cluster) == -1 else f"cluster {int(cluster)}"
        axis.hist(values, bins=20, range=(0.0, 1.0), alpha=0.45, label=name)
    axis.set_xlabel("Membership probability")
    axis.set_ylabel("Events")
    axis.set_title("HDBSCAN membership strength")
    if axis.has_data():
        axis.legend(loc="best", fontsize=8)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _plot_condition_heatmap(path: Path, condition: pd.DataFrame) -> None:
    pivot = condition.pivot(
        index="cluster",
        columns="feature",
        values="robust_standardized_difference",
    ).reindex(columns=list(FEATURE_COLUMNS))
    figure, axis = plt.subplots(
        figsize=(max(10, len(FEATURE_COLUMNS) * 0.55), max(3, len(pivot) * 0.6)),
        constrained_layout=True,
    )
    if pivot.empty:
        _plot_placeholder(axis, "Condition profile unavailable")
    else:
        values = pivot.to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        limit = max(1.0, float(np.max(np.abs(finite)))) if finite.size else 1.0
        image = axis.imshow(
            values,
            aspect="auto",
            cmap="coolwarm",
            vmin=-limit,
            vmax=limit,
        )
        axis.set_xticks(np.arange(len(pivot.columns)))
        axis.set_xticklabels(pivot.columns, rotation=75, ha="right", fontsize=8)
        axis.set_yticks(np.arange(len(pivot.index)))
        axis.set_yticklabels([str(int(value)) for value in pivot.index])
        axis.set_xlabel("Frozen pre-T1 feature")
        axis.set_ylabel("Cluster (-1 = noise)")
        axis.set_title("Robust standardized condition differences")
        figure.colorbar(image, ax=axis, label="(cluster median - overall median) / overall IQR")
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _plot_outcome_distributions(
    path: Path,
    profile_events: pd.DataFrame,
) -> None:
    available = [
        column for column in PLOT_OUTCOME_COLUMNS if column in profile_events.columns
    ]
    figure, axes = plt.subplots(3, 3, figsize=(15, 12), constrained_layout=True)
    axes_flat = axes.ravel()
    clusters = sorted(profile_events["hdbscan_cluster"].unique().tolist())
    for axis, column in zip(axes_flat, available):
        series_by_cluster: list[np.ndarray] = []
        labels: list[str] = []
        for cluster in clusters:
            numeric = pd.to_numeric(
                profile_events.loc[
                    profile_events["hdbscan_cluster"].eq(cluster), column
                ],
                errors="coerce",
            ).to_numpy(dtype=float)
            finite = numeric[np.isfinite(numeric)]
            if finite.size:
                series_by_cluster.append(finite)
                labels.append(str(int(cluster)))
        if series_by_cluster:
            axis.boxplot(series_by_cluster, tick_labels=labels, showfliers=False)
            axis.set_xlabel("Cluster (-1 = noise)")
            axis.set_ylabel(column)
        else:
            _plot_placeholder(axis, f"{column}: no finite values")
        axis.set_title(column)
    for axis in axes_flat[len(available):]:
        _plot_placeholder(axis, "Outcome unavailable")
    figure.suptitle("Post-clustering outcome distributions (not clustering inputs)")
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _json_compatible(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if pd.isna(value):
        return None
    return value


def _metrics_records(frame: pd.DataFrame) -> list[dict[str, object]]:
    return _json_compatible(frame.to_dict(orient="records"))


def _profile_events(
    events: pd.DataFrame,
    raw_features: pd.DataFrame,
    assignments: pd.DataFrame,
) -> pd.DataFrame:
    _validate_event_join(events, assignments)
    if raw_features["event_id"].isna().any() or raw_features["event_id"].duplicated().any():
        raise ValueError("raw features event_id must be non-null and unique")
    if set(raw_features["event_id"]) != set(events["event_id"]):
        raise ValueError("raw features and events must contain the same event_id set")
    base = events.drop(
        columns=[column for column in FEATURE_COLUMNS if column in events.columns]
    )
    profile = base.merge(
        raw_features.loc[:, ["event_id", *FEATURE_COLUMNS]],
        on="event_id",
        how="inner",
        validate="one_to_one",
        sort=False,
    )
    return profile.merge(
        assignments.loc[:, ["event_id", "hdbscan_cluster"]],
        on="event_id",
        how="inner",
        validate="one_to_one",
        sort=False,
    )


def _write_html(
    path: Path,
    summary: Mapping[str, object],
    hdbscan_metrics: pd.DataFrame,
    baselines: pd.DataFrame,
) -> None:
    warnings_rows = summary["bias_audit"]["concentration_warnings"]
    warnings_html = (
        "<p>None.</p>"
        if not warnings_rows
        else "<ul>"
        + "".join(
            "<li>cluster {cluster}: {dimension}={category}, share={share:.3f}</li>".format(
                **warning
            )
            for warning in warnings_rows
        )
        + "</ul>"
    )
    plots = "".join(
        f'<figure><img src="assets/{html.escape(filename)}" alt="{html.escape(filename)}"></figure>'
        for filename in REQUIRED_PLOT_FILES
    )
    features = "".join(
        f"<li><code>{html.escape(column)}</code></li>"
        for column in summary["feature_columns"]
    )
    transforms = "".join(
        f"<li>{html.escape(step)}</li>" for step in summary["transforms"]
    )
    selected = summary["selected_hdbscan"]
    selected_text = (
        "No stable discrete HDBSCAN solution selected."
        if selected is None
        else html.escape(json.dumps(selected, ensure_ascii=False, sort_keys=True))
    )
    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Site7 cut-in condition clustering Pilot</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 1200px; padding: 0 1rem; color: #17202a; }}
.warning {{ border-left: 4px solid #b03a2e; background: #fdf2f2; padding: .8rem; }}
.status {{ background: #eef5ff; padding: .8rem; }}
figure {{ margin: 1.5rem 0; }} img {{ width: 100%; height: auto; border: 1px solid #d5d8dc; }}
table {{ border-collapse: collapse; width: 100%; overflow-wrap: anywhere; font-size: .8rem; }}
th, td {{ border: 1px solid #ccd1d1; padding: .35rem; text-align: left; }}
code {{ background: #f4f6f7; padding: .1rem .25rem; }}
</style>
</head>
<body>
<h1>Site7 cut-in condition clustering Pilot</h1>
<p class="status"><strong>Run mode:</strong> {html.escape(str(summary['run_mode']))};
<strong>selection status:</strong> {html.escape(str(summary['selection_status']))};
<strong>non-inferential:</strong> {str(summary['non_inferential']).lower()}.</p>
<p>This analysis clusters only the frozen 20-dimensional T1/pre-T1 condition vector. Outcome and audit-note fields are used only after assignment.</p>
<h2>Primary result</h2><p>{selected_text}</p>
<p><strong>Events:</strong> {summary['event_count']}; <strong>noise:</strong> {summary['noise_count']}.</p>
<h2>Frozen feature contract</h2><ol>{features}</ol>
<h2>Transforms</h2><ol>{transforms}</ol>
<h2>Bias warnings</h2><div class="warning">{warnings_html}</div>
<h2>Diagnostics</h2>{plots}
<h2>HDBSCAN grid (all configurations retained)</h2>{hdbscan_metrics.to_html(index=False, border=0)}
<h2>GMM and K-Means validation baselines</h2>{baselines.to_html(index=False, border=0)}
</body>
</html>
"""
    path.write_text(document, encoding="utf-8")


def write_cluster_report(
    output_dir: Path,
    *,
    events: pd.DataFrame,
    raw_features: pd.DataFrame,
    scaled_matrix: np.ndarray,
    assignments: pd.DataFrame,
    hdbscan_metrics: pd.DataFrame,
    baselines: pd.DataFrame,
    preprocessor: Mapping[str, object],
    audit_events: pd.DataFrame | None = None,
    run_mode: str = "full",
) -> dict[str, object]:
    """Write profiles, local plots, summary JSON, and dependency-free HTML."""
    if run_mode not in {"smoke", "full"}:
        raise ValueError("run_mode must be smoke or full")
    leakage = audit_feature_names(tuple(raw_features.columns[1:]))
    if raw_features.columns.tolist() != ["event_id", *FEATURE_COLUMNS]:
        raise ValueError("raw feature columns must be event_id plus frozen features")
    if np.asarray(scaled_matrix).shape != (len(raw_features), len(FEATURE_COLUMNS)):
        raise ValueError("scaled matrix shape must match raw events and 20 features")
    if len(assignments) != len(events):
        raise ValueError("assignments must contain one row per event")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    assets = destination / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    profile_events = _profile_events(events, raw_features, assignments)
    condition, outcome = build_cluster_profiles(
        profile_events.drop(columns=["hdbscan_cluster"]),
        assignments,
        FEATURE_COLUMNS,
    )
    crosstabs, bias = build_bias_audits(events, assignments, audit_events)
    condition.to_csv(destination / "condition_profiles.csv", index=False)
    outcome.to_csv(destination / "outcome_profiles.csv", index=False)
    crosstabs.to_csv(destination / "bias_crosstabs.csv", index=False)

    _plot_pca(assets / "pca_diagnostic.png", scaled_matrix, assignments)
    _plot_cluster_sizes(assets / "cluster_sizes.png", assignments)
    _plot_membership_probability(
        assets / "membership_probability.png", assignments
    )
    _plot_condition_heatmap(assets / "condition_profile_heatmap.png", condition)
    _plot_outcome_distributions(
        assets / "outcome_distributions.png", profile_events
    )

    selected_rows = hdbscan_metrics.loc[hdbscan_metrics["is_selected"].astype(bool)]
    if len(selected_rows) > 1:
        raise ValueError("HDBSCAN metrics contain multiple selected configurations")
    if run_mode == "smoke":
        selection_status = "non_inferential_smoke"
        selected_hdbscan: dict[str, object] | None = None
    elif selected_rows.empty:
        statuses = set(hdbscan_metrics["selection_status"].dropna().astype(str))
        if statuses != {"no_stable_discrete_solution"}:
            raise ValueError("full run lacks a legal HDBSCAN selection status")
        selection_status = "no_stable_discrete_solution"
        selected_hdbscan = None
    else:
        selected_hdbscan = _json_compatible(selected_rows.iloc[0].to_dict())
        selection_status = "selected_stable_solution"
    rejected = hdbscan_metrics.loc[
        ~hdbscan_metrics.index.isin(selected_rows.index)
        if run_mode == "full"
        else np.ones(len(hdbscan_metrics), dtype=bool)
    ]
    missing_outcomes = [
        column for column in OUTCOME_COLUMNS if column not in profile_events.columns
    ]
    assignment_provenance: dict[str, str] | None = None
    provenance_columns = {
        "hdbscan_configuration_id",
        "hdbscan_assignment_role",
    }
    if provenance_columns.issubset(assignments.columns):
        configurations = assignments["hdbscan_configuration_id"].astype(str).unique()
        roles = assignments["hdbscan_assignment_role"].astype(str).unique()
        if len(configurations) != 1 or len(roles) != 1:
            raise ValueError("HDBSCAN assignment provenance must be constant")
        assignment_provenance = {
            "configuration_id": str(configurations[0]),
            "role": str(roles[0]),
        }
    summary: dict[str, object] = {
        "schema_version": 1,
        "run_mode": run_mode,
        "non_inferential": run_mode == "smoke",
        "selection_status": selection_status,
        "event_count": int(len(events)),
        "feature_count": len(FEATURE_COLUMNS),
        "feature_columns": list(FEATURE_COLUMNS),
        "transforms": list(TRANSFORM_STEPS),
        "preprocessor_feature_columns": list(
            preprocessor.get("feature_columns", [])
        ),
        "leakage_audit": leakage,
        "selected_hdbscan": selected_hdbscan,
        "assignment_provenance": assignment_provenance,
        "rejected_hdbscan_configs": _metrics_records(rejected),
        "noise_count": int(assignments["noise"].astype(bool).sum()),
        "available_outcome_columns": [
            column for column in OUTCOME_COLUMNS if column in profile_events.columns
        ],
        "missing_outcome_columns": missing_outcomes,
        "outcome_columns_used_for_clustering": False,
        "bias_audit": bias,
        "baseline_metrics": _metrics_records(baselines),
        "artifacts": {
            "condition_profiles": "condition_profiles.csv",
            "outcome_profiles": "outcome_profiles.csv",
            "bias_crosstabs": "bias_crosstabs.csv",
            "assets": [f"assets/{filename}" for filename in REQUIRED_PLOT_FILES],
        },
    }
    (destination / "summary.json").write_text(
        json.dumps(
            _json_compatible(summary),
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    _write_html(destination / "index.html", summary, hdbscan_metrics, baselines)
    return summary


def _require_report_files(output_dir: Path) -> None:
    missing = [name for name in REQUIRED_REPORT_FILES if not (output_dir / name).is_file()]
    missing.extend(
        f"assets/{name}"
        for name in REQUIRED_PLOT_FILES
        if not (output_dir / "assets" / name).is_file()
    )
    if missing:
        raise ValueError(f"Missing required report artifacts: {missing}")


def _verify_html_resources(output_dir: Path) -> None:
    html_text = (output_dir / "index.html").read_text(encoding="utf-8")
    references = re.findall(r"(?:src|href)=[\"']([^\"']+)[\"']", html_text)
    for reference in references:
        lowered = reference.lower()
        if lowered.startswith(("http://", "https://", "//", "data:")):
            raise ValueError(f"HTML contains external resource: {reference}")
        relative = Path(reference)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"HTML resource is not a safe relative path: {reference}")
        if not (output_dir / relative).is_file():
            raise ValueError(f"HTML references a missing local resource: {reference}")


def _require_columns(
    frame: pd.DataFrame,
    required: Sequence[str],
    artifact: str,
) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{artifact} missing required columns: {missing}")


def _boolean_series(
    frame: pd.DataFrame,
    column: str,
    artifact: str,
) -> pd.Series:
    def normalize(value: object) -> bool | None:
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, (int, np.integer)) and int(value) in {0, 1}:
            return bool(value)
        if isinstance(value, (float, np.floating)) and float(value) in {0.0, 1.0}:
            return bool(value)
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"true", "1"}:
                return True
            if lowered in {"false", "0"}:
                return False
        return None

    normalized = frame[column].map(normalize)
    if normalized.isna().any():
        raise ValueError(f"{artifact} {column} must contain booleans")
    return normalized.astype(bool)


def _integer_series(
    frame: pd.DataFrame,
    column: str,
    artifact: str,
) -> pd.Series:
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
        raise ValueError(f"{artifact} {column} must contain finite integers")
    return pd.Series(values.astype(np.int64), index=frame.index)


def _verify_observation_status(
    raw: pd.DataFrame,
    observation_status: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    if observation_status.columns.tolist() != list(OBSERVATION_STATUS_COLUMNS):
        raise ValueError("feature observation status must contain exactly five columns")
    if (
        len(observation_status) != len(raw)
        or observation_status["event_id"].isna().any()
        or not observation_status["event_id"].is_unique
        or set(observation_status["event_id"]) != set(raw["event_id"])
    ):
        raise ValueError("feature observation status event ID set must match artifacts")
    aligned = raw.loc[:, ["event_id"]].merge(
        observation_status,
        on="event_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )
    role_counts: dict[str, dict[str, int]] = {}
    for role in ROLES:
        status_column = f"{role}_status"
        statuses = aligned[status_column].astype("string")
        invalid = statuses.isna() | ~statuses.isin(ROLE_STATUSES)
        if invalid.any():
            raise ValueError(f"invalid {role} role status in observation sidecar")
        counts = statuses.value_counts()
        role_counts[role] = {
            status: int(counts.get(status, 0)) for status in ROLE_STATUSES
        }
        present_column = f"{role}_present"
        present_values = pd.to_numeric(raw[present_column], errors="coerce")
        expected_present = statuses.eq("observed-present").astype(float)
        if not present_values.eq(expected_present).all():
            raise ValueError(f"{status_column} conflicts with {present_column}")
        for suffix in ("clearance_T1", "closing_speed_T1", "inv_ttc_T1"):
            column = f"{role}_{suffix}"
            values = pd.to_numeric(raw[column], errors="coerce").to_numpy(float)
            finite = pd.Series(np.isfinite(values), index=raw.index)
            if not finite.eq(statuses.eq("observed-present")).all():
                raise ValueError(
                    f"{status_column}=observed-present requires finite {column}; "
                    "absent or unobservable roles require missing relations"
                )
    preprocess_frame = aligned.merge(
        raw,
        on="event_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )
    return preprocess_frame, role_counts


def _compare_preprocessor_values(
    stored: object,
    refit: object,
    path: str,
) -> None:
    if isinstance(stored, Mapping) and isinstance(refit, Mapping):
        if set(stored) != set(refit):
            raise ValueError(f"preprocessor refit differs at {path} keys")
        for key in stored:
            _compare_preprocessor_values(stored[key], refit[key], f"{path}.{key}")
        return
    if isinstance(stored, (list, tuple)) and isinstance(refit, (list, tuple)):
        if len(stored) != len(refit):
            raise ValueError(f"preprocessor refit differs at {path}")
        for index, (stored_item, refit_item) in enumerate(zip(stored, refit)):
            _compare_preprocessor_values(
                stored_item, refit_item, f"{path}[{index}]"
            )
        return
    if (
        isinstance(stored, (int, float, np.integer, np.floating))
        and not isinstance(stored, (bool, np.bool_))
        and isinstance(refit, (int, float, np.integer, np.floating))
        and not isinstance(refit, (bool, np.bool_))
    ):
        if not math.isclose(
            float(stored), float(refit), rel_tol=1e-10, abs_tol=1e-12
        ):
            raise ValueError(f"preprocessor refit differs at {path}")
        return
    if stored != refit:
        raise ValueError(f"preprocessor refit differs at {path}")


def _verify_preprocessor_artifact(
    path: Path,
    preprocess_frame: pd.DataFrame,
    role_counts: Mapping[str, Mapping[str, int]],
    *,
    expected_rows: int,
) -> None:
    state = load_preprocessor(path)
    if state.fit_event_count != expected_rows:
        raise ValueError("preprocessor fit_event_count does not match artifacts")
    if state.feature_columns != FEATURE_COLUMNS:
        raise ValueError("preprocessor feature columns do not match the frozen contract")
    if state.role_status_counts != {
        role: dict(role_counts[role]) for role in ROLES
    }:
        raise ValueError("preprocessor role_status_counts do not match sidecar")
    refit = fit_condition_preprocessor(preprocess_frame)
    _compare_preprocessor_values(state.to_dict(), refit.to_dict(), "state")


def _positive_role_counts(
    role_counts: Mapping[str, Mapping[str, int]],
) -> dict[str, dict[str, int]]:
    return {
        role: {
            status: int(count)
            for status, count in role_counts[role].items()
            if int(count) > 0
        }
        for role in ROLES
    }


def _strict_nonnegative_count(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"feature audit {name} must be a non-negative integer")
    return value


def _verify_feature_audit(
    audit: object,
    raw: pd.DataFrame,
    role_counts: Mapping[str, Mapping[str, int]],
    *,
    expected_rows: int,
) -> None:
    if not isinstance(audit, Mapping):
        raise ValueError("feature audit must be a JSON object")
    required = {
        "selected_event_count",
        "duplicate_event_id_count",
        "pre_history_status_counts",
        "pre_history_reason_counts",
        "pre_history_duplicate_row_count",
        "pre_history_duplicate_frame_policy",
        "non_finite_counts",
        "role_status_counts",
        "role_observation_status_counts",
        "role_observation_status_semantics",
        "feature_count",
    }
    missing = sorted(required - set(audit))
    if missing:
        raise ValueError(f"feature audit missing required fields: {missing}")
    if _strict_nonnegative_count(
        audit["selected_event_count"], "selected_event_count"
    ) != expected_rows:
        raise ValueError("feature audit selected_event_count does not match artifacts")
    if _strict_nonnegative_count(
        audit["duplicate_event_id_count"], "duplicate_event_id_count"
    ) != 0:
        raise ValueError("feature audit duplicate_event_id_count must be zero")
    if _strict_nonnegative_count(audit["feature_count"], "feature_count") != len(
        FEATURE_COLUMNS
    ):
        raise ValueError("feature audit feature_count does not match frozen features")

    expected_non_finite = {
        column: int(
            (~np.isfinite(pd.to_numeric(raw[column], errors="coerce").to_numpy(float))).sum()
        )
        for column in FEATURE_COLUMNS
    }
    if audit["non_finite_counts"] != expected_non_finite:
        raise ValueError("feature audit non_finite_counts do not match raw features")
    positive_counts = _positive_role_counts(role_counts)
    if audit["role_observation_status_counts"] != positive_counts:
        raise ValueError(
            "feature audit role_observation_status_counts do not match sidecar"
        )
    if audit["role_observation_status_semantics"] != ROLE_OBSERVATION_STATUS_SEMANTICS:
        raise ValueError("feature audit role observation semantics are invalid")

    raw_role_counts = audit["role_status_counts"]
    if not isinstance(raw_role_counts, Mapping) or set(raw_role_counts) != set(ROLES):
        raise ValueError("feature audit role_status_counts are invalid")
    normalized_counts: dict[str, dict[str, int]] = {}
    for role in ROLES:
        counts = raw_role_counts[role]
        if not isinstance(counts, Mapping):
            raise ValueError("feature audit role_status_counts are invalid")
        normalized = {status: 0 for status in ROLE_STATUSES}
        for status, value in counts.items():
            count = _strict_nonnegative_count(value, f"role_status_counts.{role}")
            normalized_status = (
                "unobservable"
                if status == "<missing>"
                else ROLE_OBSERVATION_STATUS_MAP.get(str(status))
            )
            if normalized_status is None:
                raise ValueError("feature audit role_status_counts are invalid")
            normalized[normalized_status] += count
        normalized_counts[role] = normalized
    if normalized_counts != {role: dict(role_counts[role]) for role in ROLES}:
        raise ValueError("feature audit role_status_counts do not match sidecar")

    history = audit["pre_history_status_counts"]
    if not isinstance(history, Mapping) or set(history) != {
        "complete",
        "partial",
        "missing",
    }:
        raise ValueError("feature audit pre_history_status_counts are invalid")
    history_counts = {
        status: _strict_nonnegative_count(
            history[status], f"pre_history_status_counts.{status}"
        )
        for status in ("complete", "partial", "missing")
    }
    if sum(history_counts.values()) != expected_rows:
        raise ValueError("feature audit pre_history status counts do not sum to events")
    if history_counts["missing"] != expected_non_finite["cv_a_lon_pre1s_median"]:
        raise ValueError("feature audit missing history count does not match raw features")
    reasons = audit["pre_history_reason_counts"]
    if (
        not isinstance(reasons, Mapping)
        or sum(
            _strict_nonnegative_count(value, "pre_history_reason_counts")
            for value in reasons.values()
        )
        != expected_rows
    ):
        raise ValueError("feature audit pre_history reason counts do not sum to events")
    _strict_nonnegative_count(
        audit["pre_history_duplicate_row_count"],
        "pre_history_duplicate_row_count",
    )
    if audit["pre_history_duplicate_frame_policy"] != (
        "median_within_frame_then_median_across_frames"
    ):
        raise ValueError("feature audit duplicate-frame policy is invalid")


def _verify_bias_crosstabs(
    crosstabs: pd.DataFrame,
    assignments: pd.DataFrame,
    summary: Mapping[str, object],
) -> None:
    if crosstabs.columns.tolist() != list(BIAS_COLUMNS) or crosstabs.empty:
        raise ValueError("bias crosstabs schema is invalid or empty")
    allowed_pairs = {
        ("all_events", "clip_id"),
        ("all_events", "lane_pair"),
        ("all_events", "target_side"),
        ("audit_subset", "audit_note_category"),
    }
    pairs = set(zip(crosstabs["scope"].astype(str), crosstabs["dimension"].astype(str)))
    if not pairs.issubset(allowed_pairs):
        raise ValueError("bias crosstabs contain an invalid scope/dimension")
    clusters = _integer_series(crosstabs, "cluster", "bias crosstabs")
    assignment_clusters = _integer_series(
        assignments, "hdbscan_cluster", "assignments"
    )
    assignment_counts = assignment_clusters.value_counts().to_dict()
    if not set(clusters).issubset(set(assignment_counts)):
        raise ValueError("bias crosstabs contain an unknown cluster")
    n = _integer_series(crosstabs, "n", "bias crosstabs")
    totals = _integer_series(crosstabs, "cluster_total", "bias crosstabs")
    shares = pd.to_numeric(crosstabs["share"], errors="coerce").to_numpy(float)
    if (
        n.le(0).any()
        or totals.le(0).any()
        or not np.isfinite(shares).all()
        or not np.allclose(shares, n.to_numpy(float) / totals.to_numpy(float), atol=1e-12)
    ):
        raise ValueError("bias crosstabs share/count/total values are inconsistent")
    checked = crosstabs.assign(_cluster=clusters, _n=n, _total=totals)
    for (scope, dimension, cluster), group in checked.groupby(
        ["scope", "dimension", "_cluster"], sort=False
    ):
        if group["_total"].nunique() != 1 or int(group["_n"].sum()) != int(
            group["_total"].iloc[0]
        ):
            raise ValueError("bias crosstabs group totals are inconsistent")
        total = int(group["_total"].iloc[0])
        if scope == "all_events" and total != int(assignment_counts[cluster]):
            raise ValueError("bias all_events total does not match assignments")
        if scope == "audit_subset" and total > int(assignment_counts[cluster]):
            raise ValueError("bias audit_subset total exceeds assignment cluster size")
    all_events = checked.loc[checked["scope"].eq("all_events")]
    required_all_groups = {
        (dimension, cluster)
        for dimension in ("clip_id", "lane_pair", "target_side")
        for cluster in assignment_counts
    }
    if set(zip(all_events["dimension"], all_events["_cluster"])) != required_all_groups:
        raise ValueError("bias all_events crosstabs are truncated")

    bias_summary = summary.get("bias_audit")
    if not isinstance(bias_summary, Mapping):
        raise ValueError("summary bias audit is missing")
    if bias_summary.get("dimensions") != [
        "clip_id",
        "lane_pair",
        "target_side",
        "audit_note_category",
    ] or bias_summary.get("notes_used_for_clustering") is not False:
        raise ValueError("summary bias audit contract is invalid")
    if not math.isclose(float(bias_summary.get("concentration_threshold", -1)), 0.5):
        raise ValueError("summary bias concentration threshold is invalid")
    audit_rows = checked.loc[checked["scope"].eq("audit_subset")]
    audited_count = int(
        audit_rows.groupby("_cluster")["_total"].first().sum()
    ) if not audit_rows.empty else 0
    if int(bias_summary.get("audited_event_count", -1)) != audited_count:
        raise ValueError("summary bias audited event count does not match crosstabs")
    unmatched = bias_summary.get("unmatched_audit_event_count")
    if type(unmatched) is not int or unmatched < 0:
        raise ValueError("summary bias unmatched audit count is invalid")
    warning_rows = checked.loc[
        checked["scope"].eq("all_events")
        & checked["dimension"].isin(("clip_id", "lane_pair"))
        & checked["share"].gt(0.5)
    ]
    expected_warnings = {
        (
            int(row["_cluster"]),
            str(row["dimension"]),
            str(row["category"]),
            int(row["_n"]),
            int(row["_total"]),
        ): float(row["share"])
        for _, row in warning_rows.iterrows()
    }
    warnings = bias_summary.get("concentration_warnings")
    if not isinstance(warnings, list) or len(warnings) != len(expected_warnings):
        raise ValueError("summary bias concentration warnings do not match crosstabs")
    for warning in warnings:
        if not isinstance(warning, Mapping):
            raise ValueError("summary bias concentration warning is malformed")
        key = (
            int(warning.get("cluster", 0)),
            str(warning.get("dimension")),
            str(warning.get("category")),
            int(warning.get("n", 0)),
            int(warning.get("cluster_total", 0)),
        )
        if key not in expected_warnings or not math.isclose(
            float(warning.get("share", -1)), expected_warnings[key], abs_tol=1e-12
        ):
            raise ValueError("summary bias concentration warnings do not match crosstabs")


def _verify_hdbscan_grid(
    grid: pd.DataFrame,
    *,
    expected_rows: int,
) -> dict[str, pd.Series]:
    required = (
        "grid_order",
        "configuration_id",
        "assignment_key",
        "probability_key",
        "min_cluster_size",
        "min_samples",
        "n_events",
        "n_clusters",
        "n_noise",
        "noise_fraction",
        "coverage",
        "smallest_cluster",
        "largest_cluster",
        "fit_status",
        "eligible",
        "bootstrap_repeats",
        "bootstrap_mean_ari",
        "bootstrap_is_valid",
        "bootstrap_status",
        "stable_eligible",
        "selection_status",
        "is_selected",
    )
    _require_columns(grid, required, "hdbscan grid")
    if len(grid) != len(FROZEN_HDBSCAN_GRID):
        raise ValueError("hdbscan grid must contain exactly 12 frozen configurations")
    order = _integer_series(grid, "grid_order", "hdbscan grid")
    min_cluster_size = _integer_series(
        grid, "min_cluster_size", "hdbscan grid"
    )
    min_samples = _integer_series(grid, "min_samples", "hdbscan grid")
    pairs = list(zip(min_cluster_size.tolist(), min_samples.tolist()))
    if order.tolist() != list(range(len(FROZEN_HDBSCAN_GRID))) or pairs != list(
        FROZEN_HDBSCAN_GRID
    ):
        raise ValueError("hdbscan grid does not match the ordered 12 frozen configurations")
    expected_ids = [f"hdbscan_mcs{mcs}_ms{ms}" for mcs, ms in pairs]
    configuration_ids = grid["configuration_id"].astype(str).tolist()
    if configuration_ids != expected_ids or not grid["configuration_id"].is_unique:
        raise ValueError("hdbscan grid configuration IDs do not match the frozen grid")
    if grid["assignment_key"].astype(str).tolist() != expected_ids:
        raise ValueError("hdbscan grid assignment keys do not match configuration IDs")
    if grid["probability_key"].astype(str).tolist() != [
        f"{configuration_id}__probability" for configuration_id in expected_ids
    ]:
        raise ValueError("hdbscan grid probability keys do not match configuration IDs")

    n_events = _integer_series(grid, "n_events", "hdbscan grid")
    n_clusters = _integer_series(grid, "n_clusters", "hdbscan grid")
    n_noise = _integer_series(grid, "n_noise", "hdbscan grid")
    smallest = _integer_series(grid, "smallest_cluster", "hdbscan grid")
    largest = _integer_series(grid, "largest_cluster", "hdbscan grid")
    if not n_events.eq(expected_rows).all():
        raise ValueError("hdbscan grid event count does not match artifacts")
    if (
        n_clusters.lt(0).any()
        or n_clusters.gt(expected_rows).any()
        or n_noise.lt(0).any()
        or n_noise.gt(expected_rows).any()
        or smallest.lt(0).any()
        or largest.lt(smallest).any()
    ):
        raise ValueError("hdbscan grid contains invalid cluster counts")
    coverage = pd.to_numeric(grid["coverage"], errors="coerce").to_numpy(float)
    noise_fraction = pd.to_numeric(
        grid["noise_fraction"], errors="coerce"
    ).to_numpy(float)
    expected_noise_fraction = n_noise.to_numpy(float) / float(expected_rows)
    if (
        not np.isfinite(coverage).all()
        or not np.isfinite(noise_fraction).all()
        or not np.allclose(coverage, 1.0 - expected_noise_fraction, atol=1e-12)
        or not np.allclose(noise_fraction, expected_noise_fraction, atol=1e-12)
    ):
        raise ValueError("hdbscan grid coverage and noise counts are inconsistent")

    eligible = _boolean_series(grid, "eligible", "hdbscan grid")
    bootstrap_valid = _boolean_series(
        grid, "bootstrap_is_valid", "hdbscan grid"
    )
    stable_eligible = _boolean_series(grid, "stable_eligible", "hdbscan grid")
    selected = _boolean_series(grid, "is_selected", "hdbscan grid")
    expected_eligible = (
        grid["fit_status"].astype(str).eq("ok")
        & n_clusters.between(2, 12, inclusive="both")
        & pd.Series(coverage, index=grid.index).ge(0.70)
        & smallest.ge(50)
    )
    if not eligible.eq(expected_eligible).all():
        raise ValueError("hdbscan grid eligible gate is internally inconsistent")
    bootstrap_status = grid["bootstrap_status"].astype(str)
    allowed_bootstrap_status = {
        "not_evaluated",
        "valid",
        "invalid_refit",
        "invalid_pairwise_overlap",
    }
    if not set(bootstrap_status).issubset(allowed_bootstrap_status):
        raise ValueError("hdbscan grid contains an illegal bootstrap status")
    expected_stable = eligible & bootstrap_valid & bootstrap_status.eq("valid")
    if not stable_eligible.eq(expected_stable).all():
        raise ValueError("hdbscan grid stable eligibility is internally inconsistent")
    not_evaluated = bootstrap_status.eq("not_evaluated")
    bootstrap_repeats = _integer_series(
        grid, "bootstrap_repeats", "hdbscan grid"
    )
    if (
        (not_evaluated & (bootstrap_valid | stable_eligible)).any()
        or (not_evaluated & bootstrap_repeats.ne(0)).any()
        or ((~not_evaluated) & ~eligible).any()
        or ((~not_evaluated) & bootstrap_repeats.ne(5)).any()
    ):
        raise ValueError("hdbscan grid bootstrap state is internally inconsistent")

    statuses = set(grid["selection_status"].astype(str))
    if selected.sum() == 1:
        if statuses != {"selected_stable_solution"}:
            raise ValueError("selected hdbscan grid has inconsistent selection status")
        selected_index = selected[selected].index[0]
        if not stable_eligible.loc[selected_index]:
            raise ValueError("selected hdbscan configuration lacks valid bootstrap")
    elif selected.sum() == 0:
        if statuses != {"no_stable_discrete_solution"} or stable_eligible.any():
            raise ValueError("unselected hdbscan grid has inconsistent selection status")
    else:
        raise ValueError("hdbscan grid must contain at most one selected configuration")
    return {
        "eligible": eligible,
        "bootstrap_valid": bootstrap_valid,
        "stable_eligible": stable_eligible,
        "selected": selected,
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "smallest": smallest,
        "largest": largest,
    }


def _verify_bootstrap_artifact(
    bootstrap: pd.DataFrame,
    grid: pd.DataFrame,
) -> None:
    leading = (
        "configuration_id",
        "min_cluster_size",
        "min_samples",
        "eligible",
        "stable_eligible",
        "selection_status",
        "is_selected",
    )
    grid_bootstrap_columns = [
        column for column in grid.columns if column.startswith("bootstrap_")
    ]
    _require_columns(
        bootstrap,
        (*leading, *grid_bootstrap_columns),
        "bootstrap stability",
    )
    if len(bootstrap) != len(grid) or not bootstrap["configuration_id"].is_unique:
        raise ValueError("bootstrap configuration rows must match hdbscan grid")
    if set(bootstrap["configuration_id"].astype(str)) != set(
        grid["configuration_id"].astype(str)
    ):
        raise ValueError("bootstrap configuration IDs do not match hdbscan grid")
    left = grid.set_index("configuration_id")
    right = bootstrap.set_index("configuration_id").loc[left.index]
    boolean_columns = {"eligible", "stable_eligible", "is_selected"}
    string_columns = {"selection_status", "bootstrap_status"}
    for column in (*leading[1:], *grid_bootstrap_columns):
        if column in boolean_columns:
            left_values = _boolean_series(
                left.reset_index(), column, "hdbscan grid"
            ).to_numpy()
            right_values = _boolean_series(
                right.reset_index(), column, "bootstrap stability"
            ).to_numpy()
            equal = np.array_equal(left_values, right_values)
        elif column in string_columns:
            equal = left[column].fillna("").astype(str).equals(
                right[column].fillna("").astype(str)
            )
        else:
            left_values = pd.to_numeric(left[column], errors="coerce").to_numpy(float)
            right_values = pd.to_numeric(right[column], errors="coerce").to_numpy(float)
            equal = np.allclose(
                left_values,
                right_values,
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
            )
        if not equal:
            raise ValueError(
                f"bootstrap stability {column} does not match hdbscan grid"
            )


def _verify_profiles(
    condition: pd.DataFrame,
    outcome: pd.DataFrame,
    assignments: pd.DataFrame,
) -> None:
    if condition.columns.tolist() != list(PROFILE_COLUMNS):
        raise ValueError("condition profiles schema does not match the contract")
    if outcome.columns.tolist() != list(OUTCOME_PROFILE_COLUMNS):
        raise ValueError("outcome profiles schema does not match the contract")
    assignment_clusters = _integer_series(
        assignments, "hdbscan_cluster", "assignments"
    )
    expected_counts = assignment_clusters.value_counts().sort_index().to_dict()
    expected_clusters = set(expected_counts)
    for profile, value_column, expected_values, label in (
        (condition, "feature", set(FEATURE_COLUMNS), "condition"),
        (outcome, "outcome", set(OUTCOME_COLUMNS), "outcome"),
    ):
        clusters = _integer_series(profile, "cluster", f"{label} profiles")
        if set(clusters) != expected_clusters:
            raise ValueError(f"{label} profile cluster set does not match assignments")
        if profile.duplicated(["cluster", value_column]).any():
            raise ValueError(f"{label} profiles contain duplicate rows")
        grouped_values = profile.assign(_cluster=clusters).groupby("_cluster")
        if any(set(group[value_column].astype(str)) != expected_values for _, group in grouped_values):
            expected_count = len(expected_values)
            descriptor = "20 frozen features" if label == "condition" else "30 frozen outcomes"
            raise ValueError(f"{label} profiles must contain exactly {descriptor} per cluster")
        n_values = _integer_series(profile, "n", f"{label} profiles")
        finite_n = _integer_series(profile, "finite_n", f"{label} profiles")
        expected_n = clusters.map(expected_counts).astype(np.int64)
        if not n_values.eq(expected_n).all():
            raise ValueError(f"{label} profile cluster counts do not match assignments")
        if finite_n.lt(0).any() or finite_n.gt(n_values).any():
            raise ValueError(f"{label} profile finite counts are invalid")


def _summary_value_matches_csv(summary_value: object, csv_value: object) -> bool:
    if summary_value is None:
        return bool(pd.isna(csv_value))
    if isinstance(summary_value, (bool, np.bool_)):
        if isinstance(csv_value, (bool, np.bool_)):
            return bool(summary_value) == bool(csv_value)
        return str(csv_value).strip().lower() == str(bool(summary_value)).lower()
    if isinstance(summary_value, (int, float, np.integer, np.floating)):
        try:
            csv_number = float(csv_value)
        except (TypeError, ValueError):
            return False
        return math.isfinite(csv_number) and math.isclose(
            float(summary_value), csv_number, rel_tol=1e-9, abs_tol=1e-12
        )
    if summary_value == "" and pd.isna(csv_value):
        return True
    return not pd.isna(csv_value) and str(summary_value) == str(csv_value)


def _verify_summary_metric_row(
    summary_row: Mapping[str, object],
    csv_row: pd.Series,
    artifact: str,
) -> None:
    for column, summary_value in summary_row.items():
        if column not in csv_row.index:
            raise ValueError(f"summary {artifact} field has no CSV source: {column}")
        if not _summary_value_matches_csv(summary_value, csv_row[column]):
            raise ValueError(
                f"summary {artifact} {column} does not match its CSV source"
            )


def _verify_baselines(
    baselines: pd.DataFrame,
    assignments: pd.DataFrame,
    summary: Mapping[str, object],
    output_dir: Path,
    *,
    expected_rows: int,
) -> None:
    _require_columns(baselines, BASELINE_COLUMNS, "baselines")
    if baselines.empty:
        raise ValueError("baselines must contain at least one metric row")
    algorithms = baselines["algorithm"].astype(str)
    if not set(algorithms).issubset({"gmm", "kmeans"}):
        raise ValueError("baselines contain an unsupported algorithm")
    if baselines.duplicated(["algorithm", "k"]).any():
        raise ValueError("baselines contain duplicate algorithm/K rows")
    n_events = _integer_series(baselines, "n_events", "baselines")
    if not n_events.eq(expected_rows).all():
        raise ValueError("baseline event count does not match artifacts")
    k = _integer_series(baselines, "k", "baselines")
    n_clusters = _integer_series(baselines, "n_clusters", "baselines")
    if k.lt(2).any() or k.gt(12).any() or n_clusters.lt(0).any() or n_clusters.gt(k).any():
        raise ValueError("baselines contain invalid K or cluster counts")
    selected = _boolean_series(baselines, "is_selected", "baselines")
    can_replace = _boolean_series(baselines, "can_replace_hdbscan", "baselines")
    if can_replace.any():
        raise ValueError("baselines must not replace the HDBSCAN primary status")
    if (selected & ~baselines["fit_status"].astype(str).eq("ok")).any():
        raise ValueError("selected baseline rows must have fit_status=ok")
    selected_gmm = baselines.loc[algorithms.eq("gmm") & selected]
    if len(selected_gmm) > 1:
        raise ValueError("baselines contain multiple selected GMM rows")
    if not selected_gmm.empty:
        selected_gmm_row = selected_gmm.iloc[0]
        successful_gmm = baselines.loc[
            algorithms.eq("gmm")
            & baselines["fit_status"].astype(str).eq("ok")
            & pd.to_numeric(baselines["bic"], errors="coerce").notna()
        ].copy()
        winner = successful_gmm.assign(
            _bic=pd.to_numeric(successful_gmm["bic"], errors="raise"),
            _k=_integer_series(successful_gmm, "k", "baselines"),
        ).sort_values(["_bic", "_k"]).iloc[0]
        if (
            selected_gmm_row.name != winner.name
            or str(selected_gmm_row["selection_basis"]) != "lowest_bic"
        ):
            raise ValueError("selected GMM row is not the unique BIC winner")

    expected_kmeans_bases: dict[int, list[str]] = {}
    if not selected_gmm.empty:
        expected_kmeans_bases.setdefault(int(selected_gmm.iloc[0]["k"]), []).append(
            "gmm_bic_selected_k"
        )
    selected_hdbscan = summary.get("selected_hdbscan")
    if isinstance(selected_hdbscan, Mapping):
        hdbscan_k = int(selected_hdbscan.get("n_clusters", -1))
        if hdbscan_k < 2 or hdbscan_k > 12:
            raise ValueError("selected HDBSCAN K is invalid for K-Means validation")
        expected_kmeans_bases.setdefault(hdbscan_k, []).append(
            "hdbscan_selected_k"
        )
    selected_kmeans = baselines.loc[algorithms.eq("kmeans") & selected]
    actual_kmeans_k = set(
        _integer_series(selected_kmeans, "k", "baselines").tolist()
    )
    if actual_kmeans_k != set(expected_kmeans_bases):
        raise ValueError("selected K-Means selected K set does not match validation targets")
    for row in selected_kmeans.itertuples():
        expected_basis = "+".join(expected_kmeans_bases[int(row.k)])
        if str(row.selection_basis) != expected_basis:
            raise ValueError("selected K-Means selection basis does not match its target K")

    summary_rows = summary.get("baseline_metrics")
    if not isinstance(summary_rows, list) or len(summary_rows) != len(baselines):
        raise ValueError("summary baseline metrics do not match baselines.csv")
    summary_keys = {
        (str(row.get("algorithm")), int(row.get("k", -1)))
        for row in summary_rows
        if isinstance(row, Mapping)
    }
    artifact_keys = set(zip(algorithms, k))
    if summary_keys != artifact_keys:
        raise ValueError("summary baseline metrics do not match baselines.csv")
    for row in summary_rows:
        key = (str(row["algorithm"]), int(row["k"]))
        artifact_row = baselines.loc[
            algorithms.eq(key[0]) & k.eq(key[1])
        ].iloc[0]
        _verify_summary_metric_row(row, artifact_row, "baseline metrics")

    if not selected_gmm.empty:
        row = selected_gmm.iloc[0]
        required_assignment_columns = {"gmm_cluster", "gmm_membership_probability"}
        if not required_assignment_columns.issubset(assignments.columns):
            raise ValueError("selected GMM label/probability artifacts are missing")
        posterior_path = output_dir / "gmm_selected_posterior.npz"
        if not posterior_path.is_file():
            raise ValueError("selected GMM posterior artifact is missing")
        with np.load(posterior_path, allow_pickle=False) as posterior_artifact:
            required_npz = {
                "event_id",
                "posterior",
                "assignment_key",
                "probability_key",
                "posterior_key",
            }
            if not required_npz.issubset(posterior_artifact.files):
                raise ValueError("selected GMM posterior artifact schema is incomplete")
            posterior = np.asarray(posterior_artifact["posterior"], dtype=float)
            if posterior.shape != (expected_rows, int(row["k"])):
                raise ValueError("selected GMM posterior shape does not match baselines")
            if (
                not np.isfinite(posterior).all()
                or np.any((posterior < 0.0) | (posterior > 1.0))
                or not np.allclose(posterior.sum(axis=1), 1.0, atol=1e-9)
            ):
                raise ValueError("selected GMM posterior probabilities are invalid")
            if np.asarray(posterior_artifact["event_id"], dtype=str).tolist() != assignments[
                "event_id"
            ].astype(str).tolist():
                raise ValueError("selected GMM posterior event IDs do not match assignments")
            for artifact_key, metric_column in (
                ("assignment_key", "assignment_key"),
                ("probability_key", "probability_key"),
                ("posterior_key", "posterior_key"),
            ):
                values = np.asarray(posterior_artifact[artifact_key], dtype=str)
                if values.shape != (1,) or values[0] != str(row[metric_column]):
                    raise ValueError("selected GMM posterior provenance does not match baselines")
        gmm_labels = _integer_series(assignments, "gmm_cluster", "assignments")
        gmm_probability = pd.to_numeric(
            assignments["gmm_membership_probability"], errors="coerce"
        ).to_numpy(float)
        if (
            not np.array_equal(gmm_labels.to_numpy(), posterior.argmax(axis=1))
            or not np.allclose(gmm_probability, posterior.max(axis=1), atol=1e-12)
        ):
            raise ValueError("selected GMM label/probability artifacts are inconsistent")
        if int(row["n_clusters"]) != int(gmm_labels.nunique()):
            raise ValueError("selected GMM n_clusters does not match its labels")

    for _, row in selected_kmeans.iterrows():
        assignment_column = f"{row['assignment_key']}_cluster"
        if assignment_column not in assignments.columns:
            raise ValueError("selected K-Means label artifact is missing")
        labels = _integer_series(assignments, assignment_column, "assignments")
        if labels.lt(0).any() or labels.ge(int(row["k"])).any():
            raise ValueError("selected K-Means labels are outside the selected K")
        if int(row["n_clusters"]) != int(labels.nunique()):
            raise ValueError("selected K-Means n_clusters does not match its labels")


def _verify_selection_provenance(
    summary: Mapping[str, object],
    grid: pd.DataFrame,
    grid_state: Mapping[str, pd.Series],
    assignments: pd.DataFrame,
    *,
    expected_mode: str,
) -> None:
    configuration_values = assignments["hdbscan_configuration_id"].astype(str)
    role_values = assignments["hdbscan_assignment_role"].astype(str)
    if configuration_values.nunique() != 1 or role_values.nunique() != 1:
        raise ValueError("assignment provenance must be constant")
    configuration_id = configuration_values.iloc[0]
    role = role_values.iloc[0]
    matching = grid.loc[grid["configuration_id"].astype(str).eq(configuration_id)]
    if len(matching) != 1:
        raise ValueError("assignment provenance configuration does not exist in grid")
    provenance = summary.get("assignment_provenance")
    expected_provenance = {"configuration_id": configuration_id, "role": role}
    if provenance != expected_provenance:
        raise ValueError("summary assignment provenance does not match assignments")
    if "selected_hdbscan" not in summary:
        raise ValueError("summary must contain selected_hdbscan")
    selected_summary = summary.get("selected_hdbscan")
    selected_grid = grid.loc[grid_state["selected"]]
    status = summary.get("selection_status")

    if expected_mode == "smoke":
        if (
            status != "non_inferential_smoke"
            or summary.get("non_inferential") is not True
            or selected_summary is not None
        ):
            raise ValueError("smoke summary selected_hdbscan must be null and non-inferential")
        if not selected_grid.empty:
            raise ValueError("smoke grid cannot contain a final selected configuration")
        if role != "smoke_diagnostic_not_final":
            raise ValueError("smoke assignment provenance role is invalid")
    elif status == "selected_stable_solution":
        if not isinstance(selected_summary, Mapping):
            raise ValueError("selected summary must contain selected_hdbscan metrics")
        if len(selected_grid) != 1:
            raise ValueError("selected summary must match one selected grid row")
        row = selected_grid.iloc[0]
        if role != "selected_stable_solution" or configuration_id != str(
            row["configuration_id"]
        ):
            raise ValueError("selected assignment provenance does not match grid winner")
        if str(selected_summary.get("configuration_id")) != configuration_id:
            raise ValueError("selected_hdbscan does not match grid winner")
        for column in (
            "assignment_key",
            "probability_key",
            "selection_status",
            "bootstrap_status",
        ):
            if str(selected_summary.get(column)) != str(row[column]):
                raise ValueError("selected_hdbscan metrics do not match grid winner")
        for column in ("eligible", "stable_eligible", "bootstrap_is_valid", "is_selected"):
            if bool(selected_summary.get(column)) is not bool(
                grid_state[
                    {
                        "eligible": "eligible",
                        "stable_eligible": "stable_eligible",
                        "bootstrap_is_valid": "bootstrap_valid",
                        "is_selected": "selected",
                    }[column]
                ].loc[row.name]
            ):
                raise ValueError("selected_hdbscan gates do not match grid winner")
    elif status == "no_stable_discrete_solution":
        if selected_summary is not None:
            raise ValueError("no-solution summary selected_hdbscan must be null")
        if not selected_grid.empty:
            raise ValueError("no-solution grid cannot contain a selected configuration")
        if role != "diagnostic_reference_not_selected":
            raise ValueError("no-solution assignment provenance role is invalid")
        if bool(grid_state["selected"].loc[matching.index[0]]):
            raise ValueError("diagnostic assignment must not use a selected configuration")
    else:
        raise ValueError("summary contains an illegal selection status")

    row = matching.iloc[0]
    labels = _integer_series(assignments, "hdbscan_cluster", "assignments")
    noise_count = int(labels.eq(-1).sum())
    non_noise_sizes = labels.loc[labels.ne(-1)].value_counts()
    cluster_count = int(len(non_noise_sizes))
    smallest = int(non_noise_sizes.min()) if cluster_count else 0
    largest = int(non_noise_sizes.max()) if cluster_count else 0
    if (
        int(row["n_noise"]) != noise_count
        or int(row["n_clusters"]) != cluster_count
        or int(row["smallest_cluster"]) != smallest
        or int(row["largest_cluster"]) != largest
        or not math.isclose(
            float(row["coverage"]),
            1.0 - noise_count / len(assignments),
            abs_tol=1e-12,
        )
    ):
        raise ValueError("assignment provenance counts do not match its grid configuration")

    rejected = summary.get("rejected_hdbscan_configs")
    if not isinstance(rejected, list):
        raise ValueError("summary rejected HDBSCAN configurations are missing")
    rejected_ids = {
        str(row.get("configuration_id"))
        for row in rejected
        if isinstance(row, Mapping)
    }
    expected_rejected = set(grid["configuration_id"].astype(str))
    if expected_mode == "full" and len(selected_grid) == 1:
        expected_rejected.remove(str(selected_grid.iloc[0]["configuration_id"]))
    if rejected_ids != expected_rejected or len(rejected) != len(expected_rejected):
        raise ValueError("summary rejected HDBSCAN configurations do not match grid")
    if isinstance(selected_summary, Mapping):
        _verify_summary_metric_row(
            selected_summary,
            selected_grid.iloc[0],
            "selected HDBSCAN metrics",
        )
    for rejected_row in rejected:
        if not isinstance(rejected_row, Mapping):
            raise ValueError("summary rejected HDBSCAN configuration is malformed")
        configuration = str(rejected_row.get("configuration_id"))
        csv_row = grid.loc[grid["configuration_id"].astype(str).eq(configuration)].iloc[0]
        _verify_summary_metric_row(
            rejected_row,
            csv_row,
            "rejected HDBSCAN metrics",
        )


def verify_report_output(
    output_dir: Path,
    *,
    expected_rows: int = 32_704,
    expected_mode: str = "full",
) -> dict[str, object]:
    """Verify the complete Pilot artifact and scientific-safety contract."""
    destination = Path(output_dir)
    _require_report_files(destination)
    raw = pd.read_csv(destination / "feature_matrix_raw.csv", low_memory=False)
    observation_status = pd.read_csv(
        destination / "feature_observation_status.csv", low_memory=False
    )
    assignments = pd.read_csv(destination / "assignments.csv", low_memory=False)
    if len(raw) != expected_rows or raw["event_id"].nunique() != expected_rows:
        raise ValueError(f"feature matrix must contain exactly {expected_rows} unique rows")
    if raw.columns.tolist() != ["event_id", *FEATURE_COLUMNS]:
        raise ValueError("feature matrix must contain event_id plus exactly 20 frozen features")
    if len(assignments) != expected_rows or assignments["event_id"].nunique() != expected_rows:
        raise ValueError(f"assignments must contain exactly {expected_rows} unique rows")
    if set(raw["event_id"]) != set(assignments["event_id"]):
        raise ValueError("feature matrix and assignments event ID set must match")
    preprocess_frame, role_counts = _verify_observation_status(
        raw, observation_status
    )
    required_assignment_columns = {
        "event_id",
        "hdbscan_cluster",
        "membership_probability",
        "noise",
        "hdbscan_configuration_id",
        "hdbscan_assignment_role",
    }
    missing_assignment_columns = sorted(
        required_assignment_columns - set(assignments.columns)
    )
    if missing_assignment_columns:
        raise ValueError(
            f"assignments missing required columns: {missing_assignment_columns}"
        )
    probabilities = pd.to_numeric(
        assignments["membership_probability"], errors="coerce"
    ).to_numpy(dtype=float)
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0.0) | (probabilities > 1.0)
    ):
        raise ValueError("membership_probability must be finite and lie in [0, 1]")
    noise = assignments["noise"]
    if noise.dtype != bool:
        normalized = noise.astype(str).str.lower().map({"true": True, "false": False})
        if normalized.isna().any():
            raise ValueError("noise must contain booleans")
        noise = normalized
    clusters = pd.to_numeric(assignments["hdbscan_cluster"], errors="raise")
    if not np.equal(clusters, np.floor(clusters)).all():
        raise ValueError("hdbscan_cluster must contain integer labels")
    if not noise.eq(clusters.eq(-1)).all():
        raise ValueError("noise must equal hdbscan_cluster == -1")
    if np.any(probabilities[noise.to_numpy()] != 0.0):
        raise ValueError("noise membership probabilities must be zero")

    summary = json.loads((destination / "summary.json").read_text(encoding="utf-8"))
    if summary.get("run_mode") != expected_mode:
        raise ValueError("summary run_mode does not match verification mode")
    legal_status = {
        "full": {"selected_stable_solution", "no_stable_discrete_solution"},
        "smoke": {"non_inferential_smoke"},
    }
    if expected_mode not in legal_status or summary.get("selection_status") not in legal_status[expected_mode]:
        raise ValueError("summary contains an illegal selection status")
    if int(summary.get("feature_count", -1)) != len(FEATURE_COLUMNS):
        raise ValueError("summary feature count does not match the frozen contract")
    if summary.get("feature_columns") != list(FEATURE_COLUMNS):
        raise ValueError("summary feature columns do not match the frozen contract")
    leakage = summary.get("leakage_audit", {})
    if leakage.get("leakage_feature_count") != 0:
        raise ValueError("summary leakage audit is not zero")
    audit_feature_names(tuple(raw.columns[1:]))
    if int(summary.get("event_count", -1)) != expected_rows:
        raise ValueError("summary event count does not match artifacts")
    noise_count = int(noise.sum())
    if int(summary.get("noise_count", -1)) != noise_count:
        raise ValueError("summary noise count does not match assignments")
    if "cluster_names" in summary:
        raise ValueError("summary must not fabricate cluster names")
    _verify_preprocessor_artifact(
        destination / "preprocessor.json",
        preprocess_frame,
        role_counts,
        expected_rows=expected_rows,
    )
    feature_audit = json.loads(
        (destination / "condition_features_audit.json").read_text(encoding="utf-8")
    )
    _verify_feature_audit(
        feature_audit,
        raw,
        role_counts,
        expected_rows=expected_rows,
    )
    grid = pd.read_csv(destination / "hdbscan_grid.csv", low_memory=False)
    grid_state = _verify_hdbscan_grid(grid, expected_rows=expected_rows)
    bootstrap = pd.read_csv(
        destination / "bootstrap_stability.csv", low_memory=False
    )
    _verify_bootstrap_artifact(bootstrap, grid)
    _verify_selection_provenance(
        summary,
        grid,
        grid_state,
        assignments,
        expected_mode=expected_mode,
    )
    condition_profiles = pd.read_csv(
        destination / "condition_profiles.csv", low_memory=False
    )
    outcome_profiles = pd.read_csv(
        destination / "outcome_profiles.csv", low_memory=False
    )
    _verify_profiles(condition_profiles, outcome_profiles, assignments)
    if summary.get("available_outcome_columns") != list(OUTCOME_COLUMNS):
        raise ValueError("summary available outcomes do not match 30 frozen outcomes")
    if summary.get("missing_outcome_columns") != []:
        raise ValueError("summary must not omit outcomes represented in profiles")
    if summary.get("outcome_columns_used_for_clustering") is not False:
        raise ValueError("summary must keep outcomes out of clustering features")
    baselines = pd.read_csv(destination / "baselines.csv", low_memory=False)
    _verify_baselines(
        baselines,
        assignments,
        summary,
        destination,
        expected_rows=expected_rows,
    )
    bias_crosstabs = pd.read_csv(
        destination / "bias_crosstabs.csv", low_memory=False
    )
    _verify_bias_crosstabs(bias_crosstabs, assignments, summary)
    _verify_html_resources(destination)
    return {
        "status": "pass",
        "run_mode": expected_mode,
        "event_count": expected_rows,
        "feature_count": len(FEATURE_COLUMNS),
        "noise_count": noise_count,
        "leakage_feature_count": 0,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify site7 clustering artifacts")
    parser.add_argument("--verify", type=Path, required=True)
    parser.add_argument(
        "--verify-mode",
        choices=("full", "smoke"),
        default="full",
        help="fixed acceptance contract: full=32704 rows, smoke=50 rows",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    expected_rows = {"full": 32_704, "smoke": 50}[args.verify_mode]
    result = verify_report_output(
        args.verify,
        expected_rows=expected_rows,
        expected_mode=args.verify_mode,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
