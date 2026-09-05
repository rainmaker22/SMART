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

from tools.dji_adapter.site7_cutin_cluster_features import FEATURE_COLUMNS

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
    assignments = pd.read_csv(destination / "assignments.csv", low_memory=False)
    if len(raw) != expected_rows or raw["event_id"].nunique() != expected_rows:
        raise ValueError(f"feature matrix must contain exactly {expected_rows} unique rows")
    if raw.columns.tolist() != ["event_id", *FEATURE_COLUMNS]:
        raise ValueError("feature matrix must contain event_id plus exactly 20 frozen features")
    if len(assignments) != expected_rows or assignments["event_id"].nunique() != expected_rows:
        raise ValueError(f"assignments must contain exactly {expected_rows} unique rows")
    if set(raw["event_id"]) != set(assignments["event_id"]):
        raise ValueError("feature matrix and assignments event ID set must match")
    required_assignment_columns = {
        "event_id",
        "hdbscan_cluster",
        "membership_probability",
        "noise",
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
    if not noise.eq(clusters.eq(-1)).all():
        raise ValueError("noise must equal hdbscan_cluster == -1")

    summary = json.loads((destination / "summary.json").read_text(encoding="utf-8"))
    if summary.get("run_mode") != expected_mode:
        raise ValueError("summary run_mode does not match verification mode")
    legal_status = {
        "full": {"selected_stable_solution", "no_stable_discrete_solution"},
        "smoke": {"non_inferential_smoke"},
    }
    if expected_mode not in legal_status or summary.get("selection_status") not in legal_status[expected_mode]:
        raise ValueError("summary contains an illegal selection status")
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
    preprocessor = json.loads(
        (destination / "preprocessor.json").read_text(encoding="utf-8")
    )
    if preprocessor.get("feature_columns") != list(FEATURE_COLUMNS):
        raise ValueError("preprocessor feature columns do not match the frozen contract")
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
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    result = verify_report_output(args.verify)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
