#!/usr/bin/env python3
"""Deterministic clustering discovery and validation for cut-in conditions.

Assignment dictionaries keep each historical configuration key mapped to hard
labels.  Companion ``__probability`` keys contain maximum membership strength;
GMM ``__posterior`` keys additionally contain the complete posterior matrix.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from itertools import combinations
from pathlib import Path
from typing import Mapping, Optional, Sequence

import hdbscan
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

from tools.dji_adapter import site7_cutin_cluster_features as cluster_features
from tools.dji_adapter.site7_cutin_cluster_features import (
    FEATURE_COLUMNS,
    build_condition_features,
    select_cluster_events,
)
from tools.dji_adapter.site7_cutin_cluster_preprocess import (
    fit_condition_preprocessor,
    save_preprocessor,
    transform_condition_features,
)
from tools.dji_adapter.site7_cutin_cluster_report import write_cluster_report


DEFAULT_SEED = 20260905
SILHOUETTE_SAMPLE_LIMIT = 5_000
BOOTSTRAP_REPEATS = 5
BOOTSTRAP_FRACTION = 0.80
PROBABILITY_SUFFIX = "__probability"
POSTERIOR_SUFFIX = "__posterior"
HDBSCAN_PARAMETER_GRID: tuple[tuple[int, int], ...] = tuple(
    (min_cluster_size, min_samples)
    for min_cluster_size in (50, 100, 200, 400)
    for min_samples in (10, 20, 50)
)
_BOOTSTRAP_REFIT_AUDIT_COLUMNS = tuple(
    f"bootstrap_refit_{index}_{field}"
    for index in range(BOOTSTRAP_REPEATS)
    for field in ("fit_ok", "valid", "n_clusters", "coverage", "n_noise")
)
_BOOTSTRAP_PAIR_AUDIT_COLUMNS = tuple(
    f"bootstrap_pair_{first}_{second}_{field}"
    for first, second in combinations(range(BOOTSTRAP_REPEATS), 2)
    for field in (
        "overlap",
        "comparable_non_noise",
        "first_clusters",
        "second_clusters",
        "noise_agreement",
        "noise_flip_rate",
        "valid",
        "ari",
    )
)

_HDBSCAN_METRIC_COLUMNS = (
    "grid_order",
    "configuration_id",
    "assignment_key",
    "probability_key",
    "min_cluster_size",
    "min_samples",
    "seed",
    "n_events",
    "n_clusters",
    "n_noise",
    "noise_fraction",
    "coverage",
    "smallest_cluster",
    "largest_cluster",
    "mean_persistence",
    "silhouette",
    "fit_status",
    "error_message",
    "eligible",
    "bootstrap_repeats",
    "bootstrap_sample_fraction",
    "bootstrap_sample_size",
    "bootstrap_total_pair_count",
    "bootstrap_valid_refit_count",
    "bootstrap_invalid_refit_count",
    "bootstrap_pair_count",
    "bootstrap_invalid_pair_count",
    "bootstrap_mean_overlap",
    "bootstrap_min_overlap",
    "bootstrap_mean_comparable_non_noise",
    "bootstrap_min_comparable_non_noise",
    "bootstrap_mean_noise_agreement",
    "bootstrap_min_noise_agreement",
    "bootstrap_mean_noise_flip_rate",
    "bootstrap_max_noise_flip_rate",
    "bootstrap_partial_mean_ari",
    "bootstrap_mean_ari",
    "bootstrap_min_ari",
    "bootstrap_ari_std",
    "bootstrap_fit_error_count",
    "bootstrap_is_valid",
    "bootstrap_status",
    "stable_eligible",
    *_BOOTSTRAP_REFIT_AUDIT_COLUMNS,
    *_BOOTSTRAP_PAIR_AUDIT_COLUMNS,
    "selection_status",
    "is_selected",
)

_BASELINE_METRIC_COLUMNS = (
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


def _validate_matrix(matrix: np.ndarray) -> np.ndarray:
    try:
        values = np.asarray(matrix, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("matrix must contain numeric finite values") from error
    if values.ndim != 2:
        raise ValueError("matrix must be a two-dimensional array")
    if values.shape[0] < 2:
        raise ValueError("matrix must contain at least two events")
    if values.shape[1] < 1:
        raise ValueError("matrix must contain at least one feature")
    if not np.isfinite(values).all():
        raise ValueError("matrix must contain only finite values")
    return values


def _validate_event_ids(event_ids: Sequence[str], n_events: int) -> list[str]:
    if isinstance(event_ids, (str, bytes)):
        raise ValueError("event_ids must be a sequence with one ID per event")
    try:
        identifiers = list(event_ids)
    except TypeError as error:
        raise ValueError("event_ids must be a sequence with one ID per event") from error
    if len(identifiers) != n_events:
        raise ValueError("event_ids length must match the number of matrix rows")
    if any(not isinstance(identifier, str) or not identifier for identifier in identifiers):
        raise ValueError("event_ids must contain non-empty strings")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("event_ids must be unique")
    return identifiers


def _validate_parameter_grid(
    parameter_grid: Optional[Sequence[Mapping[str, int]]],
) -> list[dict[str, int]]:
    if parameter_grid is None:
        return [
            {"min_cluster_size": min_cluster_size, "min_samples": min_samples}
            for min_cluster_size, min_samples in HDBSCAN_PARAMETER_GRID
        ]
    if isinstance(parameter_grid, (str, bytes)):
        raise ValueError("parameter_grid must be a non-empty sequence of mappings")
    try:
        raw_grid = list(parameter_grid)
    except TypeError as error:
        raise ValueError(
            "parameter_grid must be a non-empty sequence of mappings"
        ) from error
    if not raw_grid:
        raise ValueError("parameter_grid must contain at least one configuration")

    expected_keys = {"min_cluster_size", "min_samples"}
    validated: list[dict[str, int]] = []
    seen: set[tuple[int, int]] = set()
    for raw_params in raw_grid:
        if not isinstance(raw_params, Mapping) or set(raw_params) != expected_keys:
            raise ValueError(
                "parameter_grid entries must contain only min_cluster_size and "
                "min_samples"
            )
        min_cluster_size = raw_params["min_cluster_size"]
        min_samples = raw_params["min_samples"]
        if type(min_cluster_size) is not int or min_cluster_size < 2:
            raise ValueError("parameter_grid min_cluster_size must be an integer >= 2")
        if type(min_samples) is not int or min_samples < 1:
            raise ValueError("parameter_grid min_samples must be an integer >= 1")
        key = (min_cluster_size, min_samples)
        if key in seen:
            raise ValueError("parameter_grid configurations must be unique")
        seen.add(key)
        validated.append(
            {
                "min_cluster_size": min_cluster_size,
                "min_samples": min_samples,
            }
        )
    return validated


def _configuration_id(params: Mapping[str, int]) -> str:
    return (
        f"hdbscan_mcs{params['min_cluster_size']}_ms{params['min_samples']}"
    )


def _fit_hdbscan(
    matrix: np.ndarray,
    params: Mapping[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, str]:
    try:
        model = hdbscan.HDBSCAN(
            min_cluster_size=params["min_cluster_size"],
            min_samples=params["min_samples"],
            metric="euclidean",
            cluster_selection_method="eom",
            prediction_data=True,
            core_dist_n_jobs=1,
        )
        labels = np.asarray(model.fit_predict(matrix), dtype=np.int64)
        if labels.shape != (len(matrix),):
            raise RuntimeError("HDBSCAN returned a label array with invalid length")
        probabilities = np.asarray(model.probabilities_, dtype=float)
        _validate_probability_array(
            probabilities,
            expected_shape=(len(matrix),),
            label="HDBSCAN probabilities",
        )
        probabilities = probabilities.copy()
        probabilities[labels == -1] = 0.0
        persistence = np.asarray(model.cluster_persistence_, dtype=float)
        return labels, probabilities, persistence, "ok", ""
    except (MemoryError, RuntimeError, ValueError) as error:
        labels = np.full(len(matrix), -1, dtype=np.int64)
        probabilities = np.zeros(len(matrix), dtype=float)
        return (
            labels,
            probabilities,
            np.empty(0, dtype=float),
            "error",
            f"{type(error).__name__}: {error}",
        )


def _validate_probability_array(
    probabilities: np.ndarray,
    *,
    expected_shape: tuple[int, ...],
    label: str,
) -> None:
    if probabilities.shape != expected_shape:
        raise RuntimeError(f"{label} have invalid shape {probabilities.shape}")
    if not np.isfinite(probabilities).all():
        raise RuntimeError(f"{label} contain non-finite values")
    if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
        raise RuntimeError(f"{label} must lie in [0, 1]")


def _validate_label_array(labels: np.ndarray, n_events: int, label: str) -> None:
    if labels.shape != (n_events,):
        raise RuntimeError(f"{label} have invalid shape {labels.shape}")


def _sampled_silhouette(
    matrix: np.ndarray,
    labels: np.ndarray,
    seed: int,
    *,
    exclude_noise: bool,
) -> float:
    mask = labels != -1 if exclude_noise else np.ones(len(labels), dtype=bool)
    eligible_indices = np.flatnonzero(mask)
    if len(eligible_indices) < 2:
        return float("nan")

    if len(eligible_indices) > SILHOUETTE_SAMPLE_LIMIT:
        rng = np.random.default_rng(seed)
        sample_indices = np.sort(
            rng.choice(
                eligible_indices,
                size=SILHOUETTE_SAMPLE_LIMIT,
                replace=False,
            )
        )
    else:
        sample_indices = eligible_indices

    sample_labels = labels[sample_indices]
    n_labels = len(np.unique(sample_labels))
    if n_labels < 2 or n_labels >= len(sample_indices):
        return float("nan")
    return float(
        silhouette_score(
            matrix[sample_indices],
            sample_labels,
            metric="euclidean",
        )
    )


def _cluster_sizes(labels: np.ndarray, *, exclude_noise: bool) -> list[int]:
    cluster_labels = np.unique(labels)
    if exclude_noise:
        cluster_labels = cluster_labels[cluster_labels != -1]
    return [int(np.count_nonzero(labels == label)) for label in cluster_labels]


def _cluster_sizes_json(labels: np.ndarray) -> str:
    sizes = {
        str(int(label)): int(np.count_nonzero(labels == label))
        for label in np.unique(labels)
    }
    return json.dumps(sizes, sort_keys=True, separators=(",", ":"))


def _empty_bootstrap_audit() -> dict[str, object]:
    audit: dict[str, object] = {
        "bootstrap_repeats": 0.0,
        "bootstrap_sample_fraction": BOOTSTRAP_FRACTION,
        "bootstrap_sample_size": 0.0,
        "bootstrap_total_pair_count": float(
            math.comb(BOOTSTRAP_REPEATS, 2)
        ),
        "bootstrap_valid_refit_count": 0.0,
        "bootstrap_invalid_refit_count": 0.0,
        "bootstrap_pair_count": 0.0,
        "bootstrap_invalid_pair_count": 0.0,
        "bootstrap_mean_overlap": float("nan"),
        "bootstrap_min_overlap": float("nan"),
        "bootstrap_mean_comparable_non_noise": float("nan"),
        "bootstrap_min_comparable_non_noise": float("nan"),
        "bootstrap_mean_noise_agreement": float("nan"),
        "bootstrap_min_noise_agreement": float("nan"),
        "bootstrap_mean_noise_flip_rate": float("nan"),
        "bootstrap_max_noise_flip_rate": float("nan"),
        "bootstrap_partial_mean_ari": float("nan"),
        "bootstrap_mean_ari": float("nan"),
        "bootstrap_min_ari": float("nan"),
        "bootstrap_ari_std": float("nan"),
        "bootstrap_fit_error_count": 0.0,
        "bootstrap_is_valid": 0.0,
        "bootstrap_status": "not_evaluated",
        "stable_eligible": False,
    }
    audit.update({column: float("nan") for column in _BOOTSTRAP_REFIT_AUDIT_COLUMNS})
    audit.update({column: float("nan") for column in _BOOTSTRAP_PAIR_AUDIT_COLUMNS})
    return audit


def _hdbscan_metrics(
    matrix: np.ndarray,
    labels: np.ndarray,
    persistence: np.ndarray,
    params: Mapping[str, int],
    *,
    grid_order: int,
    seed: int,
    fit_status: str,
    error_message: str,
) -> dict[str, object]:
    sizes = _cluster_sizes(labels, exclude_noise=True)
    n_noise = int(np.count_nonzero(labels == -1))
    n_events = len(matrix)
    mean_persistence = (
        float(np.mean(persistence)) if persistence.size else float("nan")
    )
    configuration_id = _configuration_id(params)
    return {
        "grid_order": grid_order,
        "configuration_id": configuration_id,
        "assignment_key": configuration_id,
        "probability_key": f"{configuration_id}{PROBABILITY_SUFFIX}",
        "min_cluster_size": params["min_cluster_size"],
        "min_samples": params["min_samples"],
        "seed": seed,
        "n_events": n_events,
        "n_clusters": len(sizes),
        "n_noise": n_noise,
        "noise_fraction": float(n_noise / n_events),
        "coverage": float(1.0 - n_noise / n_events),
        "smallest_cluster": min(sizes) if sizes else 0,
        "largest_cluster": max(sizes) if sizes else 0,
        "mean_persistence": mean_persistence,
        "silhouette": _sampled_silhouette(
            matrix,
            labels,
            seed,
            exclude_noise=True,
        ),
        "fit_status": fit_status,
        "error_message": error_message,
        "eligible": False,
        **_empty_bootstrap_audit(),
        "selection_status": "",
        "is_selected": False,
    }


def bootstrap_stability(
    matrix: np.ndarray,
    params: Mapping[str, int],
    seed: int = DEFAULT_SEED,
) -> dict[str, float]:
    """Measure valid five-refit HDBSCAN agreement on overlapping subsamples."""
    values = _validate_matrix(matrix)
    validated_params = _validate_parameter_grid([params])[0]
    sample_size = min(
        len(values),
        max(2, int(math.floor(BOOTSTRAP_FRACTION * len(values)))),
    )
    rng = np.random.default_rng(seed)
    refits: list[tuple[np.ndarray, np.ndarray, bool]] = []
    fit_error_count = 0
    result: dict[str, float] = {}
    valid_refit_count = 0
    for refit_index in range(BOOTSTRAP_REPEATS):
        sample_indices = np.sort(
            rng.choice(len(values), size=sample_size, replace=False)
        )
        labels, _, _, fit_status, _ = _fit_hdbscan(
            values[sample_indices],
            validated_params,
        )
        fit_error_count += int(fit_status != "ok")
        sizes = _cluster_sizes(labels, exclude_noise=True)
        n_clusters = len(sizes)
        n_noise = int(np.count_nonzero(labels == -1))
        coverage = float(1.0 - n_noise / len(labels))
        valid = (
            fit_status == "ok"
            and 2 <= n_clusters <= 12
            and coverage >= 0.70
        )
        valid_refit_count += int(valid)
        result.update(
            {
                f"bootstrap_refit_{refit_index}_fit_ok": float(
                    fit_status == "ok"
                ),
                f"bootstrap_refit_{refit_index}_valid": float(valid),
                f"bootstrap_refit_{refit_index}_n_clusters": float(n_clusters),
                f"bootstrap_refit_{refit_index}_coverage": coverage,
                f"bootstrap_refit_{refit_index}_n_noise": float(n_noise),
            }
        )
        refits.append((sample_indices, labels, valid))

    aris: list[float] = []
    overlaps: list[int] = []
    comparable_counts: list[int] = []
    noise_agreements: list[float] = []
    noise_flip_rates: list[float] = []
    for first_index, second_index in combinations(range(BOOTSTRAP_REPEATS), 2):
        first_indices, first_labels, first_valid = refits[first_index]
        second_indices, second_labels, second_valid = refits[second_index]
        overlap, first_positions, second_positions = np.intersect1d(
            first_indices,
            second_indices,
            assume_unique=True,
            return_indices=True,
        )
        overlaps.append(len(overlap))
        first_overlap_labels = first_labels[first_positions]
        second_overlap_labels = second_labels[second_positions]
        comparable = (first_overlap_labels != -1) & (second_overlap_labels != -1)
        comparable_count = int(np.count_nonzero(comparable))
        comparable_counts.append(comparable_count)
        first_cluster_count = len(np.unique(first_overlap_labels[comparable]))
        second_cluster_count = len(np.unique(second_overlap_labels[comparable]))
        noise_agreement = (
            float(
                np.mean(
                    (first_overlap_labels == -1)
                    == (second_overlap_labels == -1)
                )
            )
            if len(overlap)
            else float("nan")
        )
        noise_flip_rate = (
            float(1.0 - noise_agreement)
            if math.isfinite(noise_agreement)
            else float("nan")
        )
        noise_agreements.append(noise_agreement)
        noise_flip_rates.append(noise_flip_rate)
        pair_valid = (
            first_valid
            and second_valid
            and len(overlap) >= 2
        )
        ari = float("nan")
        if pair_valid:
            ari = float(
                adjusted_rand_score(
                    first_overlap_labels,
                    second_overlap_labels,
                )
            )
            pair_valid = math.isfinite(ari)
        if pair_valid:
            aris.append(ari)
        pair_prefix = f"bootstrap_pair_{first_index}_{second_index}"
        result.update(
            {
                f"{pair_prefix}_overlap": float(len(overlap)),
                f"{pair_prefix}_comparable_non_noise": float(comparable_count),
                f"{pair_prefix}_first_clusters": float(first_cluster_count),
                f"{pair_prefix}_second_clusters": float(second_cluster_count),
                f"{pair_prefix}_noise_agreement": noise_agreement,
                f"{pair_prefix}_noise_flip_rate": noise_flip_rate,
                f"{pair_prefix}_valid": float(pair_valid),
                f"{pair_prefix}_ari": ari,
            }
        )

    total_pair_count = math.comb(BOOTSTRAP_REPEATS, 2)
    is_valid = (
        valid_refit_count == BOOTSTRAP_REPEATS
        and len(aris) == total_pair_count
        and all(math.isfinite(ari) for ari in aris)
    )
    partial_mean_ari = float(np.mean(aris)) if aris else float("nan")
    result.update(
        {
            "bootstrap_repeats": float(BOOTSTRAP_REPEATS),
            "bootstrap_sample_fraction": BOOTSTRAP_FRACTION,
            "bootstrap_sample_size": float(sample_size),
            "bootstrap_total_pair_count": float(total_pair_count),
            "bootstrap_valid_refit_count": float(valid_refit_count),
            "bootstrap_invalid_refit_count": float(
                BOOTSTRAP_REPEATS - valid_refit_count
            ),
            "bootstrap_pair_count": float(len(aris)),
            "bootstrap_invalid_pair_count": float(total_pair_count - len(aris)),
            "bootstrap_mean_overlap": (
                float(np.mean(overlaps)) if overlaps else float("nan")
            ),
            "bootstrap_min_overlap": (
                float(min(overlaps)) if overlaps else float("nan")
            ),
            "bootstrap_mean_comparable_non_noise": (
                float(np.mean(comparable_counts))
                if comparable_counts
                else float("nan")
            ),
            "bootstrap_min_comparable_non_noise": (
                float(min(comparable_counts))
                if comparable_counts
                else float("nan")
            ),
            "bootstrap_mean_noise_agreement": (
                float(np.mean(noise_agreements))
                if noise_agreements
                else float("nan")
            ),
            "bootstrap_min_noise_agreement": (
                float(min(noise_agreements))
                if noise_agreements
                else float("nan")
            ),
            "bootstrap_mean_noise_flip_rate": (
                float(np.mean(noise_flip_rates))
                if noise_flip_rates
                else float("nan")
            ),
            "bootstrap_max_noise_flip_rate": (
                float(max(noise_flip_rates))
                if noise_flip_rates
                else float("nan")
            ),
            "bootstrap_partial_mean_ari": partial_mean_ari,
            "bootstrap_mean_ari": partial_mean_ari if is_valid else float("nan"),
            "bootstrap_min_ari": (
                float(min(aris)) if is_valid else float("nan")
            ),
            "bootstrap_ari_std": (
                float(np.std(aris)) if is_valid else float("nan")
            ),
            "bootstrap_fit_error_count": float(fit_error_count),
            "bootstrap_is_valid": float(is_valid),
        }
    )
    return result


def scan_hdbscan(
    matrix: np.ndarray,
    event_ids: Sequence[str],
    seed: int = DEFAULT_SEED,
    parameter_grid: Optional[Sequence[Mapping[str, int]]] = None,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Scan the frozen HDBSCAN grid without dropping any event assignment."""
    values = _validate_matrix(matrix)
    _validate_event_ids(event_ids, len(values))
    grid = _validate_parameter_grid(parameter_grid)
    assignments: dict[str, np.ndarray] = {}
    rows: list[dict[str, object]] = []

    for grid_order, params in enumerate(grid):
        labels, probabilities, persistence, fit_status, error_message = (
            _fit_hdbscan(values, params)
        )
        configuration_id = _configuration_id(params)
        assignments[configuration_id] = labels.copy()
        assignments[f"{configuration_id}{PROBABILITY_SUFFIX}"] = probabilities.copy()
        rows.append(
            _hdbscan_metrics(
                values,
                labels,
                persistence,
                params,
                grid_order=grid_order,
                seed=seed,
                fit_status=fit_status,
                error_message=error_message,
            )
        )

    metrics = pd.DataFrame(rows, columns=_HDBSCAN_METRIC_COLUMNS)
    metrics["eligible"] = (
        metrics["fit_status"].eq("ok")
        & metrics["n_clusters"].between(2, 12, inclusive="both")
        & metrics["coverage"].ge(0.70)
        & metrics["smallest_cluster"].ge(50)
    )
    eligible = metrics.loc[metrics["eligible"]].sort_values(
        ["mean_persistence", "coverage", "grid_order"],
        ascending=[False, False, True],
        na_position="last",
    )
    if eligible.empty:
        metrics["selection_status"] = "no_stable_discrete_solution"
        return metrics, assignments

    for index in eligible.head(3).index:
        params = {
            "min_cluster_size": int(metrics.at[index, "min_cluster_size"]),
            "min_samples": int(metrics.at[index, "min_samples"]),
        }
        stability = bootstrap_stability(values, params, seed=seed)
        for name, value in stability.items():
            metrics.at[index, name] = value
        if stability["bootstrap_is_valid"] == 1.0:
            metrics.at[index, "bootstrap_status"] = "valid"
            metrics.at[index, "stable_eligible"] = True
        elif stability["bootstrap_valid_refit_count"] < BOOTSTRAP_REPEATS:
            metrics.at[index, "bootstrap_status"] = "invalid_refit"
        else:
            metrics.at[index, "bootstrap_status"] = "invalid_pairwise_overlap"

    bootstrapped = metrics.loc[metrics["stable_eligible"]].sort_values(
        [
            "bootstrap_mean_ari",
            "mean_persistence",
            "coverage",
            "grid_order",
        ],
        ascending=[False, False, False, True],
        na_position="last",
    )
    if bootstrapped.empty:
        metrics["selection_status"] = "no_stable_discrete_solution"
        return metrics, assignments
    selected_index = int(bootstrapped.index[0])
    metrics.at[selected_index, "is_selected"] = True
    metrics["selection_status"] = "selected_stable_solution"
    return metrics, assignments


def _validate_candidate_k(
    candidate_k: Sequence[int],
    n_events: int,
) -> list[int]:
    if isinstance(candidate_k, (str, bytes)):
        raise ValueError("candidate_k must be a non-empty sequence of integers")
    try:
        candidates = list(candidate_k)
    except TypeError as error:
        raise ValueError(
            "candidate_k must be a non-empty sequence of integers"
        ) from error
    if not candidates:
        raise ValueError("candidate_k must contain at least one value")
    if any(type(k) is not int or k < 2 or k > 12 for k in candidates):
        raise ValueError("candidate_k values must be unique integers in [2, 12]")
    if len(set(candidates)) != len(candidates):
        raise ValueError("candidate_k values must be unique integers in [2, 12]")
    if any(k >= n_events for k in candidates):
        raise ValueError(
            "candidate_k values must be smaller than the number of events"
        )
    return candidates


def _baseline_row(
    *,
    algorithm: str,
    k: int,
    seed: int,
    n_events: int,
    labels: np.ndarray,
    bic: float = float("nan"),
    inertia: float = float("nan"),
    silhouette: float = float("nan"),
    fit_status: str = "ok",
    error_message: str = "",
    selection_basis: str = "",
    is_selected: bool = False,
) -> dict[str, object]:
    assignment_key = f"{algorithm}_k{k}"
    return {
        "algorithm": algorithm,
        "k": k,
        "assignment_key": assignment_key,
        "probability_key": (
            f"{assignment_key}{PROBABILITY_SUFFIX}" if algorithm == "gmm" else ""
        ),
        "posterior_key": (
            f"{assignment_key}{POSTERIOR_SUFFIX}" if algorithm == "gmm" else ""
        ),
        "seed": seed,
        "n_events": n_events,
        "n_clusters": len(np.unique(labels[labels != -1])),
        "bic": bic,
        "inertia": inertia,
        "silhouette": silhouette,
        "cluster_sizes": _cluster_sizes_json(labels),
        "fit_status": fit_status,
        "error_message": error_message,
        "selection_basis": selection_basis,
        "is_selected": is_selected,
        "can_replace_hdbscan": False,
    }


def fit_baselines(
    matrix: np.ndarray,
    candidate_k: Sequence[int],
    seed: int = DEFAULT_SEED,
    *,
    selected_hdbscan_k: Optional[int] = None,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Fit GMM-BIC candidates and K-Means validation models only."""
    values = _validate_matrix(matrix)
    candidates = _validate_candidate_k(candidate_k, len(values))
    if selected_hdbscan_k is not None:
        if (
            type(selected_hdbscan_k) is not int
            or selected_hdbscan_k < 2
            or selected_hdbscan_k > 12
            or selected_hdbscan_k >= len(values)
        ):
            raise ValueError(
                "selected_hdbscan_k must be an integer in [2, 12] smaller than "
                "the number of events"
            )

    rows: list[dict[str, object]] = []
    assignments: dict[str, np.ndarray] = {}
    successful_gmms: list[tuple[int, float, int]] = []
    for k in candidates:
        key = f"gmm_k{k}"
        posterior_key = f"{key}{POSTERIOR_SUFFIX}"
        probability_key = f"{key}{PROBABILITY_SUFFIX}"
        try:
            model = GaussianMixture(
                n_components=k,
                covariance_type="full",
                random_state=seed,
                n_init=3,
                reg_covar=1e-6,
            )
            with warnings.catch_warnings(record=True) as caught_warnings:
                warnings.simplefilter("always", ConvergenceWarning)
                labels = np.asarray(model.fit_predict(values), dtype=np.int64)
            _validate_label_array(labels, len(values), "GMM labels")
            posterior = np.asarray(model.predict_proba(values), dtype=float)
            _validate_probability_array(
                posterior,
                expected_shape=(len(values), k),
                label="GMM posterior probabilities",
            )
            if not np.allclose(posterior.sum(axis=1), 1.0, rtol=1e-7, atol=1e-9):
                raise RuntimeError("GMM posterior rows must sum to one")
            probabilities = posterior.max(axis=1)
            bic = float(model.bic(values))
            n_clusters = len(np.unique(labels))
            convergence_warnings = [
                str(item.message)
                for item in caught_warnings
                if issubclass(item.category, ConvergenceWarning)
            ]
            if n_clusters != k:
                fit_status = "degenerate"
                error_message = (
                    f"requested {k} clusters but fitted {n_clusters} non-empty clusters"
                )
            elif not bool(getattr(model, "converged_", False)) or convergence_warnings:
                fit_status = "not_converged"
                error_message = "; ".join(convergence_warnings) or (
                    "GMM did not converge"
                )
            elif not math.isfinite(bic):
                fit_status = "error"
                error_message = "GMM produced non-finite BIC"
            else:
                fit_status = "ok"
                error_message = ""
            row = _baseline_row(
                algorithm="gmm",
                k=k,
                seed=seed,
                n_events=len(values),
                labels=labels,
                bic=bic,
                silhouette=_sampled_silhouette(
                    values,
                    labels,
                    seed,
                    exclude_noise=False,
                ),
                fit_status=fit_status,
                error_message=error_message,
                selection_basis="bic_candidate",
            )
            if fit_status == "ok":
                successful_gmms.append((k, bic, len(rows)))
        except (MemoryError, RuntimeError, ValueError, np.linalg.LinAlgError) as error:
            labels = np.full(len(values), -1, dtype=np.int64)
            probabilities = np.zeros(len(values), dtype=float)
            posterior = np.zeros((len(values), k), dtype=float)
            row = _baseline_row(
                algorithm="gmm",
                k=k,
                seed=seed,
                n_events=len(values),
                labels=labels,
                fit_status="error",
                error_message=f"{type(error).__name__}: {error}",
                selection_basis="bic_candidate",
            )
        assignments[key] = labels.copy()
        assignments[probability_key] = probabilities.copy()
        assignments[posterior_key] = posterior.copy()
        rows.append(row)

    selected_gmm_k: Optional[int] = None
    if successful_gmms:
        selected_gmm_k, _, selected_row_index = min(
            successful_gmms,
            key=lambda item: (item[1], item[0]),
        )
        rows[selected_row_index]["is_selected"] = True
        rows[selected_row_index]["selection_basis"] = "lowest_bic"

    kmeans_targets: dict[int, list[str]] = {}
    if selected_gmm_k is not None:
        kmeans_targets.setdefault(selected_gmm_k, []).append("gmm_bic_selected_k")
    if selected_hdbscan_k is not None:
        kmeans_targets.setdefault(selected_hdbscan_k, []).append(
            "hdbscan_selected_k"
        )

    for k, selection_reasons in kmeans_targets.items():
        selection_basis = "+".join(selection_reasons)
        key = f"kmeans_k{k}"
        try:
            model = KMeans(
                n_clusters=k,
                random_state=seed,
                n_init=20,
            )
            with warnings.catch_warnings(record=True) as caught_warnings:
                warnings.simplefilter("always", ConvergenceWarning)
                labels = np.asarray(model.fit_predict(values), dtype=np.int64)
            _validate_label_array(labels, len(values), "K-Means labels")
            n_clusters = len(np.unique(labels))
            convergence_warnings = [
                str(item.message)
                for item in caught_warnings
                if issubclass(item.category, ConvergenceWarning)
            ]
            inertia = float(model.inertia_)
            if n_clusters != k:
                fit_status = "degenerate"
                error_message = (
                    f"requested {k} clusters but fitted {n_clusters} non-empty clusters"
                )
            elif convergence_warnings:
                fit_status = "not_converged"
                error_message = "; ".join(convergence_warnings)
            elif not math.isfinite(inertia):
                fit_status = "error"
                error_message = "K-Means produced non-finite inertia"
            else:
                fit_status = "ok"
                error_message = ""
            row = _baseline_row(
                algorithm="kmeans",
                k=k,
                seed=seed,
                n_events=len(values),
                labels=labels,
                inertia=inertia,
                silhouette=_sampled_silhouette(
                    values,
                    labels,
                    seed,
                    exclude_noise=False,
                ),
                fit_status=fit_status,
                error_message=error_message,
                selection_basis=selection_basis,
                is_selected=fit_status == "ok",
            )
        except (MemoryError, RuntimeError, ValueError) as error:
            labels = np.full(len(values), -1, dtype=np.int64)
            row = _baseline_row(
                algorithm="kmeans",
                k=k,
                seed=seed,
                n_events=len(values),
                labels=labels,
                fit_status="error",
                error_message=f"{type(error).__name__}: {error}",
                selection_basis=selection_basis,
                is_selected=False,
            )
        assignments[key] = labels.copy()
        rows.append(row)

    return pd.DataFrame(rows, columns=_BASELINE_METRIC_COLUMNS), assignments


def _write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def _checked_vector(
    arrays: Mapping[str, np.ndarray],
    key: str,
    *,
    length: int,
    label: str,
) -> np.ndarray:
    if not key or key not in arrays:
        raise ValueError(f"{label} key is absent from algorithm assignments: {key}")
    values = np.asarray(arrays[key])
    if values.shape != (length,):
        raise ValueError(f"{label} array must contain one value per event")
    return values


def _assemble_event_assignments(
    event_ids: Sequence[str],
    hdbscan_metrics: pd.DataFrame,
    hdbscan_arrays: Mapping[str, np.ndarray],
    baseline_metrics: pd.DataFrame,
    baseline_arrays: Mapping[str, np.ndarray],
    output_dir: Path,
    *,
    run_mode: str,
) -> pd.DataFrame:
    """Assemble event rows only from keys recorded by Task 3 metrics."""
    if run_mode not in {"smoke", "full"}:
        raise ValueError("run_mode must be smoke or full")
    identifiers = list(event_ids)
    n_events = len(identifiers)
    selected_hdbscan = hdbscan_metrics.loc[
        hdbscan_metrics["is_selected"].astype(bool)
    ]
    if len(selected_hdbscan) > 1:
        raise ValueError("HDBSCAN metrics contain multiple selected configurations")
    if hdbscan_metrics.empty:
        raise ValueError("HDBSCAN metrics must contain at least one configuration")
    if selected_hdbscan.empty:
        diagnostic = hdbscan_metrics.copy()
        if "fit_status" in diagnostic.columns and diagnostic["fit_status"].eq("ok").any():
            diagnostic = diagnostic.loc[diagnostic["fit_status"].eq("ok")]
        sort_columns = [
            column
            for column in ("coverage", "mean_persistence", "grid_order")
            if column in diagnostic.columns
        ]
        if sort_columns:
            ascending = [column == "grid_order" for column in sort_columns]
            diagnostic = diagnostic.sort_values(
                sort_columns,
                ascending=ascending,
                na_position="last",
            )
        hdbscan_row = diagnostic.iloc[0]
    else:
        hdbscan_row = selected_hdbscan.iloc[0]
    hdbscan_labels = _checked_vector(
        hdbscan_arrays,
        str(hdbscan_row["assignment_key"]),
        length=n_events,
        label="HDBSCAN labels",
    ).astype(np.int64, copy=False)
    hdbscan_probabilities = _checked_vector(
        hdbscan_arrays,
        str(hdbscan_row["probability_key"]),
        length=n_events,
        label="HDBSCAN probabilities",
    ).astype(float, copy=False)
    _validate_probability_array(
        hdbscan_probabilities,
        expected_shape=(n_events,),
        label="selected HDBSCAN probabilities",
    )
    if np.any(hdbscan_probabilities[hdbscan_labels == -1] != 0.0):
        raise ValueError("HDBSCAN noise probabilities must be zero")
    assignments = pd.DataFrame(
        {
            "event_id": identifiers,
            "hdbscan_cluster": hdbscan_labels,
            "membership_probability": hdbscan_probabilities,
            "noise": hdbscan_labels == -1,
            "hdbscan_configuration_id": str(hdbscan_row["configuration_id"]),
            "hdbscan_assignment_role": (
                "smoke_diagnostic_not_final"
                if run_mode == "smoke"
                else (
                    "selected_stable_solution"
                    if not selected_hdbscan.empty
                    else "diagnostic_reference_not_selected"
                )
            ),
        }
    )

    selected_gmm = baseline_metrics.loc[
        baseline_metrics["algorithm"].eq("gmm")
        & baseline_metrics["is_selected"].astype(bool)
    ]
    if len(selected_gmm) > 1:
        raise ValueError("baseline metrics contain multiple selected GMM rows")
    if not selected_gmm.empty:
        row = selected_gmm.iloc[0]
        labels = _checked_vector(
            baseline_arrays,
            str(row["assignment_key"]),
            length=n_events,
            label="selected GMM labels",
        ).astype(np.int64, copy=False)
        probabilities = _checked_vector(
            baseline_arrays,
            str(row["probability_key"]),
            length=n_events,
            label="selected GMM probabilities",
        ).astype(float, copy=False)
        _validate_probability_array(
            probabilities,
            expected_shape=(n_events,),
            label="selected GMM probabilities",
        )
        posterior_key = str(row["posterior_key"])
        if not posterior_key or posterior_key not in baseline_arrays:
            raise ValueError("selected GMM posterior key is absent from assignments")
        posterior = np.asarray(baseline_arrays[posterior_key], dtype=float)
        expected_shape = (n_events, int(row["k"]))
        _validate_probability_array(
            posterior,
            expected_shape=expected_shape,
            label="selected GMM posterior probabilities",
        )
        if not np.allclose(posterior.sum(axis=1), 1.0, rtol=1e-7, atol=1e-9):
            raise ValueError("selected GMM posterior rows must sum to one")
        assignments["gmm_cluster"] = labels
        assignments["gmm_membership_probability"] = probabilities
        np.savez_compressed(
            output_dir / "gmm_selected_posterior.npz",
            event_id=np.asarray(identifiers, dtype=str),
            posterior=posterior,
            assignment_key=np.asarray([str(row["assignment_key"])], dtype=str),
            probability_key=np.asarray([str(row["probability_key"])], dtype=str),
            posterior_key=np.asarray([posterior_key], dtype=str),
        )

    selected_kmeans = baseline_metrics.loc[
        baseline_metrics["algorithm"].eq("kmeans")
        & baseline_metrics["is_selected"].astype(bool)
    ]
    for row in selected_kmeans.itertuples(index=False):
        labels = _checked_vector(
            baseline_arrays,
            str(row.assignment_key),
            length=n_events,
            label=f"selected K-Means K={int(row.k)} labels",
        ).astype(np.int64, copy=False)
        assignments[f"kmeans_k{int(row.k)}_cluster"] = labels
    if len(assignments) != n_events or not assignments["event_id"].is_unique:
        raise RuntimeError("assignment assembly did not preserve one row per event")
    return assignments


def _bootstrap_artifact(metrics: pd.DataFrame) -> pd.DataFrame:
    leading = [
        column
        for column in (
            "configuration_id",
            "min_cluster_size",
            "min_samples",
            "eligible",
            "stable_eligible",
            "selection_status",
            "is_selected",
        )
        if column in metrics.columns
    ]
    bootstrap = [
        column for column in metrics.columns if column.startswith("bootstrap_")
    ]
    return metrics.loc[:, [*leading, *bootstrap]].copy()


def _log_stage(stage: str, **details: object) -> None:
    print(
        json.dumps({"stage": stage, **details}, ensure_ascii=False, sort_keys=True),
        flush=True,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the site7 pre-T1 condition-clustering Pilot end to end"
    )
    parser.add_argument("--events-csv", type=Path, required=True)
    parser.add_argument("--tracks-root", type=Path, required=True)
    parser.add_argument("--audit-csv", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.smoke and args.limit != 50:
        raise ValueError("--smoke requires --limit 50")
    if not args.smoke and args.limit is not None:
        raise ValueError("--limit is allowed only with --smoke")
    if not args.events_csv.is_file():
        raise FileNotFoundError(f"events CSV does not exist: {args.events_csv}")
    if not args.tracks_root.is_dir():
        raise FileNotFoundError(f"tracks root does not exist: {args.tracks_root}")
    if args.audit_csv is not None and not args.audit_csv.is_file():
        raise FileNotFoundError(f"audit CSV does not exist: {args.audit_csv}")

    run_mode = "smoke" if args.smoke else "full"
    _log_stage("read_events", run_mode=run_mode, path=str(args.events_csv))
    all_events = pd.read_csv(args.events_csv, low_memory=False)
    events = select_cluster_events(all_events).reset_index(drop=True)
    if args.smoke:
        events = events.head(50).copy()
        if len(events) != 50:
            raise ValueError("smoke input must contain at least 50 selected events")
    _log_stage("build_features", events=len(events), features=len(FEATURE_COLUMNS))
    raw_features, feature_audit = build_condition_features(events, args.tracks_root)
    observation_status = cluster_features._build_observation_status(events)
    preprocessing_frame = raw_features.merge(
        observation_status,
        on="event_id",
        how="inner",
        validate="one_to_one",
        sort=False,
    )
    state = fit_condition_preprocessor(preprocessing_frame)
    scaled_matrix = transform_condition_features(preprocessing_frame, state)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_features.to_csv(args.output_dir / "feature_matrix_raw.csv", index=False)
    observation_status.to_csv(
        args.output_dir / "feature_observation_status.csv", index=False
    )
    _write_json(args.output_dir / "condition_features_audit.json", feature_audit)
    save_preprocessor(state, args.output_dir / "preprocessor.json")

    event_ids = raw_features["event_id"].astype(str).tolist()
    _log_stage("scan_hdbscan", configurations=len(HDBSCAN_PARAMETER_GRID))
    hdbscan_metrics, hdbscan_arrays = scan_hdbscan(
        scaled_matrix,
        event_ids,
        seed=DEFAULT_SEED,
    )
    selected_hdbscan = hdbscan_metrics.loc[
        hdbscan_metrics["is_selected"].astype(bool)
    ]
    selected_hdbscan_k = (
        int(selected_hdbscan.iloc[0]["n_clusters"])
        if len(selected_hdbscan) == 1
        else None
    )
    if len(selected_hdbscan) > 1:
        raise ValueError("HDBSCAN scan returned multiple selected configurations")
    _log_stage(
        "fit_baselines",
        selected_hdbscan_k=selected_hdbscan_k,
        candidate_k=list(range(2, min(12, len(events) - 1) + 1)),
    )
    candidate_k = list(range(2, min(12, len(events) - 1) + 1))
    baseline_metrics, baseline_arrays = fit_baselines(
        scaled_matrix,
        candidate_k,
        seed=DEFAULT_SEED,
        selected_hdbscan_k=selected_hdbscan_k,
    )
    assignments = _assemble_event_assignments(
        event_ids,
        hdbscan_metrics,
        hdbscan_arrays,
        baseline_metrics,
        baseline_arrays,
        args.output_dir,
        run_mode=run_mode,
    )
    hdbscan_metrics.to_csv(args.output_dir / "hdbscan_grid.csv", index=False)
    _bootstrap_artifact(hdbscan_metrics).to_csv(
        args.output_dir / "bootstrap_stability.csv", index=False
    )
    baseline_metrics.to_csv(args.output_dir / "baselines.csv", index=False)
    assignments.to_csv(args.output_dir / "assignments.csv", index=False)

    audit_events = (
        pd.read_csv(args.audit_csv, low_memory=False)
        if args.audit_csv is not None
        else None
    )
    _log_stage("write_report", output_dir=str(args.output_dir))
    summary = write_cluster_report(
        args.output_dir,
        events=events,
        raw_features=raw_features,
        scaled_matrix=scaled_matrix,
        assignments=assignments,
        hdbscan_metrics=hdbscan_metrics,
        baselines=baseline_metrics,
        preprocessor=state.to_dict(),
        audit_events=audit_events,
        run_mode=run_mode,
    )
    _log_stage(
        "complete",
        events=len(events),
        noise_count=summary["noise_count"],
        selection_status=summary["selection_status"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
