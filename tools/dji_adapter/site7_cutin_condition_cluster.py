#!/usr/bin/env python3
"""Deterministic clustering discovery and validation for cut-in conditions.

Assignment dictionaries keep each historical configuration key mapped to hard
labels.  Companion ``__probability`` keys contain maximum membership strength;
GMM ``__posterior`` keys additionally contain the complete posterior matrix.
"""

from __future__ import annotations

import json
import math
import warnings
from itertools import combinations
from typing import Mapping, Optional, Sequence

import hdbscan
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture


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
