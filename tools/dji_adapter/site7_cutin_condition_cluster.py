#!/usr/bin/env python3
"""Deterministic clustering discovery and validation for cut-in conditions."""

from __future__ import annotations

import json
import math
from itertools import combinations
from typing import Mapping, Optional, Sequence

import hdbscan
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture


DEFAULT_SEED = 20260905
SILHOUETTE_SAMPLE_LIMIT = 5_000
BOOTSTRAP_REPEATS = 5
BOOTSTRAP_FRACTION = 0.80
HDBSCAN_PARAMETER_GRID: tuple[tuple[int, int], ...] = tuple(
    (min_cluster_size, min_samples)
    for min_cluster_size in (50, 100, 200, 400)
    for min_samples in (10, 20, 50)
)

_HDBSCAN_METRIC_COLUMNS = (
    "grid_order",
    "configuration_id",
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
    "bootstrap_pair_count",
    "bootstrap_mean_overlap",
    "bootstrap_min_overlap",
    "bootstrap_mean_ari",
    "bootstrap_min_ari",
    "bootstrap_ari_std",
    "bootstrap_fit_error_count",
    "selection_status",
    "is_selected",
)

_BASELINE_METRIC_COLUMNS = (
    "algorithm",
    "k",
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
) -> tuple[np.ndarray, np.ndarray, str, str]:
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
        persistence = np.asarray(model.cluster_persistence_, dtype=float)
        return labels, persistence, "ok", ""
    except (MemoryError, RuntimeError, ValueError) as error:
        labels = np.full(len(matrix), -1, dtype=np.int64)
        return labels, np.empty(0, dtype=float), "error", (
            f"{type(error).__name__}: {error}"
        )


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
    return {
        "grid_order": grid_order,
        "configuration_id": _configuration_id(params),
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
        "bootstrap_repeats": 0.0,
        "bootstrap_sample_fraction": BOOTSTRAP_FRACTION,
        "bootstrap_sample_size": 0.0,
        "bootstrap_pair_count": 0.0,
        "bootstrap_mean_overlap": float("nan"),
        "bootstrap_min_overlap": float("nan"),
        "bootstrap_mean_ari": float("nan"),
        "bootstrap_min_ari": float("nan"),
        "bootstrap_ari_std": float("nan"),
        "bootstrap_fit_error_count": 0.0,
        "selection_status": "",
        "is_selected": False,
    }


def bootstrap_stability(
    matrix: np.ndarray,
    params: Mapping[str, int],
    seed: int = DEFAULT_SEED,
) -> dict[str, float]:
    """Measure five-refit HDBSCAN agreement on overlapping 80% subsamples."""
    values = _validate_matrix(matrix)
    validated_params = _validate_parameter_grid([params])[0]
    sample_size = min(
        len(values),
        max(2, int(math.floor(BOOTSTRAP_FRACTION * len(values)))),
    )
    rng = np.random.default_rng(seed)
    refits: list[tuple[np.ndarray, np.ndarray]] = []
    fit_error_count = 0
    for _ in range(BOOTSTRAP_REPEATS):
        sample_indices = np.sort(
            rng.choice(len(values), size=sample_size, replace=False)
        )
        labels, _, fit_status, _ = _fit_hdbscan(
            values[sample_indices],
            validated_params,
        )
        fit_error_count += int(fit_status != "ok")
        refits.append((sample_indices, labels))

    aris: list[float] = []
    overlaps: list[int] = []
    for (first_indices, first_labels), (second_indices, second_labels) in combinations(
        refits,
        2,
    ):
        overlap, first_positions, second_positions = np.intersect1d(
            first_indices,
            second_indices,
            assume_unique=True,
            return_indices=True,
        )
        overlaps.append(len(overlap))
        if len(overlap) >= 2:
            aris.append(
                float(
                    adjusted_rand_score(
                        first_labels[first_positions],
                        second_labels[second_positions],
                    )
                )
            )

    return {
        "bootstrap_repeats": float(BOOTSTRAP_REPEATS),
        "bootstrap_sample_fraction": BOOTSTRAP_FRACTION,
        "bootstrap_sample_size": float(sample_size),
        "bootstrap_pair_count": float(len(aris)),
        "bootstrap_mean_overlap": (
            float(np.mean(overlaps)) if overlaps else float("nan")
        ),
        "bootstrap_min_overlap": (
            float(min(overlaps)) if overlaps else float("nan")
        ),
        "bootstrap_mean_ari": float(np.mean(aris)) if aris else float("nan"),
        "bootstrap_min_ari": float(min(aris)) if aris else float("nan"),
        "bootstrap_ari_std": float(np.std(aris)) if aris else float("nan"),
        "bootstrap_fit_error_count": float(fit_error_count),
    }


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
        labels, persistence, fit_status, error_message = _fit_hdbscan(values, params)
        configuration_id = _configuration_id(params)
        assignments[configuration_id] = labels.copy()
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

    bootstrapped = metrics.loc[metrics["bootstrap_pair_count"].gt(0)].sort_values(
        [
            "bootstrap_mean_ari",
            "mean_persistence",
            "coverage",
            "grid_order",
        ],
        ascending=[False, False, False, True],
        na_position="last",
    )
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
    if any(k > n_events for k in candidates):
        raise ValueError("candidate_k values cannot exceed the number of events")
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
    return {
        "algorithm": algorithm,
        "k": k,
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
            or selected_hdbscan_k > len(values)
        ):
            raise ValueError(
                "selected_hdbscan_k must be an integer in [2, 12] that does not "
                "exceed the number of events"
            )

    rows: list[dict[str, object]] = []
    assignments: dict[str, np.ndarray] = {}
    successful_gmms: list[tuple[int, float, int]] = []
    for k in candidates:
        key = f"gmm_k{k}"
        try:
            model = GaussianMixture(
                n_components=k,
                covariance_type="full",
                random_state=seed,
                n_init=3,
                reg_covar=1e-6,
            )
            labels = np.asarray(model.fit_predict(values), dtype=np.int64)
            bic = float(model.bic(values))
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
                selection_basis="bic_candidate",
            )
            successful_gmms.append((k, bic, len(rows)))
        except (MemoryError, RuntimeError, ValueError, np.linalg.LinAlgError) as error:
            labels = np.full(len(values), -1, dtype=np.int64)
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
        rows.append(row)

    if successful_gmms:
        selected_gmm_k, _, selected_row_index = min(
            successful_gmms,
            key=lambda item: (item[1], item[0]),
        )
        rows[selected_row_index]["is_selected"] = True
        rows[selected_row_index]["selection_basis"] = "lowest_bic"
        kmeans_targets = [selected_gmm_k]
        if (
            selected_hdbscan_k is not None
            and selected_hdbscan_k != selected_gmm_k
        ):
            kmeans_targets.append(selected_hdbscan_k)

        for k in kmeans_targets:
            selection_basis = (
                "gmm_bic_selected_k"
                if k == selected_gmm_k
                else "hdbscan_selected_k"
            )
            key = f"kmeans_k{k}"
            try:
                model = KMeans(
                    n_clusters=k,
                    random_state=seed,
                    n_init=20,
                )
                labels = np.asarray(model.fit_predict(values), dtype=np.int64)
                row = _baseline_row(
                    algorithm="kmeans",
                    k=k,
                    seed=seed,
                    n_events=len(values),
                    labels=labels,
                    inertia=float(model.inertia_),
                    silhouette=_sampled_silhouette(
                        values,
                        labels,
                        seed,
                        exclude_noise=False,
                    ),
                    selection_basis=selection_basis,
                    is_selected=True,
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
                    is_selected=True,
                )
            assignments[key] = labels.copy()
            rows.append(row)

    return pd.DataFrame(rows, columns=_BASELINE_METRIC_COLUMNS), assignments
