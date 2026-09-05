#!/usr/bin/env python3
"""Reproducible robust preprocessing for site7 cut-in condition features."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from tools.dji_adapter.site7_cutin_cluster_features import FEATURE_COLUMNS


ROLES = ("OL", "OF", "TL", "TF")
ROLE_STATUSES = ("observed-present", "observed-absent", "unobservable")
STATUS_COLUMNS = tuple(f"{role}_status" for role in ROLES)
PRESENT_COLUMNS = tuple(f"{role}_present" for role in ROLES)
CLEARANCE_COLUMNS = tuple(f"{role}_clearance_T1" for role in ROLES)
INV_TTC_COLUMNS = tuple(f"{role}_inv_ttc_T1" for role in ROLES)
CONTINUOUS_COLUMNS = tuple(
    column for column in FEATURE_COLUMNS if column not in PRESENT_COLUMNS
)
NON_INV_TTC_CONTINUOUS_COLUMNS = tuple(
    column for column in CONTINUOUS_COLUMNS if column not in INV_TTC_COLUMNS
)

GROUPS: dict[str, tuple[str, ...]] = {
    "kinematics": (
        "cv_speed_T1",
        "tf_speed_T1",
        "cv_a_lon_pre1s_median",
    ),
    "density": ("local_density_100m_T1",),
    "OL": tuple(column for column in FEATURE_COLUMNS if column.startswith("OL_")),
    "OF": tuple(column for column in FEATURE_COLUMNS if column.startswith("OF_")),
    "TL": tuple(column for column in FEATURE_COLUMNS if column.startswith("TL_")),
    "TF": tuple(column for column in FEATURE_COLUMNS if column.startswith("TF_")),
}

ROLE_MISSINGNESS_POLICY = {
    "observed-present": "actual_relations",
    "observed-absent": "zero_present_and_neutral_scaled_relations",
    "unobservable": "neutral_scaled_relations_with_separate_status_audit",
}


@dataclass(frozen=True)
class PreprocessorState:
    """Frozen fit parameters and missingness audit for one training split."""

    schema_version: int
    fit_event_count: int
    feature_columns: tuple[str, ...]
    p1_caps: dict[str, float]
    p99_caps: dict[str, float]
    inv_ttc_p99_caps: dict[str, float]
    medians: dict[str, float]
    iqrs: dict[str, float]
    log_clearance_flags: dict[str, bool]
    imputation_values: dict[str, float]
    weights: dict[str, float]
    constant_features: tuple[str, ...]
    role_status_counts: dict[str, dict[str, int]]
    role_missingness_policy: dict[str, str]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible representation with explicit feature order."""
        return {
            "schema_version": self.schema_version,
            "fit_event_count": self.fit_event_count,
            "feature_columns": list(self.feature_columns),
            "p1_caps": dict(self.p1_caps),
            "p99_caps": dict(self.p99_caps),
            "inv_ttc_p99_caps": dict(self.inv_ttc_p99_caps),
            "medians": dict(self.medians),
            "iqrs": dict(self.iqrs),
            "log_clearance_flags": dict(self.log_clearance_flags),
            "imputation_values": dict(self.imputation_values),
            "weights": dict(self.weights),
            "constant_features": list(self.constant_features),
            "role_status_counts": {
                role: dict(counts) for role, counts in self.role_status_counts.items()
            },
            "role_missingness_policy": dict(self.role_missingness_policy),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PreprocessorState":
        """Construct state from decoded JSON without coercing invalid types."""
        try:
            _validate_json_object(payload, "preprocessor state")
            expected_fields = {
                "schema_version",
                "fit_event_count",
                "feature_columns",
                "p1_caps",
                "p99_caps",
                "inv_ttc_p99_caps",
                "medians",
                "iqrs",
                "log_clearance_flags",
                "imputation_values",
                "weights",
                "constant_features",
                "role_status_counts",
                "role_missingness_policy",
            }
            actual_fields = set(payload)
            if actual_fields != expected_fields:
                raise ValueError(
                    "preprocessor state fields differ from schema: "
                    f"missing={sorted(expected_fields - actual_fields)}, "
                    f"extra={sorted(actual_fields - expected_fields)}"
                )
            state = cls(
                schema_version=_strict_integer(
                    payload["schema_version"], "schema_version"
                ),
                fit_event_count=_strict_integer(
                    payload["fit_event_count"], "fit_event_count"
                ),
                feature_columns=_strict_string_sequence(
                    payload["feature_columns"], "feature_columns"
                ),
                p1_caps=_strict_float_mapping(payload["p1_caps"], "p1_caps"),
                p99_caps=_strict_float_mapping(payload["p99_caps"], "p99_caps"),
                inv_ttc_p99_caps=_strict_float_mapping(
                    payload["inv_ttc_p99_caps"], "inv_ttc_p99_caps"
                ),
                medians=_strict_float_mapping(payload["medians"], "medians"),
                iqrs=_strict_float_mapping(payload["iqrs"], "iqrs"),
                log_clearance_flags=_strict_bool_mapping(
                    payload["log_clearance_flags"], "log_clearance_flags"
                ),
                imputation_values=_strict_float_mapping(
                    payload["imputation_values"], "imputation_values"
                ),
                weights=_strict_float_mapping(payload["weights"], "weights"),
                constant_features=_strict_string_sequence(
                    payload["constant_features"], "constant_features"
                ),
                role_status_counts=_strict_role_status_counts(
                    payload["role_status_counts"]
                ),
                role_missingness_policy=_strict_string_mapping(
                    payload["role_missingness_policy"],
                    "role_missingness_policy",
                ),
            )
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid preprocessor state: {error}") from error
        _validate_state(state)
        return state


def _validate_json_object(value: object, name: str) -> None:
    if type(value) is not dict:
        raise ValueError(f"{name} must be an object")
    if any(type(key) is not str for key in value):
        raise ValueError(f"{name} keys must be strings")


def _strict_integer(value: object, name: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    return value


def _strict_string_sequence(value: object, name: str) -> tuple[str, ...]:
    if type(value) is not list:
        raise ValueError(f"{name} must be an array")
    if any(type(item) is not str for item in value):
        raise ValueError(f"{name} values must be strings")
    return tuple(value)


def _strict_float_mapping(value: object, name: str) -> dict[str, float]:
    _validate_json_object(value, name)
    if any(type(item) not in (int, float) for item in value.values()):
        raise ValueError(f"{name} values must be numbers")
    return {key: float(item) for key, item in value.items()}


def _strict_bool_mapping(value: object, name: str) -> dict[str, bool]:
    _validate_json_object(value, name)
    if any(type(item) is not bool for item in value.values()):
        raise ValueError(f"{name} values must be booleans")
    return dict(value)


def _strict_string_mapping(value: object, name: str) -> dict[str, str]:
    _validate_json_object(value, name)
    if any(type(item) is not str for item in value.values()):
        raise ValueError(f"{name} values must be strings")
    return dict(value)


def _strict_role_status_counts(value: object) -> dict[str, dict[str, int]]:
    name = "role_status_counts"
    _validate_json_object(value, name)
    result: dict[str, dict[str, int]] = {}
    for role, counts in value.items():
        _validate_json_object(counts, f"{name}.{role}")
        if any(type(count) is not int for count in counts.values()):
            raise ValueError(f"{name} values must be integers")
        result[role] = dict(counts)
    return result


def _require_columns(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _numeric_series(frame: pd.DataFrame, column: str) -> pd.Series:
    raw = frame[column]
    numeric = pd.to_numeric(raw, errors="coerce").astype(float)
    non_numeric = raw.notna() & numeric.isna()
    if non_numeric.any():
        raise ValueError(f"Feature {column} contains non-numeric values")
    if np.isinf(numeric.to_numpy(dtype=float)).any():
        raise ValueError(f"Feature {column} contains infinite values")
    return numeric


def _prepare_frame(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    _require_columns(frame, ("event_id", *STATUS_COLUMNS, *FEATURE_COLUMNS))
    if frame.empty:
        raise ValueError("Preprocessor input must contain at least one event")
    if frame["event_id"].isna().any():
        raise ValueError("event_id must be non-null")
    duplicate_mask = frame["event_id"].duplicated(keep=False)
    if duplicate_mask.any():
        duplicate_ids = (
            frame.loc[duplicate_mask, "event_id"].astype(str).unique().tolist()
        )
        raise ValueError(f"Duplicate event_id values: {duplicate_ids[:5]}")

    prepared = pd.DataFrame(index=frame.index)
    for column in FEATURE_COLUMNS:
        prepared[column] = _numeric_series(frame, column)

    role_status_counts: dict[str, dict[str, int]] = {}
    for role in ROLES:
        status_column = f"{role}_status"
        statuses = frame[status_column].astype("string")
        invalid = statuses.isna() | ~statuses.isin(ROLE_STATUSES)
        if invalid.any():
            values = frame.loc[invalid, status_column].astype(str).unique().tolist()
            raise ValueError(f"Invalid {status_column} values: {values[:5]}")

        counts = statuses.value_counts()
        role_status_counts[role] = {
            status: int(counts.get(status, 0)) for status in ROLE_STATUSES
        }
        present_column = f"{role}_present"
        expected_present = statuses.eq("observed-present").astype(float)
        actual_present = prepared[present_column]
        mismatch = actual_present.isna() | actual_present.ne(expected_present)
        if mismatch.any():
            raise ValueError(f"{status_column} conflicts with {present_column}")

        relation_columns = (
            f"{role}_clearance_T1",
            f"{role}_closing_speed_T1",
            f"{role}_inv_ttc_T1",
        )
        present = statuses.eq("observed-present")
        missing_role = ~present
        for column in relation_columns:
            if prepared.loc[present, column].isna().any():
                raise ValueError(
                    f"{status_column}=observed-present requires finite {column}"
                )
            if prepared.loc[missing_role, column].notna().any():
                raise ValueError(
                    f"{status_column} missing role conflicts with finite {column}"
                )
            prepared.loc[missing_role, column] = np.nan

    return prepared.loc[:, list(FEATURE_COLUMNS)], role_status_counts


def _apply_log_clearance(prepared: pd.DataFrame) -> pd.DataFrame:
    transformed = prepared.copy()
    for column in CLEARANCE_COLUMNS:
        values = transformed[column].to_numpy(dtype=float)
        transformed[column] = np.log1p(np.maximum(values, 0.0))
    return transformed


def _finite_values(series: pd.Series) -> np.ndarray:
    values = series.to_numpy(dtype=float)
    return values[np.isfinite(values)]


def _feature_weights() -> dict[str, float]:
    weights: dict[str, float] = {}
    for columns in GROUPS.values():
        weight = 1.0 / math.sqrt(len(columns))
        for column in columns:
            weights[column] = weight
    if tuple(column for columns in GROUPS.values() for column in columns) != FEATURE_COLUMNS:
        raise RuntimeError("GROUPS must cover FEATURE_COLUMNS exactly and in order")
    return weights


def fit_condition_preprocessor(frame: pd.DataFrame) -> PreprocessorState:
    """Fit clipping and robust-scaling parameters on one development frame."""
    prepared, role_status_counts = _prepare_frame(frame)
    transformed = _apply_log_clearance(prepared)

    p1_caps: dict[str, float] = {}
    p99_caps: dict[str, float] = {}
    inv_ttc_p99_caps: dict[str, float] = {}
    medians: dict[str, float] = {}
    iqrs: dict[str, float] = {}
    constant_features: list[str] = []

    for column in CONTINUOUS_COLUMNS:
        finite = _finite_values(transformed[column])
        if finite.size == 0:
            if column in INV_TTC_COLUMNS:
                inv_ttc_p99_caps[column] = 0.0
            else:
                p1_caps[column] = 0.0
                p99_caps[column] = 0.0
            medians[column] = 0.0
            iqrs[column] = 1.0
            constant_features.append(column)
            continue

        if column in INV_TTC_COLUMNS:
            upper = float(np.percentile(finite, 99.0))
            inv_ttc_p99_caps[column] = upper
            clipped = np.minimum(finite, upper)
        else:
            lower, upper = np.percentile(finite, [1.0, 99.0])
            p1_caps[column] = float(lower)
            p99_caps[column] = float(upper)
            clipped = np.clip(finite, lower, upper)

        median = float(np.median(clipped))
        q25, q75 = np.percentile(clipped, [25.0, 75.0])
        iqr = float(q75 - q25)
        medians[column] = median
        if not math.isfinite(iqr) or iqr <= 0.0:
            iqrs[column] = 1.0
            constant_features.append(column)
        else:
            iqrs[column] = iqr

    state = PreprocessorState(
        schema_version=1,
        fit_event_count=len(frame),
        feature_columns=FEATURE_COLUMNS,
        p1_caps=p1_caps,
        p99_caps=p99_caps,
        inv_ttc_p99_caps=inv_ttc_p99_caps,
        medians=medians,
        iqrs=iqrs,
        log_clearance_flags={
            column: column in CLEARANCE_COLUMNS for column in CONTINUOUS_COLUMNS
        },
        imputation_values={column: 0.0 for column in CONTINUOUS_COLUMNS},
        weights=_feature_weights(),
        constant_features=tuple(constant_features),
        role_status_counts=role_status_counts,
        role_missingness_policy=dict(ROLE_MISSINGNESS_POLICY),
    )
    _validate_state(state)
    return state


def _validate_mapping_keys(
    name: str,
    values: Mapping[str, object],
    expected_columns: Sequence[str],
) -> None:
    actual = set(values)
    expected = set(expected_columns)
    if actual != expected:
        raise ValueError(
            f"Invalid {name} keys: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )


def _validate_finite_mapping(name: str, values: Mapping[str, float]) -> None:
    invalid = [key for key, value in values.items() if not math.isfinite(float(value))]
    if invalid:
        raise ValueError(f"Invalid non-finite {name}: {invalid}")


def _validate_state(state: PreprocessorState) -> None:
    if type(state.schema_version) is not int:
        raise ValueError("schema_version must be an integer")
    if type(state.fit_event_count) is not int:
        raise ValueError("fit_event_count must be an integer")
    if state.schema_version != 1:
        raise ValueError(f"Unsupported preprocessor schema_version: {state.schema_version}")
    if state.fit_event_count <= 0:
        raise ValueError("fit_event_count must be positive")
    if state.feature_columns != FEATURE_COLUMNS:
        raise ValueError("Preprocessor feature order does not match FEATURE_COLUMNS")

    expected_mappings = (
        ("p1_caps", state.p1_caps, NON_INV_TTC_CONTINUOUS_COLUMNS),
        ("p99_caps", state.p99_caps, NON_INV_TTC_CONTINUOUS_COLUMNS),
        ("inv_ttc_p99_caps", state.inv_ttc_p99_caps, INV_TTC_COLUMNS),
        ("medians", state.medians, CONTINUOUS_COLUMNS),
        ("iqrs", state.iqrs, CONTINUOUS_COLUMNS),
        ("log_clearance_flags", state.log_clearance_flags, CONTINUOUS_COLUMNS),
        ("imputation_values", state.imputation_values, CONTINUOUS_COLUMNS),
        ("weights", state.weights, FEATURE_COLUMNS),
    )
    for name, values, expected_columns in expected_mappings:
        _validate_mapping_keys(name, values, expected_columns)

    for name, values in (
        ("p1_caps", state.p1_caps),
        ("p99_caps", state.p99_caps),
        ("inv_ttc_p99_caps", state.inv_ttc_p99_caps),
        ("medians", state.medians),
        ("iqrs", state.iqrs),
        ("imputation_values", state.imputation_values),
        ("weights", state.weights),
    ):
        _validate_finite_mapping(name, values)
    expected_weights = _feature_weights()
    mismatched_weights = [
        column
        for column in FEATURE_COLUMNS
        if not math.isclose(
            state.weights[column],
            expected_weights[column],
            rel_tol=1e-12,
            abs_tol=1e-15,
        )
    ]
    if mismatched_weights:
        raise ValueError(
            f"Preprocessor weights do not match frozen groups: {mismatched_weights}"
        )
    invalid_iqrs = [column for column, value in state.iqrs.items() if value <= 0.0]
    if invalid_iqrs:
        raise ValueError(f"Preprocessor state has non-positive IQR: {invalid_iqrs}")
    reversed_caps = [
        column
        for column in NON_INV_TTC_CONTINUOUS_COLUMNS
        if state.p1_caps[column] > state.p99_caps[column]
    ]
    if reversed_caps:
        raise ValueError(f"Preprocessor state has reversed caps: {reversed_caps}")
    if any(state.imputation_values[column] != 0.0 for column in CONTINUOUS_COLUMNS):
        raise ValueError("Preprocessor imputation values must be scaled-space zero")
    if state.log_clearance_flags != {
        column: column in CLEARANCE_COLUMNS for column in CONTINUOUS_COLUMNS
    }:
        raise ValueError("Preprocessor log-clearance flags do not match the contract")
    if len(state.constant_features) != len(set(state.constant_features)):
        raise ValueError("constant_features must be unique")
    if not set(state.constant_features).issubset(CONTINUOUS_COLUMNS):
        raise ValueError("constant_features contains a non-continuous feature")
    expected_constant_order = tuple(
        column for column in FEATURE_COLUMNS if column in set(state.constant_features)
    )
    if state.constant_features != expected_constant_order:
        raise ValueError("constant_features must follow feature order")
    invalid_constant_scales = [
        column for column in state.constant_features if state.iqrs[column] != 1.0
    ]
    if invalid_constant_scales:
        raise ValueError(
            "constant_features must use unit IQR fallback: "
            f"{invalid_constant_scales}"
        )
    if set(state.role_status_counts) != set(ROLES):
        raise ValueError("role_status_counts must contain all four roles")
    for role, counts in state.role_status_counts.items():
        if set(counts) != set(ROLE_STATUSES):
            raise ValueError(f"Invalid role_status_counts for {role}")
        if any(type(count) is not int for count in counts.values()):
            raise ValueError("role_status_counts values must be integers")
        if any(count < 0 for count in counts.values()):
            raise ValueError(f"Invalid role_status_counts for {role}")
        if sum(counts.values()) != state.fit_event_count:
            raise ValueError(
                f"role_status_counts for {role} must sum to fit_event_count"
            )
    if state.role_missingness_policy != ROLE_MISSINGNESS_POLICY:
        raise ValueError("role_missingness_policy does not match the contract")


def transform_condition_features(
    frame: pd.DataFrame,
    state: PreprocessorState,
) -> np.ndarray:
    """Apply the frozen role-aware transform and return a finite 20-D matrix."""
    _validate_state(state)
    prepared, _ = _prepare_frame(frame)
    transformed = _apply_log_clearance(prepared)

    for column in CONTINUOUS_COLUMNS:
        values = transformed[column].to_numpy(dtype=float)
        if column in INV_TTC_COLUMNS:
            values = np.minimum(values, state.inv_ttc_p99_caps[column])
        else:
            values = np.clip(values, state.p1_caps[column], state.p99_caps[column])
        values = (values - state.medians[column]) / state.iqrs[column]
        transformed[column] = np.where(
            np.isnan(values), state.imputation_values[column], values
        )

    matrix = transformed.loc[:, list(state.feature_columns)].to_numpy(dtype=float)
    weights = np.asarray(
        [state.weights[column] for column in state.feature_columns], dtype=float
    )
    matrix = matrix * weights
    if not np.isfinite(matrix).all():
        raise ValueError("Preprocessing produced infinite or non-finite transformed values")
    return matrix


def save_preprocessor(state: PreprocessorState, path: Path) -> None:
    """Write state as deterministic, strict JSON."""
    _validate_state(state)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(
            state.to_dict(),
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def load_preprocessor(path: Path) -> PreprocessorState:
    """Load and validate a serialized preprocessing state."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot load preprocessor state: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError("Invalid preprocessor state: top-level JSON must be an object")
    return PreprocessorState.from_dict(payload)
