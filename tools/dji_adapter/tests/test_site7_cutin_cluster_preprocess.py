import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tools.dji_adapter.site7_cutin_cluster_features import FEATURE_COLUMNS
from tools.dji_adapter.site7_cutin_cluster_preprocess import (
    GROUPS,
    fit_condition_preprocessor,
    load_preprocessor,
    save_preprocessor,
    transform_condition_features,
)


ROLES = ("OL", "OF", "TL", "TF")


def make_complete_feature_frame(row_count: int = 5) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for index in range(row_count):
        row: dict[str, object] = {
            "event_id": f"event-{index}",
            "cv_speed_T1": 10.0 + index,
            "tf_speed_T1": 8.0 + 2.0 * index,
            "cv_a_lon_pre1s_median": -1.0 + 0.5 * index,
            "local_density_100m_T1": 20.0 + 5.0 * index,
        }
        for role_index, role in enumerate(ROLES):
            row.update(
                {
                    f"{role}_status": "observed-present",
                    f"{role}_present": 1,
                    f"{role}_clearance_T1": 4.0 + index + role_index,
                    f"{role}_closing_speed_T1": -2.0 + index + role_index,
                    f"{role}_inv_ttc_T1": 0.02 * (index + role_index),
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def test_absent_role_uses_mask_zero_and_neutral_scaled_relations() -> None:
    frame = make_complete_feature_frame()
    frame.loc[
        0,
        [
            "OL_present",
            "OL_clearance_T1",
            "OL_closing_speed_T1",
            "OL_inv_ttc_T1",
        ],
    ] = [0, np.nan, np.nan, np.nan]
    frame.loc[0, "OL_status"] = "observed-absent"

    state = fit_condition_preprocessor(frame)
    matrix = transform_condition_features(frame, state)
    columns = list(state.feature_columns)

    assert matrix[0, columns.index("OL_present")] == 0.0
    assert np.allclose(
        matrix[
            0,
            [
                columns.index("OL_clearance_T1"),
                columns.index("OL_closing_speed_T1"),
                columns.index("OL_inv_ttc_T1"),
            ],
        ],
        0.0,
    )


def test_unobservable_role_uses_neutral_imputation_but_remains_auditable() -> None:
    frame = make_complete_feature_frame()
    frame.loc[
        0,
        [
            "OF_present",
            "OF_clearance_T1",
            "OF_closing_speed_T1",
            "OF_inv_ttc_T1",
        ],
    ] = [0, np.nan, np.nan, np.nan]
    frame.loc[0, "OF_status"] = "unobservable"

    state = fit_condition_preprocessor(frame)
    matrix = transform_condition_features(frame, state)
    columns = list(state.feature_columns)

    assert np.allclose(
        matrix[
            0,
            [
                columns.index("OF_clearance_T1"),
                columns.index("OF_closing_speed_T1"),
                columns.index("OF_inv_ttc_T1"),
            ],
        ],
        0.0,
    )
    assert state.role_status_counts["OF"] == {
        "observed-present": 4,
        "observed-absent": 0,
        "unobservable": 1,
    }
    assert state.role_missingness_policy["unobservable"] == (
        "neutral_scaled_relations_with_separate_status_audit"
    )
    assert state.role_missingness_policy["observed-absent"] == (
        "zero_present_and_neutral_scaled_relations"
    )


def test_transform_order_and_group_weights_follow_the_frozen_contract() -> None:
    frame = make_complete_feature_frame(row_count=101)
    frame["cv_speed_T1"] = np.arange(101, dtype=float)
    frame["OL_clearance_T1"] = np.arange(101, dtype=float)

    state = fit_condition_preprocessor(frame)
    matrix = transform_condition_features(frame, state)
    columns = list(state.feature_columns)

    assert state.p1_caps["cv_speed_T1"] == pytest.approx(1.0)
    assert state.p99_caps["cv_speed_T1"] == pytest.approx(99.0)
    assert state.p1_caps["OL_clearance_T1"] == pytest.approx(math.log(2.0))
    assert state.p99_caps["OL_clearance_T1"] == pytest.approx(math.log(100.0))
    assert state.medians["OL_clearance_T1"] == pytest.approx(math.log(51.0))
    assert state.iqrs["OL_clearance_T1"] == pytest.approx(
        math.log(76.0) - math.log(26.0)
    )
    expected_clearance = (
        (math.log(2.0) - math.log(51.0))
        / (math.log(76.0) - math.log(26.0))
        * 0.5
    )
    assert matrix[0, columns.index("OL_clearance_T1")] == pytest.approx(
        expected_clearance
    )
    assert matrix[0, columns.index("OL_present")] == pytest.approx(0.5)
    assert state.weights["cv_speed_T1"] == pytest.approx(1.0 / math.sqrt(3.0))
    assert state.weights["local_density_100m_T1"] == 1.0
    assert state.weights["OL_present"] == 0.5
    assert tuple(column for group in GROUPS.values() for column in group) == FEATURE_COLUMNS


def test_inverse_ttc_has_only_an_upper_tail_cap() -> None:
    frame = make_complete_feature_frame(row_count=101)
    frame["TF_inv_ttc_T1"] = np.linspace(0.0, 1.0, 101)

    state = fit_condition_preprocessor(frame)

    assert "TF_inv_ttc_T1" not in state.p1_caps
    assert "TF_inv_ttc_T1" not in state.p99_caps
    assert state.inv_ttc_p99_caps["TF_inv_ttc_T1"] == pytest.approx(0.99)


def test_zero_iqr_uses_unit_scale_and_is_recorded() -> None:
    frame = make_complete_feature_frame()
    frame["local_density_100m_T1"] = 12.0

    state = fit_condition_preprocessor(frame)
    matrix = transform_condition_features(frame, state)

    assert state.iqrs["local_density_100m_T1"] == 1.0
    assert "local_density_100m_T1" in state.constant_features
    assert np.all(matrix[:, list(state.feature_columns).index("local_density_100m_T1")] == 0.0)


def test_all_missing_continuous_feature_has_deterministic_fallback() -> None:
    frame = make_complete_feature_frame()
    frame["cv_a_lon_pre1s_median"] = np.nan

    state = fit_condition_preprocessor(frame)
    matrix = transform_condition_features(frame, state)
    index = list(state.feature_columns).index("cv_a_lon_pre1s_median")

    assert state.p1_caps["cv_a_lon_pre1s_median"] == 0.0
    assert state.p99_caps["cv_a_lon_pre1s_median"] == 0.0
    assert state.medians["cv_a_lon_pre1s_median"] == 0.0
    assert state.iqrs["cv_a_lon_pre1s_median"] == 1.0
    assert state.imputation_values["cv_a_lon_pre1s_median"] == 0.0
    assert "cv_a_lon_pre1s_median" in state.constant_features
    assert np.all(matrix[:, index] == 0.0)


def test_preprocessor_round_trip_is_exact_and_json_is_byte_stable(
    tmp_path: Path,
) -> None:
    frame = make_complete_feature_frame()
    frame.loc[0, "cv_a_lon_pre1s_median"] = np.nan
    state = fit_condition_preprocessor(frame)
    expected = transform_condition_features(frame, state)
    first_path = tmp_path / "preprocessor.json"
    second_path = tmp_path / "preprocessor-copy.json"

    save_preprocessor(state, first_path)
    save_preprocessor(state, second_path)
    loaded = load_preprocessor(first_path)
    actual = transform_condition_features(frame, loaded)

    assert np.array_equal(expected, actual)
    assert loaded == state
    assert first_path.read_bytes() == second_path.read_bytes()
    assert "NaN" not in first_path.read_text(encoding="utf-8")
    assert json.loads(first_path.read_text(encoding="utf-8"))["feature_columns"] == list(
        FEATURE_COLUMNS
    )


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda frame: frame.drop(columns=["TF_status"]), "Missing required columns"),
        (
            lambda frame: pd.concat([frame, frame.iloc[[0]]], ignore_index=True),
            "Duplicate event_id",
        ),
        (
            lambda frame: frame.assign(
                cv_speed_T1=[np.inf, *frame["cv_speed_T1"].iloc[1:]]
            ),
            "infinite",
        ),
        (
            lambda frame: frame.assign(
                OL_status=["observed-absent", *frame["OL_status"].iloc[1:]]
            ),
            "conflicts with OL_present",
        ),
    ],
)
def test_fit_rejects_invalid_input(mutate, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        fit_condition_preprocessor(mutate(make_complete_feature_frame()))


def test_transform_rejects_non_positive_iqr_state(tmp_path: Path) -> None:
    frame = make_complete_feature_frame()
    path = tmp_path / "preprocessor.json"
    save_preprocessor(fit_condition_preprocessor(frame), path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["iqrs"]["cv_speed_T1"] = 0.0
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="non-positive IQR"):
        load_preprocessor(path)


def test_load_rejects_tampered_group_weight(tmp_path: Path) -> None:
    frame = make_complete_feature_frame()
    path = tmp_path / "preprocessor.json"
    save_preprocessor(fit_condition_preprocessor(frame), path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["weights"]["OL_present"] = 123.0
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="weights do not match frozen groups"):
        load_preprocessor(path)


def test_fit_event_count_is_serialized_and_round_trips(tmp_path: Path) -> None:
    frame = make_complete_feature_frame()
    path = tmp_path / "preprocessor.json"
    state = fit_condition_preprocessor(frame)
    save_preprocessor(state, path)

    assert state.fit_event_count == 5
    assert json.loads(path.read_text(encoding="utf-8"))["fit_event_count"] == 5
    assert load_preprocessor(path).fit_event_count == 5


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda payload: payload.__setitem__("schema_version", True),
            "schema_version must be an integer",
        ),
        (
            lambda payload: payload["log_clearance_flags"].__setitem__(
                "OL_clearance_T1", "false"
            ),
            "log_clearance_flags values must be booleans",
        ),
        (
            lambda payload: payload["medians"].__setitem__(
                "cv_speed_T1", str(payload["medians"]["cv_speed_T1"])
            ),
            "medians values must be numbers",
        ),
        (
            lambda payload: payload["role_status_counts"]["OL"].__setitem__(
                "observed-present", 5.0
            ),
            "role_status_counts values must be integers",
        ),
    ],
)
def test_load_rejects_json_scalar_type_coercion(
    tmp_path: Path,
    mutate,
    message: str,
) -> None:
    path = tmp_path / "preprocessor.json"
    save_preprocessor(fit_condition_preprocessor(make_complete_feature_frame()), path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    mutate(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_preprocessor(path)


def test_load_rejects_role_count_total_inconsistent_with_fit_count(
    tmp_path: Path,
) -> None:
    path = tmp_path / "preprocessor.json"
    save_preprocessor(fit_condition_preprocessor(make_complete_feature_frame()), path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["fit_event_count"] = 5
    payload["role_status_counts"]["OF"]["observed-present"] = 4
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="must sum to fit_event_count"):
        load_preprocessor(path)


def test_load_rejects_duplicate_constant_features(tmp_path: Path) -> None:
    frame = make_complete_feature_frame()
    frame["local_density_100m_T1"] = 12.0
    path = tmp_path / "preprocessor.json"
    save_preprocessor(fit_condition_preprocessor(frame), path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["constant_features"] = [
        "local_density_100m_T1",
        "local_density_100m_T1",
    ]
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="constant_features must be unique"):
        load_preprocessor(path)


def test_load_rejects_constant_feature_without_unit_iqr_fallback(
    tmp_path: Path,
) -> None:
    path = tmp_path / "preprocessor.json"
    save_preprocessor(fit_condition_preprocessor(make_complete_feature_frame()), path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["constant_features"] = ["cv_speed_T1"]
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="must use unit IQR fallback"):
        load_preprocessor(path)


def test_load_rejects_constant_features_out_of_feature_order(tmp_path: Path) -> None:
    frame = make_complete_feature_frame()
    frame["cv_a_lon_pre1s_median"] = 1.0
    frame["local_density_100m_T1"] = 12.0
    path = tmp_path / "preprocessor.json"
    save_preprocessor(fit_condition_preprocessor(frame), path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["constant_features"] = list(reversed(payload["constant_features"]))
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="constant_features must follow feature order"):
        load_preprocessor(path)
