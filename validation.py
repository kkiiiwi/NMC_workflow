"""独立的 NMC 留一 Checkup 验证；所有输入均由调用者提供。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.spatial import QhullError


PARAMETER_COLUMNS = ["R0_ohm", "R1_ohm", "R2_ohm", "tau1_s", "tau2_s"]
PATH_BY_SWEEP = {1.0: "descending", 2.0: "ascending"}


@dataclass
class LocoResult:
    """各路径的指标、参数曲面审计记录和完整电压曲线。"""

    metrics: pd.DataFrame
    audit: pd.DataFrame
    curves: dict[tuple[float, str], pd.DataFrame]


def _require_columns(frame: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    """在进入算法前检查缺失字段。"""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame")
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")


def _cell_rows(frame: pd.DataFrame, cell_id: str) -> pd.DataFrame:
    """无电池编号列的表视为调用者提供的单电池数据。"""
    if "cell_id" in frame.columns:
        return frame.loc[frame["cell_id"].astype(str).eq(str(cell_id))].copy()
    return frame.copy()


def prepare_soh(soh: pd.DataFrame, cell_id: str) -> pd.DataFrame:
    """按每个 Checkup 最后一次容量测量取得 SOH，与原流程一致。"""
    _require_columns(soh, ["TestIndex", "SOH"], "soh")
    rows = _cell_rows(soh, cell_id)
    numeric = ["TestIndex", "SOH"]
    if "Test_Time[s]" in rows:
        numeric.append("Test_Time[s]")
    for column in numeric:
        rows[column] = pd.to_numeric(rows[column], errors="coerce")
    rows = rows.loc[np.isfinite(rows[["TestIndex", "SOH"]]).all(axis=1)]
    if (rows["SOH"] <= 0).any():
        raise ValueError("SOH must be positive and expressed as a fraction, not percent")
    if rows["TestIndex"].duplicated().any() and "Test_Time[s]" not in rows:
        raise ValueError("Repeated SOH measurements require Test_Time[s]")
    order = ["TestIndex"] + (["Test_Time[s]"] if "Test_Time[s]" in rows else [])
    return (
        rows.sort_values(order).groupby("TestIndex", as_index=False).tail(1)
        [["TestIndex", "SOH"]].reset_index(drop=True)
    )


def prepare_parameters(
    parameters: pd.DataFrame,
    soh: pd.DataFrame,
    cell_id: str,
    quality_statuses: tuple[str, ...] = ("pass",),
) -> pd.DataFrame:
    """接收 SI 单位参数或旧版毫欧参数表，并合并显式提供的 SOH。"""
    _require_columns(
        parameters,
        ["cell_id", "TestIndex", "SOC", "mean_current_A", "pulse_direction", "quality_status"],
        "parameters",
    )
    rows = _cell_rows(parameters, cell_id)
    if "soc_path" in rows:
        rows["path"] = rows["soc_path"]
    elif "path" not in rows:
        _require_columns(rows, ["sweep_id"], "parameters")
        rows["path"] = pd.to_numeric(rows["sweep_id"], errors="coerce").map(PATH_BY_SWEEP)
    rows = rows.loc[rows["quality_status"].isin(quality_statuses)].copy()
    rows = rows.loc[rows["path"].isin(PATH_BY_SWEEP.values())].copy()
    aliases = {
        "R0_ohm": [("R0_pydpeet_mohm", 0.001), ("R0_mohm", 0.001)],
        "R1_ohm": [("R1_mohm", 0.001)],
        "R2_ohm": [("R2_mohm", 0.001)],
        "tau1_s": [("tau_1_s", 1.0)],
        "tau2_s": [("tau_2_s", 1.0)],
    }
    for target, sources in aliases.items():
        if target not in rows:
            for source, scale in sources:
                if source in rows:
                    rows[target] = pd.to_numeric(rows[source], errors="coerce") * scale
                    break
    numeric = ["TestIndex", "SOC", "mean_current_A", *PARAMETER_COLUMNS]
    _require_columns(rows, numeric, "parameters")
    for column in numeric:
        rows[column] = pd.to_numeric(rows[column], errors="coerce")
    rows = rows.drop(columns=["SOH"], errors="ignore").merge(
        prepare_soh(soh, cell_id), on="TestIndex", how="left", validate="many_to_one"
    )
    valid = np.isfinite(rows[[*numeric, "SOH"]]).all(axis=1)
    valid &= rows["SOC"].between(0.0, 1.0)
    valid &= (rows[PARAMETER_COLUMNS] > 0).all(axis=1)
    valid &= rows["tau2_s"] > rows["tau1_s"]
    return rows.loc[valid].copy()


def prepare_ocv_lookup(
    ocv: pd.DataFrame, cell_id: str, test_index: float, direction: str
) -> pd.DataFrame:
    """选择独立测得的目标 Checkup、指定方向的 OCV；不使用验证电压校正。"""
    _require_columns(ocv, ["cell_id", "TestIndex", "direction", "SOC", "OCV_V"], "ocv")
    rows = _cell_rows(ocv, cell_id)
    for column in ["TestIndex", "SOC", "OCV_V"]:
        rows[column] = pd.to_numeric(rows[column], errors="coerce")
    selected = rows.loc[
        np.isclose(rows["TestIndex"], test_index)
        & rows["direction"].astype(str).str.lower().eq(direction)
        & rows["SOC"].between(0.0, 1.0)
        & np.isfinite(rows["OCV_V"])
    ].sort_values("SOC").drop_duplicates("SOC", keep="last")
    if len(selected) < 3:
        raise ValueError(f"Too few OCV points for {cell_id}, Checkup {test_index:g}, {direction}")
    return selected[["SOC", "OCV_V"]].copy()


def nominal_current(value: float, levels: list[float], tolerance: float) -> float | None:
    candidates = [level for level in levels if abs(abs(value) - level) <= tolerance]
    return min(candidates, key=lambda level: abs(abs(value) - level)) if candidates else None


def build_predicted_lookups(
    parameters: pd.DataFrame,
    target_test_index: float,
    target_soh: float,
    target_soc: np.ndarray,
    target_path: str,
    levels: list[float],
    tolerance: float,
    allow_low_support: bool = False,
) -> tuple[dict[tuple[str, float], pd.DataFrame], list[dict[str, object]]]:
    """剔除目标 Checkup，按路径、脉冲方向和电流建立参数曲面。"""
    training = parameters[~np.isclose(parameters["TestIndex"], target_test_index)].copy()
    lookups: dict[tuple[str, float], pd.DataFrame] = {}
    audit: list[dict[str, object]] = []
    soc_grid = np.linspace(float(np.nanmin(target_soc)), float(np.nanmax(target_soc)), 250)

    for path in (target_path,):
        for pulse_direction in ("charge", "discharge"):
            for level in levels:
                subset = training[
                    training["path"].eq(path)
                    & training["pulse_direction"].eq(pulse_direction)
                    & training["mean_current_A"].apply(
                        lambda value: nominal_current(value, [level], tolerance) is not None
                    )
                ].copy()
                training_checkups = int(subset["TestIndex"].nunique())
                minimum_training_checkups = 1 if allow_low_support else 3
                if len(subset) < 8 or training_checkups < minimum_training_checkups:
                    audit.append({
                        "path": path,
                        "pulse_direction": pulse_direction,
                        "nominal_current_A": level,
                        "status": "insufficient_training_data",
                        "training_rows": int(len(subset)),
                        "training_checkups": training_checkups,
                    })
                    continue

                grouped = (
                    subset.groupby(["TestIndex", "SOH", "SOC"], as_index=False)[PARAMETER_COLUMNS]
                    .median()
                    .dropna()
                )
                points = grouped[["SOH", "SOC"]].to_numpy(float)
                prediction = {column: np.full(len(soc_grid), np.nan) for column in PARAMETER_COLUMNS}
                finite_surface = True
                for column in PARAMETER_COLUMNS:
                    values = grouped[column].to_numpy(float)
                    try:
                        query = np.column_stack([
                            np.full(len(soc_grid), float(target_soh)),
                            soc_grid,
                        ])
                        if allow_low_support and grouped["SOH"].nunique() < 3:

                            nearest_soh = grouped.loc[
                                (grouped["SOH"] - target_soh).abs().idxmin(), "SOH"
                            ]
                            nearest_group = grouped[np.isclose(grouped["SOH"], nearest_soh)].sort_values("SOC")
                            soc_values = nearest_group["SOC"].to_numpy(float)
                            parameter_values = nearest_group[column].to_numpy(float)
                            if len(np.unique(soc_values)) >= 2:
                                predicted = np.interp(soc_grid, soc_values, parameter_values)
                            else:
                                predicted = np.full(len(soc_grid), float(np.nanmedian(parameter_values)))
                        else:
                            linear = LinearNDInterpolator(points, values, fill_value=np.nan, rescale=True)
                            nearest = NearestNDInterpolator(points, values, rescale=True)
                            predicted = np.asarray(linear(query), dtype=float).reshape(-1)
                            missing = ~np.isfinite(predicted)
                            if missing.any():
                                predicted[missing] = np.asarray(nearest(query[missing]), dtype=float).reshape(-1)
                        prediction[column] = predicted
                    except (QhullError, ValueError):
                        finite_surface = False
                        break
                if not finite_surface:
                    continue
                lookup = pd.DataFrame({"SOC": soc_grid, **prediction})
                valid = lookup[PARAMETER_COLUMNS].notna().all(axis=1)
                valid &= (lookup[["R0_ohm", "R1_ohm", "R2_ohm", "tau1_s", "tau2_s"]] > 0).all(axis=1)
                valid &= lookup["tau2_s"] > lookup["tau1_s"]
                lookup = lookup[valid].reset_index(drop=True)
                if len(lookup) >= 3:
                    lookups[(pulse_direction, float(level))] = lookup
                    status = "ok"
                else:
                    status = "predicted_parameters_not_physical"
                audit.append({
                    "path": path,
                    "pulse_direction": pulse_direction,
                    "nominal_current_A": level,
                    "status": status,
                    "training_rows": int(len(subset)),
                    "training_checkups": training_checkups,
                    "surface_method": (
                        "nearest available SOH + 1D SOC interpolation"
                        if allow_low_support and grouped["SOH"].nunique() < 3
                        else "2D linear interpolation in (SOH, SOC) with nearest fallback"
                    ),
                    "target_soh": float(target_soh),
                })
    return lookups, audit


def select_validation_segment(
    measurements: pd.DataFrame,
    pulses: pd.DataFrame,
    cell_id: str,
    test_index: float,
    validation_sweep: float,
    end_rest_s: float,
    maximum_inter_pulse_gap_s: float = 15000.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pulses = pulses.copy().reset_index(drop=True)
    pulses["cell_id"] = pulses["cell_id"].astype(str)
    pulses["TestIndex"] = pd.to_numeric(pulses["TestIndex"], errors="coerce")
    pulses["sweep_id"] = pd.to_numeric(pulses["sweep_id"], errors="coerce")
    selected = pulses[
        pulses["cell_id"].eq(cell_id)
        & np.isclose(pulses["TestIndex"], test_index)
        & np.isclose(pulses["sweep_id"], validation_sweep)
    ].copy()
    if selected.empty:
        raise ValueError("No validation pulses match the requested sweep")
    if maximum_inter_pulse_gap_s <= 0:
        raise ValueError("maximum_inter_pulse_gap_s must be positive")

    selected = selected.sort_values("pulse_start_time_s").reset_index(drop=True)
    original_pulse_count = int(len(selected))
    pulse_times = pd.to_numeric(
        selected["pulse_start_time_s"], errors="coerce"
    ).to_numpy(dtype=float)
    boundaries = np.flatnonzero(np.diff(pulse_times) > maximum_inter_pulse_gap_s) + 1
    groups = np.split(np.arange(len(selected), dtype=int), boundaries)
    retained_group = max(groups, key=lambda indices: (len(indices), -int(indices[0])))
    dropped_pulse_count = original_pulse_count - int(len(retained_group))
    largest_gap_s = float(np.max(np.diff(pulse_times))) if len(pulse_times) > 1 else 0.0
    if dropped_pulse_count:
        selected = selected.iloc[retained_group].copy().reset_index(drop=True)
    selected.attrs.update(
        {
            "original_pulse_count": original_pulse_count,
            "retained_pulse_count": int(len(selected)),
            "dropped_pulse_count": dropped_pulse_count,
            "split_count": int(len(groups)),
            "largest_inter_pulse_gap_s": largest_gap_s,
            "maximum_inter_pulse_gap_s": float(maximum_inter_pulse_gap_s),
        }
    )

    raw = _cell_rows(measurements, cell_id)
    raw = raw.rename(columns={"Testtime[s]": "Test_Time[s]"}) if "Test_Time[s]" not in raw else raw
    _require_columns(raw, ["TestIndex", "Test_Time[s]", "Voltage[V]", "Current[A]", "SOC"], "measurements")
    raw = raw.loc[np.isclose(pd.to_numeric(raw["TestIndex"], errors="coerce"), test_index),
                  ["Test_Time[s]", "Voltage[V]", "Current[A]", "SOC"]].copy()
    for column in raw.columns:
        raw[column] = pd.to_numeric(raw[column], errors="coerce")
    raw = raw.dropna().sort_values("Test_Time[s]").drop_duplicates("Test_Time[s]").reset_index(drop=True)
    if raw.empty:
        raise ValueError("No valid measurement rows for the target Checkup")

    times = raw["Test_Time[s]"].to_numpy(dtype=float)
    first_start = float(pd.to_numeric(selected["pulse_start_time_s"]).min())
    last_end = float(pd.to_numeric(selected["pulse_end_time_s"]).max())
    start = max(0, int(np.searchsorted(times, first_start, side="left")) - 1)
    end = int(np.searchsorted(times, last_end + end_rest_s, side="right"))
    segment = raw.iloc[start:end].copy().reset_index(drop=True)
    if segment.empty:
        raise ValueError("Pulse times do not overlap the measurement timestamps")
    segment["hppc_time_s"] = (
        segment["Test_Time[s]"] - float(segment["Test_Time[s]"].iloc[0])
    )
    return segment, selected


def assign_parameter_regime(
    current_A: np.ndarray,
    available_keys: Iterable[tuple[str, float]],
) -> tuple[np.ndarray, np.ndarray]:
    keys = list(available_keys)
    regimes = np.empty(len(current_A), dtype=object)
    supported = np.ones(len(current_A), dtype=bool)
    active = np.abs(current_A) > 0.05
    for index in np.flatnonzero(active):
        direction = "charge" if current_A[index] > 0 else "discharge"
        candidates = [key for key in keys if key[0] == direction]
        if not candidates:
            regimes[index] = None
            supported[index] = False
            continue
        regimes[index] = min(
            candidates, key=lambda key: abs(abs(current_A[index]) - key[1])
        )
    regime_series = pd.Series(regimes, dtype="object").ffill().bfill()
    unsupported_rest = regime_series.isna().to_numpy()
    supported &= ~unsupported_rest
    return regime_series.to_numpy(dtype=object), supported


def interpolate_lookup(
    lookup: pd.DataFrame,
    soc: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    support_soc = lookup["SOC"].to_numpy(dtype=float)
    inside = (soc >= support_soc.min()) & (soc <= support_soc.max())
    values = {
        column: np.interp(soc, support_soc, lookup[column].to_numpy(dtype=float))
        for column in PARAMETER_COLUMNS
    }
    return values, inside


def build_transition_mask(
    time_s: np.ndarray,
    current_A: np.ndarray,
    exclusion_s: float,
) -> np.ndarray:
    excluded = np.zeros(len(time_s), dtype=bool)
    changes = np.flatnonzero(np.abs(np.diff(current_A, prepend=current_A[0])) > 0.05)
    for position in changes:
        stop = int(np.searchsorted(time_s, time_s[position] + exclusion_s, side="right"))
        excluded[position:stop] = True
    return excluded


def simulate_complete_validation(
    segment: pd.DataFrame,
    lookups: dict[tuple[str, float], pd.DataFrame],
    ocv_lookup: pd.DataFrame,
    transition_exclusion_s: float,
) -> pd.DataFrame:
    result = segment.copy()
    time = result["Test_Time[s]"].to_numpy(dtype=float)
    local_time = result["hppc_time_s"].to_numpy(dtype=float)
    current = result["Current[A]"].to_numpy(dtype=float)
    soc = result["SOC"].to_numpy(dtype=float)
    measured = result["Voltage[V]"].to_numpy(dtype=float)

    regimes, supported = assign_parameter_regime(current, lookups.keys())
    interpolated = {
        column: np.full(len(result), np.nan, dtype=float)
        for column in PARAMETER_COLUMNS
    }
    inside_parameter_range = np.zeros(len(result), dtype=bool)
    for key, lookup in lookups.items():
        selection = np.fromiter((value == key for value in regimes), dtype=bool)
        if not selection.any():
            continue
        values, inside = interpolate_lookup(lookup, soc[selection])
        for column, data in values.items():
            interpolated[column][selection] = data
        inside_parameter_range[selection] = inside

    ocv_soc = ocv_lookup["SOC"].to_numpy(dtype=float)
    ocv = np.interp(soc, ocv_soc, ocv_lookup["OCV_V"].to_numpy(dtype=float))
    inside_ocv_range = (soc >= ocv_soc.min()) & (soc <= ocv_soc.max())
    metric_coverage = supported & inside_parameter_range & inside_ocv_range
    if not metric_coverage.any():
        raise ValueError("The validation sweep has no common SOC coverage")

    simulation_supported = supported.copy()
    for values in interpolated.values():
        simulation_supported &= np.isfinite(values)
    simulation_supported &= np.isfinite(ocv)
    first_simulated = int(np.flatnonzero(simulation_supported)[0])
    first_metric_coverage = int(np.flatnonzero(metric_coverage)[0])

    alignment_position = first_metric_coverage
    initial_offset = 0.0
    alignment_source = "no validation-based OCV alignment"

    simulated = np.full(len(result), np.nan, dtype=float)
    rc1 = 0.0
    rc2 = 0.0
    for index in range(first_simulated, len(result)):
        if not simulation_supported[index]:
            rc1 = 0.0
            rc2 = 0.0
            continue
        simulated[index] = (
            ocv[index]
            + current[index] * interpolated["R0_ohm"][index]
            + rc1
            + rc2
        )
        if index + 1 >= len(result) or not simulation_supported[index + 1]:
            continue
        dt = float(time[index + 1] - time[index])
        if dt <= 0:
            raise ValueError("Non-positive time step in the raw validation signal")
        decay1 = float(np.exp(-dt / interpolated["tau1_s"][index]))
        decay2 = float(np.exp(-dt / interpolated["tau2_s"][index]))
        rc1 = decay1 * rc1 + (
            interpolated["R1_ohm"][index] * (1.0 - decay1) * current[index]
        )
        rc2 = decay2 * rc2 + (
            interpolated["R2_ohm"][index] * (1.0 - decay2) * current[index]
        )

    error_mV = 1000.0 * (simulated - measured)
    transition_excluded = build_transition_mask(
        local_time, current, transition_exclusion_s
    )
    evaluated = metric_coverage & np.isfinite(simulated) & ~transition_excluded

    result["voltage_simulated_V"] = simulated
    result["voltage_simulated_in_domain_V"] = np.where(
        metric_coverage, simulated, np.nan
    )
    result["voltage_error_mV"] = error_mV
    result["evaluated"] = evaluated
    result["outside_calibration_coverage"] = ~metric_coverage
    result["transition_excluded"] = transition_excluded
    result["within_parameter_SOC_range"] = inside_parameter_range
    result["within_OCV_SOC_range"] = inside_ocv_range
    result["OCV_alignment_offset_V"] = initial_offset
    result["OCV_alignment_position"] = alignment_position
    result["OCV_alignment_source"] = alignment_source
    result["parameter_direction"] = [value[0] if value else "" for value in regimes]
    result["parameter_current_level_A"] = [
        value[1] if value else np.nan for value in regimes
    ]
    for column, values in interpolated.items():
        result[column] = values
    result["OCV_V"] = ocv
    return result


def calculate_metrics(curve: pd.DataFrame) -> dict[str, float | int]:
    """在覆盖范围和切换掩码内计算原始采样及时间加权误差。"""
    time = curve["Test_Time[s]"].to_numpy(dtype=float)
    duration_weights = np.diff(time, append=time[-1])
    positive_duration = duration_weights > 0
    evaluated_mask = curve["evaluated"].astype(bool).to_numpy()
    finite_error = np.isfinite(curve["voltage_error_mV"].to_numpy(dtype=float))
    evaluated_mask &= finite_error
    evaluated = curve.loc[evaluated_mask].copy()
    error = evaluated["voltage_error_mV"].to_numpy(dtype=float)
    evaluated_weights = duration_weights[evaluated_mask]
    positive_evaluated = evaluated_weights > 0
    coverage_mask = (
        ~curve["outside_calibration_coverage"].astype(bool).to_numpy()
        & np.isfinite(curve["voltage_simulated_V"].to_numpy(dtype=float))
    )
    total_duration_s = float(time[-1] - time[0])
    covered_duration_s = float(
        duration_weights[coverage_mask & positive_duration].sum()
    )
    evaluated_soc = pd.to_numeric(evaluated["SOC"], errors="coerce").dropna()
    return {
        "total_sample_count": int(len(curve)),
        "total_duration_s": total_duration_s,
        "simulated_sample_count": int(curve["voltage_simulated_V"].notna().sum()),
        "in_domain_sample_count": int(coverage_mask.sum()),
        "in_domain_duration_s": covered_duration_s,
        "coverage_percent": (
            float(100.0 * covered_duration_s / total_duration_s)
            if total_duration_s > 0
            else np.nan
        ),
        "outside_calibration_coverage_sample_count": int(
            curve["outside_calibration_coverage"].sum()
        ),
        "evaluated_sample_count": int(len(evaluated)),
        "evaluated_duration_s": float(
            evaluated_weights[positive_evaluated].sum()
        ),
        "evaluated_SOC_min": (
            float(evaluated_soc.min()) if not evaluated_soc.empty else np.nan
        ),
        "evaluated_SOC_max": (
            float(evaluated_soc.max()) if not evaluated_soc.empty else np.nan
        ),
        "rmse_mV": float(np.sqrt(np.mean(error**2))),
        "time_weighted_rmse_mV": float(
            np.sqrt(
                np.sum(
                    evaluated_weights[positive_evaluated]
                    * error[positive_evaluated] ** 2
                )
                / evaluated_weights[positive_evaluated].sum()
            )
        ),
        "mae_mV": float(np.mean(np.abs(error))),
        "bias_mV": float(np.mean(error)),
        "p95_absolute_error_mV": float(np.quantile(np.abs(error), 0.95)),
        "maximum_absolute_error_mV": float(np.max(np.abs(error))),
    }


def validate_loco(
    parameters: pd.DataFrame,
    measurements: pd.DataFrame,
    pulses: pd.DataFrame,
    soh: pd.DataFrame,
    ocv: pd.DataFrame,
    *,
    cell_id: str,
    checkups: Iterable[float] | None = None,
    current_levels_A: tuple[float, ...] = (4.8, 7.2, 9.6),
    current_tolerance_A: float = 0.30,
    quality_statuses: tuple[str, ...] = ("pass",),
    allow_low_support: bool = False,
    end_rest_s: float = 600.0,
    transition_exclusion_s: float = 0.5,
    maximum_inter_pulse_gap_s: float = 15000.0,
) -> LocoResult:
    """逐个留出 Checkup 预测 2RC 参数并验证电压；不读写文件或绘图。

    目标 Checkup 的全部参数均从训练中剔除。目标 SOH、SOC 和独立 GITT
    OCV 仍为已知输入，因此这是给定这些输入条件下的参数迁移验证。
    无法完成的路径在 metrics 中返回 failed，其他路径继续执行。
    """
    if not current_levels_A or any(not np.isfinite(x) or x <= 0 for x in current_levels_A):
        raise ValueError("current_levels_A must contain positive finite values")
    for name, value in [
        ("current_tolerance_A", current_tolerance_A),
        ("end_rest_s", end_rest_s),
        ("transition_exclusion_s", transition_exclusion_s),
    ]:
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")
    if not np.isfinite(maximum_inter_pulse_gap_s) or maximum_inter_pulse_gap_s <= 0:
        raise ValueError("maximum_inter_pulse_gap_s must be positive and finite")
    _require_columns(measurements, ["TestIndex", "SOC", "Current[A]", "Voltage[V]"], "measurements")
    _require_columns(pulses, ["cell_id", "TestIndex", "sweep_id", "pulse_start_time_s", "pulse_end_time_s"], "pulses")
    prepared = prepare_parameters(parameters, soh, cell_id, quality_statuses)
    soh_table = prepare_soh(soh, cell_id).set_index("TestIndex")
    available = sorted(prepared["TestIndex"].unique())
    minimum = 2 if allow_low_support else 4
    if len(available) < minimum:
        raise ValueError(f"At least {minimum} Checkups with valid parameters and SOH are required")
    requested = available if checkups is None else list(dict.fromkeys(float(x) for x in checkups))
    if not requested or any(not any(np.isclose(x, y) for y in available) for x in requested):
        raise ValueError("Requested Checkups are empty or lack valid parameters/SOH")
    targets = list(dict.fromkeys(next(y for y in available if np.isclose(x, y)) for x in requested))
    rows, audits, curves = [], [], {}
    for target in sorted(targets):
        target_soh = float(soh_table.loc[target, "SOH"])
        training_ids = prepared.loc[~np.isclose(prepared["TestIndex"], target), "TestIndex"].unique()
        for sweep_id, path in PATH_BY_SWEEP.items():
            row = {
                "cell_id": str(cell_id), "TestIndex": float(target), "SOH": target_soh,
                "sweep_id": sweep_id, "soc_path": path,
                "training_checkups": int(len(training_ids)),
                "target_checkup_excluded": True,
            }
            try:
                segment, selected = select_validation_segment(
                    measurements, pulses, str(cell_id), target, sweep_id,
                    end_rest_s, maximum_inter_pulse_gap_s,
                )
                lookups, audit = build_predicted_lookups(
                    prepared, target, target_soh, segment["SOC"].to_numpy(float), path,
                    list(current_levels_A), current_tolerance_A, allow_low_support,
                )
                for item in audit:
                    item.update({"cell_id": str(cell_id), "TestIndex": target, "SOH": target_soh})
                audits.extend(audit)
                if not lookups:
                    raise ValueError("No supported parameter lookups; inspect the surface audit")
                lookup = prepare_ocv_lookup(
                    ocv, str(cell_id), target, "charge" if path == "ascending" else "discharge"
                )
                curve = simulate_complete_validation(segment, lookups, lookup, transition_exclusion_s)
                if not curve["evaluated"].any():
                    raise ValueError("No samples remain after coverage and transition exclusions")
                metrics = calculate_metrics(curve)
                curves[(float(target), path)] = curve
                row.update(metrics)
                row.update({"validation_pulse_count": len(selected), "lookup_count": len(lookups), "status": "ok", "error": ""})
            except (ValueError, KeyError, IndexError, FloatingPointError) as error:
                row.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
            rows.append(row)
    return LocoResult(pd.DataFrame(rows), pd.DataFrame(audits), curves)
