"""通过显式输入路径运行 NMC 验证并保存结果。"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from validation import validate_loco


def read_table(path: Path) -> pd.DataFrame:
    """读取显式指定的 CSV 或 Parquet 表。"""
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, low_memory=False)


def read_measurements(path: Path, cell: str, checkups: list[float] | None) -> pd.DataFrame:
    """读取目标电池与 Checkup，避免加载无关的完整测量列。"""
    if path.suffix.lower() != ".parquet":
        return read_table(path)
    import pyarrow.parquet as pq

    names = set(pq.ParquetFile(path).schema.names)
    time_column = "Test_Time[s]" if "Test_Time[s]" in names else "Testtime[s]"
    required = {"TestIndex", time_column, "SOC", "Current[A]", "Voltage[V]"}
    if missing := sorted(required - names):
        raise ValueError(f"Measurement file is missing columns: {missing}")
    columns = sorted(required | ({"cell_id"} if "cell_id" in names else set()))
    filters = []
    if "cell_id" in names:
        filters.append(("cell_id", "=", cell))
    if checkups:
        filters.append(("TestIndex", "in", checkups))
    return pd.read_parquet(path, columns=columns, filters=filters or None)


def save_plot(curve: pd.DataFrame, destination: Path, title: str) -> None:
    """显示测量、仿真、电流和误差；仅为显示对密集曲线抽样。"""
    shown = curve.iloc[np.linspace(0, len(curve) - 1, min(len(curve), 20000)).astype(int)]
    hours = shown["hppc_time_s"].to_numpy(float) / 3600.0
    figure, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(hours, shown["Voltage[V]"], label="Measured", linewidth=0.7)
    axes[0].plot(hours, shown["voltage_simulated_V"], label="Simulated", linewidth=0.7, linestyle="--")
    axes[0].set_ylabel("Voltage [V]")
    axes[0].set_title(title)
    axes[0].legend()
    axes[1].plot(hours, shown["Current[A]"], color="#555555", linewidth=0.6)
    axes[1].set_ylabel("Current [A]")
    axes[2].plot(hours, shown["voltage_error_mV"], color="#444444", linewidth=0.6)
    axes[2].axhline(0, color="black", linewidth=0.5)
    axes[2].set_ylabel("Error [mV]\n(sim - measured)")
    axes[2].set_xlabel("Time [h]")
    for axis in axes:
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(destination.with_suffix(".png"), dpi=250)
    figure.savefig(destination.with_suffix(".pdf"))
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run NMC validation with explicit input files.")
    for name in ("parameters", "measurements", "pulses", "soh", "ocv"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--checkups", type=float, nargs="+")
    parser.add_argument("--current-levels-a", type=float, nargs="+", default=[4.8, 7.2, 9.6])
    parser.add_argument("--current-tolerance-a", type=float, default=0.30)
    parser.add_argument("--quality-statuses", nargs="+", default=["pass"])
    parser.add_argument("--allow-low-support", action="store_true")
    parser.add_argument("--end-rest-s", type=float, default=600.0)
    parser.add_argument("--transition-exclusion-s", type=float, default=0.5)
    parser.add_argument("--maximum-inter-pulse-gap-s", type=float, default=15000.0)
    parser.add_argument("--output-root", type=Path, default=Path.cwd() / "output")
    args = parser.parse_args()
    sources = {name: getattr(args, name).resolve() for name in ("parameters", "measurements", "pulses", "soh", "ocv")}
    for name, path in sources.items():
        if not path.is_file():
            parser.error(f"{name} file does not exist: {path}")
    result = validate_loco(
        parameters=read_table(sources["parameters"]),
        measurements=read_measurements(sources["measurements"], args.cell, args.checkups),
        pulses=read_table(sources["pulses"]),
        soh=read_table(sources["soh"]),
        ocv=read_table(sources["ocv"]),
        cell_id=args.cell, checkups=args.checkups,
        current_levels_A=tuple(args.current_levels_a),
        current_tolerance_A=args.current_tolerance_a,
        quality_statuses=tuple(args.quality_statuses),
        allow_low_support=args.allow_low_support,
        end_rest_s=args.end_rest_s,
        transition_exclusion_s=args.transition_exclusion_s,
        maximum_inter_pulse_gap_s=args.maximum_inter_pulse_gap_s,
    )
    timestamp = datetime.now(ZoneInfo("Europe/Berlin")).strftime("%Y-%m-%d_%H-%M-%S")
    output = args.output_root.resolve() / timestamp
    (output / "plot").mkdir(parents=True, exist_ok=False)
    data = output / "p_data"
    data.mkdir()
    result.metrics.to_csv(data / "leave_one_checkup_out_metrics.csv", index=False, float_format="%.15g")
    result.audit.to_csv(data / "lookup_surface_audit.csv", index=False, float_format="%.15g")
    for (checkup, path), curve in result.curves.items():
        stem = f"{args.cell}_Checkup-{checkup:g}_{path}"
        curve.to_csv(data / f"{stem}_curve.csv", index=False, float_format="%.15g")
        metric = result.metrics.loc[
            np.isclose(result.metrics["TestIndex"], checkup) & result.metrics["soc_path"].eq(path)
        ].iloc[0]
        title = f"{args.cell}, Checkup {checkup:g}, {path}; time-weighted RMSE {metric['time_weighted_rmse_mV']:.3f} mV"
        save_plot(curve, output / "plot" / stem, title)
    summary = {
        "cell_id": args.cell,
        "inputs": {name: str(path) for name, path in sources.items()},
        "settings": {name: value for name, value in vars(args).items() if name not in {*sources, "output_root"}},
        "successful_path_validations": len(result.curves),
        "failed_path_validations": int(result.metrics["status"].eq("failed").sum()),
        "target_checkup_parameters_used": False,
        "ocv_source": "independent target-Checkup GITT curve; no validation-voltage alignment",
        "output_dir": str(output),
    }
    (data / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(result.metrics[["TestIndex", "soc_path", "status", "error"]].to_string(index=False))
    print(output)
    return 1 if summary["failed_path_validations"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
