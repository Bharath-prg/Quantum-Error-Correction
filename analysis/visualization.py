"""
Matplotlib visualization module for QEC benchmarking results.

Generates 8 publication-quality PNG figures directly from experimental CSV data
produced by ``analysis/comparison.py`` (never using fabricated values) and
handles missing CSV files or incomplete subsets gracefully:

    1. Logical error rate vs. physical noise probability
    2. Four-code performance comparison across noise types
    3. Bit-flip vs. phase-flip comparison
    4. Depolarizing noise comparison
    5. Logical fidelity comparison
    6. Physical qubit overhead comparison
    7. Circuit depth comparison
    8. Execution time comparison
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import DEFAULT_CONFIG


GRAPH_FILENAMES: Dict[str, str] = {
    "logical_vs_physical": "1_logical_error_vs_physical_noise.png",
    "four_code_comparison": "2_four_code_performance_comparison.png",
    "bit_vs_phase_flip": "3_bit_flip_vs_phase_flip_comparison.png",
    "depolarizing_comparison": "4_depolarizing_noise_comparison.png",
    "logical_fidelity": "5_logical_fidelity_comparison.png",
    "physical_qubit_overhead": "6_physical_qubit_overhead.png",
    "circuit_depth": "7_circuit_depth_comparison.png",
    "execution_time": "8_execution_time_comparison.png",
}


def _group_col(df: pd.DataFrame) -> str:
    """Prefer ``code_variant`` when present so 3-qubit bit/phase variants stay distinct."""
    return "code_variant" if "code_variant" in df.columns else "code_key"


def _label_for(df: pd.DataFrame, key: str) -> str:
    if "code_name" in df.columns:
        col = _group_col(df)
        matches = df.loc[df[col] == key, "code_name"].dropna()
        if not matches.empty:
            return str(matches.iloc[0])
    return str(key)


def _safe_asymmetric_yerr(
    y: np.ndarray,
    err: np.ndarray,
    log_scale: bool,
) -> np.ndarray:
    """Return non-negative (2, N) error bars safe for linear and log axes."""
    err_clean = np.nan_to_num(err, nan=0.0)
    if log_scale:
        lower = np.minimum(err_clean, np.maximum(y - 1e-12, 0.0))
    else:
        lower = np.minimum(err_clean, y)
    return np.vstack([lower, err_clean])


def _save_if_requested(
    fig: plt.Figure,
    output_path: Optional[Path],
    dpi: int,
) -> None:
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")


def _validate_df(df: pd.DataFrame, required_cols: Tuple[str, ...]) -> None:
    if df is None or df.empty:
        raise ValueError(
            "Cannot generate plot from an empty benchmark DataFrame. "
            "Run real Qiskit Aer simulations first."
        )
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in experimental data: {missing}")


# ---------------------------------------------------------------------------
# 1. Logical Error Rate vs Physical Noise Probability
# ---------------------------------------------------------------------------
def plot_logical_vs_physical_error(
    df: pd.DataFrame,
    output_path: Optional[Path] = None,
    dpi: int = 300,
    noise_type: Optional[str] = None,
) -> plt.Figure:
    """Plot logical error rate versus physical noise probability with error bars."""
    _validate_df(df, ("physical_error_rate", "logical_error_rate", "std_error"))

    data = df.copy()
    if noise_type is not None and "noise_type" in data.columns:
        data = data[data["noise_type"] == noise_type]
    if data.empty:
        raise ValueError(f"No experimental rows found for noise_type='{noise_type}'.")

    group_col = _group_col(data)
    if "noise_type" in data.columns and data["noise_type"].nunique() > 1:
        agg = (
            data.groupby([group_col, "physical_error_rate"], as_index=False)
            .agg(
                logical_error_rate=("logical_error_rate", "mean"),
                std_error=("std_error", "mean"),
            )
        )
    else:
        agg = data

    use_log_y = bool((agg["logical_error_rate"] > 0.0).any())
    use_log_x = bool((agg["physical_error_rate"] > 0.0).all())

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for key, group in agg.groupby(group_col):
        ordered = group.sort_values("physical_error_rate")
        x = ordered["physical_error_rate"].to_numpy(dtype=float)
        y = ordered["logical_error_rate"].to_numpy(dtype=float)
        se = ordered["std_error"].to_numpy(dtype=float)

        if use_log_y:
            mask = y > 0.0
            if not np.any(mask):
                continue
            x_plot, y_plot, se_plot = x[mask], y[mask], se[mask]
        else:
            x_plot, y_plot, se_plot = x, y, se

        ax.errorbar(
            x_plot,
            y_plot,
            yerr=_safe_asymmetric_yerr(y_plot, se_plot, log_scale=use_log_y),
            marker="o",
            capsize=3,
            linewidth=1.8,
            label=_label_for(data, str(key)),
        )

    p_vals = sorted(agg["physical_error_rate"].unique())
    ax.plot(p_vals, p_vals, linestyle="--", color="gray", label="Break-even (LER = p)")

    if use_log_x:
        ax.set_xscale("log")
    if use_log_y:
        ax.set_yscale("log")
    ax.set_xlabel("Physical Noise Probability (p)")
    ax.set_ylabel("Logical Error Rate (LER)")
    title_suffix = f" ({noise_type})" if noise_type else ""
    ax.set_title(f"Logical Error Rate vs. Physical Noise Probability{title_suffix}")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(fontsize=8)
    fig.tight_layout()

    _save_if_requested(fig, output_path, dpi)
    return fig


# ---------------------------------------------------------------------------
# 2. Four-Code Performance Comparison
# ---------------------------------------------------------------------------
def plot_four_code_comparison(
    df: pd.DataFrame,
    output_path: Optional[Path] = None,
    dpi: int = 300,
) -> plt.Figure:
    """Compare all codes across every noise type in a multi-panel figure."""
    _validate_df(
        df, ("noise_type", "physical_error_rate", "logical_error_rate", "std_error")
    )

    noise_types = list(dict.fromkeys(df["noise_type"].tolist()))
    n_panels = len(noise_types)
    ncols = min(3, n_panels)
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5.2 * ncols, 4.2 * nrows), squeeze=False
    )

    group_col = _group_col(df)
    for idx, ntype in enumerate(noise_types):
        ax = axes[idx // ncols][idx % ncols]
        sub = df[df["noise_type"] == ntype]
        use_log_y = bool((sub["logical_error_rate"] > 0.0).any())

        for key, group in sub.groupby(group_col):
            ordered = group.sort_values("physical_error_rate")
            x = ordered["physical_error_rate"].to_numpy(dtype=float)
            y = ordered["logical_error_rate"].to_numpy(dtype=float)
            se = ordered["std_error"].to_numpy(dtype=float)
            if use_log_y:
                mask = y > 0.0
                if not np.any(mask):
                    continue
                x, y, se = x[mask], y[mask], se[mask]
            ax.errorbar(
                x,
                y,
                yerr=_safe_asymmetric_yerr(y, se, log_scale=use_log_y),
                marker="o",
                capsize=2.5,
                label=_label_for(sub, str(key)),
            )

        p_vals = sorted(sub["physical_error_rate"].unique())
        ax.plot(p_vals, p_vals, linestyle="--", color="gray", label="LER = p")
        ax.set_xscale("log")
        if use_log_y:
            ax.set_yscale("log")
        ax.set_title(f"Noise: {ntype}")
        ax.set_xlabel("Physical Probability (p)")
        ax.set_ylabel("Logical Error Rate")
        ax.grid(True, which="both", linestyle=":", alpha=0.6)
        ax.legend(fontsize=7)

    for idx in range(n_panels, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    fig.suptitle("Four-Code Performance Comparison Across Noise Channels", fontsize=13)
    fig.tight_layout()
    _save_if_requested(fig, output_path, dpi)
    return fig


# ---------------------------------------------------------------------------
# 3. Bit-Flip vs Phase-Flip Comparison
# ---------------------------------------------------------------------------
def plot_bit_flip_vs_phase_flip(
    df: pd.DataFrame,
    output_path: Optional[Path] = None,
    dpi: int = 300,
) -> plt.Figure:
    """Compare code performance under bit-flip versus phase-flip noise."""
    _validate_df(
        df, ("noise_type", "physical_error_rate", "logical_error_rate", "std_error")
    )
    sub = df[df["noise_type"].isin(["bit_flip", "phase_flip"])]
    if sub.empty:
        raise ValueError("No bit_flip or phase_flip rows found in experimental data.")

    channels = [c for c in ("bit_flip", "phase_flip") if c in set(sub["noise_type"])]
    fig, axes = plt.subplots(
        1, len(channels), figsize=(6.0 * len(channels), 4.8), squeeze=False
    )
    group_col = _group_col(sub)

    for idx, ch in enumerate(channels):
        ax = axes[0][idx]
        ch_df = sub[sub["noise_type"] == ch]
        use_log_y = bool((ch_df["logical_error_rate"] > 0.0).any())
        for key, group in ch_df.groupby(group_col):
            ordered = group.sort_values("physical_error_rate")
            x = ordered["physical_error_rate"].to_numpy(dtype=float)
            y = ordered["logical_error_rate"].to_numpy(dtype=float)
            se = ordered["std_error"].to_numpy(dtype=float)
            if use_log_y:
                mask = y > 0.0
                if not np.any(mask):
                    continue
                x, y, se = x[mask], y[mask], se[mask]
            ax.errorbar(
                x,
                y,
                yerr=_safe_asymmetric_yerr(y, se, log_scale=use_log_y),
                marker="o",
                capsize=3,
                label=_label_for(ch_df, str(key)),
            )
        p_vals = sorted(ch_df["physical_error_rate"].unique())
        ax.plot(p_vals, p_vals, linestyle="--", color="gray", label="LER = p")
        ax.set_xscale("log")
        if use_log_y:
            ax.set_yscale("log")
        ax.set_title(f"{ch.replace('_', '-').title()} Noise")
        ax.set_xlabel("Physical Noise Probability (p)")
        ax.set_ylabel("Logical Error Rate (LER)")
        ax.grid(True, which="both", linestyle=":", alpha=0.6)
        ax.legend(fontsize=8)

    fig.suptitle("Bit-Flip vs. Phase-Flip Error Protection", fontsize=13)
    fig.tight_layout()
    _save_if_requested(fig, output_path, dpi)
    return fig


# ---------------------------------------------------------------------------
# 4. Depolarizing Noise Comparison
# ---------------------------------------------------------------------------
def plot_depolarizing_comparison(
    df: pd.DataFrame,
    output_path: Optional[Path] = None,
    dpi: int = 300,
) -> plt.Figure:
    """Plot logical error rate comparison specifically under depolarizing noise."""
    return plot_logical_vs_physical_error(
        df=df,
        output_path=output_path,
        dpi=dpi,
        noise_type="depolarizing",
    )


# ---------------------------------------------------------------------------
# 5. Logical Fidelity Comparison
# ---------------------------------------------------------------------------
def plot_logical_fidelity_comparison(
    df: pd.DataFrame,
    output_path: Optional[Path] = None,
    dpi: int = 300,
    noise_type: Optional[str] = None,
) -> plt.Figure:
    """Plot entangled-reference logical fidelity versus physical error rate."""
    _validate_df(df, ("physical_error_rate", "logical_fidelity"))
    valid = df.dropna(subset=["logical_fidelity"]).copy()
    if noise_type is not None and "noise_type" in valid.columns:
        valid = valid[valid["noise_type"] == noise_type]
    if valid.empty:
        raise ValueError("No non-null logical_fidelity measurements available to plot.")

    group_col = _group_col(valid)
    agg = (
        valid.groupby([group_col, "physical_error_rate"], as_index=False)
        .agg(
            mean_fid=("logical_fidelity", "mean"),
            std_fid=("logical_fidelity", "std"),
        )
        .fillna(0.0)
    )

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    for key, group in agg.groupby(group_col):
        ordered = group.sort_values("physical_error_rate")
        ax.errorbar(
            ordered["physical_error_rate"],
            ordered["mean_fid"],
            yerr=ordered["std_fid"],
            marker="s",
            capsize=3,
            linewidth=1.8,
            label=_label_for(valid, str(key)),
        )

    ax.set_xscale("log")
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Physical Noise Probability (p)")
    ax.set_ylabel("Entangled-Reference Logical Fidelity (F)")
    title_suffix = f" ({noise_type})" if noise_type else ""
    ax.set_title(f"Logical State Preservation Fidelity{title_suffix}")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save_if_requested(fig, output_path, dpi)
    return fig


# ---------------------------------------------------------------------------
# 6. Physical Qubit Overhead Comparison
# ---------------------------------------------------------------------------
def plot_physical_qubit_overhead(
    df: pd.DataFrame,
    output_path: Optional[Path] = None,
    dpi: int = 300,
) -> plt.Figure:
    """Compare physical data qubits and total circuit qubits across QEC codes."""
    _validate_df(df, ("physical_qubits",))
    group_col = _group_col(df)

    cols = {"physical_qubits": "first"}
    if "total_circuit_qubits" in df.columns:
        cols["total_circuit_qubits"] = "first"
    summary = df.groupby(group_col, as_index=False).agg(cols)
    summary = summary.sort_values("physical_qubits")

    labels = [_label_for(df, str(k)) for k in summary[group_col]]
    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    ax.bar(
        x - (width / 2 if "total_circuit_qubits" in summary.columns else 0.0),
        summary["physical_qubits"],
        width=width,
        label="Data Qubits (n)",
    )
    if "total_circuit_qubits" in summary.columns:
        ax.bar(
            x + width / 2,
            summary["total_circuit_qubits"],
            width=width,
            label="Total Qubits (Data + Ancilla)",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=8)
    ax.set_ylabel("Qubit Count")
    ax.set_title("Physical Qubit Overhead Comparison Across QEC Codes")
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    _save_if_requested(fig, output_path, dpi)
    return fig


# ---------------------------------------------------------------------------
# 7. Circuit Depth Comparison
# ---------------------------------------------------------------------------
def plot_circuit_depth_comparison(
    df: pd.DataFrame,
    output_path: Optional[Path] = None,
    dpi: int = 300,
) -> plt.Figure:
    """Compare transpiled circuit depth and gate count across QEC codes."""
    _validate_df(df, ("circuit_depth",))
    group_col = _group_col(df)
    summary = (
        df.groupby(group_col, as_index=False)
        .agg(
            depth_mean=("circuit_depth", "mean"),
            depth_std=("circuit_depth", "std"),
        )
        .fillna(0.0)
        .sort_values("depth_mean")
    )

    labels = [_label_for(df, str(k)) for k in summary[group_col]]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    ax.bar(
        x,
        summary["depth_mean"],
        yerr=summary["depth_std"],
        capsize=4,
        color="steelblue",
        label="Transpiled Circuit Depth",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=8)
    ax.set_ylabel("Circuit Depth")
    ax.set_title("Transpiled Quantum Circuit Depth Comparison")
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    _save_if_requested(fig, output_path, dpi)
    return fig


# ---------------------------------------------------------------------------
# 8. Execution Time Comparison
# ---------------------------------------------------------------------------
def plot_execution_time_comparison(
    df: pd.DataFrame,
    output_path: Optional[Path] = None,
    dpi: int = 300,
) -> plt.Figure:
    """Compare simulation execution time across QEC codes with error bars."""
    _validate_df(df, ("execution_time_s",))
    group_col = _group_col(df)
    summary = (
        df.groupby(group_col, as_index=False)
        .agg(
            time_mean=("execution_time_s", "mean"),
            time_std=("execution_time_s", "std"),
        )
        .fillna(0.0)
        .sort_values("time_mean")
    )

    labels = [_label_for(df, str(k)) for k in summary[group_col]]
    x = np.arange(len(labels))
    y = summary["time_mean"].to_numpy(dtype=float)
    yerr = _safe_asymmetric_yerr(
        y, summary["time_std"].to_numpy(dtype=float), log_scale=False
    )

    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    ax.bar(
        x,
        y,
        yerr=yerr,
        capsize=4,
        color="darkorange",
        label="Mean Aer Simulation Time (s)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=8)
    ax.set_ylabel("Execution Time (seconds)")
    ax.set_title("Qiskit Aer Execution Time Comparison Across QEC Codes")
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    _save_if_requested(fig, output_path, dpi)
    return fig


# ---------------------------------------------------------------------------
# Batch Generator from Experimental CSV
# ---------------------------------------------------------------------------
def generate_all_visualizations(
    csv_path: Path = DEFAULT_CONFIG.results_dir / DEFAULT_CONFIG.analysis.results_csv_name,
    output_dir: Path = DEFAULT_CONFIG.results_dir,
    dpi: int = DEFAULT_CONFIG.analysis.figure_dpi,
) -> Dict[str, Path]:
    """Generate all available PNG graphs from an actual experimental CSV file.

    Handles missing CSV files, empty DataFrames, or missing optional columns
    (such as ``logical_fidelity``) gracefully without raising uncaught errors.

    Returns:
        Mapping from graph key to saved PNG file path for all generated plots.
    """
    if not csv_path.exists():
        return {}

    df = pd.read_csv(csv_path)
    if df.empty:
        return {}

    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: Dict[str, Path] = {}

    plot_jobs = [
        ("logical_vs_physical", lambda p: plot_logical_vs_physical_error(df, output_path=p, dpi=dpi)),
        ("four_code_comparison", lambda p: plot_four_code_comparison(df, output_path=p, dpi=dpi)),
        ("bit_vs_phase_flip", lambda p: plot_bit_flip_vs_phase_flip(df, output_path=p, dpi=dpi)),
        ("depolarizing_comparison", lambda p: plot_depolarizing_comparison(df, output_path=p, dpi=dpi)),
        ("logical_fidelity", lambda p: plot_logical_fidelity_comparison(df, output_path=p, dpi=dpi)),
        ("physical_qubit_overhead", lambda p: plot_physical_qubit_overhead(df, output_path=p, dpi=dpi)),
        ("circuit_depth", lambda p: plot_circuit_depth_comparison(df, output_path=p, dpi=dpi)),
        ("execution_time", lambda p: plot_execution_time_comparison(df, output_path=p, dpi=dpi)),
    ]

    for key, builder in plot_jobs:
        target_path = output_dir / GRAPH_FILENAMES[key]
        try:
            fig = builder(target_path)
            plt.close(fig)
            saved_paths[key] = target_path
        except ValueError:
            # Gracefully skip plots whose required subset/column is absent
            continue

    return saved_paths
