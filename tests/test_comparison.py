"""Unit and integration tests for analysis/comparison.py and analysis/visualization.py."""

import matplotlib.figure
import pandas as pd
import pytest

from analysis.comparison import (
    DEFAULT_COMPARISON_NOISE_TYPES,
    DEFAULT_COMPARISON_PROBABILITIES,
    DEFAULT_COMPARISON_SHOTS,
    EXPERIMENT_COLUMNS,
    estimate_pseudothreshold,
    load_results_csv,
    run_comparison_experiments,
    run_single_experiment,
)
from analysis.report_generator import generate_markdown_report
from analysis.visualization import (
    GRAPH_FILENAMES,
    generate_all_visualizations,
    plot_logical_vs_physical_error,
)


def test_comparison_defaults() -> None:
    """Verify default sweep probabilities, noise types, and 10,000-shot default."""
    assert DEFAULT_COMPARISON_PROBABILITIES == (0.001, 0.005, 0.01, 0.02, 0.05)
    assert DEFAULT_COMPARISON_NOISE_TYPES == (
        "bit_flip",
        "phase_flip",
        "depolarizing",
        "amplitude_damping",
        "readout",
    )
    assert DEFAULT_COMPARISON_SHOTS == 10000


def test_run_single_experiment_records_all_fields() -> None:
    """Verify single experiment records circuit metrics, timing, and fidelity."""
    rec = run_single_experiment(
        code_key="steane_7",
        noise_type="depolarizing",
        probability=0.01,
        input_state="0",
        shots=256,
        seed=42,
        include_fidelity=True,
        fidelity_shots=32,
    )
    assert rec.code_key == "steane_7"
    assert rec.physical_qubits == 7
    assert rec.total_circuit_qubits == 13
    assert rec.noise_type == "depolarizing"
    assert rec.physical_error_rate == 0.01
    assert rec.input_state == "0"
    assert rec.shots == 256
    assert 0 <= rec.logical_errors <= 256
    assert rec.logical_error_rate == pytest.approx(rec.logical_errors / 256)
    assert rec.logical_fidelity is not None and 0.0 <= rec.logical_fidelity <= 1.0
    assert rec.circuit_depth > 0
    assert rec.gate_count > 0
    assert rec.execution_time_s > 0.0
    assert rec.seed == 42


def test_run_comparison_experiments_csv_viz_and_report(tmp_path) -> None:
    """Verify multi-code comparison sweep, CSV I/O, all 8 PNG plots, and report."""
    csv_path = tmp_path / "comparison.csv"
    df1 = run_comparison_experiments(
        noise_types=("bit_flip", "phase_flip", "depolarizing", "amplitude_damping", "readout"),
        probabilities=(0.005, 0.02),
        input_state="0",
        shots=128,
        base_seed=42,
        include_repetition_variants=True,
        include_fidelity=True,
        fidelity_shots=16,
        output_csv=csv_path,
    )

    assert csv_path.exists()
    assert list(df1.columns) == EXPERIMENT_COLUMNS
    # 5 code variants x 5 noise types x 2 probabilities = 50 records
    assert len(df1) == 50
    assert set(df1["code_variant"]) == {
        "repetition_3_bit_flip",
        "repetition_3_phase_flip",
        "five_qubit",
        "steane_7",
        "shor_9",
    }
    assert set(df1["noise_type"]) == {
        "bit_flip",
        "phase_flip",
        "depolarizing",
        "amplitude_damping",
        "readout",
    }

    # Reproducibility check with identical base_seed
    df2 = run_comparison_experiments(
        noise_types=("depolarizing",),
        probabilities=(0.02,),
        input_state="0",
        shots=128,
        base_seed=99,
        include_repetition_variants=False,
        include_fidelity=False,
    )
    df3 = run_comparison_experiments(
        noise_types=("depolarizing",),
        probabilities=(0.02,),
        input_state="0",
        shots=128,
        base_seed=99,
        include_repetition_variants=False,
        include_fidelity=False,
    )
    assert df2["logical_errors"].tolist() == df3["logical_errors"].tolist()

    # Load from CSV and generate all 8 PNG figures
    loaded = load_results_csv(csv_path)
    out_dir = tmp_path / "plots"
    saved_paths = generate_all_visualizations(csv_path=csv_path, output_dir=out_dir, dpi=150)
    assert set(saved_paths.keys()) == set(GRAPH_FILENAMES.keys())
    for key, png_path in saved_paths.items():
        assert png_path.exists() and png_path.stat().st_size > 0, f"Empty PNG for {key}"

    # Verify single filtered figure return type
    depol_slice = loaded[loaded["noise_type"] == "depolarizing"]
    fig = plot_logical_vs_physical_error(depol_slice)
    assert isinstance(fig, matplotlib.figure.Figure)

    report_path = tmp_path / "report.md"
    generate_markdown_report(loaded, output_path=report_path)
    assert report_path.exists()
    assert "steane_7" in report_path.read_text(encoding="utf-8")

    _ = estimate_pseudothreshold(loaded, "five_qubit", noise_type="depolarizing")


def test_visualizations_handle_missing_or_partial_results_gracefully(tmp_path) -> None:
    """Verify graceful handling when CSV is missing, empty, or lacks fidelity."""
    # 1. Missing CSV
    assert generate_all_visualizations(tmp_path / "does_not_exist.csv", tmp_path) == {}

    # 2. Empty CSV
    empty_csv = tmp_path / "empty.csv"
    pd.DataFrame(columns=EXPERIMENT_COLUMNS).to_csv(empty_csv, index=False)
    assert generate_all_visualizations(empty_csv, tmp_path) == {}

    # 3. Missing logical_fidelity (all NaN) skips fidelity chart without crashing
    partial_csv = tmp_path / "partial.csv"
    run_comparison_experiments(
        noise_types=("bit_flip", "phase_flip", "depolarizing"),
        probabilities=(0.01, 0.02),
        shots=64,
        include_fidelity=False,
        output_csv=partial_csv,
    )
    saved = generate_all_visualizations(partial_csv, tmp_path / "partial_plots", dpi=100)
    assert "logical_fidelity" not in saved
    assert "depolarizing_comparison" in saved
    assert "bit_vs_phase_flip" in saved
