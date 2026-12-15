"""
Main entry point for the Quantum Error Correction (QEC) benchmarking project.

Responsibilities:
    - Initialize required output directories (`results/`, `notebooks/`).
    - Display active configuration and code readiness.
    - Execute Qiskit Aer comparison sweeps across all four QEC codes, run Stim
      cross-validation, save CSV datasets, generate Matplotlib PNG graphs, and
      write the Markdown summary report into `results/`.

Usage:
    python main.py
    python main.py --info
    python main.py --shots 2048
"""

from __future__ import annotations

import argparse
from typing import Sequence

from analysis.comparison import (
    DEFAULT_COMPARISON_NOISE_TYPES,
    DEFAULT_COMPARISON_PROBABILITIES,
    DEFAULT_COMPARISON_SHOTS,
    run_comparison_experiments,
)
from analysis.report_generator import generate_markdown_report
from analysis.visualization import generate_all_visualizations
from codes import CODE_CLASSES
from config import DEFAULT_CONFIG, ProjectConfig, ensure_directories
from simulation.stim_simulator import (
    DEFAULT_STIM_RESULTS_NAME,
    run_stim_validation_suite,
)


def print_project_summary(config: ProjectConfig = DEFAULT_CONFIG) -> None:
    """Print an overview of the project configuration and module readiness."""
    print("=" * 78)
    print(config.project_title)
    print("=" * 78)
    print(f"Results directory : {config.results_dir}")
    print(f"Default noise     : {config.noise.default_noise_model}")
    print(f"Physical error p  : {list(DEFAULT_COMPARISON_PROBABILITIES)}")
    print(f"Aer shots / seed  : {DEFAULT_COMPARISON_SHOTS} / {config.simulation.seed}")
    print(f"Stim validation   : {config.simulation.validate_with_stim}")
    print("-" * 78)
    print("Configured QEC Codes:")
    for key in config.simulation.active_codes:
        spec = config.codes[key]
        cls = CODE_CLASSES[key]
        instance = cls()
        print(
            f"  - {spec.name:<38} | stabilizers={len(instance.stabilizers)} "
            f"| corrects: {spec.corrects}"
        )
    print("-" * 78)


def run_pipeline(
    config: ProjectConfig = DEFAULT_CONFIG,
    shots: int = DEFAULT_COMPARISON_SHOTS,
    seed: int = DEFAULT_CONFIG.simulation.seed,
    include_stim: bool = DEFAULT_CONFIG.simulation.validate_with_stim,
    include_fidelity: bool = True,
) -> int:
    """Run the full QEC benchmarking, visualization, and reporting pipeline."""
    ensure_directories(config)
    print_project_summary(config)

    csv_path = config.results_dir / config.analysis.results_csv_name
    print(f"Running Qiskit Aer comparison experiments ({shots} shots per point)...")
    df = run_comparison_experiments(
        noise_types=DEFAULT_COMPARISON_NOISE_TYPES,
        probabilities=DEFAULT_COMPARISON_PROBABILITIES,
        input_state="0",
        shots=shots,
        base_seed=seed,
        include_repetition_variants=True,
        include_fidelity=include_fidelity,
        fidelity_shots=64,
        output_csv=csv_path,
    )
    print(f"Saved Aer benchmark CSV ({len(df)} rows) -> {csv_path}")

    if include_stim:
        stim_csv_path = config.results_dir / DEFAULT_STIM_RESULTS_NAME
        stim_df = run_stim_validation_suite(
            probabilities=DEFAULT_COMPARISON_PROBABILITIES,
            noise_channel="depolarizing",
            stim_shots=config.simulation.stim_shots,
            aer_shots=min(shots, 4096),
            base_seed=seed,
            output_csv=stim_csv_path,
        )
        print(f"Saved Stim validation CSV ({len(stim_df)} rows) -> {stim_csv_path}")

    plots = generate_all_visualizations(
        csv_path=csv_path,
        output_dir=config.results_dir,
        dpi=config.analysis.figure_dpi,
    )
    print(f"Generated {len(plots)} PNG visualizations in {config.results_dir}")

    report_path = config.results_dir / config.analysis.summary_report_name
    generate_markdown_report(df, output_path=report_path, config=config)
    print(f"Saved Markdown summary report -> {report_path}")
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Benchmark small QEC codes in Qiskit Aer and Stim."
    )
    parser.add_argument(
        "--info",
        action="store_true",
        help="Print project configuration and exit.",
    )
    parser.add_argument(
        "--shots",
        type=int,
        default=DEFAULT_COMPARISON_SHOTS,
        help=f"Monte Carlo shots per Aer experiment (default: {DEFAULT_COMPARISON_SHOTS}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_CONFIG.simulation.seed,
        help=f"Base random seed (default: {DEFAULT_CONFIG.simulation.seed}).",
    )
    parser.add_argument(
        "--skip-stim",
        action="store_true",
        help="Skip Stim cross-validation suite.",
    )
    parser.add_argument(
        "--skip-fidelity",
        action="store_true",
        help="Skip entangled-reference fidelity evaluation.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    if args.info:
        ensure_directories(DEFAULT_CONFIG)
        print_project_summary(DEFAULT_CONFIG)
        return 0
    return run_pipeline(
        config=DEFAULT_CONFIG,
        shots=args.shots,
        seed=args.seed,
        include_stim=not args.skip_stim,
        include_fidelity=not args.skip_fidelity,
    )


if __name__ == "__main__":
    raise SystemExit(main())
