"""
Analysis package for comparing QEC codes, generating plots, and writing reports.

Modules:
    comparison: Pandas-based experiment sweeps, pseudo-threshold detection, and CSV I/O.
    visualization: Matplotlib figures comparing logical vs. physical error rates.
    report_generator: Markdown summary report builder for experiment results.
"""

from analysis.comparison import (
    DEFAULT_COMPARISON_NOISE_TYPES,
    DEFAULT_COMPARISON_PROBABILITIES,
    DEFAULT_COMPARISON_SHOTS,
    ExperimentRecord,
    build_comparison_dataframe,
    build_fair_noise_profile,
    estimate_pseudothreshold,
    load_results_csv,
    run_comparison_experiments,
    run_single_experiment,
    save_results_csv,
)
from analysis.report_generator import (
    build_markdown_report_text,
    generate_markdown_report,
)
from analysis.visualization import (
    GRAPH_FILENAMES,
    generate_all_visualizations,
    plot_bit_flip_vs_phase_flip,
    plot_circuit_depth_comparison,
    plot_depolarizing_comparison,
    plot_execution_time_comparison,
    plot_four_code_comparison,
    plot_logical_fidelity_comparison,
    plot_logical_vs_physical_error,
    plot_physical_qubit_overhead,
)

__all__ = [
    "DEFAULT_COMPARISON_NOISE_TYPES",
    "DEFAULT_COMPARISON_PROBABILITIES",
    "DEFAULT_COMPARISON_SHOTS",
    "ExperimentRecord",
    "build_comparison_dataframe",
    "build_fair_noise_profile",
    "estimate_pseudothreshold",
    "load_results_csv",
    "run_comparison_experiments",
    "run_single_experiment",
    "save_results_csv",
    "GRAPH_FILENAMES",
    "generate_all_visualizations",
    "plot_bit_flip_vs_phase_flip",
    "plot_circuit_depth_comparison",
    "plot_depolarizing_comparison",
    "plot_execution_time_comparison",
    "plot_four_code_comparison",
    "plot_logical_fidelity_comparison",
    "plot_logical_vs_physical_error",
    "plot_physical_qubit_overhead",
    "build_markdown_report_text",
    "generate_markdown_report",
]
