"""
Markdown report generator for QEC benchmark experiments.

Produces structured summary reports in ``results/`` containing experiment
configuration, code metadata, pseudo-threshold estimates, and comparison tables.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import DEFAULT_CONFIG, ProjectConfig


def build_markdown_report_text(
    df: pd.DataFrame,
    config: ProjectConfig = DEFAULT_CONFIG,
) -> str:
    """Build a Markdown experiment summary report string from real results."""
    lines = [
        f"# {config.project_title}",
        "",
        "## Experiment Configuration",
        f"- **Default Noise Model**: `{config.noise.default_noise_model}`",
        f"- **Aer Shots**: `{config.simulation.shots}`",
        f"- **Stim Validation Enabled**: `{config.simulation.validate_with_stim}`",
        f"- **Random Seed**: `{config.simulation.seed}`",
        "",
        "## Summary Results",
        "",
    ]

    if df.empty:
        lines.append(
            "_No simulation results recorded yet. Run `python main.py` or the "
            "Streamlit dashboard to generate experimental results._"
        )
    else:
        headers = [str(col) for col in df.columns]
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for _, row in df.iterrows():
            lines.append("| " + " | ".join(str(row[col]) for col in df.columns) + " |")

    return "\n".join(lines) + "\n"


def generate_markdown_report(
    df: pd.DataFrame,
    output_path: Path,
    config: ProjectConfig = DEFAULT_CONFIG,
) -> Path:
    """Write a Markdown experiment summary report to disk.

    Args:
        df: Benchmark DataFrame produced by ``build_comparison_dataframe``.
        output_path: Destination Markdown file path.
        config: Project configuration used during the experiment.

    Returns:
        Resolved path to the generated Markdown report.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(build_markdown_report_text(df, config=config), encoding="utf-8")
    return output_path
