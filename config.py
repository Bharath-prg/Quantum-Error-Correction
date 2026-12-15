"""
Default project configuration and simulation settings.

This module centralizes all tunable parameters for the Quantum Error Correction
(QEC) benchmarking project:
- Project directory paths
- Supported quantum error-correcting code specifications
- Realistic noise model parameters (depolarizing, readout, and thermal relaxation)
- Qiskit Aer & Stim simulation settings
- Analysis, visualization, and Streamlit dashboard defaults
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple


# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent
RESULTS_DIR: Path = PROJECT_ROOT / "results"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"


# ---------------------------------------------------------------------------
# Quantum Error-Correcting Code Specifications
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CodeSpec:
    """Metadata describing a quantum error-correcting code [[n, k, d]].

    Attributes:
        key: Internal identifier used across modules and result tables.
        name: Human-readable display name.
        n_data_qubits: Number of physical data qubits (n).
        k_logical_qubits: Number of encoded logical qubits (k).
        distance: Code distance (d).
        n_ancilla_qubits: Number of syndrome measurement ancilla qubits.
        corrects: Error family corrected by the code.
    """

    key: str
    name: str
    n_data_qubits: int
    k_logical_qubits: int
    distance: int
    n_ancilla_qubits: int
    corrects: str


CODE_SPECS: Dict[str, CodeSpec] = {
    "repetition_3": CodeSpec(
        key="repetition_3",
        name="3-Qubit Repetition Code [[3,1,3]]",
        n_data_qubits=3,
        k_logical_qubits=1,
        distance=3,
        n_ancilla_qubits=2,
        corrects="Single bit-flip (X) or phase-flip (Z) error",
    ),
    "five_qubit": CodeSpec(
        key="five_qubit",
        name="5-Qubit Perfect Code [[5,1,3]]",
        n_data_qubits=5,
        k_logical_qubits=1,
        distance=3,
        n_ancilla_qubits=4,
        corrects="Arbitrary single-qubit (X, Y, Z) error",
    ),
    "steane_7": CodeSpec(
        key="steane_7",
        name="7-Qubit Steane CSS Code [[7,1,3]]",
        n_data_qubits=7,
        k_logical_qubits=1,
        distance=3,
        n_ancilla_qubits=6,
        corrects="Arbitrary single-qubit (X, Y, Z) error",
    ),
    "shor_9": CodeSpec(
        key="shor_9",
        name="9-Qubit Shor Code [[9,1,3]]",
        n_data_qubits=9,
        k_logical_qubits=1,
        distance=3,
        n_ancilla_qubits=8,
        corrects="Arbitrary single-qubit (X, Y, Z) error",
    ),
}


# ---------------------------------------------------------------------------
# Noise Model Settings
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class NoiseConfig:
    """Default parameters for Qiskit Aer and Stim noise models.

    Attributes:
        default_noise_model: Identifier for the default noise profile.
        physical_error_rates: Sweep values for physical error probability p.
        single_qubit_gate_error: Baseline depolarizing rate for 1-qubit gates.
        two_qubit_gate_error: Baseline depolarizing rate for 2-qubit gates (CX/CZ).
        measurement_error: Bit-flip probability on classical readout.
        reset_error: Imperfect qubit reset probability.
        t1_us: Amplitude damping relaxation time T1 in microseconds.
        t2_us: Dephasing relaxation time T2 in microseconds (must satisfy T2 <= 2*T1).
        gate_time_1q_ns: Single-qubit gate duration in nanoseconds.
        gate_time_2q_ns: Two-qubit gate duration in nanoseconds.
        measurement_time_ns: Measurement duration in nanoseconds.
    """

    default_noise_model: str = "realistic_depolarizing"
    physical_error_rates: Tuple[float, ...] = (
        0.001,
        0.002,
        0.005,
        0.01,
        0.02,
        0.05,
        0.08,
        0.10,
    )
    single_qubit_gate_error: float = 0.001
    two_qubit_gate_error: float = 0.01
    measurement_error: float = 0.01
    reset_error: float = 0.005
    t1_us: float = 100.0
    t2_us: float = 80.0
    gate_time_1q_ns: float = 50.0
    gate_time_2q_ns: float = 300.0
    measurement_time_ns: float = 1000.0


# ---------------------------------------------------------------------------
# Simulation Settings
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SimulationConfig:
    """Execution parameters for Qiskit Aer and Stim backends.

    Attributes:
        shots: Number of Monte Carlo shots per Qiskit Aer circuit run.
        stim_shots: Number of shots for fast Stim stabilizer validation runs.
        seed: Random seed for reproducible sampling across Aer and Stim.
        aer_method: Qiskit Aer simulation method ('automatic', 'stabilizer', etc.).
        validate_with_stim: Whether to cross-validate Clifford circuits in Stim.
        logical_states: Logical basis states to evaluate during benchmarking.
        active_codes: Ordered tuple of code keys included in full experiments.
    """

    shots: int = 4096
    stim_shots: int = 10000
    seed: int = 42
    aer_method: str = "automatic"
    validate_with_stim: bool = True
    logical_states: Tuple[str, ...] = ("0", "+")
    active_codes: Tuple[str, ...] = (
        "repetition_3",
        "five_qubit",
        "steane_7",
        "shor_9",
    )


# ---------------------------------------------------------------------------
# Analysis & Dashboard Settings
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AnalysisConfig:
    """Output filenames and plotting defaults for analysis artifacts."""

    results_csv_name: str = "qec_benchmark_results.csv"
    summary_report_name: str = "qec_benchmark_report.md"
    figure_dpi: int = 300
    figure_format: str = "png"


@dataclass(frozen=True)
class DashboardConfig:
    """UI defaults for the Streamlit interactive dashboard."""

    page_title: str = "QEC Benchmark Dashboard | Qiskit Aer & Stim"
    layout: str = "wide"
    default_shots: int = 2048


@dataclass(frozen=True)
class ProjectConfig:
    """Top-level configuration container aggregating all sub-configurations."""

    project_title: str = (
        "Small Quantum Error-Correcting Codes in Qiskit Aer: "
        "Logical Error Rates of the 3-qubit, 5-qubit, Steane and Shor Codes "
        "under Realistic Noise"
    )
    results_dir: Path = RESULTS_DIR
    notebooks_dir: Path = NOTEBOOKS_DIR
    codes: Dict[str, CodeSpec] = field(default_factory=lambda: dict(CODE_SPECS))
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)


DEFAULT_CONFIG = ProjectConfig()


def ensure_directories(config: ProjectConfig = DEFAULT_CONFIG) -> None:
    """Create output directories if they do not already exist."""
    config.results_dir.mkdir(parents=True, exist_ok=True)
    config.notebooks_dir.mkdir(parents=True, exist_ok=True)
