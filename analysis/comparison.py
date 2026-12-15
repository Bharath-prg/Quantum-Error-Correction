"""
Experimental comparison and benchmarking module using Pandas.

Responsibilities:
    - Run scientifically fair, reproducible Qiskit Aer simulations across all
      four QEC codes (with separate experiments for the 3-qubit code's bit-flip
      and phase-flip variants).
    - Measure circuit depth, gate count, execution time, discrete logical error
      rate, and optional entangled-reference logical fidelity.
    - Assemble tidy Pandas DataFrames compatible with ``visualization.py``,
      ``report_generator.py``, and ``dashboard/app.py``, and export CSV files.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import pandas as pd
from qiskit import transpile
from qiskit_aer import AerSimulator

from config import CODE_SPECS, DEFAULT_CONFIG
from simulation.logical_error import (
    LogicalErrorResult,
    compute_entangled_reference_fidelity,
)
from simulation.noise_model import NoiseProfile, build_aer_noise_model
from simulation.simulator import load_code, simulate_qec_code


DEFAULT_COMPARISON_PROBABILITIES: Tuple[float, ...] = (
    0.001,
    0.005,
    0.01,
    0.02,
    0.05,
)
DEFAULT_COMPARISON_NOISE_TYPES: Tuple[str, ...] = (
    "bit_flip",
    "phase_flip",
    "depolarizing",
    "amplitude_damping",
    "readout",
)
DEFAULT_COMPARISON_SHOTS: int = 10000

# Backward-compatible minimal columns for LogicalErrorResult DataFrames
EXPECTED_COLUMNS = [
    "code_key",
    "physical_error_rate",
    "shots",
    "logical_errors",
    "logical_error_rate",
    "std_error",
]

EXPERIMENT_COLUMNS = [
    "code_key",
    "code_variant",
    "code_name",
    "physical_qubits",
    "total_circuit_qubits",
    "noise_type",
    "physical_error_rate",
    "input_state",
    "shots",
    "logical_errors",
    "logical_error_rate",
    "logical_error_percentage",
    "std_error",
    "ci_lower",
    "ci_upper",
    "logical_fidelity",
    "circuit_depth",
    "gate_count",
    "execution_time_s",
    "seed",
]


@dataclass(frozen=True)
class ExperimentRecord:
    """Complete experimental record for one (code, noise, p, state) run."""

    code_key: str
    code_variant: str
    code_name: str
    physical_qubits: int
    total_circuit_qubits: int
    noise_type: str
    physical_error_rate: float
    input_state: str
    shots: int
    logical_errors: int
    logical_error_rate: float
    logical_error_percentage: float
    std_error: float
    ci_lower: float
    ci_upper: float
    logical_fidelity: Optional[float]
    circuit_depth: int
    gate_count: int
    execution_time_s: float
    seed: int


def build_fair_noise_profile(noise_type: str, probability: float) -> NoiseProfile:
    """Build a ``NoiseProfile`` isolating the requested noise channel at ``p``.

    For gate-noise channels (``bit_flip``, ``phase_flip``, ``depolarizing``,
    ``amplitude_damping``, ``phase_damping``), 1q and 2q gate error rates are
    both set to ``probability`` while measurement error is 0.0. For ``readout``,
    only ``measurement_error`` is set to ``probability``.
    """
    if noise_type == "readout":
        return NoiseProfile(
            name="readout",
            physical_error_rate=probability,
            single_qubit_error=0.0,
            two_qubit_error=0.0,
            measurement_error=probability,
        )
    return NoiseProfile(
        name=noise_type,
        physical_error_rate=probability,
        single_qubit_error=probability,
        two_qubit_error=probability,
        measurement_error=0.0,
    )


def _describe_code_variant(code_key: str, repetition_mode: str) -> Tuple[str, str]:
    """Return (code_variant, human_readable_name)."""
    if code_key == "repetition_3":
        label = "Bit-Flip" if repetition_mode == "bit_flip" else "Phase-Flip"
        return (
            f"repetition_3_{repetition_mode}",
            f"3-Qubit Repetition Code ({label}) [[3,1,3]]",
        )
    return code_key, CODE_SPECS[code_key].name


def run_single_experiment(
    code_key: str,
    noise_type: str,
    probability: float,
    input_state: str = "0",
    shots: int = DEFAULT_COMPARISON_SHOTS,
    seed: int = 42,
    repetition_mode: str = "bit_flip",
    include_fidelity: bool = True,
    fidelity_shots: int = 64,
) -> ExperimentRecord:
    """Execute one real Qiskit Aer QEC experiment and record all metrics."""
    code = load_code(code_key, repetition_mode=repetition_mode)
    code_variant, code_name = _describe_code_variant(code_key, repetition_mode)
    noise_profile = build_fair_noise_profile(noise_type, probability)

    # Inspect transpiled circuit depth & gate count on the actual noisy simulator
    circuit = code.build_qiskit_circuit(initial_state=input_state, include_correction=True)
    noise_model = build_aer_noise_model(noise_profile)
    sim_for_metrics = AerSimulator(noise_model=noise_model)
    transpiled = transpile(circuit, sim_for_metrics, optimization_level=0)
    circuit_depth = int(transpiled.depth())
    gate_count = int(transpiled.size())

    t0 = time.perf_counter()
    sim_res = simulate_qec_code(
        code_key=code_key,
        initial_state=input_state,
        noise_profile=noise_profile,
        shots=shots,
        seed=seed,
        repetition_mode=repetition_mode,
        include_correction=True,
    )
    elapsed = float(time.perf_counter() - t0)

    logical_fidelity: Optional[float] = None
    if include_fidelity:
        fid_res = compute_entangled_reference_fidelity(
            code_key=code_key,
            noise_profile=noise_profile,
            shots=fidelity_shots,
            seed=seed,
            repetition_mode=repetition_mode,
            include_correction=True,
        )
        logical_fidelity = fid_res.logical_fidelity

    ler = sim_res.logical_error_result
    return ExperimentRecord(
        code_key=code_key,
        code_variant=code_variant,
        code_name=code_name,
        physical_qubits=code.n_data_qubits,
        total_circuit_qubits=code.n_data_qubits + code.n_ancilla_qubits,
        noise_type=noise_type,
        physical_error_rate=float(probability),
        input_state=input_state,
        shots=ler.shots,
        logical_errors=ler.logical_errors,
        logical_error_rate=ler.logical_error_rate,
        logical_error_percentage=float(
            ler.logical_error_percentage
            if ler.logical_error_percentage is not None
            else 100.0 * ler.logical_error_rate
        ),
        std_error=ler.std_error,
        ci_lower=ler.ci_lower,
        ci_upper=ler.ci_upper,
        logical_fidelity=logical_fidelity,
        circuit_depth=circuit_depth,
        gate_count=gate_count,
        execution_time_s=elapsed,
        seed=seed,
    )


def run_comparison_experiments(
    noise_types: Sequence[str] = DEFAULT_COMPARISON_NOISE_TYPES,
    probabilities: Sequence[float] = DEFAULT_COMPARISON_PROBABILITIES,
    input_state: str = "0",
    shots: int = DEFAULT_COMPARISON_SHOTS,
    base_seed: int = 42,
    include_repetition_variants: bool = True,
    include_fidelity: bool = True,
    fidelity_shots: int = 64,
    output_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """Run controlled comparison experiments across all 4 QEC codes.

    Executes separate runs for the 3-qubit repetition code's bit-flip and
    phase-flip variants alongside the 5-qubit, Steane, and Shor codes.
    """
    code_runs: List[Tuple[str, str]] = [
        ("repetition_3", "bit_flip"),
    ]
    if include_repetition_variants:
        code_runs.append(("repetition_3", "phase_flip"))
    code_runs.extend(
        [
            ("five_qubit", "bit_flip"),
            ("steane_7", "bit_flip"),
            ("shor_9", "bit_flip"),
        ]
    )

    records: List[ExperimentRecord] = []
    run_idx = 0
    for code_key, rep_mode in code_runs:
        for noise_type in noise_types:
            for prob in probabilities:
                seed = base_seed + run_idx
                run_idx += 1
                rec = run_single_experiment(
                    code_key=code_key,
                    noise_type=noise_type,
                    probability=float(prob),
                    input_state=input_state,
                    shots=shots,
                    seed=seed,
                    repetition_mode=rep_mode,
                    include_fidelity=include_fidelity,
                    fidelity_shots=fidelity_shots,
                )
                records.append(rec)

    df = build_comparison_dataframe(records)
    if output_csv is not None:
        save_results_csv(df, output_csv)
    return df


def build_comparison_dataframe(
    results: Iterable[Union[LogicalErrorResult, ExperimentRecord]],
) -> pd.DataFrame:
    """Convert ``LogicalErrorResult`` or ``ExperimentRecord`` items into a DataFrame."""
    items = list(results)
    if not items:
        return pd.DataFrame(columns=EXPECTED_COLUMNS)

    records = [asdict(item) for item in items]
    if isinstance(items[0], ExperimentRecord):
        df = pd.DataFrame(records, columns=EXPERIMENT_COLUMNS)
        return df.sort_values(
            by=["noise_type", "code_variant", "physical_error_rate"]
        ).reset_index(drop=True)

    df = pd.DataFrame(records, columns=EXPECTED_COLUMNS)
    return df.sort_values(by=["code_key", "physical_error_rate"]).reset_index(
        drop=True
    )


def save_results_csv(df: pd.DataFrame, output_path: Path) -> Path:
    """Save experimental comparison DataFrame to disk as CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def load_results_csv(
    csv_path: Path = DEFAULT_CONFIG.results_dir / DEFAULT_CONFIG.analysis.results_csv_name,
) -> pd.DataFrame:
    """Load saved experimental comparison results from CSV."""
    return pd.read_csv(csv_path)


def estimate_pseudothreshold(
    df: pd.DataFrame,
    code_key: str,
    noise_type: Optional[str] = None,
) -> Optional[float]:
    """Find the largest physical error rate where LER < p for a given code."""
    subset = df[df["code_key"] == code_key]
    if noise_type is not None and "noise_type" in subset.columns:
        subset = subset[subset["noise_type"] == noise_type]
    below_breakeven = subset[
        subset["logical_error_rate"] < subset["physical_error_rate"]
    ]
    if below_breakeven.empty:
        return None
    return float(below_breakeven["physical_error_rate"].max())
