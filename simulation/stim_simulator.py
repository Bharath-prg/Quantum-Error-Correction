"""
Stim 1.16.0 stabilizer circuit simulation, DEM analysis, and Aer cross-validation.

Important Scope Note:
    Stim is a fast Clifford/stabilizer simulator and supports Pauli noise
    channels (``bit_flip`` via ``X_ERROR``, ``phase_flip`` via ``Z_ERROR``, and
    ``depolarizing`` via ``DEPOLARIZE1``). Non-Clifford / continuous Kraus
    channels supported by Qiskit Aer (such as ``amplitude_damping``,
    ``phase_damping``, and ``thermal_relaxation``) are NOT stabilizer channels
    and are rejected explicitly rather than approximated silently.

Convention Equivalence Note (Depolarizing):
    In Stim, ``DEPOLARIZE1(p)`` applies ``X``, ``Y``, and ``Z`` each with
    probability ``p / 3`` (total non-identity Pauli probability ``p``).
    In Qiskit Aer, ``depolarizing_error(p_aer, 1)`` applies ``X``, ``Y``, and
    ``Z`` each with probability ``p_aer / 4``. Therefore, equivalent comparison
    circuits in Qiskit Aer use ``pauli_error([("X", p/3), ("Y", p/3), ("Z", p/3),
    ("I", 1 - p)])`` (equivalently ``p_aer = 4 * p / 3`` for ``p <= 0.75``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, pauli_error
import stim

from config import DEFAULT_CONFIG
from simulation.logical_error import compute_logical_error_rate
from simulation.simulator import load_code


COMPATIBLE_STIM_NOISE_CHANNELS: Tuple[str, ...] = (
    "bit_flip",
    "phase_flip",
    "depolarizing",
)
VALID_LOGICAL_STATES: Tuple[str, ...] = ("0", "1", "+", "-")
DEFAULT_STIM_RESULTS_NAME: str = "stim_validation_results.csv"


@dataclass(frozen=True)
class StimSimulationResult:
    """Result from sampling a Stim stabilizer circuit and evaluating its DEM."""

    code_key: str
    code_variant: str
    initial_state: str
    noise_channel: str
    physical_error_rate: float
    shots: int
    seed: int
    logical_errors: int
    logical_error_rate: float
    std_error: float
    num_detectors: int
    num_observables: int
    dem_error_mechanisms: Optional[int]


@dataclass(frozen=True)
class StimAerComparisonResult:
    """Side-by-side validation of Stim vs. Qiskit Aer on equivalent circuits."""

    code_key: str
    code_variant: str
    initial_state: str
    noise_channel: str
    physical_error_rate: float
    stim_shots: int
    aer_shots: int
    stim_logical_error_rate: float
    aer_logical_error_rate: float
    abs_difference: float
    stim_std_error: float
    aer_std_error: float
    within_3sigma: bool
    seed: int


def _validate_stim_inputs(
    code_key: str,
    noise_channel: str,
    physical_error_rate: float,
    initial_state: str,
    shots: int,
) -> None:
    if noise_channel not in COMPATIBLE_STIM_NOISE_CHANNELS:
        raise ValueError(
            f"Noise channel '{noise_channel}' is not a Stim-compatible Pauli "
            f"stabilizer channel. Supported: {COMPATIBLE_STIM_NOISE_CHANNELS}."
        )
    if not (0.0 <= physical_error_rate <= 1.0):
        raise ValueError(
            f"physical_error_rate must be in [0, 1], got {physical_error_rate}."
        )
    if initial_state not in VALID_LOGICAL_STATES:
        raise ValueError(
            f"Unsupported initial_state '{initial_state}'. "
            f"Expected one of {VALID_LOGICAL_STATES}."
        )
    if shots <= 0:
        raise ValueError(f"shots must be positive, got {shots}.")
    if code_key not in ("repetition_3", "five_qubit", "steane_7", "shor_9"):
        raise ValueError(f"Unsupported code_key '{code_key}'.")


def _replace_pauli_noise_channel(
    circuit: stim.Circuit,
    noise_channel: str,
    physical_error_rate: float,
) -> stim.Circuit:
    """Replace DEPOLARIZE1 on data qubits with X_ERROR or Z_ERROR when requested."""
    if noise_channel == "depolarizing" or physical_error_rate == 0.0:
        return circuit

    target_gate = "X_ERROR" if noise_channel == "bit_flip" else "Z_ERROR"
    rewritten = stim.Circuit()
    for inst in circuit:
        if inst.name == "DEPOLARIZE1":
            targets = [t.value for t in inst.targets_copy()]
            rewritten.append(target_gate, targets, physical_error_rate)
        else:
            rewritten.append(inst)
    return rewritten


def build_compatible_stim_circuit(
    code_key: str,
    physical_error_rate: float,
    initial_state: str = "0",
    noise_channel: str = "depolarizing",
    repetition_mode: str = "bit_flip",
) -> stim.Circuit:
    """Build a Stim stabilizer circuit for any of the 4 codes with Pauli noise."""
    _validate_stim_inputs(
        code_key=code_key,
        noise_channel=noise_channel,
        physical_error_rate=physical_error_rate,
        initial_state=initial_state,
        shots=1,
    )
    code = load_code(code_key, repetition_mode=repetition_mode)
    if code_key == "repetition_3":
        return code.build_stim_circuit(
            physical_error_rate=physical_error_rate,
            initial_state=initial_state,
            noise_channel=noise_channel,
        )

    base_circuit = code.build_stim_circuit(
        physical_error_rate=physical_error_rate,
        initial_state=initial_state,
    )
    return _replace_pauli_noise_channel(
        base_circuit,
        noise_channel=noise_channel,
        physical_error_rate=physical_error_rate,
    )


def generate_detector_error_model(
    stim_circuit: stim.Circuit,
) -> Optional[stim.DetectorErrorModel]:
    """Generate a Stim ``DetectorErrorModel`` when noise mechanisms exist."""
    try:
        return stim_circuit.detector_error_model()
    except Exception:
        return None


def run_stim_simulation(
    code_key: str,
    physical_error_rate: float,
    initial_state: str = "0",
    noise_channel: str = "depolarizing",
    shots: int = 10000,
    seed: int = 42,
    repetition_mode: str = "bit_flip",
) -> StimSimulationResult:
    """Generate a Stim circuit, build its DEM, sample shots, and decode errors."""
    _validate_stim_inputs(
        code_key=code_key,
        noise_channel=noise_channel,
        physical_error_rate=physical_error_rate,
        initial_state=initial_state,
        shots=shots,
    )
    code = load_code(code_key, repetition_mode=repetition_mode)
    stim_circuit = build_compatible_stim_circuit(
        code_key=code_key,
        physical_error_rate=physical_error_rate,
        initial_state=initial_state,
        noise_channel=noise_channel,
        repetition_mode=repetition_mode,
    )

    dem = generate_detector_error_model(stim_circuit) if physical_error_rate > 0.0 else None
    sampler = stim_circuit.compile_detector_sampler(seed=seed)
    detectors, observables = sampler.sample(shots=shots, separate_observables=True)

    logical_errors_arr = code.decode_stim_samples(
        detectors=detectors,
        observables=observables,
        initial_state=initial_state,
    )
    err_count = int(np.sum(logical_errors_arr))
    ler = float(err_count / shots)
    std_err = float(np.sqrt(ler * (1.0 - ler) / shots))

    code_variant = (
        f"repetition_3_{repetition_mode}" if code_key == "repetition_3" else code_key
    )
    return StimSimulationResult(
        code_key=code_key,
        code_variant=code_variant,
        initial_state=initial_state,
        noise_channel=noise_channel,
        physical_error_rate=float(physical_error_rate),
        shots=shots,
        seed=seed,
        logical_errors=err_count,
        logical_error_rate=ler,
        std_error=std_err,
        num_detectors=int(stim_circuit.num_detectors),
        num_observables=int(stim_circuit.num_observables),
        dem_error_mechanisms=len(dem) if dem is not None else 0,
    )


def _build_equivalent_aer_data_noise(
    noise_channel: str,
    physical_error_rate: float,
) -> Optional[NoiseModel]:
    """Build an Aer NoiseModel on ``id`` matching Stim's data-qubit Pauli noise."""
    if physical_error_rate == 0.0:
        return None

    if noise_channel == "bit_flip":
        q_err = pauli_error([("X", physical_error_rate), ("I", 1.0 - physical_error_rate)])
    elif noise_channel == "phase_flip":
        q_err = pauli_error([("Z", physical_error_rate), ("I", 1.0 - physical_error_rate)])
    elif noise_channel == "depolarizing":
        p_each = physical_error_rate / 3.0
        q_err = pauli_error(
            [
                ("X", p_each),
                ("Y", p_each),
                ("Z", p_each),
                ("I", 1.0 - physical_error_rate),
            ]
        )
    else:
        raise ValueError(f"Unsupported noise_channel '{noise_channel}'.")

    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(q_err, ["id"])
    return nm


def compare_stim_and_aer(
    code_key: str,
    physical_error_rate: float,
    initial_state: str = "0",
    noise_channel: str = "depolarizing",
    stim_shots: int = 20000,
    aer_shots: int = 4096,
    seed: int = 42,
    repetition_mode: str = "bit_flip",
) -> StimAerComparisonResult:
    """Compare Stim and Qiskit Aer on mathematically equivalent stabilizer circuits."""
    stim_res = run_stim_simulation(
        code_key=code_key,
        physical_error_rate=physical_error_rate,
        initial_state=initial_state,
        noise_channel=noise_channel,
        shots=stim_shots,
        seed=seed,
        repetition_mode=repetition_mode,
    )

    code = load_code(code_key, repetition_mode=repetition_mode)
    qc = code.build_qiskit_circuit(
        initial_state=initial_state,
        include_correction=True,
        insert_noise_id=(physical_error_rate > 0.0),
    )
    noise_model = _build_equivalent_aer_data_noise(noise_channel, physical_error_rate)
    sim = (
        AerSimulator(method="stabilizer", noise_model=noise_model)
        if noise_model is not None
        else AerSimulator(method="stabilizer")
    )
    tqc = transpile(qc, sim, optimization_level=0)
    raw_counts = sim.run(tqc, shots=aer_shots, seed_simulator=seed).result().get_counts()
    decoded = code.decode_qiskit_counts(raw_counts, initial_state=initial_state)
    aer_ler = compute_logical_error_rate(
        counts=decoded,
        expected_logical_bit=code.expected_logical_bit(initial_state),
        code_key=code_key,
        physical_error_rate=physical_error_rate,
    )

    diff = abs(stim_res.logical_error_rate - aer_ler.logical_error_rate)
    combined_se = float(np.sqrt(stim_res.std_error**2 + aer_ler.std_error**2))
    within_3sigma = bool(diff <= max(3.0 * combined_se, 1e-9))

    return StimAerComparisonResult(
        code_key=code_key,
        code_variant=stim_res.code_variant,
        initial_state=initial_state,
        noise_channel=noise_channel,
        physical_error_rate=float(physical_error_rate),
        stim_shots=stim_shots,
        aer_shots=aer_shots,
        stim_logical_error_rate=stim_res.logical_error_rate,
        aer_logical_error_rate=aer_ler.logical_error_rate,
        abs_difference=diff,
        stim_std_error=stim_res.std_error,
        aer_std_error=aer_ler.std_error,
        within_3sigma=within_3sigma,
        seed=seed,
    )


def save_stim_results_csv(
    results: Iterable[Any],
    output_path: Path = DEFAULT_CONFIG.results_dir / DEFAULT_STIM_RESULTS_NAME,
) -> Path:
    """Persist Stim simulation or Stim-vs-Aer validation results separately to CSV."""
    rows: List[Dict[str, Any]] = [asdict(item) for item in results]
    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def run_stim_validation_suite(
    probabilities: Sequence[float] = (0.001, 0.005, 0.01, 0.02, 0.05),
    noise_channel: str = "depolarizing",
    stim_shots: int = 10000,
    aer_shots: int = 2048,
    base_seed: int = 42,
    output_csv: Optional[Path] = DEFAULT_CONFIG.results_dir / DEFAULT_STIM_RESULTS_NAME,
) -> pd.DataFrame:
    """Run Stim-vs-Aer validation across all four codes and save separately."""
    configs: List[Tuple[str, str]] = [
        ("repetition_3", "bit_flip"),
        ("repetition_3", "phase_flip"),
        ("five_qubit", "bit_flip"),
        ("steane_7", "bit_flip"),
        ("shor_9", "bit_flip"),
    ]
    results: List[StimAerComparisonResult] = []
    idx = 0
    for code_key, rep_mode in configs:
        for prob in probabilities:
            res = compare_stim_and_aer(
                code_key=code_key,
                physical_error_rate=float(prob),
                initial_state="0",
                noise_channel=noise_channel,
                stim_shots=stim_shots,
                aer_shots=aer_shots,
                seed=base_seed + idx,
                repetition_mode=rep_mode,
            )
            results.append(res)
            idx += 1

    df = pd.DataFrame([asdict(r) for r in results])
    if output_csv is not None:
        save_stim_results_csv(results, output_path=output_csv)
    return df
