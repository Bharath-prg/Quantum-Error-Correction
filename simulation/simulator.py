"""
Circuit execution engine for Qiskit Aer and Stim.

Responsibilities:
    - Run Qiskit ``QuantumCircuit`` instances on ``qiskit_aer.AerSimulator``
      with an attached ``NoiseModel`` and reproducible random seed.
    - Execute equivalent stabilizer circuits in ``stim`` for high-shot
      cross-validation of logical error scaling.
    - Provide a unified end-to-end ``simulate_qec_code`` pipeline connecting
      all four QEC codes (3-qubit, 5-qubit, Steane, Shor) with Qiskit Aer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel

from codes import CODE_CLASSES
from codes.repetition_3 import Repetition3Code
from simulation.logical_error import LogicalErrorResult, compute_logical_error_rate
from simulation.noise_model import NoiseProfile, build_aer_noise_model


VALID_LOGICAL_STATES = ("0", "1", "+", "-")


@dataclass(frozen=True)
class SimulationRunResult:
    """Structured output of a complete QEC circuit simulation run.

    Attributes:
        code_key: Code identifier (``'repetition_3'``, ``'five_qubit'``,
            ``'steane_7'``, or ``'shor_9'``).
        initial_state: Logical basis state prepared (``'0'``, ``'1'``, ``'+'``, ``'-'``).
        noise_profile: ``NoiseProfile`` applied to the circuit, or ``None`` for noiseless.
        shots: Number of Monte Carlo shots executed in Qiskit Aer.
        seed: Random seed used for simulator execution.
        raw_counts: Raw Qiskit classical-register bitstring counts.
        decoded_counts: Decoded logical outcome counts ``{'0': n0, '1': n1}``.
        logical_error_result: Statistical summary (P_L and binomial standard error).
        syndrome_counts: Aggregated syndrome register counts observed across shots.
        stim_logical_error_rate: Optional Stim stabilizer cross-validation P_L.
    """

    code_key: str
    initial_state: str
    noise_profile: Optional[NoiseProfile]
    shots: int
    seed: int
    raw_counts: Dict[str, int]
    decoded_counts: Dict[str, int]
    logical_error_result: LogicalErrorResult
    syndrome_counts: Dict[str, int]
    stim_logical_error_rate: Optional[float] = None


def load_code(code_key: str, repetition_mode: str = "bit_flip") -> Any:
    """Instantiate one of the four registered QEC code classes."""
    if code_key not in CODE_CLASSES:
        raise ValueError(
            f"Unsupported code_key '{code_key}'. "
            f"Expected one of {tuple(CODE_CLASSES.keys())}."
        )
    if code_key == "repetition_3":
        return Repetition3Code(mode=repetition_mode)
    return CODE_CLASSES[code_key]()


def run_aer_simulation(
    circuit: QuantumCircuit,
    noise_model: Optional[NoiseModel] = None,
    shots: int = 4096,
    seed: int = 42,
    method: str = "automatic",
    optimization_level: int = 0,
) -> Dict[str, int]:
    """Execute a Qiskit circuit on Qiskit AerSimulator and return counts.

    Args:
        circuit: Qiskit ``QuantumCircuit`` to simulate.
        noise_model: Optional Qiskit Aer ``NoiseModel``.
        shots: Number of measurement shots (> 0).
        seed: Random seed for simulator reproducibility.
        method: Aer simulation method (e.g., ``"automatic"``, ``"stabilizer"``).
        optimization_level: Transpiler optimization level (default 0 preserves
            exact circuit gates and noise-model attachments).

    Returns:
        Dictionary mapping measured bitstrings to shot counts.
    """
    if shots <= 0:
        raise ValueError(f"shots must be positive, got {shots}.")

    if noise_model is not None:
        simulator = AerSimulator(method=method, noise_model=noise_model)
    else:
        simulator = AerSimulator(method=method)

    transpiled = transpile(circuit, simulator, optimization_level=optimization_level)
    job = simulator.run(transpiled, shots=shots, seed_simulator=seed)
    counts = job.result().get_counts()
    return {str(k): int(v) for k, v in counts.items()}


def run_stim_validation(
    stim_circuit: Any,
    shots: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Sample a Stim stabilizer circuit to cross-validate logical error rates.

    Args:
        stim_circuit: ``stim.Circuit`` containing detectors and observables.
        shots: Number of stabilizer Monte Carlo samples (> 0).
        seed: Random seed for Stim sampler.

    Returns:
        Dictionary with ``detectors``, ``observables``, ``shots``, and ``seed``.
    """
    if shots <= 0:
        raise ValueError(f"shots must be positive, got {shots}.")

    sampler = stim_circuit.compile_detector_sampler(seed=seed)
    detectors, observables = sampler.sample(shots=shots, separate_observables=True)
    return {
        "detectors": detectors,
        "observables": observables,
        "shots": shots,
        "seed": seed,
    }


def _extract_syndrome_counts(raw_counts: Dict[str, int]) -> Dict[str, int]:
    """Extract classical syndrome bitstring distribution from raw Qiskit counts."""
    syn_counts: Dict[str, int] = {}
    for bitstring, count in raw_counts.items():
        parts = bitstring.split()
        syn_key = " ".join(parts[1:]) if len(parts) > 1 else ""
        syn_counts[syn_key] = syn_counts.get(syn_key, 0) + int(count)
    return syn_counts


def simulate_qec_code(
    code_key: str,
    initial_state: str = "0",
    noise_profile: Optional[NoiseProfile] = None,
    shots: int = 4096,
    seed: int = 42,
    method: str = "automatic",
    repetition_mode: str = "bit_flip",
    include_correction: bool = True,
    validate_with_stim: bool = False,
    stim_shots: int = 10000,
) -> SimulationRunResult:
    """Run the full end-to-end QEC pipeline for a selected code in Qiskit Aer.

    Pipeline:
        1. Load selected QEC code (3-qubit, 5-qubit, Steane, or Shor).
        2. Build Qiskit circuit (prepare -> encode -> syndrome -> decode -> correct -> readout).
        3. Construct Qiskit Aer ``NoiseModel`` from ``noise_profile`` (if given).
        4. Transpile and execute circuit on ``AerSimulator``.
        5. Decode logical readout counts and compute logical error statistics.
        6. Optionally cross-validate in ``stim``.
    """
    if initial_state not in VALID_LOGICAL_STATES:
        raise ValueError(
            f"Unsupported initial_state '{initial_state}'. "
            f"Expected one of {VALID_LOGICAL_STATES}."
        )

    code = load_code(code_key, repetition_mode=repetition_mode)
    circuit = code.build_qiskit_circuit(
        initial_state=initial_state,
        include_correction=include_correction,
    )

    noise_model = (
        build_aer_noise_model(noise_profile) if noise_profile is not None else None
    )
    raw_counts = run_aer_simulation(
        circuit=circuit,
        noise_model=noise_model,
        shots=shots,
        seed=seed,
        method=method,
        optimization_level=0,
    )

    decoded_counts = code.decode_qiskit_counts(raw_counts, initial_state=initial_state)
    syndrome_counts = _extract_syndrome_counts(raw_counts)
    p_phys = (
        float(noise_profile.physical_error_rate)
        if noise_profile is not None
        else 0.0
    )
    logical_result = compute_logical_error_rate(
        counts=decoded_counts,
        expected_logical_bit=code.expected_logical_bit(initial_state),
        code_key=code_key,
        physical_error_rate=p_phys,
    )

    stim_p_logical: Optional[float] = None
    if validate_with_stim:
        stim_circuit = code.build_stim_circuit(
            physical_error_rate=p_phys,
            initial_state=initial_state,
        )
        stim_samples = run_stim_validation(
            stim_circuit=stim_circuit,
            shots=stim_shots,
            seed=seed,
        )
        logical_errors = code.decode_stim_samples(
            stim_samples["detectors"],
            stim_samples["observables"],
            initial_state=initial_state,
        )
        stim_p_logical = float(np.mean(logical_errors))

    return SimulationRunResult(
        code_key=code_key,
        initial_state=initial_state,
        noise_profile=noise_profile,
        shots=shots,
        seed=seed,
        raw_counts=raw_counts,
        decoded_counts=decoded_counts,
        logical_error_result=logical_result,
        syndrome_counts=syndrome_counts,
        stim_logical_error_rate=stim_p_logical,
    )
