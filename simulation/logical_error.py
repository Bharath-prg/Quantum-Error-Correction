"""
Logical error rate estimation, confidence intervals, and quantum state fidelity.

Conceptual Distinction:
    - **Logical Error Rate (LER)**: Classical discrete failure probability
      ``LER = incorrect_logical_outcomes / total_shots`` measured after
      syndrome extraction, decoding, conditional recovery, and logical basis
      readout (e.g., Z_L or X_L).
    - **Quantum State Infidelity (1 - F)**: Full coherent quantum-channel
      fidelity loss computed via an untouched entangled reference qubit
      ``|Phi+> = (|00> + |11>) / sqrt(2)`` after encoding, noisy evolution,
      recovery, and decoding. Unlike discrete LER in a single basis, entangled
      fidelity is simultaneously sensitive to both bit-flip and phase-flip errors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.quantum_info import DensityMatrix, Statevector, state_fidelity
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, pauli_error
from scipy.stats import norm

from codes import CODE_CLASSES
from codes.repetition_3 import Repetition3Code
from simulation.noise_model import (
    DEFAULT_1Q_BASIS_GATES,
    DEFAULT_2Q_BASIS_GATES,
    NoiseProfile,
    _build_gate_errors,
)


@dataclass(frozen=True)
class LogicalErrorResult:
    """Summary statistics for a single discrete QEC simulation point.

    Attributes:
        code_key: Identifier of the QEC code evaluated.
        physical_error_rate: Physical error rate p.
        shots: Total number of experimental Monte Carlo shots (> 0).
        logical_errors: Count of incorrect logical outcomes after recovery.
        logical_error_rate: Empirical logical error probability LER = errors / shots.
        std_error: Binomial standard error sqrt(LER * (1 - LER) / shots).
        logical_error_percentage: LER expressed as a percentage in [0, 100].
        ci_lower: Lower bound of the Wilson score binomial confidence interval.
        ci_upper: Upper bound of the Wilson score binomial confidence interval.
        confidence_level: Confidence level used for the interval (default 0.95).
        logical_fidelity: Optional entangled-reference state fidelity in [0, 1].
    """

    code_key: str
    physical_error_rate: float
    shots: int
    logical_errors: int
    logical_error_rate: float
    std_error: float
    logical_error_percentage: Optional[float] = None
    ci_lower: float = 0.0
    ci_upper: float = 0.0
    confidence_level: float = 0.95
    logical_fidelity: Optional[float] = None

    def __post_init__(self) -> None:
        if self.logical_error_percentage is None:
            object.__setattr__(
                self,
                "logical_error_percentage",
                float(100.0 * self.logical_error_rate),
            )


@dataclass(frozen=True)
class EntangledFidelityResult:
    """Quantum state-preservation fidelity evaluated against |Phi+> reference.

    Attributes:
        code_key: Identifier of the QEC code evaluated.
        physical_error_rate: Physical error probability p.
        shots: Number of simulation shots averaged for the density matrix.
        logical_fidelity: State fidelity F(rho_recovered, |Phi+><Phi+|) in [0, 1].
        state_infidelity: Complementary quantum-state infidelity 1 - F.
    """

    code_key: str
    physical_error_rate: float
    shots: int
    logical_fidelity: float
    state_infidelity: float


def wilson_confidence_interval(
    errors: int,
    shots: int,
    confidence_level: float = 0.95,
) -> Tuple[float, float]:
    """Compute the Wilson score binomial confidence interval for LER.

    Unlike the naive Wald interval, the Wilson score interval remains well
    behaved at zero or near-unit error rates and stays strictly within [0, 1].
    """
    if shots <= 0:
        raise ValueError(f"shots must be positive, got {shots}.")
    if errors < 0 or errors > shots:
        raise ValueError(f"errors must be in [0, {shots}], got {errors}.")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError(
            f"confidence_level must be strictly in (0, 1), got {confidence_level}."
        )

    p_hat = errors / shots
    z = float(norm.ppf(0.5 * (1.0 + confidence_level)))
    z2_over_n = (z * z) / shots
    denom = 1.0 + z2_over_n
    center = (p_hat + 0.5 * z2_over_n) / denom
    half_width = (
        z * np.sqrt((p_hat * (1.0 - p_hat) / shots) + (z2_over_n / (4.0 * shots)))
    ) / denom

    lower = 0.0 if errors == 0 else float(max(0.0, center - half_width))
    upper = 1.0 if errors == shots else float(min(1.0, center + half_width))
    return lower, upper


def compute_logical_error_rate(
    counts: Dict[str, int],
    expected_logical_bit: str = "0",
    code_key: str = "",
    physical_error_rate: float = 0.0,
    confidence_level: float = 0.95,
    logical_fidelity: Optional[float] = None,
) -> LogicalErrorResult:
    """Compute empirical LER, percentage, standard error, and Wilson CI.

    Args:
        counts: Mapping from decoded logical outcome ('0' or '1') to shot counts.
        expected_logical_bit: Ideal noiseless logical outcome ('0' or '1').
        code_key: Code identifier for metadata tracking.
        physical_error_rate: Physical error probability p for metadata tracking.
        confidence_level: Confidence level in (0, 1) for Wilson score CI.
        logical_fidelity: Optional quantum state fidelity from entangled-reference
            evaluation.

    Returns:
        A populated ``LogicalErrorResult`` dataclass.

    Raises:
        ValueError: If ``counts`` is empty, contains negative counts, has
            zero total shots, or ``expected_logical_bit`` is invalid.
    """
    if not counts:
        raise ValueError("counts dictionary must not be empty.")
    if expected_logical_bit not in ("0", "1"):
        raise ValueError(
            f"expected_logical_bit must be '0' or '1', got '{expected_logical_bit}'."
        )
    if any(int(v) < 0 for v in counts.values()):
        raise ValueError("counts values must be non-negative.")

    total_shots = int(sum(int(v) for v in counts.values()))
    if total_shots <= 0:
        raise ValueError(f"Total shots must be positive, got {total_shots}.")

    correct_shots = int(counts.get(expected_logical_bit, 0))
    logical_errors = total_shots - correct_shots
    ler = float(logical_errors / total_shots)
    ler_pct = float(100.0 * ler)
    std_err = float(np.sqrt(ler * (1.0 - ler) / total_shots))
    ci_low, ci_high = wilson_confidence_interval(
        logical_errors, total_shots, confidence_level=confidence_level
    )

    return LogicalErrorResult(
        code_key=code_key,
        physical_error_rate=float(physical_error_rate),
        shots=total_shots,
        logical_errors=logical_errors,
        logical_error_rate=ler,
        std_error=std_err,
        logical_error_percentage=ler_pct,
        ci_lower=ci_low,
        ci_upper=ci_high,
        confidence_level=confidence_level,
        logical_fidelity=logical_fidelity,
    )


def _build_code_only_noise_model(
    profile: NoiseProfile,
    code_qubit_indices: Tuple[int, ...],
) -> NoiseModel:
    """Attach noise only to code qubits so the entangled reference stays untouched."""
    basis_1q = list(DEFAULT_1Q_BASIS_GATES)
    basis_2q = list(DEFAULT_2Q_BASIS_GATES)
    noise_model = NoiseModel(basis_gates=basis_1q + basis_2q)

    err_1q, err_2q = _build_gate_errors(profile)
    if err_1q is not None:
        for q in code_qubit_indices:
            noise_model.add_quantum_error(err_1q, basis_1q, [q])
    if err_2q is not None:
        for q1 in code_qubit_indices:
            for q2 in code_qubit_indices:
                if q1 != q2:
                    noise_model.add_quantum_error(err_2q, basis_2q, [q1, q2])

    if profile.reset_error > 0.0 and profile.name != "readout":
        reset_err = pauli_error(
            [("X", profile.reset_error), ("I", 1.0 - profile.reset_error)]
        )
        for q in code_qubit_indices:
            noise_model.add_quantum_error(reset_err, ["reset"], [q])

    if profile.measurement_error > 0.0:
        p_m = profile.measurement_error
        from qiskit_aer.noise import ReadoutError

        ro_err = ReadoutError([[1.0 - p_m, p_m], [p_m, 1.0 - p_m]])
        for q in code_qubit_indices:
            noise_model.add_readout_error(ro_err, [q])

    return noise_model


def _instantiate_code(code_key: str, repetition_mode: str = "bit_flip") -> Any:
    if code_key not in CODE_CLASSES:
        raise ValueError(
            f"Unsupported code_key '{code_key}'. "
            f"Expected one of {tuple(CODE_CLASSES.keys())}."
        )
    if code_key == "repetition_3":
        return Repetition3Code(mode=repetition_mode)
    return CODE_CLASSES[code_key]()


def compute_entangled_reference_fidelity(
    code_key: str,
    noise_profile: Optional[NoiseProfile] = None,
    inject_error: Optional[Tuple[str, int]] = None,
    shots: int = 256,
    seed: int = 42,
    repetition_mode: str = "bit_flip",
    include_correction: bool = True,
) -> EntangledFidelityResult:
    """Evaluate quantum-state preservation via |Phi+> = (|00> + |11>) / sqrt(2).

    Prepares ``|Phi+>`` between an untouched reference qubit and ``data[0]``,
    encodes ``data`` into the selected QEC code, applies noise only to the code
    qubits, performs syndrome extraction and recovery, decodes back to
    ``data[0]``, and computes ``state_fidelity(rho_{data[0], ref}, |Phi+>)``.
    """
    if shots <= 0:
        raise ValueError(f"shots must be positive, got {shots}.")

    code = _instantiate_code(code_key, repetition_mode=repetition_mode)
    n_data = code.n_data_qubits
    n_anc = code.n_ancilla_qubits

    data = QuantumRegister(n_data, "data")
    anc = QuantumRegister(n_anc, "anc")
    ref = QuantumRegister(1, "ref")
    ref_qubit_idx = n_data + n_anc

    # Build classical registers matching the code's syndrome layout
    if code_key == "steane_7":
        syn_x = ClassicalRegister(3, "syn_x")
        syn_z = ClassicalRegister(3, "syn_z")
        qc = QuantumCircuit(data, anc, ref, syn_x, syn_z)
    elif code_key == "shor_9":
        syn_x0 = ClassicalRegister(2, "syn_x0")
        syn_x1 = ClassicalRegister(2, "syn_x1")
        syn_x2 = ClassicalRegister(2, "syn_x2")
        syn_z = ClassicalRegister(2, "syn_z")
        qc = QuantumCircuit(data, anc, ref, syn_x0, syn_x1, syn_x2, syn_z)
    else:
        syn = ClassicalRegister(n_anc, "syn")
        qc = QuantumCircuit(data, anc, ref, syn)

    # 1. Prepare |Phi+> = (|00> + |11>) / sqrt(2) between ref and data[0]
    qc.h(ref[0])
    qc.cx(ref[0], data[0])

    # 2. Encode data[0] into the selected QEC code
    code._encode_logical_qubits(qc, data)

    # 3. Optional deterministic Pauli error injection on a data qubit
    if inject_error is not None:
        pauli_op, q_idx = inject_error
        if pauli_op not in ("I", "X", "Y", "Z") or not (0 <= q_idx < n_data):
            raise ValueError(f"Invalid inject_error {inject_error}.")
        if pauli_op == "X":
            qc.x(data[q_idx])
        elif pauli_op == "Y":
            qc.y(data[q_idx])
        elif pauli_op == "Z":
            qc.z(data[q_idx])

    # 4. Syndrome extraction and conditional recovery
    if code_key == "steane_7":
        code._extract_x_stabilizers(qc, data, anc[:3], syn_z)
        code._extract_z_stabilizers(qc, data, anc[3:], syn_x)
        if include_correction:
            code._apply_conditional_correction(qc, data, syn_x, syn_z)
    elif code_key == "shor_9":
        syn_x_regs = (syn_x0, syn_x1, syn_x2)
        code._extract_z_stabilizers(qc, data, anc[:6], syn_x_regs)
        code._extract_x_stabilizers(qc, data, anc[6:], syn_z)
        if include_correction:
            code._apply_conditional_correction(qc, data, syn_x_regs, syn_z)
    else:
        code._extract_syndrome(qc, data, anc, syn)
        if include_correction:
            code._apply_conditional_correction(qc, data, syn)

    # 5. Decode data qubits back to data[0] and inspect rho(data[0], ref)
    enc_only = QuantumCircuit(n_data)
    code._encode_logical_qubits(enc_only, list(range(n_data)))
    qc.compose(enc_only.inverse(), qubits=list(data), inplace=True)
    qc.save_density_matrix(qubits=[0, ref_qubit_idx], label="rho_phi")

    if noise_profile is not None:
        code_indices = tuple(range(n_data + n_anc))
        noise_model = _build_code_only_noise_model(noise_profile, code_indices)
        simulator = AerSimulator(noise_model=noise_model)
    else:
        simulator = AerSimulator()

    tqc = transpile(qc, simulator, optimization_level=0)
    result = simulator.run(tqc, shots=shots, seed_simulator=seed).result()
    rho_raw = result.data(0)["rho_phi"]
    mat = np.asarray(rho_raw.data, dtype=complex)
    # Hermitianize and renormalize tiny Kraus-trajectory trace drift from Aer
    mat = 0.5 * (mat + mat.conj().T)
    trace_val = float(np.real(np.trace(mat)))
    if trace_val <= 0.0:
        raise ValueError(f"Non-positive density matrix trace {trace_val}.")
    mat = mat / trace_val
    rho_phi = DensityMatrix(mat)

    bell_state = Statevector([1.0 / np.sqrt(2.0), 0.0, 0.0, 1.0 / np.sqrt(2.0)])
    fidelity = float(np.clip(np.real(state_fidelity(rho_phi, bell_state)), 0.0, 1.0))

    p_phys = (
        float(noise_profile.physical_error_rate)
        if noise_profile is not None
        else 0.0
    )
    return EntangledFidelityResult(
        code_key=code_key,
        physical_error_rate=p_phys,
        shots=shots,
        logical_fidelity=fidelity,
        state_infidelity=float(1.0 - fidelity),
    )
