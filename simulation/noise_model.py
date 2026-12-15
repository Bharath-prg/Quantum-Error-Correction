"""
Noise modeling utilities for Qiskit Aer and Stim simulations.

Supported Qiskit Aer 0.18.4 Noise Channels:
    1. ``bit_flip``: Symmetric Pauli-X bit-flip channel.
    2. ``phase_flip``: Symmetric Pauli-Z phase-flip channel.
    3. ``depolarizing`` / ``realistic_depolarizing``: Uniform single- and
       two-qubit depolarizing channels combined with readout and reset errors.
    4. ``amplitude_damping``: Energy-relaxation amplitude damping channel.
    5. ``phase_damping``: Pure dephasing channel.
    6. ``thermal_relaxation``: Combined T1/T2 thermal relaxation channel parameterized
       by gate durations (with T2 <= 2 * T1 enforced).
    7. ``readout``: Asymmetric/symmetric classical measurement bit-flip error.
    8. ``realistic``: Composite channel combining depolarizing and thermal
       relaxation gate errors with measurement readout errors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from qiskit_aer.noise import (
    NoiseModel,
    ReadoutError,
    amplitude_damping_error,
    depolarizing_error,
    pauli_error,
    phase_damping_error,
    thermal_relaxation_error,
)


INITIAL_NOISE_PROBABILITIES: Tuple[float, ...] = (0.001, 0.005, 0.01, 0.02, 0.05)

DEFAULT_1Q_BASIS_GATES: Tuple[str, ...] = (
    "id",
    "x",
    "y",
    "z",
    "h",
    "s",
    "sdg",
    "sx",
    "rx",
    "ry",
    "rz",
)
DEFAULT_2Q_BASIS_GATES: Tuple[str, ...] = ("cx", "cz")

SUPPORTED_NOISE_MODELS: Tuple[str, ...] = (
    "bit_flip",
    "phase_flip",
    "depolarizing",
    "realistic_depolarizing",
    "amplitude_damping",
    "phase_damping",
    "thermal_relaxation",
    "readout",
    "realistic",
)


def _validate_probability(value: float, field_name: str) -> None:
    if not (0.0 <= float(value) <= 1.0):
        raise ValueError(f"{field_name} must be in [0, 1], got {value}.")


@dataclass(frozen=True)
class NoiseProfile:
    """Parameters describing a single noise point for a simulation sweep.

    Attributes:
        name: Noise channel/profile identifier (see ``SUPPORTED_NOISE_MODELS``).
        physical_error_rate: Nominal physical error probability p in [0, 1].
        single_qubit_error: Single-qubit gate error probability in [0, 1].
        two_qubit_error: Two-qubit gate error probability in [0, 1].
        measurement_error: Classical readout bit-flip probability in [0, 1].
        reset_error: Qubit reset bit-flip probability in [0, 1].
        t1_us: Relaxation time T1 in microseconds (> 0).
        t2_us: Dephasing time T2 in microseconds (> 0 and <= 2 * T1).
        gate_time_1q_ns: Single-qubit gate duration in nanoseconds (> 0).
        gate_time_2q_ns: Two-qubit gate duration in nanoseconds (> 0).
        measurement_time_ns: Measurement duration in nanoseconds (> 0).
    """

    name: str
    physical_error_rate: float
    single_qubit_error: float
    two_qubit_error: float
    measurement_error: float
    reset_error: float = 0.0
    t1_us: float = 100.0
    t2_us: float = 80.0
    gate_time_1q_ns: float = 50.0
    gate_time_2q_ns: float = 300.0
    measurement_time_ns: float = 1000.0

    def __post_init__(self) -> None:
        if self.name not in SUPPORTED_NOISE_MODELS:
            raise ValueError(
                f"Unsupported noise model '{self.name}'. "
                f"Expected one of {SUPPORTED_NOISE_MODELS}."
            )
        _validate_probability(self.physical_error_rate, "physical_error_rate")
        _validate_probability(self.single_qubit_error, "single_qubit_error")
        _validate_probability(self.two_qubit_error, "two_qubit_error")
        _validate_probability(self.measurement_error, "measurement_error")
        _validate_probability(self.reset_error, "reset_error")

        if self.t1_us <= 0.0:
            raise ValueError(f"t1_us must be positive, got {self.t1_us}.")
        if self.t2_us <= 0.0:
            raise ValueError(f"t2_us must be positive, got {self.t2_us}.")
        if self.t2_us > 2.0 * self.t1_us:
            raise ValueError(
                f"Physical constraint violated: T2 ({self.t2_us} us) must be "
                f"<= 2 * T1 ({2.0 * self.t1_us} us)."
            )
        if self.gate_time_1q_ns <= 0.0 or self.gate_time_2q_ns <= 0.0 or self.measurement_time_ns <= 0.0:
            raise ValueError("Gate and measurement durations must all be positive.")


def _two_qubit_tensor_pauli(pauli_op: str, prob: float):
    """Build an independent 2-qubit Pauli error tensor product for 2q gates."""
    single = pauli_error([(pauli_op, prob), ("I", 1.0 - prob)])
    return single.tensor(single)


def _build_gate_errors(profile: NoiseProfile):
    """Construct (err_1q, err_2q) quantum errors for ``profile.name``."""
    p1 = profile.single_qubit_error
    p2 = profile.two_qubit_error

    if profile.name == "bit_flip":
        err_1q = pauli_error([("X", p1), ("I", 1.0 - p1)]) if p1 > 0.0 else None
        err_2q = _two_qubit_tensor_pauli("X", p2) if p2 > 0.0 else None
        return err_1q, err_2q

    if profile.name == "phase_flip":
        err_1q = pauli_error([("Z", p1), ("I", 1.0 - p1)]) if p1 > 0.0 else None
        err_2q = _two_qubit_tensor_pauli("Z", p2) if p2 > 0.0 else None
        return err_1q, err_2q

    if profile.name in ("depolarizing", "realistic_depolarizing"):
        err_1q = depolarizing_error(p1, 1) if p1 > 0.0 else None
        err_2q = depolarizing_error(p2, 2) if p2 > 0.0 else None
        return err_1q, err_2q

    if profile.name == "amplitude_damping":
        err_1q = amplitude_damping_error(p1) if p1 > 0.0 else None
        if p2 > 0.0:
            single_2q = amplitude_damping_error(p2)
            err_2q = single_2q.tensor(single_2q)
        else:
            err_2q = None
        return err_1q, err_2q

    if profile.name == "phase_damping":
        err_1q = phase_damping_error(p1) if p1 > 0.0 else None
        if p2 > 0.0:
            single_2q = phase_damping_error(p2)
            err_2q = single_2q.tensor(single_2q)
        else:
            err_2q = None
        return err_1q, err_2q

    if profile.name in ("thermal_relaxation", "realistic"):
        t1_ns = profile.t1_us * 1000.0
        t2_ns = profile.t2_us * 1000.0
        therm_1q = thermal_relaxation_error(t1_ns, t2_ns, profile.gate_time_1q_ns)
        therm_2q_single = thermal_relaxation_error(t1_ns, t2_ns, profile.gate_time_2q_ns)
        therm_2q = therm_2q_single.tensor(therm_2q_single)

        if profile.name == "thermal_relaxation":
            return therm_1q, therm_2q

        # "realistic": compose depolarizing gate errors with T1/T2 thermal relaxation
        err_1q = depolarizing_error(p1, 1).compose(therm_1q) if p1 > 0.0 else therm_1q
        err_2q = depolarizing_error(p2, 2).compose(therm_2q) if p2 > 0.0 else therm_2q
        return err_1q, err_2q

    # "readout" noise profile: no gate errors
    return None, None


def build_aer_noise_model(
    profile: NoiseProfile,
    basis_1q_gates: Tuple[str, ...] = DEFAULT_1Q_BASIS_GATES,
    basis_2q_gates: Tuple[str, ...] = DEFAULT_2Q_BASIS_GATES,
) -> NoiseModel:
    """Construct a Qiskit Aer ``NoiseModel`` attached cleanly to basis gates.

    Each gate name appears at most once in ``basis_1q_gates`` / ``basis_2q_gates``
    to prevent duplicate noise application during transpilation and simulation.

    Args:
        profile: Validated ``NoiseProfile`` specifying channel and probabilities.
        basis_1q_gates: Single-qubit basis gate names used for transpilation.
        basis_2q_gates: Two-qubit basis gate names used for transpilation.

    Returns:
        Configured ``qiskit_aer.noise.NoiseModel``.
    """
    # Deduplicate and verify disjointness between 1q and 2q gate sets
    unique_1q = list(dict.fromkeys(basis_1q_gates))
    unique_2q = list(dict.fromkeys(basis_2q_gates))
    overlap = set(unique_1q) & set(unique_2q)
    if overlap:
        raise ValueError(
            f"1-qubit and 2-qubit basis gate sets must be disjoint, overlap={overlap}."
        )

    all_basis = unique_1q + unique_2q
    noise_model = NoiseModel(basis_gates=all_basis)

    err_1q, err_2q = _build_gate_errors(profile)
    if err_1q is not None and unique_1q:
        noise_model.add_all_qubit_quantum_error(err_1q, unique_1q)
    if err_2q is not None and unique_2q:
        noise_model.add_all_qubit_quantum_error(err_2q, unique_2q)

    if profile.reset_error > 0.0 and profile.name != "readout":
        reset_err = pauli_error(
            [("X", profile.reset_error), ("I", 1.0 - profile.reset_error)]
        )
        noise_model.add_all_qubit_quantum_error(reset_err, ["reset"])

    if profile.measurement_error > 0.0:
        p_m = profile.measurement_error
        readout_err = ReadoutError([[1.0 - p_m, p_m], [p_m, 1.0 - p_m]])
        noise_model.add_all_qubit_readout_error(readout_err)

    return noise_model
