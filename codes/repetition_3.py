"""
3-Qubit Repetition Code module.

Theoretical Overview:
    The 3-qubit repetition code is the simplest quantum error-correcting code:
    - Bit-flip variant (``mode="bit_flip"``) encodes:
          |psi>_L = alpha|000> + beta|111>
      using stabilizers Z_0 Z_1 (``ZZI``) and Z_1 Z_2 (``IZZ``) to detect and
      correct any single-qubit X error without disturbing superpositions.
    - Phase-flip variant (``mode="phase_flip"``) applies Hadamard gates so:
          |psi>_L = alpha|+++> + beta|--->
      using stabilizers X_0 X_1 (``XXI``) and X_1 X_2 (``IXX``) to detect and
      correct any single-qubit Z error.

    Although it cannot simultaneously correct both X and Z errors, the 3-qubit
    repetition code serves as the foundational baseline against the [[5,1,3]],
    [[7,1,3]], and [[9,1,3]] codes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.quantum_info import Statevector, state_fidelity
from qiskit_aer import AerSimulator
import stim


VALID_INITIAL_STATES: Tuple[str, ...] = ("0", "1", "+", "-")
VALID_PAULIS: Tuple[str, ...] = ("I", "X", "Y", "Z")
VALID_STIM_CHANNELS: Tuple[str, ...] = (
    "auto",
    "bit_flip",
    "phase_flip",
    "depolarizing",
)

# Syndrome bitstring (MSB->LSB: syn[1]syn[0]) and integer value -> data qubit index
SYNDROME_TO_QUBIT: Dict[int, Optional[int]] = {
    0: None,  # "00": no error detected
    1: 0,     # "01": syn[0]=1, syn[1]=0 -> error on data[0]
    3: 1,     # "11": syn[0]=1, syn[1]=1 -> error on data[1]
    2: 2,     # "10": syn[0]=0, syn[1]=1 -> error on data[2]
}


def _amplitudes_to_bloch_angles(
    state_amplitudes: Tuple[complex, complex],
) -> Tuple[float, float]:
    """Convert arbitrary qubit amplitudes (alpha, beta) to (theta, phi) angles."""
    if len(state_amplitudes) != 2:
        raise ValueError(
            f"state_amplitudes must contain 2 elements (alpha, beta), got {len(state_amplitudes)}."
        )
    alpha, beta = complex(state_amplitudes[0]), complex(state_amplitudes[1])
    norm = float(np.sqrt(abs(alpha) ** 2 + abs(beta) ** 2))
    if norm <= 1e-15:
        raise ValueError("State amplitudes cannot both be zero.")

    a, b = alpha / norm, beta / norm
    theta = float(2.0 * np.arctan2(abs(b), abs(a)))
    phi = (
        float(np.angle(b) - np.angle(a))
        if (abs(a) > 1e-12 and abs(b) > 1e-12)
        else 0.0
    )
    return theta, phi


@dataclass
class Repetition3Code:
    """3-qubit bit-flip or phase-flip repetition code implementation.

    Attributes:
        mode: Either ``"bit_flip"`` (protects against X) or ``"phase_flip"``
            (protects against Z).
        n_data_qubits: Number of physical data qubits (3).
        n_ancilla_qubits: Number of syndrome measurement ancillas (2).
    """

    mode: str = "bit_flip"
    n_data_qubits: int = 3
    n_ancilla_qubits: int = 2

    def __post_init__(self) -> None:
        if self.mode not in ("bit_flip", "phase_flip"):
            raise ValueError(
                f"Unsupported repetition code mode '{self.mode}'. "
                "Expected 'bit_flip' or 'phase_flip'."
            )

    @property
    def stabilizers(self) -> Tuple[str, ...]:
        """Return the Pauli stabilizer generators for the selected mode."""
        if self.mode == "bit_flip":
            return ("ZZI", "IZZ")
        return ("XXI", "IXX")

    @staticmethod
    def _validate_initial_state(initial_state: str) -> None:
        if initial_state not in VALID_INITIAL_STATES:
            raise ValueError(
                f"Unsupported initial_state '{initial_state}'. "
                f"Expected one of {VALID_INITIAL_STATES}."
            )

    @staticmethod
    def expected_logical_bit(initial_state: str = "0") -> str:
        """Return the ideal noiseless decoded logical bit ('0' or '1')."""
        Repetition3Code._validate_initial_state(initial_state)
        return "0" if initial_state in ("0", "+") else "1"

    def _uses_majority_vote(self, initial_state: str) -> bool:
        """Return True when readout decodes Z_L via majority vote, False for X_L parity."""
        return initial_state in ("0", "1")

    def decode_syndrome(
        self,
        syndrome: Union[str, int],
    ) -> Optional[Tuple[str, int]]:
        """Decode a 2-bit syndrome into the corrective Pauli ``(pauli, qubit_idx)``.

        Args:
            syndrome: Either a 2-character Qiskit classical bitstring
                (``"syn[1]syn[0]"``, e.g. ``"01"``, ``"11"``, ``"10"``) or its
                integer value (``0``, ``1``, ``2``, ``3``).

        Returns:
            ``None`` when syndrome is trivial (``"00"`` / ``0``), otherwise
            ``("X", qubit_idx)`` for ``bit_flip`` or ``("Z", qubit_idx)`` for
            ``phase_flip``.
        """
        if isinstance(syndrome, str):
            clean = syndrome.strip()
            if len(clean) != self.n_ancilla_qubits or any(c not in "01" for c in clean):
                raise ValueError(
                    f"Syndrome bitstring must be 2 binary characters, got '{syndrome}'."
                )
            syn_int = int(clean, 2)
        elif isinstance(syndrome, (int, np.integer)):
            syn_int = int(syndrome)
            if syn_int not in SYNDROME_TO_QUBIT:
                raise ValueError(f"Syndrome integer must be in 0..3, got {syn_int}.")
        else:
            raise TypeError(f"Expected str or int syndrome, got {type(syndrome).__name__}.")

        target_qubit = SYNDROME_TO_QUBIT[syn_int]
        if target_qubit is None:
            return None
        recovery_pauli = "X" if self.mode == "bit_flip" else "Z"
        return (recovery_pauli, target_qubit)

    # ------------------------------------------------------------------
    # Modular Qiskit Circuit Construction Stages
    # ------------------------------------------------------------------
    def _prepare_input_qubit(
        self,
        qc: QuantumCircuit,
        qubit: Any,
        initial_state: str = "0",
        state_amplitudes: Optional[Tuple[complex, complex]] = None,
    ) -> None:
        """Prepare |0>, |1>, |+>, |->, or an arbitrary superposition on ``qubit``."""
        if state_amplitudes is not None:
            theta, phi = _amplitudes_to_bloch_angles(state_amplitudes)
            if abs(theta) > 1e-12:
                qc.ry(theta, qubit)
            if abs(phi) > 1e-12:
                qc.rz(phi, qubit)
            return

        self._validate_initial_state(initial_state)
        if initial_state in ("1", "-"):
            qc.x(qubit)
        if initial_state in ("+", "-"):
            qc.h(qubit)

    def _encode_logical_qubits(self, qc: QuantumCircuit, data: QuantumRegister) -> None:
        """Encode data[0] into the 3-qubit repetition code space."""
        qc.cx(data[0], data[1])
        qc.cx(data[0], data[2])
        if self.mode == "phase_flip":
            qc.h(data)

    def _extract_syndrome(
        self,
        qc: QuantumCircuit,
        data: QuantumRegister,
        anc: QuantumRegister,
        syn: ClassicalRegister,
    ) -> None:
        """Measure two stabilizer generators via ancillas without measuring data qubits."""
        if self.mode == "bit_flip":
            qc.cx(data[0], anc[0])
            qc.cx(data[1], anc[0])
            qc.cx(data[1], anc[1])
            qc.cx(data[2], anc[1])
        else:
            qc.h(anc)
            qc.cx(anc[0], data[0])
            qc.cx(anc[0], data[1])
            qc.cx(anc[1], data[1])
            qc.cx(anc[1], data[2])
            qc.h(anc)

        qc.measure(anc, syn)

    def _apply_conditional_correction(
        self,
        qc: QuantumCircuit,
        data: QuantumRegister,
        syn: ClassicalRegister,
    ) -> None:
        """Apply Qiskit 2.x dynamic ``if_test`` recovery conditioned on ``syn``."""
        for syn_val, target_qubit in SYNDROME_TO_QUBIT.items():
            if target_qubit is None:
                continue
            with qc.if_test((syn, syn_val)):
                if self.mode == "bit_flip":
                    qc.x(data[target_qubit])
                else:
                    qc.z(data[target_qubit])

    @staticmethod
    def _validate_errors(
        n_data_qubits: int,
        inject_error: Optional[Tuple[str, int]] = None,
        inject_errors: Optional[Sequence[Tuple[str, int]]] = None,
    ) -> list[Tuple[str, int]]:
        """Validate single or multiple Pauli error specifications."""
        errors: list[Tuple[str, int]] = []
        if inject_error is not None:
            errors.append(inject_error)
        if inject_errors is not None:
            errors.extend(inject_errors)

        for pauli, qubit_idx in errors:
            if pauli not in VALID_PAULIS:
                raise ValueError(
                    f"Unsupported Pauli '{pauli}'. Expected one of {VALID_PAULIS}."
                )
            if not (0 <= qubit_idx < n_data_qubits):
                raise ValueError(
                    f"qubit_idx must be in [0, {n_data_qubits - 1}], got {qubit_idx}."
                )
        return errors

    def build_qiskit_circuit(
        self,
        initial_state: str = "0",
        inject_error: Optional[Tuple[str, int]] = None,
        inject_errors: Optional[Sequence[Tuple[str, int]]] = None,
        include_correction: bool = True,
        insert_noise_id: bool = False,
        state_amplitudes: Optional[Tuple[complex, complex]] = None,
        measure_data: bool = True,
    ) -> QuantumCircuit:
        """Build the full Qiskit encode-syndrome-correct-readout circuit.

        Args:
            initial_state: Logical basis state ('0', '1', '+', or '-') when
                ``state_amplitudes`` is ``None``.
            inject_error: Optional single deterministic Pauli error
                ``(pauli, qubit_idx)`` inserted after encoding.
            inject_errors: Optional sequence of deterministic Pauli errors
                ``[(pauli, qubit_idx), ...]`` inserted after encoding.
            include_correction: Whether to apply dynamic ``if_test`` classical
                recovery conditioned on the 2-bit syndrome register.
            insert_noise_id: Whether to insert an identity layer ``qc.id(data)``
                after encoding for phenomenological noise-model testing.
            state_amplitudes: Optional arbitrary qubit amplitudes ``(alpha, beta)``
                to encode an arbitrary logical superposition ``alpha|0>_L + beta|1>_L``.
            measure_data: Whether to append basis readout and ``measure(data, out)``.
                Set to ``False`` when inspecting recovered quantum states directly.

        Returns:
            A Qiskit ``QuantumCircuit`` with registers ``data``, ``anc``, ``syn``,
            and (when ``measure_data=True``) ``out``.
        """
        errors_to_apply = self._validate_errors(
            self.n_data_qubits,
            inject_error=inject_error,
            inject_errors=inject_errors,
        )

        data = QuantumRegister(self.n_data_qubits, "data")
        anc = QuantumRegister(self.n_ancilla_qubits, "anc")
        syn = ClassicalRegister(self.n_ancilla_qubits, "syn")
        if measure_data:
            out = ClassicalRegister(self.n_data_qubits, "out")
            qc = QuantumCircuit(data, anc, syn, out, name=f"rep3_{self.mode}")
        else:
            qc = QuantumCircuit(data, anc, syn, name=f"rep3_{self.mode}")

        # 1. Input preparation (|0>, |1>, |+>, |->, or arbitrary superposition)
        self._prepare_input_qubit(
            qc,
            data[0],
            initial_state=initial_state,
            state_amplitudes=state_amplitudes,
        )

        # 2. 3-qubit encoding
        self._encode_logical_qubits(qc, data)

        # 3. Optional noise layer / deterministic error injection
        if insert_noise_id or errors_to_apply:
            qc.barrier(data, label="noise")
            if insert_noise_id:
                qc.id(data)
            for pauli, qubit_idx in errors_to_apply:
                if pauli == "X":
                    qc.x(data[qubit_idx])
                elif pauli == "Y":
                    qc.y(data[qubit_idx])
                elif pauli == "Z":
                    qc.z(data[qubit_idx])
            qc.barrier(data, label="post_noise")

        # 4. Ancilla-based syndrome extraction (data qubits are never measured here)
        self._extract_syndrome(qc, data, anc, syn)

        # 5. Conditional classical correction
        if include_correction:
            self._apply_conditional_correction(qc, data, syn)

        # 6. Optional logical basis readout
        if measure_data:
            if state_amplitudes is None and (
                (self.mode == "bit_flip" and initial_state in ("+", "-"))
                or (self.mode == "phase_flip" and initial_state in ("0", "1"))
            ):
                qc.h(data)
            elif state_amplitudes is not None and self.mode == "phase_flip":
                qc.h(data)
            qc.measure(data, out)

        return qc

    def ideal_logical_statevector(
        self,
        initial_state: str = "0",
        state_amplitudes: Optional[Tuple[complex, complex]] = None,
    ) -> Statevector:
        """Compute the noiseless 3-qubit encoded logical ``Statevector``."""
        data = QuantumRegister(self.n_data_qubits, "data")
        ideal_qc = QuantumCircuit(data)
        self._prepare_input_qubit(
            ideal_qc,
            data[0],
            initial_state=initial_state,
            state_amplitudes=state_amplitudes,
        )
        self._encode_logical_qubits(ideal_qc, data)
        return Statevector.from_instruction(ideal_qc)

    def verify_logical_recovery(
        self,
        initial_state: str = "0",
        state_amplitudes: Optional[Tuple[complex, complex]] = None,
        inject_error: Optional[Tuple[str, int]] = None,
        inject_errors: Optional[Sequence[Tuple[str, int]]] = None,
        include_correction: bool = True,
    ) -> Tuple[float, Dict[str, int]]:
        """Run recovery in Qiskit Aer and verify recovered logical state fidelity.

        Uses ``save_density_matrix`` on the 3 data qubits after conditional
        recovery so arbitrary superpositions ``alpha|0>_L + beta|1>_L`` can be
        verified directly without projective measurement collapse.

        Returns:
            Tuple ``(fidelity, syndrome_counts)`` where ``fidelity`` is the
            quantum state fidelity against ``ideal_logical_statevector(...)``.
        """
        qc = self.build_qiskit_circuit(
            initial_state=initial_state,
            inject_error=inject_error,
            inject_errors=inject_errors,
            include_correction=include_correction,
            state_amplitudes=state_amplitudes,
            measure_data=False,
        )
        qc.save_density_matrix(qubits=list(range(self.n_data_qubits)), label="rho_data")

        sim = AerSimulator()
        result = sim.run(transpile(qc, sim), shots=1, seed_simulator=42).result()
        rho_data = result.data(0)["rho_data"]
        ideal_sv = self.ideal_logical_statevector(
            initial_state=initial_state,
            state_amplitudes=state_amplitudes,
        )
        fidelity = float(state_fidelity(rho_data, ideal_sv))
        return fidelity, result.get_counts()

    def visualize_circuit(
        self,
        circuit: Optional[QuantumCircuit] = None,
        output: str = "text",
        output_path: Optional[Path] = None,
    ) -> Union[str, plt.Figure]:
        """Render a Qiskit circuit diagram as text or a Matplotlib figure.

        Args:
            circuit: Circuit to draw. Defaults to a representative error-correction
                circuit for this code's mode.
            output: ``"text"`` (ASCII diagram string) or ``"mpl"`` (Matplotlib
                ``Figure``; uses Qiskit's ``MatplotlibDrawer`` when ``pylatexenc``
                is installed, falling back to a monospace text-rendered figure).
            output_path: Optional path to save the rendered diagram (``.txt`` or
                image format like ``.png``).

        Returns:
            Rendered ASCII string (for ``output="text"``) or Matplotlib ``Figure``
            (for ``output="mpl"``).
        """
        qc = circuit if circuit is not None else self.build_qiskit_circuit()

        if output == "text":
            text_diagram = str(qc.draw(output="text"))
            if output_path is not None:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(text_diagram + "\n", encoding="utf-8")
            return text_diagram

        if output == "mpl":
            try:
                fig = qc.draw(output="mpl")
            except Exception:
                # Fallback when optional `pylatexenc` dependency is absent
                text_diagram = str(qc.draw(output="text"))
                lines = text_diagram.splitlines()
                fig, ax = plt.subplots(
                    figsize=(max(8.0, len(lines[0]) * 0.11), max(3.0, len(lines) * 0.28))
                )
                ax.axis("off")
                ax.text(
                    0.01,
                    0.98,
                    text_diagram,
                    family="monospace",
                    fontsize=8,
                    va="top",
                    ha="left",
                    transform=ax.transAxes,
                )
                fig.tight_layout()

            if output_path is not None:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(output_path, dpi=300, bbox_inches="tight")
            return fig

        raise ValueError(f"Unsupported output '{output}'. Expected 'text' or 'mpl'.")

    def decode_qiskit_counts(
        self,
        counts: Dict[str, int],
        initial_state: str = "0",
    ) -> Dict[str, int]:
        """Aggregate raw Qiskit shot counts into logical ``{'0': n0, '1': n1}`` counts.

        Args:
            counts: Raw measurement counts returned by ``AerSimulator`` where keys
                are formatted as ``"<out_bits> <syn_bits>"`` (or ``"<out_bits>"``).
            initial_state: Logical basis state prepared in the circuit.

        Returns:
            Dictionary mapping decoded logical outcome ('0' or '1') to shot count.
        """
        self._validate_initial_state(initial_state)
        use_majority = self._uses_majority_vote(initial_state)

        decoded = {"0": 0, "1": 0}
        for bitstring, count in counts.items():
            out_bits = bitstring.split()[0]
            if len(out_bits) != self.n_data_qubits:
                raise ValueError(
                    f"Expected {self.n_data_qubits} data readout bits in '{bitstring}', "
                    f"got {len(out_bits)}."
                )
            ones = out_bits.count("1")
            if use_majority:
                logical_bit = "1" if ones >= 2 else "0"
            else:
                logical_bit = "1" if (ones % 2 == 1) else "0"
            decoded[logical_bit] += int(count)

        return decoded

    def build_stim_circuit(
        self,
        physical_error_rate: float,
        initial_state: str = "0",
        noise_channel: str = "auto",
    ) -> stim.Circuit:
        """Build the equivalent Stim stabilizer circuit for cross-validation.

        Args:
            physical_error_rate: Error probability p in ``[0, 1]`` applied to
                each data qubit after encoding.
            initial_state: Logical basis state to prepare ('0', '1', '+', or '-').
            noise_channel: Noise model applied to data qubits:
                ``"auto"`` (X_ERROR for bit_flip, Z_ERROR for phase_flip),
                ``"bit_flip"``, ``"phase_flip"``, or ``"depolarizing"``.

        Returns:
            A ``stim.Circuit`` containing two syndrome ``DETECTOR`` annotations
            and one logical ``OBSERVABLE_INCLUDE(0)``.
        """
        if not (0.0 <= physical_error_rate <= 1.0):
            raise ValueError(
                f"physical_error_rate must be in [0, 1], got {physical_error_rate}."
            )
        self._validate_initial_state(initial_state)
        if noise_channel not in VALID_STIM_CHANNELS:
            raise ValueError(
                f"Unsupported noise_channel '{noise_channel}'. "
                f"Expected one of {VALID_STIM_CHANNELS}."
            )

        circuit = stim.Circuit()
        circuit.append("R", [0, 1, 2, 3, 4])

        # Prepare logical input qubit on qubit 0
        if initial_state in ("1", "-"):
            circuit.append("X", [0])
        if initial_state in ("+", "-"):
            circuit.append("H", [0])

        # Encode
        circuit.append("CX", [0, 1, 0, 2])
        if self.mode == "phase_flip":
            circuit.append("H", [0, 1, 2])

        # Apply data-qubit noise
        if physical_error_rate > 0.0:
            channel = noise_channel
            if channel == "auto":
                channel = "bit_flip" if self.mode == "bit_flip" else "phase_flip"

            if channel == "bit_flip":
                circuit.append("X_ERROR", [0, 1, 2], physical_error_rate)
            elif channel == "phase_flip":
                circuit.append("Z_ERROR", [0, 1, 2], physical_error_rate)
            else:
                circuit.append("DEPOLARIZE1", [0, 1, 2], physical_error_rate)

        # Syndrome extraction onto ancillas 3 and 4
        if self.mode == "bit_flip":
            circuit.append("CX", [0, 3, 1, 3, 1, 4, 2, 4])
        else:
            circuit.append("H", [3, 4])
            circuit.append("CX", [3, 0, 3, 1, 4, 1, 4, 2])
            circuit.append("H", [3, 4])

        circuit.append("M", [3, 4])
        circuit.append("DETECTOR", [stim.target_rec(-2)])
        circuit.append("DETECTOR", [stim.target_rec(-1)])

        # Basis rotation before final 3-qubit parity observable
        if (self.mode == "bit_flip" and initial_state in ("+", "-")) or (
            self.mode == "phase_flip" and initial_state in ("0", "1")
        ):
            circuit.append("H", [0, 1, 2])

        circuit.append("M", [0, 1, 2])
        circuit.append(
            "OBSERVABLE_INCLUDE",
            [stim.target_rec(-3), stim.target_rec(-2), stim.target_rec(-1)],
            0,
        )
        return circuit

    def decode_stim_samples(
        self,
        detectors: np.ndarray,
        observables: np.ndarray,
        initial_state: str = "0",
    ) -> np.ndarray:
        """Decode Stim detector syndromes and return per-shot logical error flags.

        Args:
            detectors: Boolean/uint8 array of shape ``(shots, 2)``.
            observables: Boolean/uint8 array of shape ``(shots, 1)``.
            initial_state: Logical basis state prepared in the Stim circuit.

        Returns:
            1D ``uint8`` array of length ``shots`` where ``1`` indicates a
            logical error after recovery and ``0`` indicates logical preservation.
        """
        self._validate_initial_state(initial_state)
        det_arr = np.asarray(detectors, dtype=np.uint8)
        obs_arr = np.asarray(observables, dtype=np.uint8).reshape(-1)

        if det_arr.ndim != 2 or det_arr.shape[1] != self.n_ancilla_qubits:
            raise ValueError(
                f"Expected detectors shape (shots, {self.n_ancilla_qubits}), "
                f"got {det_arr.shape}."
            )
        if obs_arr.shape[0] != det_arr.shape[0]:
            raise ValueError(
                "detectors and observables must have the same number of shots."
            )

        if self._uses_majority_vote(initial_state):
            correction_flip = np.logical_or(det_arr[:, 0], det_arr[:, 1]).astype(
                np.uint8
            )
        else:
            correction_flip = np.zeros(det_arr.shape[0], dtype=np.uint8)

        return np.bitwise_xor(obs_arr, correction_flip)
