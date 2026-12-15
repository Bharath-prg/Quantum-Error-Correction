"""
7-Qubit Steane CSS Code ([[7, 1, 3]]) module.

Theoretical Overview:
    Introduced by Andrew Steane (1996), the [[7, 1, 3]] code is a Calderbank-
    Shor-Steane (CSS) code derived from the classical [7, 4, 3] Hamming code.
    Because X and Z syndromes decouple completely, bit-flip and phase-flip
    errors can be diagnosed independently:
        X-type stabilizers (detect Z errors):
            IIIXXXX, IXXIIXX, XIXIXIX
        Z-type stabilizers (detect X errors):
            IIIZZZZ, IZZIIZZ, ZIZIZIZ

    Logical Pauli Operators:
        Z_L = Z Z Z Z Z Z Z
        X_L = X X X X X X X

    A Y_j = i X_j Z_j error triggers both the X-syndrome and Z-syndrome at
    qubit index j, so independent CSS X-recovery and Z-recovery automatically
    correct arbitrary single-qubit X, Y, and Z errors.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.quantum_info import Pauli, Statevector, state_fidelity
from qiskit_aer import AerSimulator
import stim

from codes.repetition_3 import _amplitudes_to_bloch_angles


VALID_INITIAL_STATES: Tuple[str, ...] = ("0", "1", "+", "-")
VALID_PAULIS: Tuple[str, ...] = ("I", "X", "Y", "Z")
X_STABILIZERS: Tuple[str, ...] = ("IIIXXXX", "IXXIIXX", "XIXIXIX")
Z_STABILIZERS: Tuple[str, ...] = ("IIIZZZZ", "IZZIIZZ", "ZIZIZIZ")


def build_steane_syndrome_table(
    stabilizers: Tuple[str, ...] = Z_STABILIZERS,
) -> Dict[int, Optional[int]]:
    """Derive the 8-entry CSS syndrome-to-qubit map from 3 stabilizer generators.

    Bit ``k`` of the integer key corresponds to ``syn[k]`` (measurement outcome
    of ``stabilizers[k]``).
    """
    table: Dict[int, Optional[int]] = {0: None}
    for qubit_idx in range(7):
        syn_int = 0
        for k, stab in enumerate(stabilizers):
            if stab[qubit_idx] in ("X", "Z"):
                syn_int |= 1 << k
        if syn_int in table:
            raise ValueError(
                f"Syndrome collision detected at {syn_int:#05b} for qubit {qubit_idx}."
            )
        table[syn_int] = qubit_idx
    return table


# Identical CSS structure: X-type and Z-type stabilizers share support positions
SYNDROME_TO_QUBIT: Dict[int, Optional[int]] = build_steane_syndrome_table()


@dataclass
class Steane7Code:
    """[[7, 1, 3]] Steane CSS quantum error-correcting code.

    Attributes:
        n_data_qubits: Number of physical data qubits (7).
        n_ancilla_qubits: Number of syndrome measurement ancillas (6).
    """

    n_data_qubits: int = 7
    n_ancilla_qubits: int = 6

    @property
    def x_stabilizers(self) -> Tuple[str, ...]:
        """Return the three X-type CSS stabilizer generators."""
        return X_STABILIZERS

    @property
    def z_stabilizers(self) -> Tuple[str, ...]:
        """Return the three Z-type CSS stabilizer generators."""
        return Z_STABILIZERS

    @property
    def stabilizers(self) -> Tuple[str, ...]:
        """Return all six CSS stabilizer generators."""
        return self.x_stabilizers + self.z_stabilizers

    @staticmethod
    def _validate_initial_state(initial_state: str) -> None:
        if initial_state not in VALID_INITIAL_STATES:
            raise ValueError(
                f"Unsupported initial_state '{initial_state}'. "
                f"Expected one of {VALID_INITIAL_STATES}."
            )

    @staticmethod
    def expected_logical_bit(initial_state: str = "0") -> str:
        """Return the ideal noiseless parity outcome ('0' or '1') for Z_L or X_L."""
        Steane7Code._validate_initial_state(initial_state)
        return "0" if initial_state in ("0", "+") else "1"

    def verify_stabilizer_commutation(self) -> bool:
        """Verify pairwise commutation of all 6 stabilizers and with X_L, Z_L."""
        paulis = [Pauli(gen[::-1]) for gen in self.stabilizers]
        z_logical = Pauli("ZZZZZZZ")
        x_logical = Pauli("XXXXXXX")

        for i, p_i in enumerate(paulis):
            for p_j in paulis[i:]:
                if not p_i.commutes(p_j):
                    return False
            if not p_i.commutes(z_logical) or not p_i.commutes(x_logical):
                return False

        return not z_logical.commutes(x_logical)

    @staticmethod
    def _parse_syndrome(syndrome: Union[str, int]) -> int:
        if isinstance(syndrome, str):
            clean = syndrome.strip()
            if len(clean) != 3 or any(c not in "01" for c in clean):
                raise ValueError(
                    f"Syndrome bitstring must be 3 binary characters, got '{syndrome}'."
                )
            return int(clean, 2)
        if isinstance(syndrome, (int, np.integer)):
            syn_int = int(syndrome)
            if syn_int not in SYNDROME_TO_QUBIT:
                raise ValueError(f"Syndrome integer must be in 0..7, got {syn_int}.")
            return syn_int
        raise TypeError(f"Expected str or int syndrome, got {type(syndrome).__name__}.")

    def decode_x_syndrome(self, syndrome: Union[str, int]) -> Optional[Tuple[str, int]]:
        """Decode the 3-bit Z-stabilizer syndrome into ``('X', qubit_idx)`` or ``None``."""
        q_idx = SYNDROME_TO_QUBIT[self._parse_syndrome(syndrome)]
        return None if q_idx is None else ("X", q_idx)

    def decode_z_syndrome(self, syndrome: Union[str, int]) -> Optional[Tuple[str, int]]:
        """Decode the 3-bit X-stabilizer syndrome into ``('Z', qubit_idx)`` or ``None``."""
        q_idx = SYNDROME_TO_QUBIT[self._parse_syndrome(syndrome)]
        return None if q_idx is None else ("Z", q_idx)

    def decode_syndrome_pair(
        self,
        syn_x: Union[str, int],
        syn_z: Union[str, int],
    ) -> Optional[Tuple[str, int]]:
        """Combine decoupled X- and Z-syndrome results into X, Z, or Y error."""
        x_err = self.decode_x_syndrome(syn_x)
        z_err = self.decode_z_syndrome(syn_z)
        if x_err is None and z_err is None:
            return None
        if x_err is not None and z_err is None:
            return x_err
        if x_err is None and z_err is not None:
            return z_err
        assert x_err is not None and z_err is not None
        if x_err[1] == z_err[1]:
            return ("Y", x_err[1])
        raise ValueError(
            f"Simultaneous distinct X ({x_err[1]}) and Z ({z_err[1]}) syndromes "
            "exceed weight-1 recovery."
        )

    # ------------------------------------------------------------------
    # Modular CSS Circuit Stages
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

    @staticmethod
    def _encode_logical_qubits(qc: QuantumCircuit, data: QuantumRegister) -> None:
        """Encode ``data[0]`` into the [[7, 1, 3]] Steane CSS code space.

        Uses the standard pure-CSS (H + CNOT) encoder:
            1. Route input from data[0] to the logical-X support {2, 4, 5}.
            2. Place X-stabilizer pivot qubits {0, 1, 3} into |+>.
            3. Fan out CNOTs along the three X-type stabilizer supports.
        """
        qc.cx(data[0], data[2])
        qc.cx(data[2], data[0])
        qc.cx(data[2], data[4])
        qc.cx(data[2], data[5])

        qc.h(data[0])
        qc.h(data[1])
        qc.h(data[3])

        qc.cx(data[0], data[2])
        qc.cx(data[0], data[4])
        qc.cx(data[0], data[6])
        qc.cx(data[1], data[2])
        qc.cx(data[1], data[5])
        qc.cx(data[1], data[6])
        qc.cx(data[3], data[4])
        qc.cx(data[3], data[5])
        qc.cx(data[3], data[6])

    def _extract_x_stabilizers(
        self,
        qc: QuantumCircuit,
        data: QuantumRegister,
        anc_z: Sequence[Any],
        syn_z: ClassicalRegister,
    ) -> None:
        """Measure the 3 X-type stabilizers (detects Z errors) into ``syn_z``."""
        for k, stab in enumerate(self.x_stabilizers):
            qc.h(anc_z[k])
            for qubit_idx, pauli_char in enumerate(stab):
                if pauli_char == "X":
                    qc.cx(anc_z[k], data[qubit_idx])
            qc.h(anc_z[k])
        qc.measure(anc_z, syn_z)

    def _extract_z_stabilizers(
        self,
        qc: QuantumCircuit,
        data: QuantumRegister,
        anc_x: Sequence[Any],
        syn_x: ClassicalRegister,
    ) -> None:
        """Measure the 3 Z-type stabilizers (detects X errors) into ``syn_x``."""
        for k, stab in enumerate(self.z_stabilizers):
            for qubit_idx, pauli_char in enumerate(stab):
                if pauli_char == "Z":
                    qc.cx(data[qubit_idx], anc_x[k])
        qc.measure(anc_x, syn_x)

    @staticmethod
    def _apply_conditional_correction(
        qc: QuantumCircuit,
        data: QuantumRegister,
        syn_x: ClassicalRegister,
        syn_z: ClassicalRegister,
    ) -> None:
        """Apply independent conditional X and Z recovery using Qiskit ``if_test``."""
        for syn_val, target_qubit in SYNDROME_TO_QUBIT.items():
            if target_qubit is None:
                continue
            with qc.if_test((syn_x, syn_val)):
                qc.x(data[target_qubit])
            with qc.if_test((syn_z, syn_val)):
                qc.z(data[target_qubit])

    def _validate_errors(
        self,
        inject_error: Optional[Tuple[str, int]] = None,
        inject_errors: Optional[Sequence[Tuple[str, int]]] = None,
    ) -> list[Tuple[str, int]]:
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
            if not (0 <= qubit_idx < self.n_data_qubits):
                raise ValueError(
                    f"qubit_idx must be in [0, {self.n_data_qubits - 1}], got {qubit_idx}."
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
        """Build the full Qiskit [[7, 1, 3]] Steane CSS circuit.

        Classical registers:
            - ``syn_x`` (3 bits): Z-stabilizer syndrome detecting bit-flip (X) errors.
            - ``syn_z`` (3 bits): X-stabilizer syndrome detecting phase-flip (Z) errors.
            - ``out`` (7 bits, when ``measure_data=True``): final logical readout.
        """
        errors_to_apply = self._validate_errors(
            inject_error=inject_error,
            inject_errors=inject_errors,
        )

        data = QuantumRegister(self.n_data_qubits, "data")
        anc = QuantumRegister(self.n_ancilla_qubits, "anc")
        syn_x = ClassicalRegister(3, "syn_x")
        syn_z = ClassicalRegister(3, "syn_z")
        if measure_data:
            out = ClassicalRegister(self.n_data_qubits, "out")
            qc = QuantumCircuit(data, anc, syn_x, syn_z, out, name="steane_713")
        else:
            qc = QuantumCircuit(data, anc, syn_x, syn_z, name="steane_713")

        # 1. Input preparation
        self._prepare_input_qubit(
            qc,
            data[0],
            initial_state=initial_state,
            state_amplitudes=state_amplitudes,
        )

        # 2. Steane CSS encoding
        self._encode_logical_qubits(qc, data)

        # 3. Optional noise layer / deterministic Pauli error injection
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

        # 4. Ancilla-based CSS syndrome extraction (data qubits untouched by measure)
        self._extract_x_stabilizers(qc, data, anc[:3], syn_z)
        self._extract_z_stabilizers(qc, data, anc[3:], syn_x)

        # 5. Conditional CSS recovery
        if include_correction:
            self._apply_conditional_correction(qc, data, syn_x, syn_z)

        # 6. Logical parity readout (Z_L = Z^7 for 0/1, X_L = X^7 for +/-)
        if measure_data:
            if state_amplitudes is None and initial_state in ("+", "-"):
                qc.h(data)
            qc.measure(data, out)

        return qc

    def ideal_logical_statevector(
        self,
        initial_state: str = "0",
        state_amplitudes: Optional[Tuple[complex, complex]] = None,
    ) -> Statevector:
        """Compute the noiseless 7-qubit encoded logical ``Statevector``."""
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
        """Run recovery in Qiskit Aer and verify recovered logical state fidelity."""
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
        """Render the Steane [[7, 1, 3]] circuit as ASCII text or Matplotlib figure."""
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
                text_diagram = str(qc.draw(output="text"))
                lines = text_diagram.splitlines()
                fig, ax = plt.subplots(
                    figsize=(max(10.0, len(lines[0]) * 0.10), max(5.0, len(lines) * 0.26))
                )
                ax.axis("off")
                ax.text(
                    0.01,
                    0.98,
                    text_diagram,
                    family="monospace",
                    fontsize=6.5,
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
        """Aggregate raw Qiskit counts via exact 7-qubit Z_L / X_L parity."""
        self._validate_initial_state(initial_state)
        decoded = {"0": 0, "1": 0}
        for bitstring, count in counts.items():
            out_bits = bitstring.split()[0]
            if len(out_bits) != self.n_data_qubits:
                raise ValueError(
                    f"Expected {self.n_data_qubits} data readout bits in '{bitstring}', "
                    f"got {len(out_bits)}."
                )
            logical_bit = "1" if (out_bits.count("1") % 2 == 1) else "0"
            decoded[logical_bit] += int(count)
        return decoded

    def build_stim_circuit(
        self,
        physical_error_rate: float,
        initial_state: str = "0",
    ) -> stim.Circuit:
        """Build the equivalent [[7, 1, 3]] Steane Stim stabilizer circuit."""
        if not (0.0 <= physical_error_rate <= 1.0):
            raise ValueError(
                f"physical_error_rate must be in [0, 1], got {physical_error_rate}."
            )
        self._validate_initial_state(initial_state)

        circuit = stim.Circuit()
        circuit.append("R", list(range(13)))

        # Input preparation on qubit 0
        if initial_state in ("1", "-"):
            circuit.append("X", [0])
        if initial_state in ("+", "-"):
            circuit.append("H", [0])

        # CSS encoder matching _encode_logical_qubits
        circuit.append("CX", [0, 2, 2, 0, 2, 4, 2, 5])
        circuit.append("H", [0, 1, 3])
        circuit.append(
            "CX",
            [0, 2, 0, 4, 0, 6, 1, 2, 1, 5, 1, 6, 3, 4, 3, 5, 3, 6],
        )

        if physical_error_rate > 0.0:
            circuit.append("DEPOLARIZE1", list(range(7)), physical_error_rate)

        # 3 X-type stabilizers on ancillas 7, 8, 9 (detects Z errors)
        circuit.append("H", [7, 8, 9])
        for k, stab in enumerate(self.x_stabilizers):
            anc_idx = 7 + k
            for qubit_idx, ch in enumerate(stab):
                if ch == "X":
                    circuit.append("CX", [anc_idx, qubit_idx])
        circuit.append("H", [7, 8, 9])

        # 3 Z-type stabilizers on ancillas 10, 11, 12 (detects X errors)
        for k, stab in enumerate(self.z_stabilizers):
            anc_idx = 10 + k
            for qubit_idx, ch in enumerate(stab):
                if ch == "Z":
                    circuit.append("CX", [qubit_idx, anc_idx])

        circuit.append("M", [7, 8, 9, 10, 11, 12])
        for offset in range(-6, 0):
            circuit.append("DETECTOR", [stim.target_rec(offset)])

        if initial_state in ("+", "-"):
            circuit.append("H", list(range(7)))

        circuit.append("M", list(range(7)))
        circuit.append(
            "OBSERVABLE_INCLUDE",
            [stim.target_rec(offset) for offset in range(-7, 0)],
            0,
        )
        return circuit

    def decode_stim_samples(
        self,
        detectors: np.ndarray,
        observables: np.ndarray,
        initial_state: str = "0",
    ) -> np.ndarray:
        """Decode Stim detector syndromes into per-shot logical error flags."""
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

        # Detectors 0..2 are X-stabilizers (Z errors, flip X_L for +/-)
        # Detectors 3..5 are Z-stabilizers (X errors, flip Z_L for 0/1)
        if initial_state in ("0", "1"):
            relevant = det_arr[:, 3:6]
        else:
            relevant = det_arr[:, 0:3]

        correction_flip = np.any(relevant, axis=1).astype(np.uint8)
        return np.bitwise_xor(obs_arr, correction_flip)
