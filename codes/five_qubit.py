"""
5-Qubit Perfect Code ([[5, 1, 3]]) module.

Theoretical Overview:
    Discovered by Laflamme et al. (1996) and Bennett et al. (1996), the
    [[5, 1, 3]] code is the smallest quantum error-correcting code capable of
    correcting an arbitrary single-qubit error (X, Y, or Z).

    Stabilizer Generators (cyclic shifts of X Z Z X I):
        g_1 = X Z Z X I
        g_2 = I X Z Z X
        g_3 = X I X Z Z
        g_4 = Z X I X Z

    Logical Pauli Operators:
        Z_L = Z Z Z Z Z
        X_L = X X X X X

    With 4 stabilizer generators, there are 2^4 = 16 syndromes: 1 trivial
    syndrome (0000) and 15 non-trivial syndromes corresponding bijectively to the
    3 * 5 = 15 single-qubit Pauli errors (X_i, Y_i, Z_i for i in 0..4),
    saturating the quantum Hamming bound ("perfect" code).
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
STABILIZER_GENERATORS: Tuple[str, ...] = ("XZZXI", "IXZZX", "XIXZZ", "ZXIXZ")


def _anticommutes(pauli_char: str, stab_char: str) -> int:
    """Return 1 if single-qubit Paulis anticommute, else 0."""
    if pauli_char == "I" or stab_char == "I" or pauli_char == stab_char:
        return 0
    return 1


def build_five_qubit_syndrome_table(
    stabilizers: Tuple[str, ...] = STABILIZER_GENERATORS,
) -> Dict[int, Optional[Tuple[str, int]]]:
    """Derive the 16-entry syndrome-to-Pauli-error lookup table from stabilizers.

    The integer key follows Qiskit's classical register bit order where
    ``syn[k]`` (the measurement outcome of ``stabilizers[k]``) is bit ``k``.
    """
    table: Dict[int, Optional[Tuple[str, int]]] = {0: None}
    for qubit_idx in range(5):
        for pauli_op in ("X", "Y", "Z"):
            syn_int = 0
            for k, stab in enumerate(stabilizers):
                if _anticommutes(pauli_op, stab[qubit_idx]):
                    syn_int |= 1 << k
            if syn_int in table:
                raise ValueError(
                    f"Syndrome collision detected at {syn_int:#06b} for "
                    f"{pauli_op}_{qubit_idx}."
                )
            table[syn_int] = (pauli_op, qubit_idx)
    return table


SYNDROME_TABLE: Dict[int, Optional[Tuple[str, int]]] = build_five_qubit_syndrome_table()


@dataclass
class FiveQubitCode:
    """[[5, 1, 3]] Laflamme perfect quantum error-correcting code.

    Attributes:
        n_data_qubits: Number of physical data qubits (5).
        n_ancilla_qubits: Number of syndrome measurement ancillas (4).
    """

    n_data_qubits: int = 5
    n_ancilla_qubits: int = 4

    @property
    def stabilizers(self) -> Tuple[str, ...]:
        """Return the four cyclic stabilizer generators of the [[5, 1, 3]] code."""
        return STABILIZER_GENERATORS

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
        FiveQubitCode._validate_initial_state(initial_state)
        return "0" if initial_state in ("0", "+") else "1"

    def verify_stabilizer_commutation(self) -> bool:
        """Verify that all 4 stabilizers commute pairwise and with X_L, Z_L."""
        # Qiskit Pauli strings index qubit 0 on the rightmost character.
        paulis = [Pauli(gen[::-1]) for gen in self.stabilizers]
        z_logical = Pauli("ZZZZZ")
        x_logical = Pauli("XXXXX")

        for i, p_i in enumerate(paulis):
            for p_j in paulis[i:]:
                if not p_i.commutes(p_j):
                    return False
            if not p_i.commutes(z_logical) or not p_i.commutes(x_logical):
                return False

        return not z_logical.commutes(x_logical)

    def decode_syndrome(
        self,
        syndrome: Union[str, int],
    ) -> Optional[Tuple[str, int]]:
        """Decode a 4-bit syndrome into ``(pauli, qubit_idx)`` or ``None``.

        Args:
            syndrome: Either a 4-character Qiskit bitstring (``"syn[3]..syn[0]"``)
                or its integer value in ``0..15``.
        """
        if isinstance(syndrome, str):
            clean = syndrome.strip()
            if len(clean) != self.n_ancilla_qubits or any(c not in "01" for c in clean):
                raise ValueError(
                    f"Syndrome bitstring must be 4 binary characters, got '{syndrome}'."
                )
            syn_int = int(clean, 2)
        elif isinstance(syndrome, (int, np.integer)):
            syn_int = int(syndrome)
            if syn_int not in SYNDROME_TABLE:
                raise ValueError(f"Syndrome integer must be in 0..15, got {syn_int}.")
        else:
            raise TypeError(f"Expected str or int syndrome, got {type(syndrome).__name__}.")

        return SYNDROME_TABLE[syn_int]

    # ------------------------------------------------------------------
    # Modular Circuit Stages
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
        """Apply the Clifford encoder mapping |psi>_0 |0000>_{1..4} -> |psi>_L.

        Verified against the stabilizer tableau:
            Z_0 -> ZZZZZ, X_0 -> XXXXX,
            Z_1 -> XZZXI, Z_2 -> IXZZX, Z_3 -> XIXZZ, Z_4 -> ZXIXZ.
        """
        qc.h(data[2])
        qc.cx(data[2], data[4])
        qc.cx(data[3], data[0])
        qc.cx(data[0], data[4])
        qc.cx(data[4], data[3])
        qc.h(data[0])
        qc.s(data[0])
        qc.s(data[1])
        qc.s(data[2])
        qc.h(data[2])
        qc.s(data[2])
        qc.s(data[3])
        qc.h(data[3])
        qc.cx(data[2], data[1])
        qc.cx(data[3], data[0])
        qc.cx(data[0], data[2])
        qc.cx(data[2], data[3])
        qc.h(data[0])
        qc.h(data[1])
        qc.s(data[1])
        qc.cx(data[0], data[1])
        qc.cx(data[1], data[3])
        qc.h(data[3])
        qc.cx(data[3], data[1])
        qc.h(data[0])
        qc.s(data[3])
        qc.cx(data[0], data[3])
        qc.h(data[3])
        qc.s(data[3])
        qc.z(data[0])
        qc.z(data[1])
        qc.x(data[3])
        qc.z(data[4])

    def _extract_syndrome(
        self,
        qc: QuantumCircuit,
        data: QuantumRegister,
        anc: QuantumRegister,
        syn: ClassicalRegister,
    ) -> None:
        """Measure all four stabilizers using ancillas without measuring data qubits."""
        for k, stab in enumerate(self.stabilizers):
            qc.h(anc[k])
            for qubit_idx, pauli_char in enumerate(stab):
                if pauli_char == "X":
                    qc.cx(anc[k], data[qubit_idx])
                elif pauli_char == "Z":
                    qc.cz(anc[k], data[qubit_idx])
                elif pauli_char == "Y":
                    qc.cy(anc[k], data[qubit_idx])
            qc.h(anc[k])
        qc.measure(anc, syn)

    @staticmethod
    def _apply_conditional_correction(
        qc: QuantumCircuit,
        data: QuantumRegister,
        syn: ClassicalRegister,
    ) -> None:
        """Apply Qiskit 2.x dynamic ``if_test`` Pauli recovery for all 15 syndromes."""
        for syn_val, err in SYNDROME_TABLE.items():
            if err is None:
                continue
            pauli_op, target_qubit = err
            with qc.if_test((syn, syn_val)):
                if pauli_op == "X":
                    qc.x(data[target_qubit])
                elif pauli_op == "Y":
                    qc.y(data[target_qubit])
                elif pauli_op == "Z":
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
        """Build the full Qiskit [[5,1,3]] encode-syndrome-correct-readout circuit.

        Args:
            initial_state: Logical basis state ('0', '1', '+', or '-') when
                ``state_amplitudes`` is ``None``.
            inject_error: Optional single deterministic Pauli error
                ``(pauli, qubit_idx)`` inserted after encoding.
            inject_errors: Optional sequence of deterministic Pauli errors.
            include_correction: Whether to apply dynamic ``if_test`` classical
                recovery conditioned on the 4-bit syndrome register.
            insert_noise_id: Whether to insert ``qc.id(data)`` after encoding for
                phenomenological data-qubit noise injection.
            state_amplitudes: Optional arbitrary amplitudes ``(alpha, beta)`` for
                ``alpha|0>_L + beta|1>_L``.
            measure_data: Whether to append logical-basis measurement of ``data``
                into ``out`` (set ``False`` for statevector/density-matrix checks).

        Returns:
            A Qiskit ``QuantumCircuit`` with registers ``data``, ``anc``, ``syn``,
            and (when ``measure_data=True``) ``out``.
        """
        errors_to_apply = self._validate_errors(
            inject_error=inject_error,
            inject_errors=inject_errors,
        )

        data = QuantumRegister(self.n_data_qubits, "data")
        anc = QuantumRegister(self.n_ancilla_qubits, "anc")
        syn = ClassicalRegister(self.n_ancilla_qubits, "syn")
        if measure_data:
            out = ClassicalRegister(self.n_data_qubits, "out")
            qc = QuantumCircuit(data, anc, syn, out, name="five_qubit_513")
        else:
            qc = QuantumCircuit(data, anc, syn, name="five_qubit_513")

        # 1. Input state preparation
        self._prepare_input_qubit(
            qc,
            data[0],
            initial_state=initial_state,
            state_amplitudes=state_amplitudes,
        )

        # 2. 5-qubit encoding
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

        # 4. Ancilla-based syndrome extraction (never measure data qubits here)
        self._extract_syndrome(qc, data, anc, syn)

        # 5. Conditional recovery
        if include_correction:
            self._apply_conditional_correction(qc, data, syn)

        # 6. Logical parity readout (Z_L = Z^5 for 0/1, X_L = X^5 for +/-)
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
        """Compute the noiseless 5-qubit encoded logical ``Statevector``."""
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
        """Render the 5-qubit circuit diagram as ASCII text or Matplotlib figure."""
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
                    figsize=(max(10.0, len(lines[0]) * 0.11), max(4.0, len(lines) * 0.28))
                )
                ax.axis("off")
                ax.text(
                    0.01,
                    0.98,
                    text_diagram,
                    family="monospace",
                    fontsize=7,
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
        """Aggregate raw Qiskit counts via exact Z_L / X_L 5-qubit parity.

        Note:
            Classical majority voting is NOT valid for [[5, 1, 3]]. Logical
            eigenstates are decoded by the 5-qubit Pauli parity (``Z^5`` for
            ``0``/``1``, ``X^5`` for ``+``/``-``).
        """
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
        """Build the equivalent [[5, 1, 3]] Stim stabilizer circuit.

        Args:
            physical_error_rate: Single-qubit depolarizing probability p in [0, 1]
                applied to all 5 data qubits after encoding.
            initial_state: Logical basis state ('0', '1', '+', or '-').

        Returns:
            A ``stim.Circuit`` with 4 stabilizer ``DETECTOR`` annotations and
            1 logical ``OBSERVABLE_INCLUDE(0)``.
        """
        if not (0.0 <= physical_error_rate <= 1.0):
            raise ValueError(
                f"physical_error_rate must be in [0, 1], got {physical_error_rate}."
            )
        self._validate_initial_state(initial_state)

        circuit = stim.Circuit()
        circuit.append("R", list(range(9)))

        # Input preparation on data qubit 0
        if initial_state in ("1", "-"):
            circuit.append("X", [0])
        if initial_state in ("+", "-"):
            circuit.append("H", [0])

        # Exact Clifford encoder matching _encode_logical_qubits
        circuit.append("H", [2])
        circuit.append("CX", [2, 4, 3, 0, 0, 4, 4, 3])
        circuit.append("H", [0])
        circuit.append("S", [0, 1, 2])
        circuit.append("H", [2])
        circuit.append("S", [2, 3])
        circuit.append("H", [3])
        circuit.append("CX", [2, 1, 3, 0, 0, 2, 2, 3])
        circuit.append("H", [0, 1])
        circuit.append("S", [1])
        circuit.append("CX", [0, 1, 1, 3])
        circuit.append("H", [3])
        circuit.append("CX", [3, 1])
        circuit.append("H", [0])
        circuit.append("S", [3])
        circuit.append("CX", [0, 3])
        circuit.append("H", [3])
        circuit.append("S", [3])
        circuit.append("Z", [0, 1])
        circuit.append("X", [3])
        circuit.append("Z", [4])

        if physical_error_rate > 0.0:
            circuit.append("DEPOLARIZE1", [0, 1, 2, 3, 4], physical_error_rate)

        # Syndrome extraction onto ancillas 5, 6, 7, 8
        for k, stab in enumerate(self.stabilizers):
            anc_idx = self.n_data_qubits + k
            circuit.append("H", [anc_idx])
            for data_idx, pauli_char in enumerate(stab):
                if pauli_char == "X":
                    circuit.append("CX", [anc_idx, data_idx])
                elif pauli_char == "Z":
                    circuit.append("CZ", [anc_idx, data_idx])
            circuit.append("H", [anc_idx])

        circuit.append("M", [5, 6, 7, 8])
        for rec_offset in (-4, -3, -2, -1):
            circuit.append("DETECTOR", [stim.target_rec(rec_offset)])

        if initial_state in ("+", "-"):
            circuit.append("H", [0, 1, 2, 3, 4])

        circuit.append("M", [0, 1, 2, 3, 4])
        circuit.append(
            "OBSERVABLE_INCLUDE",
            [stim.target_rec(offset) for offset in range(-5, 0)],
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

        flipped_by_recovery = ("X", "Y") if initial_state in ("0", "1") else ("Z", "Y")
        correction_flip = np.zeros(det_arr.shape[0], dtype=np.uint8)

        for idx, row in enumerate(det_arr):
            syn_int = (
                int(row[0])
                | (int(row[1]) << 1)
                | (int(row[2]) << 2)
                | (int(row[3]) << 3)
            )
            err = SYNDROME_TABLE[syn_int]
            if err is not None and err[0] in flipped_by_recovery:
                correction_flip[idx] = 1

        return np.bitwise_xor(obs_arr, correction_flip)
