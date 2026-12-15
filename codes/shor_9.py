"""
9-Qubit Shor Code ([[9, 1, 3]]) module.

Theoretical Overview:
    Proposed by Peter Shor (1995) as the first quantum error-correcting code,
    the [[9, 1, 3]] code concatenates a 3-qubit phase-flip outer code with three
    3-qubit bit-flip inner blocks:
        |0>_L = (|000> + |111>)^(tensor 3) / 2*sqrt(2)
        |1>_L = (|000> - |111>)^(tensor 3) / 2*sqrt(2)

    Stabilizer Generators (8 generators):
        - Six weight-2 Z stabilizers (within blocks {0,1,2}, {3,4,5}, {6,7,8})
          to detect single-qubit bit-flip (X) errors:
              ZZIIIIIII, IZZIIIIII,
              IIIZZIIII, IIIIZZIII,
              IIIIIIZZI, IIIIIIIZZ
        - Two weight-6 X stabilizers (across adjacent blocks) to detect
          phase-flip (Z) errors:
              XXXXXXIII, IIIXXXXXX

    Logical Pauli Operators:
        Z_L = X^9 (XXXXXXXXX)
        X_L = Z^9 (ZZZZZZZZZ)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.quantum_info import Pauli, Statevector, state_fidelity
from qiskit_aer import AerSimulator
import stim

from codes.repetition_3 import _amplitudes_to_bloch_angles


VALID_INITIAL_STATES: Tuple[str, ...] = ("0", "1", "+", "-")
VALID_PAULIS: Tuple[str, ...] = ("I", "X", "Y", "Z")
Z_STABILIZERS: Tuple[str, ...] = (
    "ZZIIIIIII",
    "IZZIIIIII",
    "IIIZZIIII",
    "IIIIZZIII",
    "IIIIIIZZI",
    "IIIIIIIZZ",
)
X_STABILIZERS: Tuple[str, ...] = (
    "XXXXXXIII",
    "IIIXXXXXX",
)

# 2-bit syndrome (syn[0]=LSB, syn[1]=MSB) -> offset within 3-unit group
BLOCK_SYNDROME_TO_OFFSET: Dict[int, Optional[int]] = {
    0: None,  # "00": no error
    1: 0,     # "01": element 0
    3: 1,     # "11": element 1
    2: 2,     # "10": element 2
}


@dataclass
class Shor9Code:
    """[[9, 1, 3]] Shor concatenated quantum error-correcting code.

    Attributes:
        n_data_qubits: Number of physical data qubits (9).
        n_ancilla_qubits: Number of syndrome measurement ancillas (8).
    """

    n_data_qubits: int = 9
    n_ancilla_qubits: int = 8

    @property
    def z_stabilizers(self) -> Tuple[str, ...]:
        """Return the six weight-2 intra-block Z stabilizers."""
        return Z_STABILIZERS

    @property
    def x_stabilizers(self) -> Tuple[str, ...]:
        """Return the two weight-6 inter-block X stabilizers."""
        return X_STABILIZERS

    @property
    def stabilizers(self) -> Tuple[str, ...]:
        """Return all eight stabilizer generators of the [[9, 1, 3]] Shor code."""
        return self.z_stabilizers + self.x_stabilizers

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
        Shor9Code._validate_initial_state(initial_state)
        return "0" if initial_state in ("0", "+") else "1"

    def verify_stabilizer_commutation(self) -> bool:
        """Verify pairwise commutation of all 8 stabilizers and with X_L, Z_L."""
        paulis = [Pauli(gen[::-1]) for gen in self.stabilizers]
        z_logical = Pauli("X" * 9)
        x_logical = Pauli("Z" * 9)

        for i, p_i in enumerate(paulis):
            for p_j in paulis[i:]:
                if not p_i.commutes(p_j):
                    return False
            if not p_i.commutes(z_logical) or not p_i.commutes(x_logical):
                return False

        return not z_logical.commutes(x_logical)

    @staticmethod
    def _parse_2bit_syndrome(syndrome: Union[str, int]) -> int:
        if isinstance(syndrome, str):
            clean = syndrome.strip()
            if len(clean) != 2 or any(c not in "01" for c in clean):
                raise ValueError(
                    f"Syndrome bitstring must be 2 binary characters, got '{syndrome}'."
                )
            return int(clean, 2)
        if isinstance(syndrome, (int, np.integer)):
            syn_int = int(syndrome)
            if syn_int not in BLOCK_SYNDROME_TO_OFFSET:
                raise ValueError(f"Syndrome integer must be in 0..3, got {syn_int}.")
            return syn_int
        raise TypeError(f"Expected str or int syndrome, got {type(syndrome).__name__}.")

    def decode_bit_flip_syndrome(
        self,
        block_idx: int,
        syndrome: Union[str, int],
    ) -> Optional[Tuple[str, int]]:
        """Decode a 2-bit intra-block syndrome into ``('X', qubit_idx)`` or ``None``."""
        if block_idx not in (0, 1, 2):
            raise ValueError(f"block_idx must be 0, 1, or 2, got {block_idx}.")
        offset = BLOCK_SYNDROME_TO_OFFSET[self._parse_2bit_syndrome(syndrome)]
        if offset is None:
            return None
        return ("X", block_idx * 3 + offset)

    def decode_phase_flip_syndrome(
        self,
        syndrome: Union[str, int],
    ) -> Optional[Tuple[str, int]]:
        """Decode the 2-bit inter-block syndrome into ``('Z', block_leader)`` or ``None``."""
        block_idx = BLOCK_SYNDROME_TO_OFFSET[self._parse_2bit_syndrome(syndrome)]
        if block_idx is None:
            return None
        return ("Z", block_idx * 3)

    def decode_syndromes(
        self,
        syn_x0: Union[str, int],
        syn_x1: Union[str, int],
        syn_x2: Union[str, int],
        syn_z: Union[str, int],
    ) -> List[Tuple[str, int]]:
        """Decode all 4 syndrome registers into corrective Pauli operations."""
        corrections: List[Tuple[str, int]] = []
        for block_idx, syn_x in enumerate((syn_x0, syn_x1, syn_x2)):
            err_x = self.decode_bit_flip_syndrome(block_idx, syn_x)
            if err_x is not None:
                corrections.append(err_x)
        err_z = self.decode_phase_flip_syndrome(syn_z)
        if err_z is not None:
            corrections.append(err_z)
        return corrections

    # ------------------------------------------------------------------
    # Modular Shor [[9, 1, 3]] Circuit Stages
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
        """Concatenated Shor 9-qubit encoder: outer phase-flip + 3 inner bit-flip blocks."""
        # Outer 3-qubit phase-flip encoding across block leaders 0, 3, 6
        qc.cx(data[0], data[3])
        qc.cx(data[0], data[6])
        qc.h(data[0])
        qc.h(data[3])
        qc.h(data[6])

        # Inner 3-qubit bit-flip encoding within each block
        for leader in (0, 3, 6):
            qc.cx(data[leader], data[leader + 1])
            qc.cx(data[leader], data[leader + 2])

    def _extract_z_stabilizers(
        self,
        qc: QuantumCircuit,
        data: QuantumRegister,
        anc_z: Sequence[Any],
        syn_x_regs: Tuple[ClassicalRegister, ClassicalRegister, ClassicalRegister],
    ) -> None:
        """Measure the 6 Z-type intra-block stabilizers onto ancillas 0..5."""
        for k, stab in enumerate(self.z_stabilizers):
            for qubit_idx, pauli_char in enumerate(stab):
                if pauli_char == "Z":
                    qc.cx(data[qubit_idx], anc_z[k])
        qc.measure(anc_z[0:2], syn_x_regs[0])
        qc.measure(anc_z[2:4], syn_x_regs[1])
        qc.measure(anc_z[4:6], syn_x_regs[2])

    def _extract_x_stabilizers(
        self,
        qc: QuantumCircuit,
        data: QuantumRegister,
        anc_x: Sequence[Any],
        syn_z: ClassicalRegister,
    ) -> None:
        """Measure the 2 X-type inter-block stabilizers onto ancillas 6..7."""
        for k, stab in enumerate(self.x_stabilizers):
            qc.h(anc_x[k])
            for qubit_idx, pauli_char in enumerate(stab):
                if pauli_char == "X":
                    qc.cx(anc_x[k], data[qubit_idx])
            qc.h(anc_x[k])
        qc.measure(anc_x, syn_z)

    @staticmethod
    def _apply_conditional_correction(
        qc: QuantumCircuit,
        data: QuantumRegister,
        syn_x_regs: Tuple[ClassicalRegister, ClassicalRegister, ClassicalRegister],
        syn_z: ClassicalRegister,
    ) -> None:
        """Apply Qiskit 2.x dynamic ``if_test`` X and Z recovery."""
        for block_idx, syn_reg in enumerate(syn_x_regs):
            base = block_idx * 3
            for syn_val, offset in BLOCK_SYNDROME_TO_OFFSET.items():
                if offset is None:
                    continue
                with qc.if_test((syn_reg, syn_val)):
                    qc.x(data[base + offset])

        for syn_val, block_idx in BLOCK_SYNDROME_TO_OFFSET.items():
            if block_idx is None:
                continue
            with qc.if_test((syn_z, syn_val)):
                qc.z(data[block_idx * 3])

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
        """Build the full Qiskit [[9, 1, 3]] Shor concatenated code circuit.

        Classical registers:
            - ``syn_x0``, ``syn_x1``, ``syn_x2`` (2 bits each): intra-block Z
              stabilizer syndromes detecting X errors in blocks 0, 1, 2.
            - ``syn_z`` (2 bits): inter-block X stabilizer syndrome detecting Z errors.
            - ``out`` (9 bits, when ``measure_data=True``): final logical readout.
        """
        errors_to_apply = self._validate_errors(
            inject_error=inject_error,
            inject_errors=inject_errors,
        )

        data = QuantumRegister(self.n_data_qubits, "data")
        anc = QuantumRegister(self.n_ancilla_qubits, "anc")
        syn_x0 = ClassicalRegister(2, "syn_x0")
        syn_x1 = ClassicalRegister(2, "syn_x1")
        syn_x2 = ClassicalRegister(2, "syn_x2")
        syn_z = ClassicalRegister(2, "syn_z")
        syn_x_regs = (syn_x0, syn_x1, syn_x2)

        if measure_data:
            out = ClassicalRegister(self.n_data_qubits, "out")
            qc = QuantumCircuit(
                data, anc, syn_x0, syn_x1, syn_x2, syn_z, out, name="shor_913"
            )
        else:
            qc = QuantumCircuit(
                data, anc, syn_x0, syn_x1, syn_x2, syn_z, name="shor_913"
            )

        # 1. Input state preparation
        self._prepare_input_qubit(
            qc,
            data[0],
            initial_state=initial_state,
            state_amplitudes=state_amplitudes,
        )

        # 2. 9-qubit concatenated encoding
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

        # 4. Ancilla-based syndrome extraction (data qubits never measured here)
        self._extract_z_stabilizers(qc, data, anc[:6], syn_x_regs)
        self._extract_x_stabilizers(qc, data, anc[6:], syn_z)

        # 5. Conditional bit-flip and phase-flip recovery
        if include_correction:
            self._apply_conditional_correction(qc, data, syn_x_regs, syn_z)

        # 6. Logical parity readout (Z_L = X^9 for 0/1, X_L = Z^9 for +/-)
        if measure_data:
            if state_amplitudes is not None or initial_state in ("0", "1"):
                qc.h(data)
            qc.measure(data, out)

        return qc

    def ideal_logical_statevector(
        self,
        initial_state: str = "0",
        state_amplitudes: Optional[Tuple[complex, complex]] = None,
    ) -> Statevector:
        """Compute the noiseless 9-qubit encoded logical ``Statevector``."""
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
        """Render the Shor [[9, 1, 3]] circuit as ASCII text or Matplotlib figure."""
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
                    figsize=(max(10.0, len(lines[0]) * 0.09), max(6.0, len(lines) * 0.24))
                )
                ax.axis("off")
                ax.text(
                    0.01,
                    0.98,
                    text_diagram,
                    family="monospace",
                    fontsize=6,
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
        """Aggregate raw Qiskit counts via exact 9-qubit Z_L / X_L parity."""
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
        """Build the equivalent [[9, 1, 3]] Shor Stim stabilizer circuit."""
        if not (0.0 <= physical_error_rate <= 1.0):
            raise ValueError(
                f"physical_error_rate must be in [0, 1], got {physical_error_rate}."
            )
        self._validate_initial_state(initial_state)

        circuit = stim.Circuit()
        circuit.append("R", list(range(17)))

        # Input preparation on qubit 0
        if initial_state in ("1", "-"):
            circuit.append("X", [0])
        if initial_state in ("+", "-"):
            circuit.append("H", [0])

        # Shor encoding matching _encode_logical_qubits
        circuit.append("CX", [0, 3, 0, 6])
        circuit.append("H", [0, 3, 6])
        circuit.append("CX", [0, 1, 0, 2, 3, 4, 3, 5, 6, 7, 6, 8])

        if physical_error_rate > 0.0:
            circuit.append("DEPOLARIZE1", list(range(9)), physical_error_rate)

        # 6 Z-type stabilizers onto ancillas 9..14
        for k, stab in enumerate(self.z_stabilizers):
            anc_idx = 9 + k
            for qubit_idx, ch in enumerate(stab):
                if ch == "Z":
                    circuit.append("CX", [qubit_idx, anc_idx])

        # 2 X-type stabilizers onto ancillas 15..16
        circuit.append("H", [15, 16])
        for k, stab in enumerate(self.x_stabilizers):
            anc_idx = 15 + k
            for qubit_idx, ch in enumerate(stab):
                if ch == "X":
                    circuit.append("CX", [anc_idx, qubit_idx])
        circuit.append("H", [15, 16])

        circuit.append("M", list(range(9, 17)))
        for offset in range(-8, 0):
            circuit.append("DETECTOR", [stim.target_rec(offset)])

        if initial_state in ("0", "1"):
            circuit.append("H", list(range(9)))

        circuit.append("M", list(range(9)))
        circuit.append(
            "OBSERVABLE_INCLUDE",
            [stim.target_rec(offset) for offset in range(-9, 0)],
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

        # Detectors 0..5 are intra-block Z stabilizers (detect X errors -> flip X_L for +/-)
        # Detectors 6..7 are inter-block X stabilizers (detect Z errors -> flip Z_L for 0/1)
        if initial_state in ("0", "1"):
            correction_flip = np.any(det_arr[:, 6:8], axis=1).astype(np.uint8)
        else:
            # Each 3-qubit block with a non-trivial syndrome contributes one X flip to Z^9
            b0 = np.any(det_arr[:, 0:2], axis=1).astype(np.uint8)
            b1 = np.any(det_arr[:, 2:4], axis=1).astype(np.uint8)
            b2 = np.any(det_arr[:, 4:6], axis=1).astype(np.uint8)
            correction_flip = (b0 ^ b1 ^ b2).astype(np.uint8)

        return np.bitwise_xor(obs_arr, correction_flip)
