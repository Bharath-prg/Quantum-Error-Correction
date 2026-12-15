"""Unit and simulation tests for the 3-qubit repetition code."""

import matplotlib.figure
import numpy as np
import pytest
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, pauli_error

from codes.repetition_3 import Repetition3Code
from config import DEFAULT_CONFIG
from simulation.logical_error import compute_logical_error_rate


def test_repetition_metadata_and_stabilizers() -> None:
    """Verify qubit counts, config alignment, and stabilizer definitions."""
    spec = DEFAULT_CONFIG.codes["repetition_3"]
    bit_code = Repetition3Code(mode="bit_flip")
    phase_code = Repetition3Code(mode="phase_flip")

    assert bit_code.n_data_qubits == spec.n_data_qubits == 3
    assert bit_code.n_ancilla_qubits == spec.n_ancilla_qubits == 2
    assert bit_code.stabilizers == ("ZZI", "IZZ")
    assert phase_code.stabilizers == ("XXI", "IXX")


def test_repetition_syndrome_decoding() -> None:
    """Verify syndrome decoding table for both bit-flip and phase-flip modes."""
    bit_code = Repetition3Code(mode="bit_flip")
    phase_code = Repetition3Code(mode="phase_flip")

    assert bit_code.decode_syndrome("00") is None
    assert bit_code.decode_syndrome("01") == ("X", 0)
    assert bit_code.decode_syndrome("11") == ("X", 1)
    assert bit_code.decode_syndrome("10") == ("X", 2)

    assert phase_code.decode_syndrome(0) is None
    assert phase_code.decode_syndrome(1) == ("Z", 0)
    assert phase_code.decode_syndrome(3) == ("Z", 1)
    assert phase_code.decode_syndrome(2) == ("Z", 2)


def test_repetition_input_validation() -> None:
    """Reject unsupported modes, states, errors, syndromes, and noise rates."""
    with pytest.raises(ValueError):
        Repetition3Code(mode="invalid")

    code = Repetition3Code(mode="bit_flip")
    with pytest.raises(ValueError):
        code.build_qiskit_circuit(initial_state="2")
    with pytest.raises(ValueError):
        code.build_qiskit_circuit(inject_error=("W", 0))
    with pytest.raises(ValueError):
        code.build_qiskit_circuit(inject_error=("X", 3))
    with pytest.raises(ValueError):
        code.build_qiskit_circuit(state_amplitudes=(0.0, 0.0))
    with pytest.raises(ValueError):
        code.decode_syndrome("101")
    with pytest.raises(ValueError):
        code.decode_syndrome(4)
    with pytest.raises(ValueError):
        code.build_stim_circuit(physical_error_rate=1.2)
    with pytest.raises(ValueError):
        code.build_stim_circuit(physical_error_rate=0.01, noise_channel="unknown")


def test_repetition_ancilla_only_syndrome_measurement() -> None:
    """Ensure logical data qubits are never measured during syndrome extraction."""
    for mode in ("bit_flip", "phase_flip"):
        code = Repetition3Code(mode=mode)
        qc = code.build_qiskit_circuit(initial_state="0", measure_data=False)
        data_qubits = set(qc.qregs[0])
        measured_qubits = {
            inst.qubits[0]
            for inst in qc.data
            if inst.operation.name == "measure"
        }
        assert measured_qubits.isdisjoint(data_qubits)
        assert len(measured_qubits) == 2


@pytest.mark.parametrize("mode", ["bit_flip", "phase_flip"])
@pytest.mark.parametrize("initial_state", ["0", "1", "+", "-"])
def test_repetition_noiseless_aer_roundtrip(mode: str, initial_state: str) -> None:
    """Verify 0% logical error rate across all basis states in noiseless Aer."""
    code = Repetition3Code(mode=mode)
    qc = code.build_qiskit_circuit(initial_state=initial_state)

    sim = AerSimulator()
    counts = sim.run(transpile(qc, sim), shots=256, seed_simulator=42).result().get_counts()
    decoded = code.decode_qiskit_counts(counts, initial_state=initial_state)

    expected = code.expected_logical_bit(initial_state)
    result = compute_logical_error_rate(
        decoded,
        expected_logical_bit=expected,
        code_key="repetition_3",
        physical_error_rate=0.0,
    )
    assert result.logical_error_rate == 0.0


@pytest.mark.parametrize("qubit_idx,expected_syn", [(0, "01"), (1, "11"), (2, "10")])
def test_repetition_single_bit_flip_correction(
    qubit_idx: int,
    expected_syn: str,
) -> None:
    """Verify deterministic single-X error detection and recovery on every qubit."""
    code = Repetition3Code(mode="bit_flip")
    sim = AerSimulator()

    for state in ("0", "1"):
        qc = code.build_qiskit_circuit(
            initial_state=state,
            inject_error=("X", qubit_idx),
            include_correction=True,
        )
        counts = sim.run(transpile(qc, sim), shots=128, seed_simulator=42).result().get_counts()
        assert len(counts) == 1
        key = next(iter(counts))
        out_bits, syn_bits = key.split()
        assert syn_bits == expected_syn
        assert out_bits == state * 3


@pytest.mark.parametrize("qubit_idx,expected_syn", [(0, "01"), (1, "11"), (2, "10")])
def test_repetition_single_phase_flip_correction(
    qubit_idx: int,
    expected_syn: str,
) -> None:
    """Verify deterministic single-Z error detection and recovery on every qubit."""
    code = Repetition3Code(mode="phase_flip")
    sim = AerSimulator()

    for state in ("0", "1"):
        qc = code.build_qiskit_circuit(
            initial_state=state,
            inject_error=("Z", qubit_idx),
            include_correction=True,
        )
        counts = sim.run(transpile(qc, sim), shots=128, seed_simulator=42).result().get_counts()
        assert len(counts) == 1
        key = next(iter(counts))
        out_bits, syn_bits = key.split()
        assert syn_bits == expected_syn
        assert out_bits == state * 3


@pytest.mark.parametrize(
    "mode,error_pauli",
    [("bit_flip", "X"), ("phase_flip", "Z")],
)
@pytest.mark.parametrize("qubit_idx,expected_syn", [(0, "01"), (1, "11"), (2, "10")])
def test_repetition_arbitrary_superposition_preservation(
    mode: str,
    error_pauli: str,
    qubit_idx: int,
    expected_syn: str,
) -> None:
    """Verify full quantum state fidelity=1.0 for arbitrary superpositions after recovery."""
    code = Repetition3Code(mode=mode)
    arbitrary_amplitudes = (0.6, 0.8j)

    fidelity_no_err, syn_no_err = code.verify_logical_recovery(
        state_amplitudes=arbitrary_amplitudes,
        inject_error=None,
    )
    assert fidelity_no_err == pytest.approx(1.0, abs=1e-9)
    assert syn_no_err == {"00": 1}

    fidelity_corrected, syn_counts = code.verify_logical_recovery(
        state_amplitudes=arbitrary_amplitudes,
        inject_error=(error_pauli, qubit_idx),
        include_correction=True,
    )
    assert fidelity_corrected == pytest.approx(1.0, abs=1e-9)
    assert syn_counts == {expected_syn: 1}


def test_repetition_weight_two_error_causes_logical_failure() -> None:
    """Verify distance-3 boundary: two simultaneous X errors cause a logical flip."""
    code = Repetition3Code(mode="bit_flip")
    qc = code.build_qiskit_circuit(
        initial_state="0",
        inject_errors=[("X", 0), ("X", 1)],
        include_correction=True,
    )

    sim = AerSimulator()
    counts = sim.run(transpile(qc, sim), shots=64, seed_simulator=42).result().get_counts()
    decoded = code.decode_qiskit_counts(counts, initial_state="0")
    assert decoded == {"0": 0, "1": 64}


def test_repetition_circuit_visualization(tmp_path) -> None:
    """Verify circuit visualization in text and Matplotlib modes."""
    code = Repetition3Code(mode="bit_flip")
    qc = code.build_qiskit_circuit(
        state_amplitudes=(0.6, 0.8j),
        inject_error=("X", 1),
    )

    txt_path = tmp_path / "rep3_circuit.txt"
    diagram_text = code.visualize_circuit(qc, output="text", output_path=txt_path)
    assert isinstance(diagram_text, str)
    assert "anc_0" in diagram_text and "data_0" in diagram_text
    assert txt_path.exists()

    png_path = tmp_path / "rep3_circuit.png"
    fig = code.visualize_circuit(qc, output="mpl", output_path=png_path)
    assert isinstance(fig, matplotlib.figure.Figure)
    assert png_path.exists()


@pytest.mark.parametrize("mode", ["bit_flip", "phase_flip"])
@pytest.mark.parametrize("initial_state", ["0", "1", "+", "-"])
def test_repetition_stim_noiseless(mode: str, initial_state: str) -> None:
    """Verify Stim stabilizer circuit produces zero detectors and errors at p=0."""
    code = Repetition3Code(mode=mode)
    stim_circuit = code.build_stim_circuit(
        physical_error_rate=0.0,
        initial_state=initial_state,
    )
    dets, obs = stim_circuit.compile_detector_sampler(seed=42).sample(
        shots=500,
        separate_observables=True,
    )
    logical_errors = code.decode_stim_samples(dets, obs, initial_state=initial_state)
    assert not np.any(dets)
    assert np.sum(logical_errors) == 0


def test_repetition_noisy_aer_and_stim_suppression() -> None:
    """Verify logical error suppression P_L < p and Stim/Aer consistency at p=0.02."""
    p = 0.02
    theoretical = 3.0 * (p**2) * (1.0 - p) + (p**3)

    # 1. Stim validation
    code = Repetition3Code(mode="bit_flip")
    stim_circuit = code.build_stim_circuit(physical_error_rate=p, initial_state="0")
    dets, obs = stim_circuit.compile_detector_sampler(seed=42).sample(
        shots=20000,
        separate_observables=True,
    )
    stim_logical_err = float(
        np.mean(code.decode_stim_samples(dets, obs, initial_state="0"))
    )
    assert stim_logical_err < p
    assert abs(stim_logical_err - theoretical) < 0.002

    # 2. Qiskit Aer validation under data-qubit X noise applied to the id layer
    noisy_qc = code.build_qiskit_circuit(initial_state="0", insert_noise_id=True)

    noise_model = NoiseModel()
    noise_model.add_all_qubit_quantum_error(
        pauli_error([("X", p), ("I", 1.0 - p)]),
        ["id"],
    )
    sim = AerSimulator(noise_model=noise_model)
    # Use optimization_level=0 so transpile preserves `id` noise channels
    tqc = transpile(noisy_qc, sim, optimization_level=0)
    counts = sim.run(tqc, shots=8192, seed_simulator=42).result().get_counts()
    decoded = code.decode_qiskit_counts(counts, initial_state="0")
    aer_res = compute_logical_error_rate(
        decoded,
        expected_logical_bit="0",
        code_key="repetition_3",
        physical_error_rate=p,
    )
    assert aer_res.logical_error_rate < p
    assert abs(aer_res.logical_error_rate - theoretical) < 0.004
