"""Unit and simulation tests for the [[9, 1, 3]] Shor concatenated code."""

import matplotlib.figure
import numpy as np
import pytest
from qiskit import transpile
from qiskit.quantum_info import Pauli
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

from codes.shor_9 import Shor9Code
from config import DEFAULT_CONFIG
from simulation.logical_error import compute_logical_error_rate


ALL_SHOR_ERRORS = [
    (pauli, qubit_idx)
    for qubit_idx in range(9)
    for pauli in ("X", "Y", "Z")
]


def test_shor_metadata_and_stabilizers() -> None:
    """Verify qubit counts and 8 Shor code stabilizer generators."""
    spec = DEFAULT_CONFIG.codes["shor_9"]
    code = Shor9Code()

    assert code.n_data_qubits == spec.n_data_qubits == 9
    assert code.n_ancilla_qubits == spec.n_ancilla_qubits == 8
    assert len(code.z_stabilizers) == 6
    assert len(code.x_stabilizers) == 2
    assert len(code.stabilizers) == 8


def test_shor_stabilizer_commutation_and_codespace() -> None:
    """Verify stabilizer commutation and logical eigenstate expectations."""
    code = Shor9Code()
    assert code.verify_stabilizer_commutation() is True

    z_logical = Pauli("X" * 9)
    x_logical = Pauli("Z" * 9)

    for state, exp_zl, exp_xl in [
        ("0", 1.0, 0.0),
        ("1", -1.0, 0.0),
        ("+", 0.0, 1.0),
        ("-", 0.0, -1.0),
    ]:
        sv = code.ideal_logical_statevector(initial_state=state)
        for gen in code.stabilizers:
            assert np.real(sv.expectation_value(Pauli(gen[::-1]))) == pytest.approx(
                1.0, abs=1e-9
            )
        assert np.real(sv.expectation_value(z_logical)) == pytest.approx(
            exp_zl, abs=1e-9
        )
        assert np.real(sv.expectation_value(x_logical)) == pytest.approx(
            exp_xl, abs=1e-9
        )


def test_shor_syndrome_decoding() -> None:
    """Verify intra-block bit-flip and inter-block phase-flip syndrome decoding."""
    code = Shor9Code()
    assert code.decode_bit_flip_syndrome(0, "00") is None
    assert code.decode_bit_flip_syndrome(0, "01") == ("X", 0)
    assert code.decode_bit_flip_syndrome(1, "11") == ("X", 4)
    assert code.decode_bit_flip_syndrome(2, "10") == ("X", 8)

    assert code.decode_phase_flip_syndrome("00") is None
    assert code.decode_phase_flip_syndrome("01") == ("Z", 0)
    assert code.decode_phase_flip_syndrome("11") == ("Z", 3)
    assert code.decode_phase_flip_syndrome("10") == ("Z", 6)

    assert code.decode_syndromes("00", "11", "00", "01") == [("X", 4), ("Z", 0)]


def test_shor_ancilla_only_syndrome_measurement() -> None:
    """Ensure logical data qubits are never measured during syndrome extraction."""
    code = Shor9Code()
    qc = code.build_qiskit_circuit(initial_state="0", measure_data=False)
    data_qubits = set(qc.qregs[0])
    measured_qubits = {
        inst.qubits[0]
        for inst in qc.data
        if inst.operation.name == "measure"
    }
    assert measured_qubits.isdisjoint(data_qubits)
    assert len(measured_qubits) == 8


def test_shor_input_validation() -> None:
    """Reject unsupported states, Pauli errors, qubit indices, and syndromes."""
    code = Shor9Code()
    with pytest.raises(ValueError):
        code.build_qiskit_circuit(initial_state="invalid")
    with pytest.raises(ValueError):
        code.build_qiskit_circuit(inject_error=("W", 0))
    with pytest.raises(ValueError):
        code.build_qiskit_circuit(inject_error=("X", 9))
    with pytest.raises(ValueError):
        code.decode_bit_flip_syndrome(3, "01")
    with pytest.raises(ValueError):
        code.decode_phase_flip_syndrome("101")
    with pytest.raises(ValueError):
        code.build_stim_circuit(physical_error_rate=1.2)


@pytest.mark.parametrize("initial_state", ["0", "1", "+", "-"])
def test_shor_noiseless_aer_roundtrip(initial_state: str) -> None:
    """Verify 0% logical error rate across basis states in noiseless Aer."""
    code = Shor9Code()
    qc = code.build_qiskit_circuit(initial_state=initial_state)

    sim = AerSimulator()
    counts = sim.run(transpile(qc, sim), shots=256, seed_simulator=42).result().get_counts()
    decoded = code.decode_qiskit_counts(counts, initial_state=initial_state)
    res = compute_logical_error_rate(
        decoded,
        expected_logical_bit=code.expected_logical_bit(initial_state),
        code_key="shor_9",
        physical_error_rate=0.0,
    )
    assert res.logical_error_rate == 0.0


@pytest.mark.parametrize("error_spec", [None] + ALL_SHOR_ERRORS)
def test_shor_concatenated_error_correction(error_spec) -> None:
    """Verify no-error and all 27 single-qubit Pauli errors (9 X, 9 Y, 9 Z) recover fidelity=1.0."""
    code = Shor9Code()
    arbitrary_amplitudes = (0.6, 0.8j)

    fidelity, syn_counts = code.verify_logical_recovery(
        state_amplitudes=arbitrary_amplitudes,
        inject_error=error_spec,
        include_correction=True,
    )
    assert fidelity == pytest.approx(1.0, abs=1e-9)
    assert len(syn_counts) == 1

    # Qiskit classical register print order: "<syn_z> <syn_x2> <syn_x1> <syn_x0>"
    syn_z, syn_x2, syn_x1, syn_x0 = next(iter(syn_counts)).split()
    corrections = code.decode_syndromes(syn_x0, syn_x1, syn_x2, syn_z)
    if error_spec is None:
        assert corrections == []
    else:
        pauli, q_idx = error_spec
        block_leader = (q_idx // 3) * 3
        if pauli == "X":
            assert corrections == [("X", q_idx)]
        elif pauli == "Z":
            assert corrections == [("Z", block_leader)]
        else:
            assert corrections == [("X", q_idx), ("Z", block_leader)]


def test_shor_multi_block_bit_flip_and_distance_boundary() -> None:
    """Verify multi-block X recovery and distance-3 same-block failure."""
    code = Shor9Code()
    # One X error in block 0 and one X error in block 1 are independently correctable
    fidelity_multi, _ = code.verify_logical_recovery(
        state_amplitudes=(0.6, 0.8j),
        inject_errors=[("X", 0), ("X", 4)],
        include_correction=True,
    )
    assert fidelity_multi == pytest.approx(1.0, abs=1e-9)

    # Two X errors in the same block cause a logical failure
    fidelity_fail, _ = code.verify_logical_recovery(
        initial_state="+",
        inject_errors=[("X", 0), ("X", 1)],
        include_correction=True,
    )
    assert fidelity_fail < 0.1


def test_shor_circuit_visualization(tmp_path) -> None:
    """Verify circuit visualization in text and Matplotlib modes."""
    code = Shor9Code()
    qc = code.build_qiskit_circuit(
        state_amplitudes=(0.6, 0.8j),
        inject_error=("Y", 4),
    )

    txt_path = tmp_path / "shor_9.txt"
    text_diagram = code.visualize_circuit(qc, output="text", output_path=txt_path)
    assert isinstance(text_diagram, str)
    assert "syn_x0" in text_diagram and "syn_z" in text_diagram
    assert txt_path.exists()

    png_path = tmp_path / "shor_9.png"
    fig = code.visualize_circuit(qc, output="mpl", output_path=png_path)
    assert isinstance(fig, matplotlib.figure.Figure)
    assert png_path.exists()


@pytest.mark.parametrize("initial_state", ["0", "1", "+", "-"])
def test_shor_stim_noiseless(initial_state: str) -> None:
    """Verify Stim [[9,1,3]] circuit produces zero detectors and errors at p=0."""
    code = Shor9Code()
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


def test_shor_noisy_aer_and_stim_suppression() -> None:
    """Verify logical error suppression P_L < p under depolarizing noise at p=0.01."""
    p = 0.01
    code = Shor9Code()

    # 1. Stim validation
    stim_circuit = code.build_stim_circuit(physical_error_rate=p, initial_state="0")
    dets, obs = stim_circuit.compile_detector_sampler(seed=42).sample(
        shots=20000,
        separate_observables=True,
    )
    stim_logical_err = float(
        np.mean(code.decode_stim_samples(dets, obs, initial_state="0"))
    )
    assert stim_logical_err < p

    # 2. Qiskit Aer validation under 1-qubit depolarizing channel on data id layer
    noisy_qc = code.build_qiskit_circuit(initial_state="0", insert_noise_id=True)
    noise_model = NoiseModel()
    noise_model.add_all_qubit_quantum_error(depolarizing_error(p, 1), ["id"])

    sim = AerSimulator(noise_model=noise_model)
    tqc = transpile(noisy_qc, sim, optimization_level=0)
    counts = sim.run(tqc, shots=2048, seed_simulator=42).result().get_counts()
    decoded = code.decode_qiskit_counts(counts, initial_state="0")
    res = compute_logical_error_rate(
        decoded,
        expected_logical_bit="0",
        code_key="shor_9",
        physical_error_rate=p,
    )
    assert res.logical_error_rate < p
