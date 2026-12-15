"""Unit and simulation tests for the [[7, 1, 3]] Steane CSS code."""

import matplotlib.figure
import numpy as np
import pytest
from qiskit import transpile
from qiskit.quantum_info import Pauli
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

from codes.steane_7 import SYNDROME_TO_QUBIT, Steane7Code
from config import DEFAULT_CONFIG
from simulation.logical_error import compute_logical_error_rate


ALL_STEANE_ERRORS = [
    (pauli, qubit_idx)
    for qubit_idx in range(7)
    for pauli in ("X", "Y", "Z")
]


def test_steane_metadata_and_css_stabilizers() -> None:
    """Verify qubit counts and decoupled X/Z CSS stabilizer generators."""
    spec = DEFAULT_CONFIG.codes["steane_7"]
    code = Steane7Code()

    assert code.n_data_qubits == spec.n_data_qubits == 7
    assert code.n_ancilla_qubits == spec.n_ancilla_qubits == 6
    assert code.x_stabilizers == ("IIIXXXX", "IXXIIXX", "XIXIXIX")
    assert code.z_stabilizers == ("IIIZZZZ", "IZZIIZZ", "ZIZIZIZ")
    assert len(code.stabilizers) == 6


def test_steane_stabilizer_commutation_and_codespace() -> None:
    """Verify CSS stabilizer commutation and logical eigenstate expectations."""
    code = Steane7Code()
    assert code.verify_stabilizer_commutation() is True

    z_logical = Pauli("ZZZZZZZ")
    x_logical = Pauli("XXXXXXX")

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


def test_steane_syndrome_decoding_and_y_identification() -> None:
    """Verify decoupled X/Z decoding and combined Y identification."""
    code = Steane7Code()
    assert len(SYNDROME_TO_QUBIT) == 8
    assert code.decode_x_syndrome("000") is None
    assert code.decode_z_syndrome("000") is None

    for syn_int in range(1, 8):
        q_idx = SYNDROME_TO_QUBIT[syn_int]
        assert code.decode_x_syndrome(syn_int) == ("X", q_idx)
        assert code.decode_z_syndrome(syn_int) == ("Z", q_idx)
        assert code.decode_syndrome_pair(syn_int, 0) == ("X", q_idx)
        assert code.decode_syndrome_pair(0, syn_int) == ("Z", q_idx)
        assert code.decode_syndrome_pair(syn_int, syn_int) == ("Y", q_idx)


def test_steane_ancilla_only_syndrome_measurement() -> None:
    """Ensure logical data qubits are never measured during syndrome extraction."""
    code = Steane7Code()
    qc = code.build_qiskit_circuit(initial_state="0", measure_data=False)
    data_qubits = set(qc.qregs[0])
    measured_qubits = {
        inst.qubits[0]
        for inst in qc.data
        if inst.operation.name == "measure"
    }
    assert measured_qubits.isdisjoint(data_qubits)
    assert len(measured_qubits) == 6


def test_steane_input_validation() -> None:
    """Reject unsupported states, Pauli errors, qubit indices, and syndromes."""
    code = Steane7Code()
    with pytest.raises(ValueError):
        code.build_qiskit_circuit(initial_state="invalid")
    with pytest.raises(ValueError):
        code.build_qiskit_circuit(inject_error=("W", 0))
    with pytest.raises(ValueError):
        code.build_qiskit_circuit(inject_error=("X", 7))
    with pytest.raises(ValueError):
        code.decode_x_syndrome("10")
    with pytest.raises(ValueError):
        code.decode_z_syndrome(8)
    with pytest.raises(ValueError):
        code.build_stim_circuit(physical_error_rate=1.5)


@pytest.mark.parametrize("initial_state", ["0", "1", "+", "-"])
def test_steane_noiseless_aer_roundtrip(initial_state: str) -> None:
    """Verify 0% logical error rate across basis states in noiseless Aer."""
    code = Steane7Code()
    qc = code.build_qiskit_circuit(initial_state=initial_state)

    sim = AerSimulator()
    counts = sim.run(transpile(qc, sim), shots=256, seed_simulator=42).result().get_counts()
    decoded = code.decode_qiskit_counts(counts, initial_state=initial_state)
    res = compute_logical_error_rate(
        decoded,
        expected_logical_bit=code.expected_logical_bit(initial_state),
        code_key="steane_7",
        physical_error_rate=0.0,
    )
    assert res.logical_error_rate == 0.0


@pytest.mark.parametrize("error_spec", [None] + ALL_STEANE_ERRORS)
def test_steane_css_error_correction(error_spec) -> None:
    """Verify no-error and all 21 single-qubit Pauli errors (7 X, 7 Y, 7 Z) recover fidelity=1.0."""
    code = Steane7Code()
    arbitrary_amplitudes = (0.6, 0.8j)

    fidelity, syn_counts = code.verify_logical_recovery(
        state_amplitudes=arbitrary_amplitudes,
        inject_error=error_spec,
        include_correction=True,
    )
    assert fidelity == pytest.approx(1.0, abs=1e-9)
    assert len(syn_counts) == 1
    # Qiskit bitstring order for (syn_x, syn_z): "<syn_z> <syn_x>"
    syn_z_bits, syn_x_bits = next(iter(syn_counts)).split()
    detected = code.decode_syndrome_pair(syn_x_bits, syn_z_bits)
    assert detected == error_spec
    if error_spec is not None and error_spec[0] == "Y":
        assert syn_x_bits != "000" and syn_z_bits != "000"


def test_steane_weight_two_x_error_uncorrectable() -> None:
    """Verify distance-3 boundary: two simultaneous X errors cause logical error."""
    code = Steane7Code()
    fidelity, _ = code.verify_logical_recovery(
        initial_state="0",
        inject_errors=[("X", 0), ("X", 1)],
        include_correction=True,
    )
    assert fidelity < 0.1


def test_steane_circuit_visualization(tmp_path) -> None:
    """Verify circuit visualization in text and Matplotlib modes."""
    code = Steane7Code()
    qc = code.build_qiskit_circuit(
        state_amplitudes=(0.6, 0.8j),
        inject_error=("Y", 3),
    )

    txt_path = tmp_path / "steane_7.txt"
    text_diagram = code.visualize_circuit(qc, output="text", output_path=txt_path)
    assert isinstance(text_diagram, str)
    assert "syn_x" in text_diagram and "syn_z" in text_diagram
    assert txt_path.exists()

    png_path = tmp_path / "steane_7.png"
    fig = code.visualize_circuit(qc, output="mpl", output_path=png_path)
    assert isinstance(fig, matplotlib.figure.Figure)
    assert png_path.exists()


@pytest.mark.parametrize("initial_state", ["0", "1", "+", "-"])
def test_steane_stim_noiseless(initial_state: str) -> None:
    """Verify Stim [[7,1,3]] circuit produces zero detectors and errors at p=0."""
    code = Steane7Code()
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


def test_steane_noisy_aer_and_stim_suppression() -> None:
    """Verify logical error suppression P_L < p under depolarizing noise at p=0.01."""
    p = 0.01
    code = Steane7Code()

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
        code_key="steane_7",
        physical_error_rate=p,
    )
    assert res.logical_error_rate < p
