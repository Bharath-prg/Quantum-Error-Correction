"""Unit and simulation tests for the [[5, 1, 3]] Laflamme perfect code."""

import matplotlib.figure
import numpy as np
import pytest
from qiskit import transpile
from qiskit.quantum_info import Pauli
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

from codes.five_qubit import SYNDROME_TABLE, FiveQubitCode
from config import DEFAULT_CONFIG
from simulation.logical_error import compute_logical_error_rate


ALL_SINGLE_QUBIT_ERRORS = [
    (pauli, qubit_idx)
    for qubit_idx in range(5)
    for pauli in ("X", "Y", "Z")
]


def test_five_qubit_metadata_and_stabilizers() -> None:
    """Verify qubit counts, config alignment, and stabilizer generators."""
    spec = DEFAULT_CONFIG.codes["five_qubit"]
    code = FiveQubitCode()

    assert code.n_data_qubits == spec.n_data_qubits == 5
    assert code.n_ancilla_qubits == spec.n_ancilla_qubits == 4
    assert code.stabilizers == ("XZZXI", "IXZZX", "XIXZZ", "ZXIXZ")


def test_five_qubit_stabilizer_commutation_and_codespace() -> None:
    """Verify pairwise stabilizer commutation and encoded logical eigenstates."""
    code = FiveQubitCode()
    assert code.verify_stabilizer_commutation() is True

    z_logical = Pauli("ZZZZZ")
    x_logical = Pauli("XXXXX")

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


def test_five_qubit_syndrome_table_bijection() -> None:
    """Verify the 4-bit syndrome table maps 0 -> None and 1..15 to all 15 errors."""
    code = FiveQubitCode()
    assert len(SYNDROME_TABLE) == 16
    assert code.decode_syndrome("0000") is None
    assert code.decode_syndrome(0) is None

    decoded_errors = {
        code.decode_syndrome(syn_int)
        for syn_int in range(1, 16)
    }
    assert decoded_errors == set(ALL_SINGLE_QUBIT_ERRORS)


def test_five_qubit_ancilla_only_syndrome_measurement() -> None:
    """Ensure logical data qubits are never measured during syndrome extraction."""
    code = FiveQubitCode()
    qc = code.build_qiskit_circuit(initial_state="0", measure_data=False)
    data_qubits = set(qc.qregs[0])
    measured_qubits = {
        inst.qubits[0]
        for inst in qc.data
        if inst.operation.name == "measure"
    }
    assert measured_qubits.isdisjoint(data_qubits)
    assert len(measured_qubits) == 4


def test_five_qubit_input_validation() -> None:
    """Reject invalid states, Pauli errors, qubit indices, and syndromes."""
    code = FiveQubitCode()
    with pytest.raises(ValueError):
        code.build_qiskit_circuit(initial_state="invalid")
    with pytest.raises(ValueError):
        code.build_qiskit_circuit(inject_error=("W", 0))
    with pytest.raises(ValueError):
        code.build_qiskit_circuit(inject_error=("X", 5))
    with pytest.raises(ValueError):
        code.decode_syndrome("101")
    with pytest.raises(ValueError):
        code.decode_syndrome(16)
    with pytest.raises(ValueError):
        code.build_stim_circuit(physical_error_rate=-0.1)


@pytest.mark.parametrize("initial_state", ["0", "1", "+", "-"])
def test_five_qubit_noiseless_aer_roundtrip(initial_state: str) -> None:
    """Verify 0% logical error rate across basis states in noiseless Aer."""
    code = FiveQubitCode()
    qc = code.build_qiskit_circuit(initial_state=initial_state)

    sim = AerSimulator()
    counts = sim.run(transpile(qc, sim), shots=256, seed_simulator=42).result().get_counts()
    decoded = code.decode_qiskit_counts(counts, initial_state=initial_state)
    res = compute_logical_error_rate(
        decoded,
        expected_logical_bit=code.expected_logical_bit(initial_state),
        code_key="five_qubit",
        physical_error_rate=0.0,
    )
    assert res.logical_error_rate == 0.0


@pytest.mark.parametrize("error_spec", [None] + ALL_SINGLE_QUBIT_ERRORS)
def test_five_qubit_arbitrary_single_qubit_error_correction(error_spec) -> None:
    """Verify no-error and all 15 single-qubit Pauli errors (5 X, 5 Y, 5 Z) recover fidelity=1.0."""
    code = FiveQubitCode()
    arbitrary_amplitudes = (0.6, 0.8j)

    fidelity, syn_counts = code.verify_logical_recovery(
        state_amplitudes=arbitrary_amplitudes,
        inject_error=error_spec,
        include_correction=True,
    )
    assert fidelity == pytest.approx(1.0, abs=1e-9)
    assert len(syn_counts) == 1
    syn_bits = next(iter(syn_counts))
    if error_spec is None:
        assert syn_bits == "0000"
    else:
        assert syn_bits != "0000"
        assert code.decode_syndrome(syn_bits) == error_spec


def test_five_qubit_weight_two_error_uncorrectable() -> None:
    """Verify distance-3 boundary: weight-2 error fails recovery."""
    code = FiveQubitCode()
    fidelity, _ = code.verify_logical_recovery(
        initial_state="0",
        inject_errors=[("X", 0), ("Z", 1)],
        include_correction=True,
    )
    assert fidelity < 0.1


def test_five_qubit_circuit_visualization(tmp_path) -> None:
    """Verify circuit visualization in text and Matplotlib modes."""
    code = FiveQubitCode()
    qc = code.build_qiskit_circuit(
        state_amplitudes=(0.6, 0.8j),
        inject_error=("Y", 2),
    )

    txt_path = tmp_path / "five_qubit.txt"
    text_diagram = code.visualize_circuit(qc, output="text", output_path=txt_path)
    assert isinstance(text_diagram, str)
    assert "anc_3" in text_diagram and "data_4" in text_diagram
    assert txt_path.exists()

    png_path = tmp_path / "five_qubit.png"
    fig = code.visualize_circuit(qc, output="mpl", output_path=png_path)
    assert isinstance(fig, matplotlib.figure.Figure)
    assert png_path.exists()


@pytest.mark.parametrize("initial_state", ["0", "1", "+", "-"])
def test_five_qubit_stim_noiseless(initial_state: str) -> None:
    """Verify Stim [[5,1,3]] circuit produces zero detectors and errors at p=0."""
    code = FiveQubitCode()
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


def test_five_qubit_noisy_aer_and_stim_suppression() -> None:
    """Verify logical error suppression P_L < p under depolarizing noise at p=0.01."""
    p = 0.01
    code = FiveQubitCode()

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
    counts = sim.run(tqc, shots=4096, seed_simulator=42).result().get_counts()
    decoded = code.decode_qiskit_counts(counts, initial_state="0")
    res = compute_logical_error_rate(
        decoded,
        expected_logical_bit="0",
        code_key="five_qubit",
        physical_error_rate=p,
    )
    assert res.logical_error_rate < p
