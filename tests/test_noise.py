"""Unit and integration tests for noise models and the simulation engine."""

import pytest
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

from codes.steane_7 import Steane7Code
from config import DEFAULT_CONFIG
from simulation.logical_error import (
    compute_entangled_reference_fidelity,
    compute_logical_error_rate,
    wilson_confidence_interval,
)
from simulation.noise_model import (
    DEFAULT_1Q_BASIS_GATES,
    DEFAULT_2Q_BASIS_GATES,
    INITIAL_NOISE_PROBABILITIES,
    NoiseProfile,
    SUPPORTED_NOISE_MODELS,
    build_aer_noise_model,
)
from simulation.simulator import (
    SimulationRunResult,
    run_aer_simulation,
    simulate_qec_code,
)


def test_default_noise_config_and_initial_probabilities() -> None:
    """Verify default T1/T2, sweep values, and required initial probabilities."""
    noise = DEFAULT_CONFIG.noise
    assert noise.t2_us <= 2.0 * noise.t1_us
    assert all(0.0 < p < 1.0 for p in noise.physical_error_rates)
    assert INITIAL_NOISE_PROBABILITIES == (0.001, 0.005, 0.01, 0.02, 0.05)


def test_noise_profile_validation() -> None:
    """Verify NoiseProfile enforces model names, bounds, T2 <= 2*T1, and times."""
    valid = NoiseProfile(
        name="depolarizing",
        physical_error_rate=0.01,
        single_qubit_error=0.001,
        two_qubit_error=0.01,
        measurement_error=0.01,
        t1_us=100.0,
        t2_us=80.0,
    )
    assert valid.physical_error_rate == 0.01

    with pytest.raises(ValueError):
        NoiseProfile(
            name="unknown_channel",
            physical_error_rate=0.01,
            single_qubit_error=0.01,
            two_qubit_error=0.01,
            measurement_error=0.01,
        )

    for kwargs in (
        {"physical_error_rate": 1.5},
        {"single_qubit_error": -0.01},
        {"two_qubit_error": 1.01},
        {"measurement_error": -0.1},
        {"reset_error": 2.0},
        {"t1_us": 0.0},
        {"t2_us": 0.0},
        {"t1_us": 50.0, "t2_us": 120.0},
        {"gate_time_1q_ns": 0.0},
    ):
        params = {
            "name": "depolarizing",
            "physical_error_rate": 0.01,
            "single_qubit_error": 0.01,
            "two_qubit_error": 0.01,
            "measurement_error": 0.01,
        }
        params.update(kwargs)
        with pytest.raises(ValueError):
            NoiseProfile(**params)


def test_noise_model_attached_to_basis_gates_without_duplication() -> None:
    """Verify basis gate coverage and absence of duplicate noise attachments."""
    profile = NoiseProfile(
        name="realistic_depolarizing",
        physical_error_rate=0.01,
        single_qubit_error=0.005,
        two_qubit_error=0.02,
        measurement_error=0.01,
    )
    noise_model = build_aer_noise_model(profile)
    expected_basis = set(DEFAULT_1Q_BASIS_GATES) | set(DEFAULT_2Q_BASIS_GATES)
    assert expected_basis.issubset(set(noise_model.basis_gates))
    assert set(noise_model.noise_instructions) == (expected_basis | {"measure"})

    # Overlapping 1q/2q gate sets must be rejected to avoid double noise
    with pytest.raises(ValueError):
        build_aer_noise_model(profile, basis_1q_gates=("cx",), basis_2q_gates=("cx",))

    # Transpiled Steane circuit ops must be a subset of simulator basis + control/measure
    sim = AerSimulator(noise_model=noise_model)
    tqc = transpile(Steane7Code().build_qiskit_circuit(), sim, optimization_level=0)
    allowed = set(sim.configuration().basis_gates) | {"measure", "barrier"}
    assert set(tqc.count_ops().keys()).issubset(allowed)


@pytest.mark.parametrize(
    "channel_name",
    [
        "bit_flip",
        "phase_flip",
        "depolarizing",
        "amplitude_damping",
        "phase_damping",
        "thermal_relaxation",
        "readout",
        "realistic_depolarizing",
        "realistic",
    ],
)
def test_all_noise_channels_execute_and_affect_outcomes(channel_name: str) -> None:
    """Test each supported noise channel independently on AerSimulator."""
    assert channel_name in SUPPORTED_NOISE_MODELS

    profile = NoiseProfile(
        name=channel_name,
        physical_error_rate=0.1,
        single_qubit_error=0.1,
        two_qubit_error=0.15,
        measurement_error=0.1 if channel_name == "readout" else 0.0,
        t1_us=1.0,
        t2_us=1.0,
        gate_time_1q_ns=200.0,
        gate_time_2q_ns=500.0,
    )
    noise_model = build_aer_noise_model(profile)

    # Prepare a state sensitive to each channel (|1> for amp/therm, |+> for phase)
    qc = QuantumCircuit(2, 2)
    if channel_name in ("phase_flip", "phase_damping"):
        qc.h(0)
        qc.h(1)
        qc.id(0)
        qc.id(1)
        qc.h(0)
        qc.h(1)
    elif channel_name in ("amplitude_damping", "thermal_relaxation"):
        qc.x(0)
        qc.x(1)
        qc.cx(0, 1)
    else:
        qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])

    counts = run_aer_simulation(qc, noise_model=noise_model, shots=1024, seed=42)
    assert sum(counts.values()) == 1024
    # Ideal noiseless output would be purely '00' (or '01' for X-X-CX)
    ideal_key = "01" if channel_name in ("amplitude_damping", "thermal_relaxation") else "00"
    assert counts.get(ideal_key, 0) < 1024


def test_independent_1q_2q_measurement_probabilities() -> None:
    """Verify single-qubit, two-qubit, and measurement probabilities act independently."""
    # Measurement-only error on |0>
    p_meas = 0.1
    meas_profile = NoiseProfile(
        name="readout",
        physical_error_rate=p_meas,
        single_qubit_error=0.0,
        two_qubit_error=0.0,
        measurement_error=p_meas,
    )
    qc_m = QuantumCircuit(1, 1)
    qc_m.measure(0, 0)
    counts_m = run_aer_simulation(
        qc_m, noise_model=build_aer_noise_model(meas_profile), shots=4000, seed=42
    )
    assert abs(counts_m.get("1", 0) / 4000.0 - p_meas) < 0.02

    # 2q-only bit-flip noise with 0 1q noise and 0 measurement noise
    p_2q = 0.1
    twoq_profile = NoiseProfile(
        name="bit_flip",
        physical_error_rate=p_2q,
        single_qubit_error=0.0,
        two_qubit_error=p_2q,
        measurement_error=0.0,
    )
    qc_2q = QuantumCircuit(2, 2)
    qc_2q.cx(0, 1)
    qc_2q.measure([0, 1], [0, 1])
    counts_2q = run_aer_simulation(
        qc_2q, noise_model=build_aer_noise_model(twoq_profile), shots=4000, seed=42
    )
    # 0 errors on cx occurs with probability (1 - p_2q)^2 = 0.81
    assert abs(counts_2q.get("00", 0) / 4000.0 - (1.0 - p_2q) ** 2) < 0.025


def test_compute_logical_error_rate_statistics() -> None:
    """Verify LER, percentage, standard error, Wilson CI, and validation."""
    result = compute_logical_error_rate(
        counts={"0": 9500, "1": 500},
        expected_logical_bit="0",
        code_key="steane_7",
        physical_error_rate=0.01,
    )
    assert result.shots == 10000
    assert result.logical_errors == 500
    assert result.logical_error_rate == pytest.approx(0.05)
    assert result.logical_error_percentage == pytest.approx(5.0)
    assert result.std_error == pytest.approx((0.05 * 0.95 / 10000) ** 0.5)
    assert 0.0 < result.ci_lower < 0.05 < result.ci_upper < 1.0

    # Zero-error and all-error Wilson bounds remain within [0, 1]
    zero_res = compute_logical_error_rate({"0": 1000}, expected_logical_bit="0")
    assert zero_res.logical_error_rate == 0.0
    assert zero_res.logical_error_percentage == 0.0
    assert zero_res.ci_lower == 0.0
    assert zero_res.ci_upper > 0.0

    all_err_res = compute_logical_error_rate({"1": 1000}, expected_logical_bit="0")
    assert all_err_res.logical_error_rate == 1.0
    assert all_err_res.ci_upper == 1.0
    assert all_err_res.ci_lower < 1.0

    # Prevent division by zero and invalid inputs
    for bad_counts in ({}, {"0": 0}, {"0": -1, "1": 5}):
        with pytest.raises(ValueError):
            compute_logical_error_rate(bad_counts)
    with pytest.raises(ValueError):
        compute_logical_error_rate({"0": 10}, expected_logical_bit="2")
    with pytest.raises(ValueError):
        wilson_confidence_interval(1, 10, confidence_level=1.0)


def test_entangled_reference_fidelity_and_ler_distinction() -> None:
    """Verify |Phi+> entangled-reference fidelity and LER vs. state infidelity."""
    # 1. Noiseless recovery across all 4 codes preserves |Phi+> with fidelity 1.0
    for code_key in ("repetition_3", "five_qubit", "steane_7", "shor_9"):
        res = compute_entangled_reference_fidelity(code_key, shots=1, seed=42)
        assert res.logical_fidelity == pytest.approx(1.0, abs=1e-9)
        assert res.state_infidelity == pytest.approx(0.0, abs=1e-9)

    # 2. 5-qubit code corrects X, Y, Z errors in entangled-reference state
    for err in (("X", 1), ("Y", 2), ("Z", 4)):
        res_corr = compute_entangled_reference_fidelity(
            "five_qubit", inject_error=err, shots=1, seed=42
        )
        assert res_corr.logical_fidelity == pytest.approx(1.0, abs=1e-9)

    # 3. Contrast LER vs quantum state infidelity on 3-qubit bit-flip code:
    # A Z error does not flip Z_L (bit-flip LER=0), yet flips |Phi+> -> |Phi-> (infidelity=1.0)
    z_res = compute_entangled_reference_fidelity(
        "repetition_3",
        inject_error=("Z", 0),
        shots=1,
        seed=42,
        repetition_mode="bit_flip",
    )
    assert z_res.logical_fidelity == pytest.approx(0.0, abs=1e-9)
    assert z_res.state_infidelity == pytest.approx(1.0, abs=1e-9)

    # 4. Noisy channel degrades entangled-reference fidelity smoothly
    noisy_prof = NoiseProfile(
        name="depolarizing",
        physical_error_rate=0.01,
        single_qubit_error=0.01,
        two_qubit_error=0.01,
        measurement_error=0.0,
    )
    noisy_fid = compute_entangled_reference_fidelity(
        "five_qubit", noise_profile=noisy_prof, shots=64, seed=42
    )
    assert 0.0 < noisy_fid.logical_fidelity < 1.0
    assert noisy_fid.state_infidelity == pytest.approx(1.0 - noisy_fid.logical_fidelity)

    # 5. Amplitude-damping Kraus trajectories must normalize cleanly (regression test)
    amp_prof = NoiseProfile(
        name="amplitude_damping",
        physical_error_rate=0.05,
        single_qubit_error=0.05,
        two_qubit_error=0.05,
        measurement_error=0.0,
    )
    amp_fid = compute_entangled_reference_fidelity(
        "steane_7", noise_profile=amp_prof, shots=64, seed=136
    )
    assert 0.0 < amp_fid.logical_fidelity <= 1.0


@pytest.mark.parametrize("code_key", ["repetition_3", "five_qubit", "steane_7", "shor_9"])
@pytest.mark.parametrize("initial_state", ["0", "1", "+", "-"])
def test_simulator_noiseless_all_codes_and_states(
    code_key: str,
    initial_state: str,
) -> None:
    """Run noiseless end-to-end simulation across all 4 codes and 4 basis states."""
    result = simulate_qec_code(
        code_key=code_key,
        initial_state=initial_state,
        noise_profile=None,
        shots=128,
        seed=42,
        validate_with_stim=True,
        stim_shots=256,
    )
    assert isinstance(result, SimulationRunResult)
    assert result.logical_error_result.logical_error_rate == 0.0
    assert result.stim_logical_error_rate == 0.0


@pytest.mark.parametrize("code_key", ["repetition_3", "five_qubit", "steane_7", "shor_9"])
def test_simulator_realistic_noise_sweep_and_reproducibility(code_key: str) -> None:
    """Verify noisy Aer execution across INITIAL_NOISE_PROBABILITIES and seed repeatability."""
    low_p, high_p = INITIAL_NOISE_PROBABILITIES[0], INITIAL_NOISE_PROBABILITIES[-1]

    low_profile = NoiseProfile(
        name="realistic_depolarizing",
        physical_error_rate=low_p,
        single_qubit_error=low_p,
        two_qubit_error=low_p,
        measurement_error=low_p,
    )
    high_profile = NoiseProfile(
        name="realistic_depolarizing",
        physical_error_rate=high_p,
        single_qubit_error=high_p,
        two_qubit_error=high_p,
        measurement_error=high_p,
    )

    res_low_1 = simulate_qec_code(
        code_key=code_key,
        initial_state="0",
        noise_profile=low_profile,
        shots=512,
        seed=42,
    )
    res_low_2 = simulate_qec_code(
        code_key=code_key,
        initial_state="0",
        noise_profile=low_profile,
        shots=512,
        seed=42,
    )
    res_high = simulate_qec_code(
        code_key=code_key,
        initial_state="0",
        noise_profile=high_profile,
        shots=512,
        seed=42,
    )

    # Identical seeds produce identical Monte Carlo outcomes
    assert res_low_1.raw_counts == res_low_2.raw_counts
    # Higher physical noise increases logical error rate
    assert (
        res_high.logical_error_result.logical_error_rate
        > res_low_1.logical_error_result.logical_error_rate
    )
