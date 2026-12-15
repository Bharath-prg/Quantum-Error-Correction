"""Unit and cross-validation tests for simulation/stim_simulator.py."""

import pytest

from simulation.stim_simulator import (
    COMPATIBLE_STIM_NOISE_CHANNELS,
    StimAerComparisonResult,
    StimSimulationResult,
    build_compatible_stim_circuit,
    compare_stim_and_aer,
    generate_detector_error_model,
    run_stim_simulation,
    run_stim_validation_suite,
)


def test_stim_rejects_incompatible_noise_channels() -> None:
    """Ensure Stim rejects non-Clifford/non-Pauli noise channels explicitly."""
    assert COMPATIBLE_STIM_NOISE_CHANNELS == ("bit_flip", "phase_flip", "depolarizing")
    for bad_channel in ("amplitude_damping", "phase_damping", "thermal_relaxation", "readout"):
        with pytest.raises(ValueError):
            build_compatible_stim_circuit(
                code_key="steane_7",
                physical_error_rate=0.01,
                noise_channel=bad_channel,
            )


@pytest.mark.parametrize("code_key", ["repetition_3", "five_qubit", "steane_7", "shor_9"])
@pytest.mark.parametrize("noise_channel", ["bit_flip", "phase_flip", "depolarizing"])
def test_stim_circuit_dem_and_sampling_all_codes(
    code_key: str,
    noise_channel: str,
) -> None:
    """Verify Stim circuit generation, valid DEMs, and sampling for all 4 codes."""
    res = run_stim_simulation(
        code_key=code_key,
        physical_error_rate=0.01,
        initial_state="0",
        noise_channel=noise_channel,
        shots=2000,
        seed=42,
    )
    assert isinstance(res, StimSimulationResult)
    assert res.num_detectors > 0
    assert res.num_observables == 1
    assert res.dem_error_mechanisms is not None and res.dem_error_mechanisms > 0
    assert 0.0 <= res.logical_error_rate <= 1.0

    # Direct DEM inspection check
    circ = build_compatible_stim_circuit(
        code_key=code_key,
        physical_error_rate=0.01,
        noise_channel=noise_channel,
    )
    dem = generate_detector_error_model(circ)
    assert dem is not None
    assert dem.num_detectors == res.num_detectors


@pytest.mark.parametrize("code_key", ["repetition_3", "five_qubit", "steane_7", "shor_9"])
def test_stim_and_aer_agree_on_equivalent_stabilizer_circuits(code_key: str) -> None:
    """Verify Stim and Qiskit Aer agree within 3-sigma on equivalent circuits."""
    comp = compare_stim_and_aer(
        code_key=code_key,
        physical_error_rate=0.02,
        initial_state="0",
        noise_channel="depolarizing",
        stim_shots=15000,
        aer_shots=4096,
        seed=42,
    )
    assert isinstance(comp, StimAerComparisonResult)
    assert comp.within_3sigma is True


def test_stim_validation_suite_saves_separate_csv(tmp_path) -> None:
    """Verify Stim validation suite saves results separately from Aer benchmark CSV."""
    stim_csv = tmp_path / "stim_validation_results.csv"
    df = run_stim_validation_suite(
        probabilities=(0.005, 0.02),
        noise_channel="depolarizing",
        stim_shots=1000,
        aer_shots=512,
        base_seed=42,
        output_csv=stim_csv,
    )
    assert stim_csv.exists()
    # 5 code variants x 2 probabilities = 10 rows
    assert len(df) == 10
    assert set(df["code_variant"]) == {
        "repetition_3_bit_flip",
        "repetition_3_phase_flip",
        "five_qubit",
        "steane_7",
        "shor_9",
    }
    assert df["within_3sigma"].all()
