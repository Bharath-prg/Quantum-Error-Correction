"""
Simulation package for noisy QEC circuit execution.

Modules:
    noise_model: Construction of realistic Qiskit Aer noise models and Stim
        circuit noise annotations (depolarizing, readout, thermal relaxation).
    simulator: Unified runner executing circuits on Qiskit AerSimulator and
        cross-validating stabilizer behavior in Stim.
    logical_error: Computation of logical error rates, confidence intervals,
        and pseudo-threshold metrics from measurement shot counts.
"""

from simulation.logical_error import (
    EntangledFidelityResult,
    LogicalErrorResult,
    compute_entangled_reference_fidelity,
    compute_logical_error_rate,
    wilson_confidence_interval,
)
from simulation.noise_model import (
    INITIAL_NOISE_PROBABILITIES,
    NoiseProfile,
    SUPPORTED_NOISE_MODELS,
    build_aer_noise_model,
)
from simulation.simulator import (
    SimulationRunResult,
    load_code,
    run_aer_simulation,
    run_stim_validation,
    simulate_qec_code,
)
from simulation.stim_simulator import (
    COMPATIBLE_STIM_NOISE_CHANNELS,
    StimAerComparisonResult,
    StimSimulationResult,
    build_compatible_stim_circuit,
    compare_stim_and_aer,
    generate_detector_error_model,
    run_stim_simulation,
    run_stim_validation_suite,
    save_stim_results_csv,
)

__all__ = [
    "INITIAL_NOISE_PROBABILITIES",
    "SUPPORTED_NOISE_MODELS",
    "NoiseProfile",
    "build_aer_noise_model",
    "SimulationRunResult",
    "load_code",
    "run_aer_simulation",
    "run_stim_validation",
    "simulate_qec_code",
    "EntangledFidelityResult",
    "LogicalErrorResult",
    "compute_entangled_reference_fidelity",
    "compute_logical_error_rate",
    "wilson_confidence_interval",
    "COMPATIBLE_STIM_NOISE_CHANNELS",
    "StimAerComparisonResult",
    "StimSimulationResult",
    "build_compatible_stim_circuit",
    "compare_stim_and_aer",
    "generate_detector_error_model",
    "run_stim_simulation",
    "run_stim_validation_suite",
    "save_stim_results_csv",
]
