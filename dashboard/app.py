"""
Interactive Streamlit results dashboard for Quantum Error Correction benchmarking.

Launch from `Quantum_Error_Correction/`:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# Ensure project root is on sys.path when invoked via `streamlit run dashboard/app.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.comparison import build_comparison_dataframe
from analysis.report_generator import build_markdown_report_text
from analysis.visualization import (
    plot_bit_flip_vs_phase_flip,
    plot_circuit_depth_comparison,
    plot_depolarizing_comparison,
    plot_execution_time_comparison,
    plot_four_code_comparison,
    plot_logical_fidelity_comparison,
    plot_logical_vs_physical_error,
    plot_physical_qubit_overhead,
)
from config import DEFAULT_CONFIG
from simulation.logical_error import compute_entangled_reference_fidelity
from simulation.noise_model import NoiseProfile, SUPPORTED_NOISE_MODELS
from simulation.simulator import load_code, simulate_qec_code
from simulation.stim_simulator import (
    COMPATIBLE_STIM_NOISE_CHANNELS,
    DEFAULT_STIM_RESULTS_NAME,
    run_stim_simulation,
)


def _build_profile_from_sidebar(
    noise_choice: str,
    noise_prob: float,
) -> Optional[NoiseProfile]:
    if noise_choice == "noiseless":
        return None
    if noise_choice == "readout":
        return NoiseProfile(
            name="readout",
            physical_error_rate=noise_prob,
            single_qubit_error=0.0,
            two_qubit_error=0.0,
            measurement_error=noise_prob,
        )
    if noise_choice in ("realistic_depolarizing", "realistic"):
        return NoiseProfile(
            name=noise_choice,
            physical_error_rate=noise_prob,
            single_qubit_error=noise_prob,
            two_qubit_error=noise_prob,
            measurement_error=noise_prob,
            t1_us=DEFAULT_CONFIG.noise.t1_us,
            t2_us=DEFAULT_CONFIG.noise.t2_us,
        )
    return NoiseProfile(
        name=noise_choice,
        physical_error_rate=noise_prob,
        single_qubit_error=noise_prob,
        two_qubit_error=noise_prob,
        measurement_error=0.0,
        t1_us=DEFAULT_CONFIG.noise.t1_us,
        t2_us=DEFAULT_CONFIG.noise.t2_us,
    )


def _render_live_run_results(last_run: dict, code_obj: object) -> None:
    """Display measured metrics, decoded counts, syndromes, and Stim check."""
    sim_res = last_run["sim"]
    fid_res = last_run["fid"]
    stim_res = last_run["stim"]
    ler_obj = sim_res.logical_error_result
    expected_bit = code_obj.expected_logical_bit(sim_res.initial_state)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Logical Error Rate (LER)", f"{ler_obj.logical_error_rate:.5f}")
    m2.metric("Logical Error (%)", f"{ler_obj.logical_error_percentage:.3f}%")
    m3.metric("Logical Fidelity (|Phi+>)", f"{fid_res.logical_fidelity:.5f}")
    m4.metric("State Infidelity (1 - F)", f"{fid_res.state_infidelity:.5f}")

    m5, m6, m7, m8 = st.columns(4)
    m5.metric("Expected / Correct Shots", f"|{expected_bit}> : {sim_res.decoded_counts.get(expected_bit, 0)}")
    m6.metric("Incorrect Shots", f"{ler_obj.logical_errors} / {ler_obj.shots}")
    m7.metric("Binomial Std Error", f"{ler_obj.std_error:.5f}")
    m8.metric("95% Wilson CI", f"[{ler_obj.ci_lower:.5f}, {ler_obj.ci_upper:.5f}]")

    if stim_res is not None:
        s1, s2, s3 = st.columns(3)
        s1.metric("Stim Stabilizer LER", f"{stim_res.logical_error_rate:.5f}")
        s2.metric("Stim Shots", stim_res.shots)
        s3.metric("DEM Error Mechanisms", stim_res.dem_error_mechanisms or 0)

    col_syn, col_dec = st.columns([2, 1])
    syn_df = (
        pd.DataFrame(
            [
                {"Syndrome": k or "N/A", "Counts": v}
                for k, v in sim_res.syndrome_counts.items()
            ]
        )
        .sort_values("Counts", ascending=False)
        .reset_index(drop=True)
    )
    with col_syn:
        st.subheader("Measured Syndrome Distribution")
        st.bar_chart(syn_df.head(16).set_index("Syndrome")["Counts"])
    with col_dec:
        st.subheader("Top Syndrome Counts")
        st.dataframe(syn_df.head(16), hide_index=True)

    dec_df = pd.DataFrame(
        [
            {"Decoded Outcome": f"|{bit}>", "Shots": cnt}
            for bit, cnt in sim_res.decoded_counts.items()
        ]
    )
    st.subheader("Decoded Logical Outcomes")
    st.dataframe(dec_df, hide_index=True)


def _render_benchmark_charts(df: pd.DataFrame) -> None:
    """Render all data-driven performance comparison charts from real CSV/run data."""
    if df.empty:
        st.info(
            "No benchmark CSV data found. Run `python main.py` or click "
            "**Run Simulation** in the sidebar."
        )
        return

    chart_specs = [
        ("Logical Error Rate vs. Physical Noise", lambda d: plot_logical_vs_physical_error(d)),
        ("Four-Code Comparison by Noise Channel", lambda d: plot_four_code_comparison(d)),
        ("Bit-Flip vs. Phase-Flip Comparison", lambda d: plot_bit_flip_vs_phase_flip(d)),
        ("Depolarizing Noise Comparison", lambda d: plot_depolarizing_comparison(d)),
        ("Logical Fidelity Comparison", lambda d: plot_logical_fidelity_comparison(d)),
        ("Physical Qubit Overhead", lambda d: plot_physical_qubit_overhead(d)),
        ("Circuit Depth Comparison", lambda d: plot_circuit_depth_comparison(d)),
        ("Execution Time Comparison", lambda d: plot_execution_time_comparison(d)),
    ]

    cols = st.columns(2)
    plotted = 0
    for title, plotter in chart_specs:
        try:
            fig = plotter(df)
            with cols[plotted % 2]:
                st.subheader(title)
                st.pyplot(fig)
            plt.close(fig)
            plotted += 1
        except ValueError:
            continue


def main() -> None:
    """Render the results-focused QEC Streamlit dashboard."""
    st.set_page_config(
        page_title=DEFAULT_CONFIG.dashboard.page_title,
        layout=DEFAULT_CONFIG.dashboard.layout,
    )

    if "experiment_history" not in st.session_state:
        st.session_state["experiment_history"] = []
    if "last_run" not in st.session_state:
        st.session_state["last_run"] = None

    # ------------------------------------------------------------------
    # Sidebar Controls (Simulation Inputs)
    # ------------------------------------------------------------------
    st.sidebar.header("Simulation Controls")
    code_options = list(DEFAULT_CONFIG.codes.keys())
    selected_code = st.sidebar.selectbox(
        "Quantum Error-Correcting Code",
        options=code_options,
        index=code_options.index("steane_7"),
        format_func=lambda k: DEFAULT_CONFIG.codes[k].name,
    )
    repetition_mode = "bit_flip"
    if selected_code == "repetition_3":
        repetition_mode = st.sidebar.radio(
            "3-Qubit Repetition Mode",
            options=["bit_flip", "phase_flip"],
            index=0,
        )

    noise_options = ["noiseless"] + list(SUPPORTED_NOISE_MODELS)
    selected_noise = st.sidebar.selectbox(
        "Noise Model",
        options=noise_options,
        index=noise_options.index("depolarizing"),
    )
    noise_probability = st.sidebar.slider(
        "Physical Noise Probability (p)",
        min_value=0.001,
        max_value=0.10,
        value=0.01,
        step=0.001,
        format="%.3f",
        disabled=(selected_noise == "noiseless"),
    )
    input_state = st.sidebar.selectbox(
        "Logical Input State",
        options=["0", "1", "+", "-"],
        index=0,
    )
    shots = int(
        st.sidebar.number_input(
            "Simulation Shots",
            min_value=128,
            max_value=20000,
            value=DEFAULT_CONFIG.dashboard.default_shots,
            step=256,
        )
    )
    seed = int(
        st.sidebar.number_input(
            "Random Seed",
            min_value=0,
            max_value=999999,
            value=DEFAULT_CONFIG.simulation.seed,
            step=1,
        )
    )
    run_clicked = st.sidebar.button("Run Simulation", type="primary")

    # ------------------------------------------------------------------
    # Execute Live Simulation When Requested
    # ------------------------------------------------------------------
    code_obj = load_code(selected_code, repetition_mode=repetition_mode)
    noise_profile = _build_profile_from_sidebar(selected_noise, float(noise_probability))

    if run_clicked:
        try:
            with st.spinner("Executing Qiskit Aer & Stim simulations..."):
                sim_res = simulate_qec_code(
                    code_key=selected_code,
                    initial_state=input_state,
                    noise_profile=noise_profile,
                    shots=shots,
                    seed=seed,
                    repetition_mode=repetition_mode,
                    include_correction=True,
                )
                fid_res = compute_entangled_reference_fidelity(
                    code_key=selected_code,
                    noise_profile=noise_profile,
                    shots=min(shots, 128),
                    seed=seed,
                    repetition_mode=repetition_mode,
                    include_correction=True,
                )
                stim_res = None
                if (
                    noise_profile is not None
                    and noise_profile.name in COMPATIBLE_STIM_NOISE_CHANNELS
                ):
                    stim_res = run_stim_simulation(
                        code_key=selected_code,
                        physical_error_rate=noise_profile.physical_error_rate,
                        initial_state=input_state,
                        noise_channel=noise_profile.name,
                        shots=min(max(shots, 2048), 10000),
                        seed=seed,
                        repetition_mode=repetition_mode,
                    )

                st.session_state["last_run"] = {
                    "sim": sim_res,
                    "fid": fid_res,
                    "stim": stim_res,
                    "noise_name": selected_noise,
                    "repetition_mode": repetition_mode,
                }
                ler_obj = sim_res.logical_error_result
                st.session_state["experiment_history"].append(
                    {
                        "code_key": selected_code,
                        "code_variant": (
                            f"repetition_3_{repetition_mode}"
                            if selected_code == "repetition_3"
                            else selected_code
                        ),
                        "noise_type": selected_noise,
                        "physical_error_rate": ler_obj.physical_error_rate,
                        "input_state": input_state,
                        "shots": ler_obj.shots,
                        "logical_errors": ler_obj.logical_errors,
                        "logical_error_rate": ler_obj.logical_error_rate,
                        "logical_error_percentage": ler_obj.logical_error_percentage,
                        "std_error": ler_obj.std_error,
                        "ci_lower": ler_obj.ci_lower,
                        "ci_upper": ler_obj.ci_upper,
                        "logical_fidelity": fid_res.logical_fidelity,
                        "state_infidelity": fid_res.state_infidelity,
                        "stim_ler": stim_res.logical_error_rate if stim_res is not None else None,
                        "seed": seed,
                    }
                )
        except Exception as exc:
            st.error(f"Simulation failed: {exc}")

    # ------------------------------------------------------------------
    # Main Dashboard Layout (Results & Visuals Only)
    # ------------------------------------------------------------------
    st.title("QEC Benchmark Results Dashboard")

    csv_path = DEFAULT_CONFIG.results_dir / DEFAULT_CONFIG.analysis.results_csv_name
    stim_csv_path = DEFAULT_CONFIG.results_dir / DEFAULT_STIM_RESULTS_NAME
    saved_df = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
    stim_df = pd.read_csv(stim_csv_path) if stim_csv_path.exists() else pd.DataFrame()
    history_df = pd.DataFrame(st.session_state["experiment_history"])

    tab_live, tab_bench, tab_stim, tab_circuit = st.tabs(
        [
            "Live Simulation",
            "Benchmark Charts & Data",
            "Stim vs. Aer Validation",
            "Circuit & Export",
        ]
    )

    with tab_live:
        last_run = st.session_state.get("last_run")
        if last_run is None:
            st.info(
                "Configure parameters in the sidebar and click **Run Simulation** "
                "to view live LER, syndrome counts, fidelity, and Stim validation."
            )
        else:
            _render_live_run_results(last_run, code_obj)

        if not history_df.empty:
            st.subheader("Session Run History")
            st.dataframe(history_df, hide_index=True)

    with tab_bench:
        chart_df = saved_df if not saved_df.empty else history_df
        if not saved_df.empty:
            noise_choices = sorted(saved_df["noise_type"].unique().tolist())
            selected_filter = st.multiselect(
                "Filter Benchmark Noise Channels",
                options=noise_choices,
                default=noise_choices,
            )
            filtered_df = saved_df[saved_df["noise_type"].isin(selected_filter)]
        else:
            filtered_df = chart_df

        _render_benchmark_charts(filtered_df)

        if not filtered_df.empty:
            st.subheader("Experimental Dataset")
            st.dataframe(filtered_df, hide_index=True)

    with tab_stim:
        if stim_df.empty:
            st.info("No saved Stim validation CSV found at `results/stim_validation_results.csv`.")
        else:
            s1, s2, s3 = st.columns(3)
            s1.metric("Validated Runs", len(stim_df))
            s2.metric("Within 3-Sigma", f"{int(stim_df['within_3sigma'].sum())} / {len(stim_df)}")
            s3.metric("Max |Stim - Aer|", f"{stim_df['abs_difference'].max():.5f}")
            st.dataframe(stim_df, hide_index=True)

    with tab_circuit:
        try:
            qc = code_obj.build_qiskit_circuit(initial_state=input_state, include_correction=True)
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Qubits", qc.num_qubits)
            c2.metric("Circuit Depth", qc.depth())
            c3.metric("Gate Operations", qc.size())

            if noise_profile is None:
                st.caption("Noise Configuration: Noiseless (ideal)")
            else:
                st.json(
                    {
                        "noise_model": noise_profile.name,
                        "physical_error_rate": noise_profile.physical_error_rate,
                        "single_qubit_error": noise_profile.single_qubit_error,
                        "two_qubit_error": noise_profile.two_qubit_error,
                        "measurement_error": noise_profile.measurement_error,
                    }
                )

            fig_circ = code_obj.visualize_circuit(qc, output="mpl")
            st.pyplot(fig_circ)
            plt.close(fig_circ)
            with st.expander("ASCII Circuit Diagram", expanded=False):
                st.code(code_obj.visualize_circuit(qc, output="text"), language="text")
        except Exception as exc:
            st.error(f"Circuit rendering error: {exc}")

        st.subheader("Export Results")
        export_df = history_df if not history_df.empty else saved_df
        if export_df.empty:
            empty_df = build_comparison_dataframe([])
            csv_bytes = empty_df.to_csv(index=False).encode("utf-8")
            report_text = build_markdown_report_text(empty_df)
        else:
            csv_bytes = export_df.to_csv(index=False).encode("utf-8")
            report_text = build_markdown_report_text(export_df)

        dl1, dl2 = st.columns(2)
        dl1.download_button(
            label="Download Results CSV",
            data=csv_bytes,
            file_name=DEFAULT_CONFIG.analysis.results_csv_name,
            mime="text/csv",
        )
        dl2.download_button(
            label="Download Markdown Report",
            data=report_text.encode("utf-8"),
            file_name=DEFAULT_CONFIG.analysis.summary_report_name,
            mime="text/markdown",
        )


if __name__ == "__main__":
    main()
