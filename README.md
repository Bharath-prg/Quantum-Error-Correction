# Small Quantum Error-Correcting Codes in Qiskit Aer: Logical Error Rates of the 3-qubit, 5-qubit, Steane and Shor Codes under Realistic Noise

---

## 1. Introduction

Quantum computers store information in quantum bits (qubits) that can exist in arbitrary superpositions and entangled states. Unlike classical bits, qubits are fragile and lose coherence rapidly through unwanted interactions with their environment (decoherence), imperfect quantum gates, and noisy readout operations. Quantum Error Correction (QEC) protects logical quantum information by encoding a single logical qubit into multiple entangled physical qubits and using ancilla qubits to detect and correct errors without collapsing the encoded superposition.

This project implements, simulates, and compares four foundational small distance-3 QEC codes—the **3-qubit repetition code**, the **5-qubit perfect code (`[[5,1,3]]`)**, the **7-qubit Steane CSS code (`[[7,1,3]]`)**, and the **9-qubit Shor concatenated code (`[[9,1,3]]`)**—using **Qiskit `2.6.3`**, **Qiskit Aer `0.18.4`**, and **Stim `1.16.0`**, together with a **Pandas/Matplotlib** analysis pipeline and an interactive **Streamlit `1.68.0`** dashboard.

---

## 2. Problem Statement

Before larger fault-tolerant architectures (such as surface codes) can be scaled, it is important to understand how small stabilizer codes behave under both idealized data-qubit noise and full circuit-level gate/measurement noise. Specifically, larger codes can correct more error types (such as arbitrary single-qubit $X$, $Y$, and $Z$ errors) at the cost of extra physical qubits, deeper encoding circuits, and more two-qubit gates—each of which introduces additional noise in non-fault-tolerant circuits.

This project addresses the need for a unified, reproducible Python testbed that:
1. Constructs true ancilla-based Qiskit circuits for all four codes without classical shortcuts or fabricated results.
2. Evaluates both discrete logical error rates and full quantum-state preservation fidelities under multiple realistic Qiskit Aer noise models.
3. Cross-validates compatible stabilizer circuits against Stim on mathematically equivalent Pauli channels.

---

## 3. Objectives

- Implement complete Qiskit `2.6.3` circuits (preparation, encoding, ancilla-based syndrome extraction, Qiskit `if_test` conditional recovery, and logical readout) for the 3-qubit, 5-qubit, Steane, and Shor codes.
- Verify deterministic correction of every single-qubit Pauli error ($X$, $Y$, $Z$ where supported) on arbitrary superpositions $|\psi\rangle = \alpha|0\rangle + \beta|1\rangle$.
- Implement independent Qiskit Aer `0.18.4` noise models (`bit_flip`, `phase_flip`, `depolarizing`, `amplitude_damping`, `phase_damping`, `thermal_relaxation`, and `readout`).
- Measure both **Logical Error Rate (LER)** with Wilson confidence intervals and **entangled-reference quantum fidelity** using a $|\Phi^+\rangle$ Bell pair.
- Cross-validate Stim `1.16.0` stabilizer circuits and Detector Error Models (DEMs) against equivalent Qiskit Aer circuits.
- Generate CSV datasets, eight Matplotlib PNG figures, a Markdown summary report, and an interactive Streamlit dashboard.

---

## 4. Quantum Error Correction Fundamentals

1. **Discretization of Errors**: Any arbitrary single-qubit error operator can be written as a linear combination of the identity $I$ and the Pauli matrices $\{X, Y, Z\}$, where $X$ is a bit-flip, $Z$ is a phase-flip, and $Y = iXZ$ is a combined bit-flip and phase-flip.
2. **Stabilizer Formalism (`[[n, k, d]]`)**: A stabilizer code encodes $k$ logical qubits into $n$ physical qubits with code distance $d$, defined as the $+1$ eigenspace of $n - k$ commuting Pauli stabilizer generators. An error $E$ that anticommutes with a generator flips that generator's ancilla measurement outcome from $0$ to $1$, forming a binary **syndrome**.
3. **Ancilla-Based Measurement**: Syndrome extraction entangles ancilla qubits with the data qubits and measures *only* the ancillas. This reveals what error occurred without measuring the data qubits or collapsing the logical superposition.
4. **Distance $d = 3$**: All four codes in this project have distance $d = 3$, meaning they can correct $t = \lfloor (d - 1)/2 \rfloor = 1$ arbitrary single-qubit error (for the 5-qubit, Steane, and Shor codes) or $1$ bit-flip/phase-flip error (for the 3-qubit repetition code).

---

## 5. Four Code Explanations

| Code | Notation | Data Qubits ($n$) | Ancillas | Stabilizer Generators | Error Correction Capability |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **3-Qubit Repetition** | `[[3,1,3]]` | 3 | 2 | Bit-flip: `ZZI`, `IZZ`<br>Phase-flip: `XXI`, `IXX` | Single $X$ error (bit-flip mode) or single $Z$ error (phase-flip mode), not both simultaneously |
| **5-Qubit Perfect** | `[[5,1,3]]` | 5 | 4 | `XZZXI`, `IXZZX`, `XIXZZ`, `ZXIXZ` | All 15 single-qubit Pauli errors ($5 X + 5 Y + 5 Z$), saturating the quantum Hamming bound |
| **7-Qubit Steane CSS** | `[[7,1,3]]` | 7 | 6 | X-type: `IIIXXXX`, `IXXIIXX`, `XIXIXIX`<br>Z-type: `IIIZZZZ`, `IZZIIZZ`, `ZIZIZIZ` | All 21 single-qubit Pauli errors ($7 X + 7 Y + 7 Z$) via decoupled X/Z Hamming `[7,4,3]` CSS syndromes |
| **9-Qubit Shor** | `[[9,1,3]]` | 9 | 8 | Z-type: 6 intra-block weight-2 (`ZZIIIIIII`, ...)<br>X-type: 2 inter-block weight-6 (`XXXXXXIII`, `IIIXXXXXX`) | All 27 single-qubit Pauli errors ($9 X + 9 Y + 9 Z$) via outer phase-flip and 3 inner bit-flip blocks |

---

## 6. System Architecture

The codebase is organized into modular packages separating code definitions, noise/simulation engines, statistical analysis, and interactive visualization:

```mermaid
flowchart TB
    User["User / CLI / Browser"] --> Main["main.py (CLI Pipeline)"]
    User --> Dash["dashboard/app.py (Streamlit UI)"]

    Main --> Comp["analysis/comparison.py"]
    Main --> StimSim["simulation/stim_simulator.py"]
    Main --> Viz["analysis/visualization.py"]
    Main --> Rep["analysis/report_generator.py"]

    Dash --> Sim["simulation/simulator.py"]
    Dash --> LER["simulation/logical_error.py"]
    Dash --> StimSim
    Dash --> Viz
    Dash --> Rep

    Comp --> Sim
    Comp --> LER
    Sim --> Codes["codes/ (repetition_3, five_qubit, steane_7, shor_9)"]
    Sim --> Noise["simulation/noise_model.py"]
    Sim --> LER
    StimSim --> Codes
    LER --> Codes
    LER --> Noise

    Comp --> Results["results/ (CSV, PNG Graphs, MD Report)"]
    StimSim --> Results
    Viz --> Results
    Rep --> Results
```

### Directory Overview
- [config.py](file:///e:/QC_Project/Quantum_Error_Correction/config.py): Centralized dataclasses (`CodeSpec`, `NoiseConfig`, `SimulationConfig`, `AnalysisConfig`, `DashboardConfig`) and paths.
- [codes/](file:///e:/QC_Project/Quantum_Error_Correction/codes/__init__.py): Complete circuit implementations for [repetition_3.py](file:///e:/QC_Project/Quantum_Error_Correction/codes/repetition_3.py), [five_qubit.py](file:///e:/QC_Project/Quantum_Error_Correction/codes/five_qubit.py), [steane_7.py](file:///e:/QC_Project/Quantum_Error_Correction/codes/steane_7.py), and [shor_9.py](file:///e:/QC_Project/Quantum_Error_Correction/codes/shor_9.py).
- [simulation/](file:///e:/QC_Project/Quantum_Error_Correction/simulation/__init__.py): Qiskit Aer noise models ([noise_model.py](file:///e:/QC_Project/Quantum_Error_Correction/simulation/noise_model.py)), Aer simulation engine ([simulator.py](file:///e:/QC_Project/Quantum_Error_Correction/simulation/simulator.py)), Stim validation ([stim_simulator.py](file:///e:/QC_Project/Quantum_Error_Correction/simulation/stim_simulator.py)), and error/fidelity metrics ([logical_error.py](file:///e:/QC_Project/Quantum_Error_Correction/simulation/logical_error.py)).
- [analysis/](file:///e:/QC_Project/Quantum_Error_Correction/analysis/__init__.py): Fair sweep runner & CSV I/O ([comparison.py](file:///e:/QC_Project/Quantum_Error_Correction/analysis/comparison.py)), 8 PNG plotters ([visualization.py](file:///e:/QC_Project/Quantum_Error_Correction/analysis/visualization.py)), and Markdown report builder ([report_generator.py](file:///e:/QC_Project/Quantum_Error_Correction/analysis/report_generator.py)).
- [dashboard/app.py](file:///e:/QC_Project/Quantum_Error_Correction/dashboard/app.py): Academic Streamlit interactive dashboard.
- [tests/](file:///e:/QC_Project/Quantum_Error_Correction/tests): Automated `pytest` suite (`207` tests across all codes, noise channels, metrics, comparison sweeps, Stim validation, and Streamlit `AppTest`).

---

## 7. Implementation Details

- **Qiskit `2.6.3` Dynamic Circuits**: Because `QuantumCircuit.c_if` was removed in Qiskit 2.x, every syndrome-conditioned recovery gate uses Qiskit 2.x `with qc.if_test((syndrome_register, value)):` directly inside the circuit before final readout.
- **Arbitrary Superposition Preparation**: Arbitrary input states $|\psi\rangle = \alpha|0\rangle + \beta|1\rangle$ are mapped via exact Bloch-sphere rotations $R_z(\phi) R_y(\theta)|0\rangle$ on `data[0]` without non-unitary reset decompositions.
- **Parity-Based Logical Readout (No Majority Voting for Multi-Qubit Codes)**:
  - Repetition code (`bit_flip` / `phase_flip` on $|0\rangle_L, |1\rangle_L$) uses majority vote; $|+\rangle_L, |-\rangle_L$ uses 3-qubit parity.
  - 5-qubit (`Z_L = Z^5`, `X_L = X^5`), Steane (`Z_L = Z^7`, `X_L = X^7`), and Shor (`Z_L = X^9`, `X_L = Z^9`) decode logical eigenvalues via exact multi-qubit Pauli parity.
- **No-Duplication Basis-Gate Noise Attachment**: `build_aer_noise_model` uses disjoint single-qubit (`id, x, y, z, h, s, sdg, sx, rx, ry, rz`) and two-qubit (`cx, cz`) gate lists with `optimization_level=0` transpilation so each gate receives its error channel once.

---

## 8. Noise Model Equations

Let $\rho$ denote a single-qubit density matrix and $p \in [0, 1]$ the configured error probability:

1. **Bit-Flip Channel**:
   $$\mathcal{E}_{\text{bit}}(\rho) = (1 - p)\rho + p\, X\rho X$$
2. **Phase-Flip Channel**:
   $$\mathcal{E}_{\text{phase}}(\rho) = (1 - p)\rho + p\, Z\rho Z$$
3. **Depolarizing Channel (Qiskit Aer convention)**:
   $$\mathcal{E}_{\text{dep}}(\rho) = (1 - p)\rho + p \frac{I}{2} = \left(1 - \frac{3p}{4}\right)\rho + \frac{p}{4}(X\rho X + Y\rho Y + Z\rho Z)$$
   *(Note: Stim's `DEPOLARIZE1(p)` assigns $p/3$ to each of $X, Y, Z$; `simulation/stim_simulator.py` explicitly aligns Qiskit Aer to $p/3$ per Pauli during equivalent cross-validation.)*
4. **Amplitude Damping ($K_0, K_1$ Kraus operators)**:
   $$K_0 = \begin{pmatrix} 1 & 0 \\ 0 & \sqrt{1 - p} \end{pmatrix}, \quad K_1 = \begin{pmatrix} 0 & \sqrt{p} \\ 0 & 0 \end{pmatrix}, \quad \mathcal{E}_{\text{amp}}(\rho) = K_0 \rho K_0^\dagger + K_1 \rho K_1^\dagger$$
5. **Phase Damping**:
   $$K_0 = \begin{pmatrix} 1 & 0 \\ 0 & \sqrt{1 - p} \end{pmatrix}, \quad K_1 = \begin{pmatrix} 0 & 0 \\ 0 & \sqrt{p} \end{pmatrix}$$
6. **Thermal Relaxation ($T_1, T_2$, gate time $t$)**: Enforces $T_2 \le 2T_1$ with amplitude damping $\gamma_1 = 1 - e^{-t/T_1}$ and dephasing $\gamma_2 = 1 - e^{-t/T_2}$.
7. **Measurement Readout Error**: Symmetric classical confusion matrix $P(\text{readout } b' \mid b) = 1 - p_m$ for $b' = b$, and $p_m$ for $b' \ne b$.

---

## 9. Experimental Methodology

```mermaid
flowchart LR
    A["Select Code & Variant"] --> B["Prepare Input State |0>, |1>, |+>, |-> or |Phi+>"]
    B --> C["Encode Logical Qubit into n Data Qubits"]
    C --> D["Transpile to Basis Gates & Attach Aer NoiseModel"]
    D --> E["Extract Syndrome onto Ancillas (No Data Measurement)"]
    E --> F["Decode Syndrome & Apply Conditional Recovery (if_test)"]
    F --> G["Measure Logical Parity / Save |Phi+> Density Matrix"]
    G --> H["Compute LER, Wilson CI, Fidelity, Depth, Time"]
    H --> I["Save CSV, 8 PNG Graphs, & Markdown Report"]
```

- **Qiskit Aer Full Circuit-Level Sweep** (`results/qec_benchmark_results.csv`):
  - **Code variants (5)**: `repetition_3_bit_flip`, `repetition_3_phase_flip`, `five_qubit`, `steane_7`, `shor_9`.
  - **Noise models (5)**: `bit_flip`, `phase_flip`, `depolarizing`, `amplitude_damping`, `readout`.
  - **Noise probabilities (5)**: $p \in \{0.001, 0.005, 0.01, 0.02, 0.05\}$ (`125` total runs, executed with `1,024` shots per Aer run, `64` shots for entangled $|\Phi^+\rangle$ fidelity, deterministic seeds `42..166`, and `input_state = "0"`). *(Default `DEFAULT_COMPARISON_SHOTS` in `analysis/comparison.py` is `10,000` for high-precision runs.)*
- **Stim vs. Aer Phenomenological Validation** (`results/stim_validation_results.csv`):
  - Compares Stim (`10,000` shots) and Qiskit Aer (`1,024` shots) across all 5 code variants under equivalent data-qubit depolarizing noise at $p \in \{0.001, 0.005, 0.01, 0.02, 0.05\}$ (`25` paired runs).

---

## 10. Logical Error Rate Formula

1. **Logical Error Rate (LER)**:
   $$\text{LER} = \frac{N_{\text{incorrect}}}{N_{\text{shots}}}, \qquad \text{LER (\%)} = 100 \times \text{LER}$$
   where $N_{\text{incorrect}}$ counts only shots whose *decoded* logical outcome disagrees with the prepared logical state after syndrome correction.
2. **Binomial Standard Error & 95% Wilson Score Confidence Interval**:
   $$\text{SE} = \sqrt{\frac{\text{LER}(1 - \text{LER})}{N_{\text{shots}}}}, \qquad \text{CI}_{\text{Wilson}} = \frac{\hat{p} + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$
3. **Entangled-Reference Logical Fidelity vs. Infidelity**:
   Preparing $|\Phi^+\rangle = \frac{|00\rangle + |11\rangle}{\sqrt{2}}$ between an untouched reference qubit and the encoded logical qubit, recovering, and decoding yields:
   $$F = F\!\left(\rho_{\text{recovered}}, |\Phi^+\rangle\langle\Phi^+|\right), \qquad \text{Infidelity} = 1 - F$$
   Discrete LER in a single basis (e.g., $Z_L$) cannot see pure phase errors on $|0\rangle_L$, whereas $1 - F$ captures both bit-flip and phase-flip decoherence.

---

## 11. Experimental Results

### A. Circuit-Level Qiskit Aer Depolarizing LER (`results/qec_benchmark_results.csv`, 1,024 shots/point)

| Code Variant | Data Qubits | Total Qubits | Transpiled Depth | Gate Count | LER ($p=0.001$) | LER ($p=0.005$) | LER ($p=0.010$) | LER ($p=0.020$) | LER ($p=0.050$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `repetition_3_bit_flip` | 3 | 5 | 11 | 14 | 0.00293 | 0.00684 | 0.01172 | 0.02148 | 0.06543 |
| `repetition_3_phase_flip` | 3 | 5 | 14 | 24 | 0.00000 | 0.01172 | 0.01465 | 0.03223 | 0.08496 |
| `steane_7` | 7 | 13 | 28 | 73 | 0.01367 | 0.04395 | 0.09082 | 0.17188 | 0.31250 |
| `shor_9` | 9 | 17 | 24 | 77 | 0.01758 | 0.07129 | 0.10352 | 0.21094 | 0.37402 |
| `five_qubit` | 5 | 9 | 42 | 81 | 0.02051 | 0.08008 | 0.16016 | 0.24023 | 0.44922 |

### B. Entangled-Reference Fidelity & Basis Sensitivity ($p=0.001 \to 0.050$)

| Code Variant | Noise Type | LER ($p=0.001$) | LER ($p=0.050$) | Fidelity $F$ ($p=0.001$) | Fidelity $F$ ($p=0.050$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `repetition_3_bit_flip` | `bit_flip` | 0.00000 | 0.10547 | 1.00000 | 0.78125 |
| `repetition_3_bit_flip` | `phase_flip` | 0.00000 | 0.00000 | 1.00000 | 0.73438 |
| `repetition_3_phase_flip` | `phase_flip` | 0.00195 | 0.08203 | 0.98438 | 0.50000 |
| `steane_7` | `phase_flip` | 0.00000 | 0.00000 | 0.96875 | 0.23438 |
| `steane_7` | `amplitude_damping` | 0.01074 | 0.35645 | 0.97653 | 0.44840 |
| `shor_9` | `amplitude_damping` | 0.01660 | 0.33496 | 0.98696 | 0.46874 |
| `five_qubit` | `amplitude_damping` | 0.01465 | 0.41016 | 0.95312 | 0.36284 |

### C. Stim vs. Qiskit Aer Equivalent Phenomenological Validation (`results/stim_validation_results.csv`, Stim 10,000 shots vs. Aer 1,024 shots)

| Code Variant | $p=0.010$ Stim LER | $p=0.010$ Aer LER | $p=0.050$ Stim LER | $p=0.050$ Aer LER | All 5 $p$ Within $3\sigma$? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `repetition_3_bit_flip` | 0.0002 | 0.00000 | 0.0027 | 0.00195 | Yes (`5/5`) |
| `repetition_3_phase_flip` | 0.0002 | 0.00000 | 0.0032 | 0.00195 | Yes (`5/5`) |
| `five_qubit` | 0.0005 | 0.00098 | 0.0137 | 0.01074 | Yes (`5/5`) |
| `steane_7` | 0.0006 | 0.00195 | 0.0213 | 0.02441 | Yes (`5/5`) |
| `shor_9` | 0.0006 | 0.00000 | 0.0252 | 0.02637 | Yes (`5/5`) |

---

## 12. Graph Explanations

All eight PNG visualizations in [results/](file:///e:/QC_Project/Quantum_Error_Correction/results) are generated directly from `results/qec_benchmark_results.csv`:

1. **1_logical_error_vs_physical_noise.png**: Log-log plot of mean LER against physical probability $p$ with uncertainty bars and the $LER = p$ break-even reference line.
2. **2_four_code_performance_comparison.png**: Five-panel breakdown comparing all code variants separately under `bit_flip`, `phase_flip`, `depolarizing`, `amplitude_damping`, and `readout`.
3. **3_bit_flip_vs_phase_flip_comparison.png**: Side-by-side comparison isolating bit-flip and phase-flip behavior, showing basis-dependent protection differences.
4. **4_depolarizing_noise_comparison.png**: Log-log comparison under uniform circuit-level depolarizing noise.
5. **5_logical_fidelity_comparison.png**: Mean entangled-reference Bell fidelity $F$ across physical noise rates $p$.
6. **6_physical_qubit_overhead.png**: Grouped bar chart comparing data qubits ($n \in \{3,5,7,9\}$) and total circuit qubits including ancillas ($5, 9, 13, 17$).
7. **7_circuit_depth_comparison.png**: Bar chart comparing transpiled circuit depths (`11`, `14`, `24`, `28`, `42`).
8. **8_execution_time_comparison.png**: Bar chart comparing mean Qiskit Aer simulation runtimes with standard-deviation error bars.

---

## 13. Performance Comparison

1. **Phenomenological Data Noise vs. Circuit-Level Gate Noise**: When encoding and syndrome extraction are ideal (`stim_validation_results.csv`), every code achieves strong error suppression ($LER \ll p$): e.g., at $p = 0.010$, `five_qubit` reduces error $20\times$ in Stim (`0.0005`), and all 25 Stim-vs-Aer checks agree within $3\sigma$. However, under full circuit-level noise (`qec_benchmark_results.csv`) without fault-tolerant syndrome extraction, multi-qubit gate errors during encoding (`73–81` gates) propagate into weight-2+ data errors, raising circuit-level LER above the repetition codes.
2. **Depth vs. Qubit Count Tradeoff**: Although `five_qubit` uses fewer qubits ($n = 5$) than `steane_7` ($n = 7$) and `shor_9` ($n = 9$), its non-CSS Clifford encoder has the highest transpiled depth (`42`) and gate count (`81`), producing higher circuit-level depolarizing LER (`0.16016` at $p = 0.010$) than `steane_7` (`0.09082`, depth `28`, `73` gates) and `shor_9` (`0.10352`, depth `24`, `77` gates).
3. **Simulation Runtime Scaling**: Clifford/Pauli channels (`bit_flip`, `phase_flip`, `depolarizing`, `readout`) execute in `< 0.6s` per experiment, whereas non-Clifford `amplitude_damping` Kraus trajectories scale strongly with qubit count (`0.18s` on 9-qubit `five_qubit`, `1.72s` on 13-qubit `steane_7`, and `29.55s` on 17-qubit `shor_9` at 1,024 shots).

---

## 14. Limitations

- **Non-Fault-Tolerant Encoding and Syndrome Extraction**: Single bare ancilla qubits are used per stabilizer generator rather than Shor-style cat-state/flag-qubit fault-tolerant syndrome extraction, so a single CNOT fault during encoding or measurement can propagate into an uncorrectable weight-2 error.
- **Single-Round Syndrome Measurement**: Circuits execute one QEC cycle without repeated syndrome rounds or flag-based readout verification.
- **Circuit-Level $T_1/T_2$ & Amplitude Damping Cost**: Non-Clifford Kraus trajectory simulation in Qiskit Aer is computationally expensive on 17 qubits (`shor_9`), making 10,000-shot amplitude-damping sweeps slow on CPU.
- **Stim Scope**: Stim only simulates Clifford circuits with Pauli noise channels (`bit_flip`, `phase_flip`, `depolarizing`) and cannot simulate continuous amplitude damping or thermal relaxation.

---

## 15. Conclusion

All four distance-3 quantum error-correcting codes—3-qubit repetition, 5-qubit perfect, 7-qubit Steane CSS, and 9-qubit Shor—were implemented from scratch in Qiskit `2.6.3`, Qiskit Aer `0.18.4`, and Stim `1.16.0`. Deterministic verification confirmed $1.0$ quantum state fidelity recovery across all single-qubit Pauli errors (3+3 for repetition, 15 for 5-qubit, 21 for Steane, and 27 for Shor) on arbitrary superpositions. Benchmarking demonstrated clear error suppression under phenomenological data noise while revealing how non-fault-tolerant circuit depth and gate count govern real circuit-level performance—with the CSS Steane (`depth 28`) and Shor (`depth 24`) codes outperforming the higher-depth 5-qubit code (`depth 42`) under circuit-level depolarizing noise.

---

## 16. Future Enhancements

- Add **flag-qubit** or **cat-state (Shor-style)** fault-tolerant syndrome extraction to prevent single-gate hook errors from propagating to weight-2 data errors.
- Implement **multi-round repeated syndrome extraction** with measurement-error decoding across time.
- Add **transversal logical gate benchmarks** (e.g., logical Hadamard, S, and CNOT on the Steane `[[7,1,3]]` code).
- Extend the comparison suite to small **surface/rotated surface codes** (`[[17,1,3]]` or `d=3` rotated surface code) using PyMatching MWPM decoding in Stim.

---

## 17. Installation Instructions

Python **3.10–3.12** is recommended for compatibility with `qiskit`, `qiskit-aer`, `stim`, and `streamlit`.

1. **Navigate to the project directory**:
   ```bash
   cd Quantum_Error_Correction
   ```

2. **Create and activate a virtual environment**:
   - **Windows (PowerShell)**:
     ```powershell
     py -3.12 -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux**:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies**:
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## 18. Execution Instructions

Run all commands from inside `Quantum_Error_Correction/`:

- **Run the complete unit & integration test suite (`207` tests)**:
  ```bash
  python -m pytest -v
  ```

- **Inspect configuration without running simulations**:
  ```bash
  python main.py --info
  ```

- **Run the full experimental pipeline (Aer CSV, Stim CSV, 8 PNG plots, Markdown report)**:
  ```bash
  python main.py
  ```
  *(Or adjust shot count for faster exploratory runs: `python main.py --shots 1024`.)*

- **Launch the interactive Streamlit dashboard**:
  ```bash
  streamlit run dashboard/app.py
  ```
