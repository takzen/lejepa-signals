# Project Plan: LeJEPA-Signals

## 1. Objective

Build an experimental, from-scratch PyTorch lab exploring **LeJEPA** (*Provable and Scalable Self-Supervised Learning Without the Heuristics*, Balestriero & LeCun, arXiv:2511.08544) on **multi-channel 1D physical and industrial time-series**.

Core goals:
- Understand and implement **SIGReg** (Sketched Isotropic Gaussian Regularization) from first principles with zero black-box SSL frameworks.
- Test whether LeJEPA's theoretical guarantees hold up on messy, noisy, multi-channel engineering signals (high-frequency noise, distractor channels, non-stationary operating points, small batch sizes).
- Move beyond toy benchmarks by connecting the trained model to **real desk hardware (ATxmega256A3BU)** and an **industrial PLC workflow (Siemens TIA Portal)**.

---

## 2. Guiding Engineering Principles

- **Pure PyTorch first:** Every core algorithm (SIGReg, 1D patch encoder, masked/action predictor, anomaly scorer) is written cleanly from scratch in small, readable scripts.
- **Controlled experiments over demos:** Every architectural claim is backed by quantitative ablations (probe `R^2`, noise invariance, fault-detection AUROC, early-detection latency, VRAM & wall-clock time).
- **Consumer GPU budget:** Everything must train comfortably on an **NVIDIA RTX 4060 (8 GB VRAM)** using Python 3.13 + `uv`.
- **Pluggable Signal Adapter interface:** Offline datasets, live USB microcontrollers, and live PLC protocols all feed the same sliding-window tensor interface `(B, T, C_obs)` (+ optional actions `(B, T, C_act)`).

---

## 3. Phased Roadmap

### Phase 0: Pure-PyTorch SIGReg & Collapse Diagnostics
- **Deliverable:** `01_sigreg_from_scratch.py`
- **What we build:**
  - Exact implementation of **SIGReg**:
    1. Draw `M` random unit projection vectors on the hypersphere (Cramér-Wold slicing).
    2. Project batch embeddings `Z` of shape `(B, D)` onto `M` 1D slices `(B, M)`.
    3. Compute the **Epps-Pulley** univariate Gaussianity statistic using the empirical characteristic function (Fourier transform of the empirical 1D distribution evaluated at quadrature points `t`) against the target standard normal characteristic function `exp(-t^2 / 2)`.
- **Experiments & Checks:**
  - Verify gradients and loss values on synthetic distributions: isotropic Gaussian `N(0, I)` (~0), collapsed constant vectors, rank-deficient correlated Gaussians, uniform/bimodal/heavy-tailed distributions.
  - Benchmark speed, VRAM, and stability of **SIGReg (`O(N)`)** vs **VICReg (`O(D^2)`)** across embedding dimensions `D = 16, 64, 256, 1024` and small batches `B = 16, 32, 64, 256`.

---

### Phase 1: Masked Temporal LeJEPA on a Multi-Sensor Industrial Plant
- **Deliverable:** `02_temporal_lejepa.py`
- **Environment:** Synthetic coupled electro-mechanical + thermal plant simulator:
  - Multi-channel signals: rotor speed, motor phase current, vibration envelope (fundamental + harmonics), temperature, control command `u_t`, plus **16-64 distractor / colored-noise channels**.
  - Changing operating regimes (variable setpoints and external load profiles) so simple threshold alarms fail.
  - Fault test suite (never seen during training): bearing impulse wear, sudden mechanical drag, gradual sensor bias drift, intermittent wiring drop.
- **Model:**
  - Lightweight **1D Patch Encoder** (strided Conv1D tokenizer + small Transformer or ResNet1D blocks).
  - **Masked / Future Patch Predictor** (`P(z_context, mask_pos, u) -> z_hat_target`) trained solely with:
    `L = L_pred + lambda * L_SIGReg` (no EMA, no stop-grad, no decoder).
- **Metrics:**
  - Linear probe `R^2` recovering hidden physical states (true torque, true wear level, temperature) from frozen `z`.
  - Zero-shot **Latent Surprise** anomaly score (`||z_hat - z||_2`) separating healthy regime changes from real faults (AUROC / AUPRC).

---

### Phase 2: Head-to-Head SSL Ablation Benchmark
- **Deliverable:** `03_benchmark_ssl.py`
- **Comparison on identical signal streams (clean vs heavy distractor noise):**
  1. **LeJEPA (SIGReg):** 1 hyperparameter (`lambda`), single encoder.
  2. **VICReg-TS:** 3 weights (`sim`, `var`, `cov`).
  3. **EMA-JEPA (I-JEPA style):** momentum target encoder + stop-gradient.
  4. **Masked Autoencoder (MSE Decoder):** raw waveform reconstruction.
- **Stress tests:**
  - High distractor-to-signal ratio (e.g., 5 physical channels + 64 noise channels).
  - Hyperparameter sensitivity sweep (`lambda` for SIGReg vs `var/cov` weights for VICReg).
  - Small-batch regime (`B = 16, 32`) typical of edge/industrial fine-tuning.

---

### Phase 3: Real Public Industrial Dataset Validation
- **Deliverable:** `04_bearing_vibration.py`
- **Dataset:** Public rotating-machinery vibration benchmark (starting with **CWRU Bearing Dataset**, optionally extending to **IMS** or **Paderborn**).
- **Protocol:**
  - Train **LeJEPA** exclusively on healthy baseline vibration streams (zero fault labels).
  - Evaluate:
    1. Zero-shot anomaly detection across fault types (inner race, outer race, ball) and unseen motor loads (`0..3 HP`),
    2. Few-shot / linear-probe fault classification using frozen LeJEPA embeddings vs raw FFT features and MSE Autoencoder features.

---

### Phase 4: Live Desk Hardware Rig (ATxmega256A3BU Xplained)
- **Deliverable:** `05_xmega_rig.py` + `firmware/xmega_daq/`
- **Goal:** Run live real-time LeJEPA representation learning and anomaly scoring on real noisy analog/digital electronics at `50-200 Hz` over native USB CDC.
- **Hardware options (modular, starting simple and scaling up):**
  - **Stage 4A (Zero extra components):** High-rate multi-channel DAQ on onboard sensors: `PA0` light sensor (16x PGA), `PA1` NTC thermistor, `PA2` RC filter, `PE4` PWM backlight excitation, plus floating ADC noise channels. Inject physical anomalies (optical shadow/flash, finger heat on NTC, sudden PWM distortion).
  - **Stage 4B (Low-cost mechanical/electrical add-on on `J1-J3`):**
    - Small 5 V DC motor / cooling fan driven via MOSFET PWM + **piezo vibration disk** or **ADXL345 / MPU6050** (SPI/I2C) and/or **shunt resistor / INA219** current sensing.
    - Train LeJEPA on normal fan/motor speed sweeps, then test real-time detection of blade imbalance (piece of tape), obstructed airflow, stalled rotor, or supply voltage dip.

---

### Phase 5: Siemens TIA Portal Industrial Bridge
- **Deliverable:** `06_tia_portal_bridge.py` + `plc/tia_demo_notes.md`
- **Goal:** Prove that a PyTorch LeJEPA world/signal model can plug directly into an industrial Siemens PLC workflow.
- **Two integration tiers:**
  1. **Tier 1 - Offline TIA Portal Traces (zero networking setup):**
     - Parser for `.csv` recordings exported directly from **TIA Portal Traces** (high-frequency 1-10 ms captures of `PID_Compact`, Sinamics drive current/torque, encoder velocity, analog sensors).
     - Train LeJEPA on healthy machine cycles and generate diagnostic anomaly timelines.
  2. **Tier 2 - Live Closed-Loop PLC Telemetry Bridge:**
     - Pluggable transport supporting the exact protocol available in the user's TIA setup:
       - **OPC UA (`asyncua`):** Native on S7-1500, S7-1200 (FW >= 4.4), and **PLCSIM Advanced**.
       - **S7 Protocol (`python-snap7`):** Direct DB read/write via PUT/GET (real S7-1200/1500/300/400, or standard TIA **PLCSIM** via **NetToPLCSim**).
       - **Modbus TCP (`pymodbus`):** Cyclic polling via TIA `MB_SERVER`.
     - **TIA Portal Reference Testbench:** A simulated industrial loop in TIA (`OB30` cyclic interrupt running `PID_Compact` + 1st/2nd-order plant model with actuator limits and noise). Python streams `[Setpoint, ProcessValue, Output, LoadProxy]` at `10-50 Hz`, runs live LeJEPA inference on GPU/CPU, and writes back `JEPA_AnomalyScore (REAL)` and `JEPA_FaultFlag (BOOL)` into a PLC Data Block for HMI/SCADA visualization.
     - **Live Fault Injection Tests in TIA Watch Table:** Valve stiction, sensor offset drift, sudden unmeasured load jump, or actuator gain drop during active setpoint ramping (where static alarm limits miss the fault, but LeJEPA catches the broken dynamics immediately).

---

## 4. Planned Repository Layout

```text
lejepa-signals/
├── README.md
├── PLAN.md
├── LICENSE
├── pyproject.toml
├── 01_sigreg_from_scratch.py      # Phase 0: Pure-PyTorch SIGReg + VICReg benchmark
├── 02_temporal_lejepa.py          # Phase 1: Masked/Action LeJEPA on multi-sensor plant
├── 03_benchmark_ssl.py            # Phase 2: SIGReg vs VICReg vs EMA-JEPA vs MAE
├── 04_bearing_vibration.py        # Phase 3: Real industrial vibration dataset (CWRU)
├── 05_xmega_rig.py                # Phase 4: Live ATxmega256A3BU USB CDC desk rig
├── 06_tia_portal_bridge.py        # Phase 5: TIA Portal Trace CSV + OPC UA / S7 / Modbus
├── adapters/                      # Shared signal streaming & windowing interfaces
├── firmware/                      # Bare-metal C DAQ firmware for ATxmega256A3BU
└── plc/                           # TIA Portal DB layout, SCL plant block, bridge notes
```

*(Files and folders will be added incrementally one phase at a time as each experiment is implemented and verified.)*
