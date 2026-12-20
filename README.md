# LeJEPA-Signals

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

**Self-supervised Joint-Embedding Predictive Architecture (LeJEPA + SIGReg) for multi-channel physical, hardware, and industrial time-series signals.**

**Interactive Visual Results Page (PL / EN):** [takzen.github.io/lejepa-signals](https://takzen.github.io/lejepa-signals/)

Instead of repeating standard image benchmarks, this research lab applies **LeJEPA** (Balestriero & LeCun, *arXiv:2511.08544*) from scratch in pure PyTorch to real engineering signals: vibration, motor currents, thermal/optical loops, embedded microcontroller streams (**ATxmega256A3BU**), and industrial PLC telemetry (**OpenPLC v3 IEC 61131-3 ST + Modbus TCP**, plus **Siemens TIA Portal OPC UA / S7 / Trace CSV**).

## Why LeJEPA + SIGReg for Signals?

- **No pixel/waveform decoder:** Classic autoencoders waste capacity reconstructing high-frequency sensor noise and irrelevant background channels. JEPA predicts future/masked states in latent space, filtering out unpredictable noise.
- **No heuristic collapse hacks:** **SIGReg** (Sketched Isotropic Gaussian Regularization) replaces EMA target networks, stop-gradients, and multi-term covariance penalties (`O(D^2)`) with random 1D projections + the Epps-Pulley characteristic-function Gaussianity test (`O(N)` complexity, a single regularization weight `lambda`).
- **Unsupervised anomaly & drift detection:** Trained strictly on healthy operation (across changing setpoints and loads), latent prediction surprise `||P(z_t, u_t) - z_{t+1}||` detects incipient faults, sensor drift, and physical disturbances without labeled failure data.

## Project Scope & Architecture

1. **Pure-PyTorch SIGReg (`O(N)`):** Cramér-Wold random slicing + Epps-Pulley test written from scratch, benchmarked head-to-head against **VICReg**, **EMA-JEPA**, and **MSE Masked Autoencoders**.
2. **Masked Temporal & Action-Conditioned LeJEPA:** Lightweight 1D Patch Conv/Transformer encoder designed to train rapidly on a single consumer GPU (NVIDIA RTX 4060, 8 GB VRAM).
3. **Real Public Industrial Validation:** Unsupervised fault detection and linear probing on real bearing vibration data (**CWRU 12 kHz**, dual-channel `DE+FE`, healthy `0–2 HP` → unseen `3 HP`).
4. **Live Hardware & Industrial Bridges:**
   - **ATxmega256A3BU Xplained (USB CDC):** Live 50 Hz multi-sensor desk rig (`PA0` light sensor, `PA1` NTC thermistor, `PE4` PWM excitation, + 4 floating ADC distractors).
   - **Industrial PLC Bridge (OpenPLC v3 + Siemens TIA Portal):** Live 20 Hz closed-loop **OpenPLC v3** (`IEC 61131-3 ST` compiled with `matiec` over **Modbus TCP (`pymodbus`)**), plus **Siemens TIA Portal** support (**OPC UA (`asyncua`)**, **S7 (`python-snap7`)**, and offline **TIA Portal Trace CSV**), writing real-time anomaly scores and fault flags back into PLC registers (`AUROC = 0.950` vs static `|PV-SP|` alarm `0.531`).

## Roadmap

See [PLAN.md](PLAN.md) for the complete phase-by-phase research and engineering plan.

| Phase | Milestone | Status |
| :--- | :--- | :--- |
| Phase 0 | Pure-PyTorch SIGReg + statistical verification (`SIGReg` vs `VICReg`) | Done |
| Phase 1 | Masked Temporal LeJEPA on synthetic multi-sensor drive/thermal plant | Done |
| Phase 2 | Head-to-head SSL benchmark (`LeJEPA` vs `VICReg` vs `EMA-JEPA` vs `MAE`) | Done |
| Phase 3 | Real public industrial vibration benchmark (CWRU / bearing faults) | Done |
| Phase 4 | Live ATxmega256A3BU multi-sensor desk rig (50 Hz USB CDC) | Done |
| Phase 5 | Live OpenPLC v3 (IEC 61131-3 ST + Modbus TCP 20 Hz) & TIA Portal bridge | Done |

## Quickstart

```powershell
# Phase 0: Pure-PyTorch SIGReg vs VICReg
uv run python 01_sigreg_from_scratch.py

# Phase 1: Spatio-Temporal LeJEPA on multi-sensor plant + 32 distractors
uv run python 02_temporal_lejepa.py

# Phase 2: Head-to-head SSL benchmark (34 GPU trainings)
uv run python 03_benchmark_ssl.py

# Phase 3: Real CWRU 12 kHz bearing vibration (unseen 3 HP)
uv run python 04_bearing_vibration.py

# Phase 4: Live ATxmega256A3BU USB CDC desk rig (or --replay)
uv run python 05_xmega_rig.py --port COM8

# Phase 5: Live OpenPLC v3 Modbus TCP (or --mode opcua / --mode trace-csv / --mode sim)
uv run python 06_tia_portal_bridge.py --mode modbus --host 127.0.0.1 --port 502
```

## Environment

- **Hardware target:** NVIDIA RTX 4060 (8 GB VRAM), Windows / Linux
- **Stack:** Python 3.13, `uv`, PyTorch (CUDA), NumPy, SciPy, Matplotlib
- **Related predecessor:** [mini-jepa-world-model](https://github.com/takzen/mini-jepa-world-model) (foundational 10-lesson JEPA + CEM MPC + ATxmega HIL project)

## License

MIT + NO CLAUDE License (`MITNC-1.0`, SPDX: `LicenseRef-MITNC-1.0`). See [LICENSE](LICENSE).
