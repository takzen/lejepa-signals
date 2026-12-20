# LeJEPA-Signals

**Self-supervised Joint-Embedding Predictive Architecture (LeJEPA + SIGReg) for multi-channel physical, hardware, and industrial time-series signals.**

**Interactive Visual Results Page (PL / EN):** [takzen.github.io/lejepa-signals](https://takzen.github.io/lejepa-signals/)

Instead of repeating standard image benchmarks, this research lab applies **LeJEPA** (Balestriero & LeCun, *arXiv:2511.08544*) from scratch in pure PyTorch to real engineering signals: vibration, motor currents, thermal/optical loops, embedded microcontroller streams (**ATxmega256A3BU**), and industrial PLC telemetry (**Siemens TIA Portal**).

## Why LeJEPA + SIGReg for Signals?

- **No pixel/waveform decoder:** Classic autoencoders waste capacity reconstructing high-frequency sensor noise and irrelevant background channels. JEPA predicts future/masked states in latent space, filtering out unpredictable noise.
- **No heuristic collapse hacks:** **SIGReg** (Sketched Isotropic Gaussian Regularization) replaces EMA target networks, stop-gradients, and multi-term covariance penalties (`O(D^2)`) with random 1D projections + the Epps-Pulley characteristic-function Gaussianity test (`O(N)` complexity, a single regularization weight `lambda`).
- **Unsupervised anomaly & drift detection:** Trained strictly on healthy operation (across changing setpoints and loads), latent prediction surprise `||P(z_t, u_t) - z_{t+1}||` detects incipient faults, sensor drift, and physical disturbances without labeled failure data.

## Project Scope & Architecture

1. **Pure-PyTorch SIGReg (`O(N)`):** Cramér-Wold random slicing + Epps-Pulley test written from scratch, benchmarked head-to-head against **VICReg**, **EMA-JEPA**, and **MSE Masked Autoencoders**.
2. **Masked Temporal & Action-Conditioned LeJEPA:** Lightweight 1D Patch Conv/Transformer encoder designed to train rapidly on a single consumer GPU (NVIDIA RTX 4060, 8 GB VRAM).
3. **Real Public Industrial Validation:** Unsupervised fault detection and linear probing on real bearing/motor vibration datasets (e.g., CWRU / Paderborn).
4. **Live Hardware & Industrial Bridges:**
   - **ATxmega256A3BU Xplained (USB CDC):** Live multi-sensor desk rig (light, NTC thermistor, PWM, plus optional vibration/current/motor add-on).
   - **Siemens TIA Portal Bridge:** Offline high-speed **TIA Portal Trace CSV** ingestion + live **OPC UA (`asyncua`) / S7 (`python-snap7`) / Modbus TCP (`pymodbus`)** streaming with S7-1200/S7-1500 or PLCSIM Advanced, writing real-time anomaly scores back into a PLC Data Block.

## Roadmap

See [PLAN.md](PLAN.md) for the complete phase-by-phase research and engineering plan.

| Phase | Milestone | Status |
| :--- | :--- | :--- |
| Phase 0 | Pure-PyTorch SIGReg + statistical verification (`SIGReg` vs `VICReg`) | Done |
| Phase 1 | Masked Temporal LeJEPA on synthetic multi-sensor drive/thermal plant | Done |
| Phase 2 | Head-to-head SSL benchmark (`LeJEPA` vs `VICReg` vs `EMA-JEPA` vs `MAE`) | Done |
| Phase 3 | Real public industrial vibration benchmark (CWRU / bearing faults) | Done |
| Phase 4 | Live ATxmega256A3BU multi-sensor desk rig (vibration / motor / thermal) | Done |
| Phase 5 | Siemens TIA Portal integration (Trace CSV + live OPC UA / S7 / Modbus) | Planned |

## Environment

- **Hardware target:** NVIDIA RTX 4060 (8 GB VRAM), Windows / Linux
- **Stack:** Python 3.13, `uv`, PyTorch (CUDA), NumPy, SciPy, Matplotlib
- **Related predecessor:** [mini-jepa-world-model](https://github.com/takzen/mini-jepa-world-model) (foundational 10-lesson JEPA + CEM MPC + ATxmega HIL project)

## License

MIT License. See [LICENSE](LICENSE).
