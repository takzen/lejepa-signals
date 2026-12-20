# Phase 5: Siemens TIA Portal + PLCSIM Advanced Setup Guide

This folder contains the single-file Siemens S7-1500 SCL source ([TIA_JEPA_Plant.scl](TIA_JEPA_Plant.scl)) that creates:
- `DB_JEPA_Plant` (`S7_Optimized_Access := 'FALSE'`, compatible with **both OPC UA and S7 PUT/GET**)
- `FC_JEPA_PlantStep` (closed-loop 20 Hz PI + 2nd-order flow/current/thermal plant + 2 uncoupled EMI noise tags + live `FaultMode` injection)

## 1. Import into TIA Portal (2 minutes)

1. Create a new TIA Portal project and add an **S7-1500 CPU** (e.g., `CPU 1515-2 PN`, FW >= 2.8).
2. In **Project Tree → External source files → Add new external file**, select `plc/TIA_JEPA_Plant.scl`.
3. Right-click `TIA_JEPA_Plant.scl` → **Generate blocks from source**.
   - This creates `DB_JEPA_Plant` and `FC_JEPA_PlantStep` inside *Program blocks*.
4. **Add cyclic interrupt OB30**:
   - *Program blocks → Add new block → Organization block → Cyclic interrupt* (`OB30`).
   - Set **Cyclic time = `50000` µs (50 ms = 20 Hz)**, language **SCL**.
   - Inside `OB30`, write one line:
     ```scl
     "FC_JEPA_PlantStep"();
     ```
5. **Enable OPC UA Server on CPU**:
   - *Device configuration → CPU Properties → OPC UA → Server*:
     - Check **Activate OPC UA server** (default port `4840`).
     - Under **Security policies**, enable **No security** (for local PLCSIM Advanced testing).
     - Under **Runtime licenses → OPC UA**, select an S7-1500 OPC UA license (e.g. *Medium* — required by TIA compile check for PLCSIM Advanced).
   - *CPU Properties → Protection & Security → Connection mechanisms* (optional, only if using `--mode s7`):
     - Check **Permit access with PUT/GET communication**.
6. **Enable PLCSIM Advanced simulation support**:
   - Right-click the Project name → **Properties → Protection** → check **Support simulation during block compilation**.

## 2. Start PLCSIM Advanced & Download

1. Launch **S7-PLCSIM Advanced**, switch Online Access to **PLCSIM Virtual Eth. Adapter** (TCP/IP).
2. Create an instance (e.g. `JEPA_PLC`), assign an IP in the same subnet as your `Siemens PLCSIM Virtual Ethernet Adapter` (e.g. `192.168.0.10`, mask `255.255.255.0` — set the Windows adapter to `192.168.0.100/24`, or match your existing subnet).
3. In TIA Portal, set the CPU's PROFINET interface `X1` IP to the same `192.168.0.10`, compile, and **Download to device** (put CPU in **RUN**).

## 3. Run Live LeJEPA Bridge (OPC UA)

```powershell
# Automated end-to-end live run (collect healthy -> train RTX 4060 -> live fault verification + writeback to PLC):
uv run python 06_tia_portal_bridge.py --mode opcua --endpoint opc.tcp://192.168.0.10:4840

# Stay online afterwards so you can flip FaultMode (0..4) live in a TIA Portal Watch Table:
uv run python 06_tia_portal_bridge.py --mode opcua --endpoint opc.tcp://192.168.0.10:4840 --interactive
```

## 4. Watch Table Tags in TIA Portal

Add these tags to a **TIA Portal Watch Table** and click *Monitor all*:

| Tag | Direction | Role |
|---|---|---|
| `"DB_JEPA_Plant".Setpoint` | PLC → Python | Exogenous SP command (`act`) |
| `"DB_JEPA_Plant".ProcessValue` | PLC → Python | Controlled PV (`obs[0]`) |
| `"DB_JEPA_Plant".ValveOutput` | PLC → Python | PI output (`obs[1]`) |
| `"DB_JEPA_Plant".MotorCurrent` | PLC → Python | Coupled drive current (`obs[2]`) |
| `"DB_JEPA_Plant".TempSensor` | PLC → Python | Coupled temperature (`obs[3]`) |
| `"DB_JEPA_Plant".FaultMode` | Watch Table | `0`=OK, `1`=Stiction, `2`=PV Drift, `3`=Load Jump, `4`=Gain Drop |
| `"DB_JEPA_Plant".JEPA_AnomalyScore` | **Python → PLC** | Live LeJEPA latent surprise |
| `"DB_JEPA_Plant".JEPA_Threshold` | **Python → PLC** | Calibrated 2% FPR alarm limit |
| `"DB_JEPA_Plant".JEPA_FaultFlag` | **Python → PLC** | `TRUE` when dynamics break! |
| `"DB_JEPA_Plant".JEPA_Heartbeat` | **Python → PLC** | Watchdog counter from RTX 4060 |

## 5. Offline Tier 1: TIA Portal Trace CSV

Export any **TIA Portal Trace** recording as `.csv` (supports `;` or `,` separators, European decimal commas `12,34`, and Siemens header metadata) and run:

```powershell
uv run python 06_tia_portal_bridge.py --mode trace-csv --csv path/to/tia_trace.csv
```
