# Phase 5: Industrial PLC Bridge — OpenPLC v3 (Modbus TCP) & Siemens TIA Portal (OPC UA / S7 / CSV)

This folder contains two equivalent IEC 61131-3 PLC implementations of the closed-loop 20 Hz industrial plant (`Setpoint -> PI -> Valve -> 2nd-order Flow/Current/Thermal + 2 EMI distractors + live FaultMode 0..4`):
- **[openplc_jepa_plant.st](openplc_jepa_plant.st)** — Standard IEC 61131-3 Structured Text for **OpenPLC v3** (`matiec` / `iec2c` -> native cyclic `T#50ms` runtime + **Modbus TCP** on port `502`). Verified live end-to-end with RTX 4060 (`AUROC = 0.9497` vs `|PV-SP| = 0.5313`).
- **[TIA_JEPA_Plant.scl](TIA_JEPA_Plant.scl)** — Single-file Siemens S7-1500 SCL external source (`DB_JEPA_Plant` + `FC_JEPA_PlantStep` for `OB30` 50 ms, compatible with **OPC UA** and **S7 PUT/GET**).

## 0. Fast Path: Live OpenPLC v3 (Modbus TCP, 20 Hz)

Compile `plc/openplc_jepa_plant.st` in OpenPLC v3 (`iec2c` + `glue_generator` + `openplc`), start Modbus TCP on port `502`, and run:

```powershell
uv run python 06_tia_portal_bridge.py --mode modbus --host 127.0.0.1 --port 502
```

| Register | IEC Address | Tag | Direction |
|---|---|---|---|
| Holding 2048..2049 | `%MD0` (`REAL`) | `Setpoint` (`act`) | PLC → Python |
| Holding 2050..2061 | `%MD1..%MD6` (`REAL`) | `PV, MV, Current, Temp, EMI1, EMI2` | PLC → Python |
| Holding 2062..2065 | `%MD7..%MD8` (`REAL`) | `JEPA_AnomalyScore`, `JEPA_Threshold` | **Python → PLC** |
| Holding 2066..2069 | `%MD9..%MD10` (`DINT`) | `CycleCount`, `JEPA_Heartbeat` | Bi-directional |
| Holding 1024 | `%MW0` (`INT`) | `FaultMode` (`0..4`) | Control / Injection |
| Coils 0, 1, 2 | `%QX0.0..0.2` (`BOOL`) | `AutoSweep`, **`JEPA_FaultFlag`**, `ResetPlant` | Bi-directional |

---

## 1. Siemens TIA Portal (OPC UA / S7 / Trace CSV)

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
