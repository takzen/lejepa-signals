"""Siemens TIA Portal adapters for Phase 5 (OPC UA, S7, Trace CSV, Local Sim).

Supports four unified backends feeding the exact same SignalEpisode / OnlineWindowBuffer
pipeline as Phases 1-4:
  1. OPCUAPLCClient      -- Native S7-1500 / S7-1200 / PLCSIM Advanced OPC UA (asyncua)
  2. Snap7PLCClient      -- Optional S7 PUT/GET direct DB read/write (python-snap7)
  3. LocalTIAPlantClient -- Exact Python twin of plc/TIA_JEPA_Plant.scl (OB30 @ 20 Hz)
  4. load_tia_trace_csv  -- Offline Siemens TIA Portal Trace .csv parser (Tier 1)
"""

from __future__ import annotations

import asyncio
import csv
import math
import re
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

from .windowing import SignalEpisode

TIA_OBS_CHANNELS: tuple[str, ...] = (
    "ProcessValue",
    "ValveOutput",
    "MotorCurrent",
    "TempSensor",
    "AuxNoise1",
    "AuxNoise2",
)
TIA_ACT_CHANNELS: tuple[str, ...] = ("Setpoint",)

TIA_FAULT_NAMES: dict[int, str] = {
    0: "Healthy",
    1: "Valve stiction",
    2: "PV sensor drift",
    3: "Unmeasured load jump",
    4: "Actuator gain drop",
}

TIA_PUBLIC_TAGS: tuple[str, ...] = (
    "Setpoint",
    "ProcessValue",
    "ValveOutput",
    "MotorCurrent",
    "TempSensor",
    "AuxNoise1",
    "AuxNoise2",
    "JEPA_AnomalyScore",
    "JEPA_Threshold",
    "CycleCount",
    "JEPA_Heartbeat",
    "FaultMode",
    "AutoSweep",
    "JEPA_FaultFlag",
    "ResetPlant",
)


@dataclass
class PLCSample:
    """Single synchronized scan read from DB_JEPA_Plant (20 Hz OB30)."""

    setpoint: float
    obs: np.ndarray  # shape (6,), float32 matching TIA_OBS_CHANNELS
    cycle_count: int
    fault_mode: int
    timestamp: float


class PLCBridgeClient(Protocol):
    """Common interface shared by OPC UA, S7, and LocalTIAPlantClient."""

    dt: float

    def connect(self) -> None: ...
    def close(self) -> None: ...
    def read_next_sample(self, timeout: float = 2.0) -> PLCSample: ...
    def set_fault_mode(self, mode: int) -> None: ...
    def set_auto_sweep(self, enabled: bool) -> None: ...
    def set_setpoint(self, setpoint: float) -> None: ...
    def reset_plant(self) -> None: ...
    def write_diagnostics(
        self,
        anomaly_score: float,
        threshold: float,
        fault_flag: bool,
        heartbeat: int,
    ) -> None: ...


# ---------------------------------------------------------------------------
# 1. Exact Python Twin of plc/TIA_JEPA_Plant.scl (for offline test & benchmark)
# ---------------------------------------------------------------------------


class LocalTIAPlantClient:
    """Bit-faithful Python twin of DB_JEPA_Plant + FC_JEPA_PlantStep (OB30 50 ms)."""

    def __init__(self, dt: float = 0.05, realtime: bool = False, seed: int = 12345) -> None:
        self.dt = float(dt)
        self.realtime = bool(realtime)
        self._seed1 = int(seed) % 65536
        self._seed2 = (int(seed) * 3 + 17286) % 65536
        self._last_tick = time.perf_counter()

        # Public DB_JEPA_Plant fields
        self.setpoint: float = 50.0
        self.process_value: float = 50.0
        self.valve_output: float = 50.0
        self.motor_current: float = 8.0
        self.temp_sensor: float = 45.0
        self.aux_noise1: float = 0.0
        self.aux_noise2: float = 0.0
        self.jepa_anomaly_score: float = 0.0
        self.jepa_threshold: float = 2.0
        self.cycle_count: int = 0
        self.jepa_heartbeat: int = 0
        self.fault_mode: int = 0
        self.auto_sweep: bool = True
        self.jepa_fault_flag: bool = False

        # Internal simulation states (matching DB_JEPA_Plant.Int_*)
        self._sim_time: float = 0.0
        self._sp_filt: float = 50.0
        self._pi_integ: float = 0.0
        self._valve_pos: float = 50.0
        self._plant_x1: float = 50.0
        self._plant_x2: float = 50.0
        self._temp_state: float = 45.0
        self._drift_accum: float = 0.0
        self._rng1: int = self._seed1
        self._rng2: int = self._seed2

    def connect(self) -> None:
        self._last_tick = time.perf_counter()

    def close(self) -> None:
        pass

    def __enter__(self) -> LocalTIAPlantClient:
        self.connect()
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def set_fault_mode(self, mode: int) -> None:
        self.fault_mode = int(mode)

    def set_auto_sweep(self, enabled: bool) -> None:
        self.auto_sweep = bool(enabled)

    def set_setpoint(self, setpoint: float) -> None:
        self.setpoint = float(setpoint)

    def reset_plant(self) -> None:
        self._sim_time = 0.0
        self._sp_filt = 50.0
        self._pi_integ = 0.0
        self._valve_pos = 50.0
        self._plant_x1 = 50.0
        self._plant_x2 = 50.0
        self._temp_state = 45.0
        self._drift_accum = 0.0
        self.setpoint = 50.0
        self.process_value = 50.0
        self.valve_output = 50.0
        self.motor_current = 8.0
        self.temp_sensor = 45.0

    def write_diagnostics(
        self,
        anomaly_score: float,
        threshold: float,
        fault_flag: bool,
        heartbeat: int,
    ) -> None:
        self.jepa_anomaly_score = float(anomaly_score)
        self.jepa_threshold = float(threshold)
        self.jepa_fault_flag = bool(fault_flag)
        self.jepa_heartbeat = int(heartbeat)

    def _lcg_next(self, state: int) -> tuple[int, float]:
        nxt = (state * 25173 + 13849) % 65536
        return nxt, (nxt / 32768.0) - 1.0

    def _step_ob30(self) -> None:
        ts = self.dt

        self._rng1, n1 = self._lcg_next(self._rng1)
        self._rng1, n2 = self._lcg_next(self._rng1)
        self._rng2, n3 = self._lcg_next(self._rng2)
        self._rng2, n4 = self._lcg_next(self._rng2)

        self._sim_time += ts
        t_phase = self._sim_time % 20.0

        if self.auto_sweep:
            if t_phase < 5.0:
                sp_target = 50.0 + 20.0 * math.sin(1.25 * t_phase) + 8.0 * math.cos(2.60 * t_phase)
            elif t_phase < 10.0:
                if (t_phase - 5.0) < 2.5:
                    sp_target = 24.0 + 20.8 * (t_phase - 5.0)
                else:
                    sp_target = 76.0 - 20.8 * (t_phase - 7.5)
            elif t_phase < 15.0:
                if t_phase < 11.0:
                    sp_target = 30.0
                elif t_phase < 12.0:
                    sp_target = 70.0
                elif t_phase < 13.0:
                    sp_target = 42.0
                elif t_phase < 14.0:
                    sp_target = 75.0
                else:
                    sp_target = 34.0
            else:
                sp_target = (
                    50.0
                    + 17.0 * math.sin(1.80 * (t_phase - 15.0))
                    + 10.0 * math.sin(3.40 * (t_phase - 15.0))
                )
            self._sp_filt = 0.78 * self._sp_filt + 0.22 * sp_target
            self.setpoint = self._sp_filt

        self.setpoint = min(85.0, max(15.0, self.setpoint))

        # PI Controller
        err = self.setpoint - self.process_value
        self._pi_integ = min(45.0, max(-45.0, self._pi_integ + 0.95 * err * ts))
        u_cmd = min(100.0, max(0.0, 50.0 + 1.55 * err + self._pi_integ))
        self.valve_output = u_cmd

        # Fault Injection
        gain = 1.0
        load_dist = 0.0
        pv_bias = 0.0

        if self.fault_mode == 1:
            if abs(u_cmd - self._valve_pos) >= 20.0:
                self._valve_pos += 0.85 * (u_cmd - self._valve_pos)
            self._drift_accum = 0.0
        else:
            self._valve_pos += (ts / 0.18) * (u_cmd - self._valve_pos)
            if self.fault_mode == 2:
                self._drift_accum = min(20.0, self._drift_accum + 2.4 * ts)
                pv_bias = self._drift_accum
            else:
                self._drift_accum = 0.0

            if self.fault_mode == 3:
                load_dist = 24.0
            elif self.fault_mode == 4:
                gain = 0.52

        # Second-order physical plant
        eff_u = gain * self._valve_pos - load_dist
        self._plant_x1 += (ts / 0.35) * (eff_u - self._plant_x1)
        self._plant_x2 += (ts / 0.25) * (self._plant_x1 - self._plant_x2)

        self.process_value = min(100.0, max(0.0, self._plant_x2 + pv_bias + 0.30 * n1))
        self.motor_current = max(
            0.5,
            2.5
            + 0.115 * self._valve_pos
            + 0.085 * load_dist
            + 0.045 * abs(u_cmd - self._valve_pos)
            + 0.12 * n2,
        )
        temp_eq = 35.0 + 0.13 * (self.motor_current ** 2) + 0.10 * load_dist
        self._temp_state += (ts / 4.0) * (temp_eq - self._temp_state)
        self.temp_sensor = self._temp_state + 0.05 * n1

        self.aux_noise1 = 0.50 * self.aux_noise1 + 2.2 * n3
        self.aux_noise2 = 0.25 * self.aux_noise2 + 2.5 * n4
        self.cycle_count += 1

    def read_next_sample(self, timeout: float = 2.0) -> PLCSample:
        if self.realtime:
            now = time.perf_counter()
            wait = self.dt - (now - self._last_tick)
            if wait > 0:
                time.sleep(wait)
            self._last_tick = time.perf_counter()
        self._step_ob30()
        return PLCSample(
            setpoint=float(self.setpoint),
            obs=np.array(
                [
                    self.process_value,
                    self.valve_output,
                    self.motor_current,
                    self.temp_sensor,
                    self.aux_noise1,
                    self.aux_noise2,
                ],
                dtype=np.float32,
            ),
            cycle_count=int(self.cycle_count),
            fault_mode=int(self.fault_mode),
            timestamp=time.perf_counter(),
        )


# ---------------------------------------------------------------------------
# 2. Live Siemens S7-1500 / PLCSIM Advanced OPC UA Client (asyncua)
# ---------------------------------------------------------------------------


class OPCUAPLCClient:
    """Synchronous wrapper over asyncua for Siemens S7-1500 / PLCSIM Advanced.

    Automatically resolves Siemens SIMATIC OPC UA NodeIds:
      - Fast path: ns=<ns_index>;s="<db_name>"."<Tag>" (default ns=3)
      - Fallback:  recursive browse under Objects for `<db_name>` if custom ns/interface
    """

    def __init__(
        self,
        endpoint: str = "opc.tcp://192.168.0.10:4840",
        db_name: str = "DB_JEPA_Plant",
        ns_index: int = 3,
        dt: float = 0.05,
        username: str | None = None,
        password: str | None = None,
        timeout: float = 4.0,
    ) -> None:
        self.endpoint = endpoint
        self.db_name = db_name
        self.ns_index = int(ns_index)
        self.dt = float(dt)
        self.username = username
        self.password = password
        self.timeout = float(timeout)

        self._loop: asyncio.AbstractEventLoop | None = None
        self._client: Any = None
        self._nodes: dict[str, Any] = {}
        self._read_nodes: list[Any] = []
        self._diag_nodes: list[Any] = []
        self._last_cycle: int | None = None

    def _run(self, coro: Any) -> Any:
        if self._loop is None:
            raise RuntimeError("OPCUAPLCClient is not connected.")
        return self._loop.run_until_complete(coro)

    async def _discover_db_nodes(self) -> dict[str, Any]:
        """Resolve all required DB_JEPA_Plant nodes via fast path or tree browse."""
        # Fast path: standard Siemens S7-1500 SIMATIC OPC UA server interface
        fast_nodes: dict[str, Any] = {}
        for tag in TIA_PUBLIC_TAGS:
            node_id = f'ns={self.ns_index};s="{self.db_name}"."{tag}"'
            fast_nodes[tag] = self._client.get_node(node_id)
        try:
            _ = await fast_nodes["CycleCount"].read_value()
            return fast_nodes
        except Exception:
            pass

        # Fallback: browse Objects subtree (depth <= 4) for matching DB name
        found_db = None

        async def _walk(node: Any, depth: int) -> None:
            nonlocal found_db
            if found_db is not None or depth > 4:
                return
            try:
                children = await node.get_children()
            except Exception:
                return
            for ch in children:
                try:
                    bname = (await ch.read_browse_name()).Name
                except Exception:
                    continue
                if bname.strip('"') == self.db_name:
                    found_db = ch
                    return
                if any(
                    k in bname.lower()
                    for k in ("plc", "datablock", "global", "server", "simatic", "cpu")
                ):
                    await _walk(ch, depth + 1)

        await _walk(self._client.nodes.objects, 0)
        if found_db is None:
            raise RuntimeError(
                f"Could not locate '{self.db_name}' on OPC UA server {self.endpoint}. "
                f"Verify TIA Portal OPC UA server is active and DB_JEPA_Plant is downloaded."
            )

        children = await found_db.get_children()
        by_name: dict[str, Any] = {}
        for ch in children:
            bname = (await ch.read_browse_name()).Name.strip('"')
            by_name[bname] = ch

        missing = [t for t in TIA_PUBLIC_TAGS if t not in by_name]
        if missing:
            raise RuntimeError(
                f"Found '{self.db_name}' on {self.endpoint}, but missing tags: {missing}"
            )
        return {t: by_name[t] for t in TIA_PUBLIC_TAGS}

    async def _connect_async(self) -> None:
        from asyncua import Client

        self._client = Client(url=self.endpoint, timeout=self.timeout)
        if self.username is not None:
            self._client.set_user(self.username)
        if self.password is not None:
            self._client.set_password(self.password)
        await self._client.connect()
        self._nodes = await self._discover_db_nodes()
        self._read_nodes = [
            self._nodes["Setpoint"],
            self._nodes["ProcessValue"],
            self._nodes["ValveOutput"],
            self._nodes["MotorCurrent"],
            self._nodes["TempSensor"],
            self._nodes["AuxNoise1"],
            self._nodes["AuxNoise2"],
            self._nodes["CycleCount"],
            self._nodes["FaultMode"],
        ]
        self._diag_nodes = [
            self._nodes["JEPA_AnomalyScore"],
            self._nodes["JEPA_Threshold"],
            self._nodes["JEPA_FaultFlag"],
            self._nodes["JEPA_Heartbeat"],
        ]

    def connect(self) -> None:
        self._loop = asyncio.new_event_loop()
        try:
            self._run(self._connect_async())
            self._last_cycle = None
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if self._client is not None and self._loop is not None:
            try:
                self._run(self._client.disconnect())
            except Exception:
                pass
        self._client = None
        if self._loop is not None:
            try:
                self._loop.close()
            except Exception:
                pass
        self._loop = None

    def __enter__(self) -> OPCUAPLCClient:
        self.connect()
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    async def _read_raw_async(self) -> list[Any]:
        return await self._client.read_values(self._read_nodes)

    def read_next_sample(self, timeout: float = 2.0) -> PLCSample:
        """Wait for the next fresh OB30 scan (CycleCount increment) and return PLCSample."""
        deadline = time.perf_counter() + timeout
        while True:
            vals = self._run(self._read_raw_async())
            cyc = int(vals[7])
            if self._last_cycle is None or cyc != self._last_cycle:
                self._last_cycle = cyc
                obs = np.array(
                    [float(vals[1]), float(vals[2]), float(vals[3]), float(vals[4]), float(vals[5]), float(vals[6])],
                    dtype=np.float32,
                )
                return PLCSample(
                    setpoint=float(vals[0]),
                    obs=obs,
                    cycle_count=cyc,
                    fault_mode=int(vals[8]),
                    timestamp=time.perf_counter(),
                )
            if time.perf_counter() >= deadline:
                raise TimeoutError(
                    f"PLC CycleCount stuck at {cyc} for >{timeout:.1f}s. "
                    f"Check that CPU is in RUN and OB30 calls FC_JEPA_PlantStep()."
                )
            time.sleep(0.004)

    async def _write_single_async(self, tag: str, value: Any, vtype: Any) -> None:
        from asyncua import ua

        dv = ua.DataValue(ua.Variant(value, vtype))
        await self._nodes[tag].write_value(dv)

    def set_fault_mode(self, mode: int) -> None:
        from asyncua import ua

        self._run(self._write_single_async("FaultMode", int(mode), ua.VariantType.Int16))

    def set_auto_sweep(self, enabled: bool) -> None:
        from asyncua import ua

        self._run(self._write_single_async("AutoSweep", bool(enabled), ua.VariantType.Boolean))

    def set_setpoint(self, setpoint: float) -> None:
        from asyncua import ua

        self._run(self._write_single_async("Setpoint", float(setpoint), ua.VariantType.Float))

    def reset_plant(self) -> None:
        from asyncua import ua

        self._run(self._write_single_async("ResetPlant", True, ua.VariantType.Boolean))
        time.sleep(0.08)

    def write_diagnostics(
        self,
        anomaly_score: float,
        threshold: float,
        fault_flag: bool,
        heartbeat: int,
    ) -> None:
        from asyncua import ua

        async def _write() -> None:
            vals = [
                ua.DataValue(ua.Variant(float(anomaly_score), ua.VariantType.Float)),
                ua.DataValue(ua.Variant(float(threshold), ua.VariantType.Float)),
                ua.DataValue(ua.Variant(bool(fault_flag), ua.VariantType.Boolean)),
                ua.DataValue(ua.Variant(int(heartbeat), ua.VariantType.Int32)),
            ]
            await self._client.write_values(self._diag_nodes, vals)

        self._run(_write())


# ---------------------------------------------------------------------------
# 3. Optional S7 PUT/GET Client (python-snap7, exact 48-byte DB_JEPA_Plant map)
# ---------------------------------------------------------------------------


class Snap7PLCClient:
    """Direct S7 PUT/GET client for non-optimized DB_JEPA_Plant (bytes 0..47)."""

    _HEADER_FMT = ">9f2ihB"  # 9*4 + 2*4 + 2 + 1 = 47 bytes

    def __init__(
        self,
        host: str = "192.168.0.10",
        db_number: int = 1,
        rack: int = 0,
        slot: int = 1,
        dt: float = 0.05,
    ) -> None:
        self.host = host
        self.db_number = int(db_number)
        self.rack = int(rack)
        self.slot = int(slot)
        self.dt = float(dt)
        self._client: Any = None
        self._last_cycle: int | None = None

    def connect(self) -> None:
        try:
            import snap7
        except ImportError as exc:
            raise ImportError(
                "python-snap7 is not installed. Run `uv add python-snap7` or use --mode opcua."
            ) from exc
        self._client = snap7.client.Client()
        self._client.connect(self.host, self.rack, self.slot)
        self._last_cycle = None

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.disconnect()
                self._client.destroy()
            except Exception:
                pass
        self._client = None

    def __enter__(self) -> Snap7PLCClient:
        self.connect()
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def read_next_sample(self, timeout: float = 2.0) -> PLCSample:
        deadline = time.perf_counter() + timeout
        while True:
            raw = bytes(self._client.db_read(self.db_number, 0, 47))
            unpacked = struct.unpack(self._HEADER_FMT, raw)
            cyc = int(unpacked[9])
            if self._last_cycle is None or cyc != self._last_cycle:
                self._last_cycle = cyc
                return PLCSample(
                    setpoint=float(unpacked[0]),
                    obs=np.array(unpacked[1:7], dtype=np.float32),
                    cycle_count=cyc,
                    fault_mode=int(unpacked[11]),
                    timestamp=time.perf_counter(),
                )
            if time.perf_counter() >= deadline:
                raise TimeoutError(f"S7 CycleCount stuck at {cyc} for >{timeout:.1f}s.")
            time.sleep(0.004)

    def set_fault_mode(self, mode: int) -> None:
        self._client.db_write(self.db_number, 44, bytearray(struct.pack(">h", int(mode))))

    def set_auto_sweep(self, enabled: bool) -> None:
        b = bytearray(self._client.db_read(self.db_number, 46, 1))
        b[0] = (b[0] | 0x01) if enabled else (b[0] & ~0x01)
        self._client.db_write(self.db_number, 46, b)

    def set_setpoint(self, setpoint: float) -> None:
        self._client.db_write(self.db_number, 0, bytearray(struct.pack(">f", float(setpoint))))

    def reset_plant(self) -> None:
        b = bytearray(self._client.db_read(self.db_number, 46, 1))
        b[0] |= 0x04
        self._client.db_write(self.db_number, 46, b)
        time.sleep(0.08)

    def write_diagnostics(
        self,
        anomaly_score: float,
        threshold: float,
        fault_flag: bool,
        heartbeat: int,
    ) -> None:
        self._client.db_write(
            self.db_number,
            28,
            bytearray(struct.pack(">2f", float(anomaly_score), float(threshold))),
        )
        self._client.db_write(self.db_number, 40, bytearray(struct.pack(">i", int(heartbeat))))
        b = bytearray(self._client.db_read(self.db_number, 46, 1))
        b[0] = (b[0] | 0x02) if fault_flag else (b[0] & ~0x02)
        self._client.db_write(self.db_number, 46, b)


# ---------------------------------------------------------------------------
# 3b. Live OpenPLC v3 / Industrial Modbus TCP Client (pymodbus)
# ---------------------------------------------------------------------------


class ModbusPLCClient:
    """Live Modbus TCP client for OpenPLC v3 (plc/openplc_jepa_plant.st) or any PLC.

    Uses OpenPLC v3 standard located-variable Modbus map:
      - %MD0..%MD10 : Holding Regs 2048..2069 (9 x float32 + 2 x int32, big-endian)
      - %MW0        : Holding Reg  1024       (FaultMode int16)
      - %QX0.0..0.2 : Coils        0..2       (AutoSweep, JEPA_FaultFlag, ResetPlant)
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 502,
        dt: float = 0.05,
        timeout: float = 2.0,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.dt = float(dt)
        self.timeout = float(timeout)
        self._client: Any = None
        self._last_cycle: int | None = None

    def connect(self) -> None:
        import socket
        from pymodbus.client import ModbusTcpClient

        # Only trigger OpenPLC interactive start_modbus() if Modbus port is not yet open
        port_open = False
        try:
            with socket.create_connection((self.host, self.port), timeout=0.4):
                port_open = True
        except OSError:
            port_open = False

        if not port_open:
            try:
                with socket.create_connection((self.host, 43628), timeout=0.5) as s:
                    s.sendall(f"start_modbus({self.port})\n".encode("ascii"))
                    time.sleep(0.35)
            except OSError:
                pass

        self._client = ModbusTcpClient(self.host, port=self.port, timeout=self.timeout)
        if not self._client.connect():
            raise ConnectionError(
                f"Could not connect to Modbus TCP PLC at {self.host}:{self.port}."
            )
        self._last_cycle = None

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
        self._client = None

    def __enter__(self) -> ModbusPLCClient:
        self.connect()
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def read_next_sample(self, timeout: float = 2.0) -> PLCSample:
        deadline = time.perf_counter() + timeout
        while True:
            rr = self._client.read_holding_registers(2048, count=22)
            rm = self._client.read_holding_registers(1024, count=1)
            if rr.isError() or rm.isError():
                raise RuntimeError(f"Modbus read error: {rr} / {rm}")
            raw = struct.pack(">" + "H" * 22, *rr.registers)
            floats = struct.unpack(">9f", raw[:36])
            cyc, _hb = struct.unpack(">2i", raw[36:44])
            fmode = struct.unpack(">h", struct.pack(">H", rm.registers[0]))[0]
            if self._last_cycle is None or cyc != self._last_cycle:
                self._last_cycle = cyc
                return PLCSample(
                    setpoint=float(floats[0]),
                    obs=np.array(floats[1:7], dtype=np.float32),
                    cycle_count=int(cyc),
                    fault_mode=int(fmode),
                    timestamp=time.perf_counter(),
                )
            if time.perf_counter() >= deadline:
                raise TimeoutError(
                    f"OpenPLC CycleCount stuck at {cyc} for >{timeout:.1f}s."
                )
            time.sleep(0.004)

    def set_fault_mode(self, mode: int) -> None:
        res = self._client.write_register(1024, int(mode) & 0xFFFF)
        if res.isError():
            raise RuntimeError(f"Modbus write FaultMode failed: {res}")

    def set_auto_sweep(self, enabled: bool) -> None:
        res = self._client.write_coil(0, bool(enabled))
        if res.isError():
            raise RuntimeError(f"Modbus write AutoSweep failed: {res}")

    def set_setpoint(self, setpoint: float) -> None:
        words = list(struct.unpack(">2H", struct.pack(">f", float(setpoint))))
        res = self._client.write_registers(2048, words)
        if res.isError():
            raise RuntimeError(f"Modbus write Setpoint failed: {res}")

    def reset_plant(self) -> None:
        res = self._client.write_coil(2, True)
        if res.isError():
            raise RuntimeError(f"Modbus write ResetPlant failed: {res}")
        time.sleep(0.10)

    def write_diagnostics(
        self,
        anomaly_score: float,
        threshold: float,
        fault_flag: bool,
        heartbeat: int,
    ) -> None:
        score_words = list(
            struct.unpack(">4H", struct.pack(">2f", float(anomaly_score), float(threshold)))
        )
        hb_words = list(struct.unpack(">2H", struct.pack(">i", int(heartbeat))))
        r1 = self._client.write_registers(2062, score_words)
        r2 = self._client.write_registers(2068, hb_words)
        r3 = self._client.write_coil(1, bool(fault_flag))
        if r1.isError() or r2.isError() or r3.isError():
            raise RuntimeError(f"Modbus write diagnostics failed: {r1} / {r2} / {r3}")


# ---------------------------------------------------------------------------
# 4. Tier 1 Offline Parser & Exporter for Siemens TIA Portal Trace CSV
# ---------------------------------------------------------------------------


def _parse_tia_number(token: str, decimal_comma: bool) -> float | None:
    s = token.strip().strip('"').strip("'")
    if not s:
        return None
    low = s.lower()
    if low in ("true", "1#true"):
        return 1.0
    if low in ("false", "1#false"):
        return 0.0
    if decimal_comma:
        s = s.replace(",", ".")
    # Handle hh:mm:ss.fff or mm:ss.fff timestamps
    if ":" in s:
        parts = s.split(":")
        try:
            nums = [float(p) for p in parts]
            if len(nums) == 3:
                return nums[0] * 3600.0 + nums[1] * 60.0 + nums[2]
            if len(nums) == 2:
                return nums[0] * 60.0 + nums[1]
        except ValueError:
            return None
    # Strip trailing unit suffixes like "ms" or "s"
    s_clean = re.sub(r"\s*(ms|us|s)$", "", s, flags=re.IGNORECASE)
    try:
        val = float(s_clean)
        if s.lower().endswith("ms"):
            val *= 1e-3
        elif s.lower().endswith("us"):
            val *= 1e-6
        return val
    except ValueError:
        return None


def _clean_tag_name(col: str) -> str:
    s = col.strip().strip('"').strip("'")
    if "." in s:
        s = s.split(".")[-1].strip('"').strip("'")
    return s


def load_tia_trace_csv(
    csv_path: str | Path,
    act_cols: Sequence[str] | None = None,
    obs_cols: Sequence[str] | None = None,
) -> tuple[SignalEpisode, list[str], list[str], float]:
    """Parse a Siemens TIA Portal Trace .csv export into a SignalEpisode.

    Handles:
      - UTF-8 BOM and Siemens metadata preamble lines before the data table
      - Semicolon (`;`), comma (`,`), or tab (`\\t`) delimiters
      - European decimal commas (`12,34`) when `;` or `\\t` is the separator
      - Quoted TIA DB paths such as `"DB_JEPA_Plant"."ProcessValue"`
      - Optional `FaultMode` column automatically converted into `fault_mask`
    """
    path = Path(csv_path)
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    non_empty = [ln for ln in lines if ln.strip()]
    if len(non_empty) < 3:
        raise ValueError(f"TIA Trace CSV {path} has too few rows ({len(non_empty)}).")

    # Detect delimiter from the data body (bottom half of file)
    sample_lines = non_empty[min(len(non_empty) - 1, max(1, len(non_empty) // 3)) :][:20]
    delim = max((";", ",", "\t"), key=lambda d: sum(ln.count(d) for ln in sample_lines))
    decimal_comma = delim in (";", "\t")

    # Find header row: first row whose next row has >= 2 parseable numeric columns
    header_idx: int | None = None
    parsed_rows = list(csv.reader(non_empty, delimiter=delim))
    for i in range(len(parsed_rows) - 1):
        row = parsed_rows[i]
        nxt = parsed_rows[i + 1]
        if len(row) < 2 or len(nxt) < len(row):
            continue
        numeric_next = sum(_parse_tia_number(tok, decimal_comma) is not None for tok in nxt)
        numeric_curr = sum(_parse_tia_number(tok, decimal_comma) is not None for tok in row)
        if numeric_next >= 2 and numeric_curr < max(2, len(row) // 2):
            header_idx = i
            break

    if header_idx is None:
        raise ValueError(f"Could not detect TIA Trace header row in {path}.")

    raw_headers = [h.strip() for h in parsed_rows[header_idx]]
    clean_headers = [_clean_tag_name(h) for h in raw_headers]
    n_cols = len(raw_headers)

    data_rows: list[list[float]] = []
    for row in parsed_rows[header_idx + 1 :]:
        if len(row) < n_cols:
            continue
        vals = [_parse_tia_number(row[c], decimal_comma) for c in range(n_cols)]
        if all(v is None for v in vals):
            continue
        if any(v is None for v in vals):
            continue
        data_rows.append([float(v) for v in vals if v is not None])

    if len(data_rows) < 16:
        raise ValueError(f"Parsed only {len(data_rows)} numeric trace rows from {path}.")

    mat = np.asarray(data_rows, dtype=np.float64)

    # Identify time/index/meta columns
    skip_idx: set[int] = set()
    time_idx: int | None = None
    fault_idx: int | None = None
    for idx, name in enumerate(clean_headers):
        low = name.lower()
        if any(k in low for k in ("time", "zeit", "timestamp")) or low in ("t", "t [s]", "t [ms]"):
            if time_idx is None:
                time_idx = idx
            skip_idx.add(idx)
        elif low in ("record", "index", "sample", "cyclecount", "jepa_heartbeat", "jepa_anomalyscore", "jepa_threshold", "jepa_faultflag"):
            skip_idx.add(idx)
        elif "faultmode" in low or low == "fault":
            fault_idx = idx
            skip_idx.add(idx)

    # Estimate sampling period dt
    dt = 0.05
    if time_idx is not None and mat.shape[0] >= 2:
        diffs = np.diff(mat[:, time_idx])
        pos_diffs = diffs[diffs > 0]
        if pos_diffs.size > 0:
            med = float(np.median(pos_diffs))
            # TIA Trace often stores integer milliseconds without unit suffix
            if "[ms]" in raw_headers[time_idx].lower() or med > 1.0:
                dt = med * 1e-3 if med > 1.0 else med
            else:
                dt = med

    # Resolve action and observation columns
    if act_cols is not None:
        act_indices = [clean_headers.index(_clean_tag_name(c)) for c in act_cols]
    else:
        act_indices = [
            i for i, h in enumerate(clean_headers)
            if i not in skip_idx and any(k in h.lower() for k in ("setpoint", "sp_"))
        ]

    if obs_cols is not None:
        obs_indices = [clean_headers.index(_clean_tag_name(c)) for c in obs_cols]
    else:
        obs_indices = [
            i for i in range(n_cols) if i not in skip_idx and i not in act_indices
        ]

    if not obs_indices:
        raise ValueError(f"No observation signal columns found in {path} (headers={clean_headers}).")

    obs_arr = mat[:, obs_indices].astype(np.float32)
    act_arr = mat[:, act_indices].astype(np.float32) if act_indices else None
    fault_mask = (
        (mat[:, fault_idx] > 0.5).astype(np.float32) if fault_idx is not None else None
    )

    obs_names = [clean_headers[i] for i in obs_indices]
    act_names = [clean_headers[i] for i in act_indices]
    ep = SignalEpisode(
        obs=obs_arr,
        act=act_arr,
        fault_mask=fault_mask,
        meta={"source": str(path), "dt": dt, "obs_names": obs_names, "act_names": act_names},
    )
    return ep, obs_names, act_names, float(dt)


def save_tia_trace_csv(
    csv_path: str | Path,
    episode: SignalEpisode,
    obs_names: Sequence[str] = TIA_OBS_CHANNELS,
    act_names: Sequence[str] = TIA_ACT_CHANNELS,
    dt: float = 0.05,
    fault_modes: np.ndarray | None = None,
    db_name: str = "DB_JEPA_Plant",
    european_format: bool = True,
) -> Path:
    """Export a recording in genuine Siemens TIA Portal Trace .csv format."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    delim = ";" if european_format else ","

    def _fmt(val: float) -> str:
        s = f"{val:.5f}"
        return s.replace(".", ",") if european_format else s

    headers = ["Record", "Time [ms]"]
    if episode.act is not None:
        headers.extend(f'"{db_name}"."{c}"' for c in act_names)
    headers.extend(f'"{db_name}"."{c}"' for c in obs_names)
    if fault_modes is not None or episode.fault_mask is not None:
        headers.append(f'"{db_name}"."FaultMode"')

    lines = [
        f"Device{delim}PLC_1 [CPU 1515-2 PN]",
        f"Trace{delim}JEPA_OB30_Trace",
        f"Sampling{delim}{int(round(dt * 1000))} ms",
        "",
        delim.join(headers),
    ]
    n_steps = episode.length
    for i in range(n_steps):
        row = [str(i + 1), _fmt(i * dt * 1000.0)]
        if episode.act is not None:
            row.extend(_fmt(float(v)) for v in episode.act[i])
        row.extend(_fmt(float(v)) for v in episode.obs[i])
        if fault_modes is not None:
            row.append(str(int(fault_modes[i])))
        elif episode.fault_mask is not None:
            row.append("1" if episode.fault_mask[i] > 0.5 else "0")
        lines.append(delim.join(row))

    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    return path
