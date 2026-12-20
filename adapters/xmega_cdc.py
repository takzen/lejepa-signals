"""Live USB CDC signal adapter for ATxmega256A3BU Xplained (Phase 4).

Speaks the ASCII DAQ protocol:
    Host -> MCU:  "U <0..255>\\n"  (set PE4 PWM & read 6 ADC channels)
                  "R\\n"           (read 6 ADC channels without changing PWM)
    MCU  -> Host: "Y u,pa0,pa1,pa2,pa3,pa4,pa5\\n"

Feeds the exact same SignalEpisode / OnlineWindowBuffer interface as offline
simulators (Phases 1-2), CWRU vibration (Phase 3), and TIA Portal PLC (Phase 5).
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import serial
from serial.tools import list_ports

from .windowing import SignalEpisode


XMEGA_CHANNELS = ("PA0_light", "PA1_ntc", "PA2_aux", "PA3_flt", "PA4_flt", "PA5_flt")
XMEGA_ACTIONS = ("PE4_pwm",)


def find_xmega_port(preferred: str | None = None) -> str:
    """Locate the ATxmega256A3BU USB CDC COM port (VID 0x03EB by default)."""
    if preferred and preferred.lower() != "auto":
        return preferred

    ports = list(list_ports.comports())
    # Prefer Microchip/Atmel VID 0x03EB CDC device
    for p in ports:
        if p.vid == 0x03EB:
            return p.device
    for p in ports:
        desc = f"{p.description} {p.hwid}".lower()
        if any(tok in desc for tok in ("asf", "xmega", "atmel", "cdc")):
            return p.device
    available = [f"{p.device} ({p.description})" for p in ports]
    raise RuntimeError(
        f"No ATxmega USB CDC port found. Available ports: {available}. "
        "Pass --port COMx explicitly or use --replay."
    )


class XMegaCDCClient:
    """Synchronous low-latency USB CDC client for the ATxmega256A3BU DAQ rig."""

    def __init__(
        self,
        port: str = "auto",
        baudrate: int = 115200,
        timeout: float = 0.25,
    ) -> None:
        self.port = find_xmega_port(port)
        self.baudrate = int(baudrate)
        self.timeout = float(timeout)
        self._ser: serial.Serial | None = None

    def __enter__(self) -> XMegaCDCClient:
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def open(self) -> None:
        if self._ser is not None and self._ser.is_open:
            return
        self._ser = serial.Serial(self.port, self.baudrate, timeout=self.timeout)
        time.sleep(0.12)
        self._ser.reset_input_buffer()
        self._ser.reset_output_buffer()
        # Sanity handshake
        self.read_frame()

    def close(self) -> None:
        if self._ser is not None and self._ser.is_open:
            try:
                self.step_pwm(0)
            except Exception:
                pass
            self._ser.close()
        self._ser = None

    @staticmethod
    def _parse_frame(line: bytes) -> tuple[int, np.ndarray] | None:
        text = line.decode("ascii", errors="ignore").strip()
        if not text.startswith("Y "):
            return None
        parts = text[2:].split(",")
        if len(parts) != 7:
            return None
        try:
            vals = [int(v) for v in parts]
        except ValueError:
            return None
        return vals[0], np.asarray(vals[1:], dtype=np.float32)

    def read_frame(self) -> tuple[int, np.ndarray]:
        if self._ser is None:
            raise RuntimeError("XMegaCDCClient is not open.")
        for _ in range(3):
            self._ser.write(b"R\n")
            parsed = self._parse_frame(self._ser.readline())
            if parsed is not None:
                return parsed
        raise TimeoutError(f"Failed to read valid Y-frame from {self.port}.")

    def step_pwm(self, pwm_duty: int) -> tuple[int, np.ndarray]:
        if self._ser is None:
            raise RuntimeError("XMegaCDCClient is not open.")
        u_clamped = int(np.clip(round(pwm_duty), 0, 255))
        cmd = f"U {u_clamped}\n".encode("ascii")
        for _ in range(3):
            self._ser.write(cmd)
            parsed = self._parse_frame(self._ser.readline())
            if parsed is not None:
                return parsed
        raise TimeoutError(f"Failed to read valid Y-frame after U {u_clamped} on {self.port}.")

    def record_episode(
        self,
        n_steps: int,
        sample_hz: float,
        pwm_fn: Callable[[int, float], int],
        recorded_u_fn: Callable[[int, float, int], float] | None = None,
        fault_mask: np.ndarray | None = None,
        regime: str = "healthy",
    ) -> SignalEpisode:
        """Collect a fixed-rate real-hardware SignalEpisode at sample_hz."""
        dt = 1.0 / float(sample_hz)
        obs = np.empty((n_steps, 6), dtype=np.float32)
        act = np.empty((n_steps, 1), dtype=np.float32)
        timestamps = np.empty(n_steps, dtype=np.float64)

        t0 = time.perf_counter()
        for k in range(n_steps):
            t_rel = k * dt
            u_hw = int(np.clip(round(pwm_fn(k, t_rel)), 0, 255))
            u_applied, adc_vec = self.step_pwm(u_hw)
            obs[k] = adc_vec
            u_logged = (
                float(u_applied)
                if recorded_u_fn is None
                else float(recorded_u_fn(k, t_rel, u_applied))
            )
            act[k, 0] = u_logged
            timestamps[k] = time.perf_counter() - t0

            next_deadline = t0 + (k + 1) * dt
            rem = next_deadline - time.perf_counter()
            if rem > 0.0:
                time.sleep(rem)

        actual_hz = (n_steps - 1) / max(timestamps[-1] - timestamps[0], 1e-6)
        return SignalEpisode(
            obs=obs,
            act=act,
            fault_mask=fault_mask,
            meta={
                "port": self.port,
                "regime": regime,
                "target_hz": sample_hz,
                "actual_hz": float(actual_hz),
                "dt": dt,
            },
        )
