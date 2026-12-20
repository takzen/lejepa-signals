"""Phase 1: Spatio-Temporal Action-Conditioned LeJEPA on a Multi-Sensor Plant.

Builds from scratch in pure PyTorch:
  1. Coupled electro-mechanical + thermal motor/rotor plant simulator (100 Hz)
     with changing operating regimes (setpoint sweeps + variable external load),
     5 closed-loop physical sensors (omega, current, drive_cmd, vib_env, temp),
     exogenous control command (setpoint), 32 colored-noise/EMI distractor
     channels, and 4 unseen industrial fault modes.
  2. Channel-Factored Temporal LeJEPA:
     - Grouped 1D Patch Conv Encoder (groups=C, patch-isolated, zero leakage)
       assigning each channel c its own isotropic Gaussian patch latent z_{t,c}
       in R^{d_c}. Prevents slow-channel hijacking (e.g., slow temperature
       monopolizing latent capacity at the expense of faster vibration/current).
     - Spatio-Temporal Action-Conditioned Transformer Predictor trained with
       50% temporal block masking (causal future + interior dynamics) and
       50% cross-channel masking (inter-sensor physical laws: Ohm, torque,
       vibration, thermal coupling).
     - Pure LeJEPA objective:
           L = (1 - lambda) * L_pred + lambda * L_SIGReg
       (no EMA target encoder, no stop-gradient, no waveform decoder).
  3. Unsupervised validation calibration & quantitative verification:
     - Per-channel unsupervised predictive skill R^2_pred (rejects all 32
       unpredictable distractors with zero channel labels).
     - Frozen linear probe R^2 recovering hidden physical states (true load
       torque, shaft power, core temperature, unseen bearing wear severity).
     - Zero-shot Latent Surprise anomaly detection (AUROC, AUPRC, early
       detection latency) vs PCA-SPE and Raw Z-Score baselines.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import time
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from adapters import ChannelNormalizer, SignalEpisode, SlidingWindowDataset


# ---------------------------------------------------------------------------
# 0. Load Phase 0 EppsPulley (Single Source of Truth)
# ---------------------------------------------------------------------------


def _load_phase0_module():
    path = Path(__file__).with_name("01_sigreg_from_scratch.py")
    spec = importlib.util.spec_from_file_location("phase0_sigreg", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_PHASE0 = _load_phase0_module()
EppsPulley = _PHASE0.EppsPulley
effective_rank = _PHASE0.effective_rank


# ---------------------------------------------------------------------------
# 1. Coupled Electro-Mechanical + Thermal Plant Simulator (100 Hz)
# ---------------------------------------------------------------------------


PHYSICAL_CHANNELS = ("omega", "current", "drive_cmd", "vib_env", "temperature")
ACTION_CHANNELS = ("setpoint",)


def _smooth_profile(
    rng: np.random.Generator,
    length: int,
    low: float,
    high: float,
    n_knots: int,
    step_prob: float = 0.35,
) -> np.ndarray:
    """Generate piecewise-smooth / ramp / filtered-step operating profiles."""
    knot_x = np.linspace(0, length - 1, n_knots)
    knot_y = rng.uniform(low, high, size=n_knots)
    t = np.arange(length, dtype=np.float64)

    if rng.random() < step_prob:
        idx = np.searchsorted(knot_x, t, side="right") - 1
        idx = np.clip(idx, 0, n_knots - 1)
        raw = knot_y[idx]
        out = np.empty_like(raw)
        out[0] = raw[0]
        alpha = 0.04
        for k in range(1, length):
            out[k] = (1.0 - alpha) * out[k - 1] + alpha * raw[k]
        return out

    return np.interp(t, knot_x, knot_y)


def _generate_distractors(
    rng: np.random.Generator,
    length: int,
    n_distractors: int,
    dt: float,
) -> np.ndarray:
    """Generate challenging non-physical distractor channels (colored EMI, bursts, jitter)."""
    if n_distractors <= 0:
        return np.zeros((length, 0), dtype=np.float32)

    out = np.empty((length, n_distractors), dtype=np.float32)
    t = np.arange(length, dtype=np.float64) * dt

    for c in range(n_distractors):
        kind = c % 3
        if kind == 0:
            # Medium-band AR(1) colored noise
            rho = rng.uniform(0.30, 0.72)
            sigma = math.sqrt(1.0 - rho * rho)
            eps = rng.normal(0.0, sigma, size=length)
            x = np.empty(length, dtype=np.float64)
            x[0] = rng.normal(0.0, 1.0)
            for k in range(1, length):
                x[k] = rho * x[k - 1] + eps[k]
            out[:, c] = x
        elif kind == 1:
            # Colored noise + random switching EMI impulses
            rho = rng.uniform(0.45, 0.78)
            sigma = math.sqrt(1.0 - rho * rho)
            eps = rng.normal(0.0, sigma, size=length)
            bursts = (rng.random(length) < 0.025) * rng.normal(0.0, 3.2, size=length)
            x = np.empty(length, dtype=np.float64)
            x[0] = 0.0
            for k in range(1, length):
                x[k] = rho * x[k - 1] + eps[k] + bursts[k]
            out[:, c] = x
        else:
            # Uncoupled phase-jittered oscillator (drifting frequency)
            base_freq = rng.uniform(4.0, 22.0)
            freq_rw = np.cumsum(rng.normal(0.0, 0.65, size=length))
            inst_freq = np.clip(base_freq + freq_rw, 2.0, 35.0)
            phase = rng.uniform(0.0, 2.0 * math.pi) + np.cumsum(
                2.0 * math.pi * inst_freq * dt
            )
            amp = 0.7 + 0.4 * np.sin(
                2.0 * math.pi * rng.uniform(0.1, 0.6) * t + rng.uniform(0, 6.28)
            )
            out[:, c] = amp * np.sin(phase) + rng.normal(0.0, 0.35, size=length)

    return out


def simulate_plant_episode(
    rng: np.random.Generator,
    length: int = 2400,
    dt: float = 0.01,
    n_distractors: int = 32,
    regime: str = "healthy",
    fault_type: str | None = None,
    fault_onset: int = 800,
    constant_wear: float = 0.0,
) -> SignalEpisode:
    """Simulate one 100 Hz multi-sensor electro-mechanical + thermal episode."""
    # Physical plant parameters (industrial 24-36 V servo/DC drive)
    r0 = 1.20           # Ohm at T_amb
    alpha_t = 0.0042    # Copper resistance tempco (1/K)
    l_ind = 0.085       # Inductance (H)
    k_e = 0.35          # Back-EMF constant (V*s/rad)
    k_t = 0.24          # Torque constant (N*m/A)
    j_rot = 0.042       # Rotor inertia (kg*m^2)
    b0 = 0.0085         # Baseline viscous damping (N*m*s/rad)
    c_th = 20.0         # Thermal capacitance (J/K)
    t_amb = 25.0        # Ambient temp (C)
    v_max = 36.0        # Drive voltage rail (V)

    if regime == "hard_healthy":
        setpoint = _smooth_profile(rng, length, 13.0, 47.0, n_knots=10, step_prob=0.5)
        load_torque = _smooth_profile(rng, length, 0.22, 1.38, n_knots=9, step_prob=0.45)
    else:
        setpoint = _smooth_profile(rng, length, 12.0, 48.0, n_knots=7, step_prob=0.35)
        load_torque = _smooth_profile(rng, length, 0.20, 1.40, n_knots=7, step_prob=0.30)

    omega = float(setpoint[0] + rng.normal(0.0, 1.0))
    theta = float(rng.uniform(0.0, 2.0 * math.pi))
    temp = float(rng.uniform(30.0, 68.0))
    r_init = r0 * (1.0 + alpha_t * (temp - t_amb))
    current = float((b0 * omega + load_torque[0]) / k_t)
    v_init = float(np.clip(k_e * omega + r_init * current, 0.0, v_max))
    pi_int = v_init

    kp = 1.65
    ki = 11.0
    substeps = 4
    sub_dt = dt / substeps

    obs_phys = np.empty((length, 5), dtype=np.float32)
    act = np.empty((length, 1), dtype=np.float32)
    true_load = np.empty(length, dtype=np.float32)
    true_power = np.empty(length, dtype=np.float32)
    true_temp = np.empty(length, dtype=np.float32)
    true_wear = np.empty(length, dtype=np.float32)
    fault_mask = np.zeros(length, dtype=np.float32)

    bpfo_ratio = 3.56  # Bearing ball-pass frequency outer race (cycles / rev)
    prev_bpfo_phase = bpfo_ratio * theta
    impulse_env = 0.0
    impulse_age = 1.0
    vib_env_state = 0.25

    drop_remaining = 0
    drop_channel = int(rng.integers(0, 2))  # 0=omega or 1=current
    next_drop_step = fault_onset + int(rng.integers(15, 50))

    drift_sign = float(rng.choice([-1.0, 1.0]))

    for k in range(length):
        is_fault = fault_type is not None and k >= fault_onset
        fault_elapsed = max(0, k - fault_onset) * dt

        wear_k = float(constant_wear)
        extra_drag = 0.0
        extra_damping = 0.0

        if is_fault:
            if fault_type == "bearing_impulse_wear":
                wear_k = min(1.0, 0.35 + 0.65 * (fault_elapsed / 1.2))
                extra_damping = 0.0020 * wear_k
                fault_mask[k] = 1.0
            elif fault_type == "sudden_mechanical_drag":
                extra_drag = 0.65
                extra_damping = 0.010
                fault_mask[k] = 1.0
            elif fault_type == "gradual_sensor_bias_drift":
                # Subtle current sensor bias drift well within healthy range (1.0-8.5 A)
                drift_val = 0.16 * fault_elapsed
                if drift_val >= 0.35:
                    fault_mask[k] = 1.0
            elif fault_type == "intermittent_wiring_drop":
                if drop_remaining == 0 and k >= next_drop_step:
                    drop_remaining = int(rng.integers(7, 14))
                    next_drop_step = k + int(rng.integers(55, 110))
                if drop_remaining > 0:
                    fault_mask[k] = 1.0

        err = float(setpoint[k]) - omega
        v_raw = kp * err + pi_int
        v_cmd = float(np.clip(v_raw, 0.0, v_max))
        if (0.0 < v_raw < v_max) or (v_raw >= v_max and err < 0.0) or (v_raw <= 0.0 and err > 0.0):
            pi_int += ki * err * dt

        r_now = r0 * (1.0 + alpha_t * (temp - t_amb))
        tau_l = float(load_torque[k])
        for _ in range(substeps):
            di_dt = (v_cmd - r_now * current - k_e * omega) / l_ind
            current = max(0.0, current + di_dt * sub_dt)

            tau_em = k_t * current
            tau_fric = (b0 + extra_damping) * omega + extra_drag
            domega_dt = (tau_em - tau_fric - tau_l) / j_rot
            omega = max(0.5, omega + domega_dt * sub_dt)
            theta += omega * sub_dt

            p_heat = r_now * (current**2) + 0.012 * (omega**2) + 0.5 * extra_drag * omega
            p_cool = (0.62 + 0.036 * abs(omega)) * (temp - t_amb)
            temp += ((p_heat - p_cool) / c_th) * sub_dt

        bpfo_phase = bpfo_ratio * theta
        if wear_k > 0.0 and int(bpfo_phase / (2.0 * math.pi)) > int(prev_bpfo_phase / (2.0 * math.pi)):
            impulse_env = wear_k * (0.45 + 0.022 * omega) * rng.uniform(0.85, 1.15)
            impulse_age = 0.0
        prev_bpfo_phase = bpfo_phase

        vib_base = 0.12 + 0.018 * omega + 0.22 * tau_l
        vib_harmonic = (0.04 + 0.002 * omega) * math.sin(theta) + 0.025 * math.sin(
            2.0 * theta + 0.45
        )
        vib_bearing = (
            impulse_env
            * math.exp(-impulse_age / 0.025)
            * (0.65 + 0.35 * math.cos(2.0 * math.pi * 24.0 * impulse_age))
        )
        impulse_age += dt
        vib_env_state = 0.72 * vib_env_state + 0.28 * (vib_base + vib_bearing)
        vib_true = vib_env_state + vib_harmonic + 0.55 * vib_bearing

        omega_meas = omega + rng.normal(0.0, 0.22)
        curr_meas = current + rng.normal(0.0, 0.10)
        v_meas = v_cmd + rng.normal(0.0, 0.08)
        vib_meas = vib_true + rng.normal(0.0, 0.045)
        temp_meas = temp + rng.normal(0.0, 0.45)

        if is_fault and fault_type == "gradual_sensor_bias_drift":
            curr_meas += drift_sign * 0.16 * fault_elapsed

        if is_fault and fault_type == "intermittent_wiring_drop" and drop_remaining > 0:
            if drop_channel == 0:
                omega_meas = rng.normal(0.0, 0.15)
            else:
                curr_meas = rng.normal(0.0, 0.08)
            drop_remaining -= 1

        obs_phys[k] = (omega_meas, curr_meas, v_meas, vib_meas, temp_meas)
        act[k] = (setpoint[k],)
        true_load[k] = tau_l + extra_drag
        true_power[k] = omega * (tau_l + extra_drag)
        true_temp[k] = temp
        true_wear[k] = wear_k

    distractors = _generate_distractors(rng, length, n_distractors, dt)
    obs_all = np.concatenate([obs_phys, distractors], axis=1)

    return SignalEpisode(
        obs=obs_all,
        act=act,
        hidden={
            "load_torque": true_load,
            "shaft_power": true_power,
            "core_temp": true_temp,
            "wear_level": true_wear,
        },
        fault_mask=fault_mask,
        meta={
            "regime": regime,
            "fault_type": fault_type or "healthy",
            "fault_onset": fault_onset if fault_type is not None else -1,
            "dt": dt,
        },
    )


# ---------------------------------------------------------------------------
# 2. Spatio-Temporal Channel-Factored LeJEPA (Pure L_pred + lambda * L_SIGReg)
# ---------------------------------------------------------------------------


class GroupedChannelPatchEncoder(nn.Module):
    """Per-channel patch-isolated 1D Conv encoder via fused grouped Conv1D.

    Maps (B, T, C) -> (B, N_p, C, d_c) with zero cross-patch leakage and zero
    cross-channel interference at the encoder stage, preventing slow-channel
    hijacking across multi-timescale physical sensors.
    """

    def __init__(
        self,
        in_channels: int,
        patch_len: int = 8,
        hidden_per_ch: int = 8,
        embed_per_ch: int = 4,
    ) -> None:
        super().__init__()
        if patch_len % 4 != 0:
            raise ValueError(f"patch_len must be divisible by 4, got {patch_len}")
        self.in_channels = int(in_channels)
        self.patch_len = int(patch_len)
        self.embed_per_ch = int(embed_per_ch)
        h = self.in_channels * int(hidden_per_ch)

        # No output LayerNorm: SIGReg shapes each channel's z_{t,c} into N(0, I_{d_c})
        self.net = nn.Sequential(
            nn.Conv1d(self.in_channels, h, kernel_size=3, padding=1, groups=self.in_channels),
            nn.GELU(),
            nn.Conv1d(h, h, kernel_size=3, stride=2, padding=1, groups=self.in_channels),
            nn.GELU(),
            nn.Conv1d(h, h, kernel_size=3, stride=2, padding=1, groups=self.in_channels),
            nn.GELU(),
            nn.Conv1d(
                h,
                self.in_channels * self.embed_per_ch,
                kernel_size=self.patch_len // 4,
                groups=self.in_channels,
            ),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, n_ch = obs.shape
        if seq_len % self.patch_len != 0:
            raise ValueError(f"seq_len {seq_len} not divisible by patch_len {self.patch_len}")
        n_patches = seq_len // self.patch_len
        x = obs.reshape(bsz * n_patches, self.patch_len, n_ch).transpose(1, 2)
        z = self.net(x).squeeze(-1)
        return z.reshape(bsz, n_patches, n_ch, self.embed_per_ch)


class SpatioTemporalActionPredictor(nn.Module):
    """Cross-channel, action-conditioned Transformer predictor over 2D (time x sensor) masks.

    Handles arbitrary boolean masks M of shape (B, N_p, C):
      - Temporal block masks: predicts future/missing timesteps from context + actions.
      - Cross-channel masks: predicts held-out sensors from sibling sensors + actions.
    """

    def __init__(
        self,
        in_channels: int,
        embed_per_ch: int,
        n_patches: int,
        patch_len: int,
        act_dim: int = 1,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.embed_per_ch = int(embed_per_ch)
        self.n_patches = int(n_patches)
        self.patch_len = int(patch_len)
        self.act_dim = int(act_dim)

        # Each channel slot receives [z_visible_or_zero (d_c), is_masked_flag (1)]
        self.in_proj = nn.Linear(in_channels * (embed_per_ch + 1), d_model)
        self.act_proj = nn.Linear(patch_len * act_dim, d_model) if act_dim > 0 else None
        self.pos_emb = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.out_head = nn.Linear(d_model, in_channels * embed_per_ch)

    def forward(
        self,
        z: torch.Tensor,
        mask: torch.Tensor,
        act: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict masked latent slots given z (B, N_p, C, d_c) and mask (B, N_p, C)."""
        bsz, n_patches, n_ch, d_c = z.shape
        mask_f = mask.unsqueeze(-1).to(z.dtype)  # (B, N_p, C, 1)
        z_masked = z * (1.0 - mask_f)
        slot_in = torch.cat([z_masked, mask_f], dim=-1).reshape(
            bsz, n_patches, n_ch * (d_c + 1)
        )

        tokens = self.in_proj(slot_in)
        if self.act_proj is not None and act is not None:
            act_patches = act.reshape(bsz, n_patches, self.patch_len * self.act_dim)
            tokens = tokens + self.act_proj(act_patches)
        tokens = tokens + self.pos_emb[:, :n_patches, :]

        h = self.transformer(tokens)
        out = self.out_head(self.out_norm(h))
        return out.reshape(bsz, n_patches, n_ch, d_c)


class TemporalLeJEPA(nn.Module):
    """Pure LeJEPA for multi-channel signals: single encoder, NO EMA, NO stop-grad, NO decoder."""

    def __init__(
        self,
        in_channels: int,
        act_dim: int = 1,
        window_len: int = 128,
        patch_len: int = 8,
        embed_per_ch: int = 4,
        d_model: int = 128,
        sigreg_slices: int = 64,
        sigreg_lambda: float = 0.05,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.window_len = int(window_len)
        self.patch_len = int(patch_len)
        self.n_patches = self.window_len // self.patch_len
        self.embed_per_ch = int(embed_per_ch)
        self.sigreg_slices = int(sigreg_slices)
        self.sigreg_lambda = float(sigreg_lambda)

        self.encoder = GroupedChannelPatchEncoder(
            in_channels=in_channels,
            patch_len=patch_len,
            hidden_per_ch=8,
            embed_per_ch=embed_per_ch,
        )
        self.predictor = SpatioTemporalActionPredictor(
            in_channels=in_channels,
            embed_per_ch=embed_per_ch,
            n_patches=self.n_patches,
            patch_len=patch_len,
            act_dim=act_dim,
            d_model=d_model,
            n_heads=4,
            n_layers=3,
        )
        self.epps_pulley = EppsPulley(t_max=3.0, n_points=17)

    def sigreg_loss(self, z: torch.Tensor, sample_patches: int = 4) -> torch.Tensor:
        """Vectorized per-channel SIGReg strictly across independent batch dim B."""
        bsz, n_patches, n_ch, d_c = z.shape
        if sample_patches < n_patches:
            idx = torch.randperm(n_patches, device=z.device)[:sample_patches]
            z_sub = z[:, idx, :, :]
        else:
            z_sub = z
        z_flat = z_sub.reshape(bsz, -1, d_c)  # (B, S*C, d_c)
        dirs = torch.randn((d_c, self.sigreg_slices), device=z.device, dtype=z.dtype)
        dirs = F.normalize(dirs, p=2, dim=0, eps=1e-12)
        proj = torch.matmul(z_flat, dirs)  # (B, S*C, M)
        return self.epps_pulley(proj).mean()

    def sample_spatiotemporal_mask(
        self,
        batch_size: int,
        n_mask: int,
        device: torch.device,
        channel_mask_prob: float = 0.25,
    ) -> torch.Tensor:
        """Sample 2D (time x channel) mask: 50% temporal blocks + 50% cross-channel masks."""
        mask = torch.zeros(
            (batch_size, self.n_patches, self.in_channels),
            dtype=torch.bool,
            device=device,
        )
        # First half of batch: contiguous temporal blocks (half causal future, half interior)
        half = batch_size // 2
        if half > 0:
            is_future = torch.rand(half, device=device) < 0.5
            max_int = max(2, self.n_patches - n_mask)
            r_starts = torch.randint(1, max_int, (half,), device=device)
            starts = torch.where(
                is_future,
                torch.full_like(r_starts, self.n_patches - n_mask),
                r_starts,
            )
            pos = torch.arange(self.n_patches, device=device).unsqueeze(0)
            t_mask = (pos >= starts.unsqueeze(1)) & (pos < (starts + n_mask).unsqueeze(1))
            mask[:half] = t_mask.unsqueeze(-1).expand(-1, -1, self.in_channels)

        # Second half of batch: cross-channel masking across the full window (teaches physical laws)
        rem = batch_size - half
        if rem > 0:
            ch_mask = torch.rand((rem, 1, self.in_channels), device=device) < channel_mask_prob
            # Guarantee at least one masked channel per sample
            none_masked = ~ch_mask.any(dim=-1, keepdim=True)
            rand_ch = torch.randint(0, self.in_channels, (rem, 1, 1), device=device)
            fallback = torch.zeros_like(ch_mask).scatter_(-1, rand_ch, True)
            ch_mask = torch.where(none_masked, fallback, ch_mask)
            mask[half:] = ch_mask.expand(-1, self.n_patches, -1)

        return mask

    def forward_loss(
        self,
        obs: torch.Tensor,
        act: torch.Tensor | None = None,
        n_mask: int = 4,
    ) -> dict[str, torch.Tensor]:
        """Pure LeJEPA loss: L = (1 - lambda) * L_pred + lambda * L_SIGReg."""
        z = self.encoder(obs)  # (B, N_p, C, d_c)
        mask = self.sample_spatiotemporal_mask(obs.shape[0], n_mask=n_mask, device=obs.device)
        z_hat = self.predictor(z, mask, act)

        pred_loss = F.mse_loss(z_hat[mask], z[mask])
        sig_loss = self.sigreg_loss(z)
        total = (1.0 - self.sigreg_lambda) * pred_loss + self.sigreg_lambda * sig_loss

        return {
            "loss": total,
            "pred_loss": pred_loss,
            "sigreg_loss": sig_loss,
            "z": z,
        }

    @torch.no_grad()
    def temporal_channel_errors(
        self,
        obs: torch.Tensor,
        act: torch.Tensor | None = None,
        n_future: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Causal future prediction error per channel over last n_future patches.

        Returns:
            max_l2:  (B, C) max per-patch L2 surprise across the future horizon
            mse_c:   (B, C) mean squared error per channel
            z_var_c: (B, C) mean squared target embedding norm per channel
        """
        z = self.encoder(obs)
        mask = torch.zeros(
            (obs.shape[0], self.n_patches, self.in_channels),
            dtype=torch.bool,
            device=obs.device,
        )
        mask[:, -n_future:, :] = True
        z_hat = self.predictor(z, mask, act)

        diff = z_hat[:, -n_future:, :, :] - z[:, -n_future:, :, :]  # (B, n_fut, C, d_c)
        l2_per_patch = diff.norm(p=2, dim=-1)  # (B, n_fut, C)
        max_l2 = l2_per_patch.max(dim=1).values
        mse_c = diff.square().mean(dim=(1, 3))
        z_var_c = z[:, -n_future:, :, :].square().mean(dim=(1, 3))
        return max_l2, mse_c, z_var_c

    @torch.no_grad()
    def cross_channel_errors(
        self,
        obs: torch.Tensor,
        act: torch.Tensor | None,
        channels: Sequence[int],
        n_future: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Leave-one-channel-out latent physics consistency error for selected channels.

        Masks channel c across the entire window and predicts z_{tail, c} purely
        from the remaining channels and control actions. Returns (mean_l2, mse)
        of shape (B, len(channels)).
        """
        z = self.encoder(obs)
        bsz = obs.shape[0]
        k_ch = len(channels)
        if k_ch == 0:
            empty = torch.zeros((bsz, 0), device=obs.device, dtype=z.dtype)
            return empty, empty

        # Batch all leave-one-channel-out queries in one GPU pass
        z_rep = z.unsqueeze(1).expand(bsz, k_ch, self.n_patches, self.in_channels, self.embed_per_ch)
        z_rep = z_rep.reshape(bsz * k_ch, self.n_patches, self.in_channels, self.embed_per_ch)
        act_rep = (
            act.unsqueeze(1).expand(bsz, k_ch, self.window_len, -1).reshape(bsz * k_ch, self.window_len, -1)
            if act is not None
            else None
        )

        mask = torch.zeros(
            (bsz, k_ch, self.n_patches, self.in_channels),
            dtype=torch.bool,
            device=obs.device,
        )
        for idx, ch in enumerate(channels):
            mask[:, idx, :, ch] = True
        mask_flat = mask.reshape(bsz * k_ch, self.n_patches, self.in_channels)

        z_hat_flat = self.predictor(z_rep, mask_flat, act_rep)
        z_hat = z_hat_flat.reshape(bsz, k_ch, self.n_patches, self.in_channels, self.embed_per_ch)

        ch_idx = torch.tensor(channels, device=obs.device, dtype=torch.long)
        k_idx = torch.arange(k_ch, device=obs.device, dtype=torch.long)
        # Keep advanced indices adjacent on (B, n_future, k_ch, C, d_c) -> (B, k_ch, n_future, d_c)
        z_hat_sel = (
            z_hat[:, :, -n_future:, :, :]
            .permute(0, 2, 1, 3, 4)[:, :, k_idx, ch_idx, :]
            .permute(0, 2, 1, 3)
        )
        z_true_sel = z[:, -n_future:, ch_idx, :].permute(0, 2, 1, 3)

        diff = z_hat_sel - z_true_sel
        l2_mean = diff.norm(p=2, dim=-1).mean(dim=-1)  # (B, k_ch)
        mse_val = diff.square().mean(dim=(2, 3))       # (B, k_ch)
        return l2_mean, mse_val


# ---------------------------------------------------------------------------
# 3. Unsupervised Calibration, Baselines, Probes, and Exact Metrics
# ---------------------------------------------------------------------------


class UnsupervisedAnomalyCalibrator:
    """Calibrates per-channel predictive skill & surprise scaling strictly on healthy val data.

    Uses zero channel labels and zero fault labels:
      1. Computes temporal predictability skill R^2_temp[c] on healthy validation windows.
         Unpredictable distractor channels automatically score R^2_temp ~ 0 and get dropped.
      2. For active predictable channels (R^2_temp > skill_floor), also calibrates
         cross-channel physical consistency R^2_cross[c] (catches slow sensor drift).
      3. Standardizes both temporal and cross-channel surprise on healthy validation data.
    """

    def __init__(self, skill_floor: float = 0.15) -> None:
        self.skill_floor = float(skill_floor)
        self.temporal_skill: np.ndarray | None = None
        self.cross_skill: np.ndarray | None = None
        self.active_channels: list[int] = []
        self.temp_mu: np.ndarray | None = None
        self.temp_sd: np.ndarray | None = None
        self.cross_mu: np.ndarray | None = None
        self.cross_sd: np.ndarray | None = None
        self.temp_weights: np.ndarray | None = None
        self.cross_weights: np.ndarray | None = None
        self.threshold_2pct: float = 0.0

    @torch.no_grad()
    def fit(
        self,
        model: TemporalLeJEPA,
        val_ds: SlidingWindowDataset,
        device: torch.device,
        n_future: int = 4,
    ) -> UnsupervisedAnomalyCalibrator:
        model.eval()
        loader = DataLoader(val_ds, batch_size=256, shuffle=False)

        l2_list, mse_list, var_list = [], [], []
        for batch in loader:
            obs = batch["obs"].to(device)
            act = batch["act"].to(device) if "act" in batch else None
            l2_c, mse_c, zv_c = model.temporal_channel_errors(obs, act, n_future=n_future)
            l2_list.append(l2_c.cpu().numpy())
            mse_list.append(mse_c.cpu().numpy())
            var_list.append(zv_c.cpu().numpy())

        l2_t = np.concatenate(l2_list, axis=0)
        mse_t = np.concatenate(mse_list, axis=0)
        var_t = np.concatenate(var_list, axis=0)

        self.temporal_skill = np.clip(
            1.0 - mse_t.mean(axis=0) / np.maximum(var_t.mean(axis=0), 1e-6), 0.0, 1.0
        )
        self.active_channels = [
            int(c) for c, sk in enumerate(self.temporal_skill) if sk >= self.skill_floor
        ]
        if not self.active_channels:
            self.active_channels = [int(np.argmax(self.temporal_skill))]

        # Calibrate cross-channel skill only on unsupervised predictable channels
        cl2_list, cmse_list = [], []
        for batch in loader:
            obs = batch["obs"].to(device)
            act = batch["act"].to(device) if "act" in batch else None
            cl2, cmse = model.cross_channel_errors(obs, act, self.active_channels, n_future=n_future)
            cl2_list.append(cl2.cpu().numpy())
            cmse_list.append(cmse.cpu().numpy())

        cl2_all = np.concatenate(cl2_list, axis=0)
        cmse_all = np.concatenate(cmse_list, axis=0)
        active_var = var_t[:, self.active_channels].mean(axis=0)
        self.cross_skill = np.clip(
            1.0 - cmse_all.mean(axis=0) / np.maximum(active_var, 1e-6), 0.0, 1.0
        )

        # Healthy tail-calibrated standardization (q95 - median) on healthy validation windows:
        # prevents heavy-tailed step-transient channels from inflating the alarm threshold
        active_l2_t = l2_t[:, self.active_channels]
        self.temp_mu = np.median(active_l2_t, axis=0)
        self.temp_sd = np.maximum(
            np.quantile(active_l2_t, 0.95, axis=0) - self.temp_mu,
            1e-3,
        )
        self.cross_mu = np.median(cl2_all, axis=0)
        self.cross_sd = np.maximum(
            np.quantile(cl2_all, 0.95, axis=0) - self.cross_mu,
            1e-3,
        )

        tw = self.temporal_skill[self.active_channels] ** 2
        self.temp_weights = tw / max(float(tw.sum()), 1e-8)
        cw = self.cross_skill**2
        self.cross_weights = cw / max(float(cw.sum()), 1e-8) if float(cw.sum()) > 1e-8 else np.zeros_like(cw)

        val_scores = self._combine(active_l2_t, cl2_all)
        self.threshold_2pct = float(np.quantile(val_scores, 0.98))
        return self

    def _combine(self, active_temp_l2: np.ndarray, cross_l2: np.ndarray) -> np.ndarray:
        assert self.temp_mu is not None and self.temp_sd is not None
        assert self.cross_mu is not None and self.cross_sd is not None
        assert self.temp_weights is not None and self.cross_weights is not None

        z_temp = np.maximum((active_temp_l2 - self.temp_mu) / self.temp_sd, 0.0)
        z_cross = np.maximum((cross_l2 - self.cross_mu) / self.cross_sd, 0.0)

        # Combine RMS-like max-sensitive per-channel surprise (catches single-sensor faults
        # cleanly without averaging them out across healthy sibling channels)
        score_temp = np.sqrt((z_temp**2 * self.temp_weights).sum(axis=1)) + 0.35 * z_temp.max(axis=1)
        score_cross = np.sqrt((z_cross**2 * self.cross_weights).sum(axis=1)) + 0.35 * (
            z_cross * (self.cross_skill >= 0.20)
        ).max(axis=1)
        return 0.5 * score_temp + 0.5 * score_cross

    @torch.no_grad()
    def score_batch(
        self,
        model: TemporalLeJEPA,
        obs: torch.Tensor,
        act: torch.Tensor | None,
        n_future: int = 4,
    ) -> np.ndarray:
        l2_t, _, _ = model.temporal_channel_errors(obs, act, n_future=n_future)
        cl2, _ = model.cross_channel_errors(obs, act, self.active_channels, n_future=n_future)
        return self._combine(
            l2_t[:, self.active_channels].cpu().numpy(),
            cl2.cpu().numpy(),
        )


def fit_ridge_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    alphas: Sequence[float] = (1e-2, 1e-1, 1.0, 10.0, 100.0),
) -> tuple[float, float]:
    """Closed-form Ridge linear probe with internal validation split; returns (R^2, best_alpha)."""
    n = x_train.shape[0]
    split = max(1, int(0.8 * n))
    mean = x_train[:split].mean(axis=0, keepdims=True)
    std = np.maximum(x_train[:split].std(axis=0, keepdims=True), 1e-6)

    def prep(arr: np.ndarray) -> np.ndarray:
        normed = (arr - mean) / std
        return np.concatenate([normed, np.ones((arr.shape[0], 1), dtype=np.float64)], axis=1)

    x_tr = prep(x_train[:split].astype(np.float64))
    y_tr = y_train[:split].astype(np.float64)
    x_va = prep(x_train[split:].astype(np.float64))
    y_va = y_train[split:].astype(np.float64)

    d_aug = x_tr.shape[1]
    reg_eye = np.eye(d_aug, dtype=np.float64)
    reg_eye[-1, -1] = 0.0

    best_alpha = float(alphas[0])
    best_val_mse = float("inf")
    xtx = x_tr.T @ x_tr
    xty = x_tr.T @ y_tr
    for alpha in alphas:
        w = np.linalg.solve(xtx + alpha * reg_eye, xty)
        mse = float(np.mean((x_va @ w - y_va) ** 2))
        if mse < best_val_mse:
            best_val_mse = mse
            best_alpha = float(alpha)

    x_full = prep(x_train.astype(np.float64))
    y_full = y_train.astype(np.float64)
    w_full = np.linalg.solve(x_full.T @ x_full + best_alpha * reg_eye, x_full.T @ y_full)

    x_te = prep(x_test.astype(np.float64))
    y_te = y_test.astype(np.float64)
    preds = x_te @ w_full
    ss_res = float(np.sum((y_te - preds) ** 2))
    ss_tot = float(np.sum((y_te - y_te.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return r2, best_alpha


def compute_auroc_auprc(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Exact ROC-AUC and PR-AUC (average precision) in pure NumPy."""
    y = (np.asarray(y_true) > 0.5).astype(np.int32)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan"), float("nan")

    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]

    tps = np.cumsum(y_sorted)
    fps = np.cumsum(1 - y_sorted)

    tpr = np.concatenate(([0.0], tps / n_pos))
    fpr = np.concatenate(([0.0], fps / n_neg))
    auroc = float(np.trapezoid(tpr, fpr))

    prec = tps / np.maximum(tps + fps, 1)
    auprc = float(np.sum(prec * y_sorted) / n_pos)
    return auroc, auprc


class PCASpeDetector:
    """Classical industrial PCA Squared Prediction Error (SPE) baseline."""

    def __init__(self, n_components: int = 6) -> None:
        self.n_components = int(n_components)
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None

    def fit(self, episodes: Sequence[SignalEpisode], normalizer: ChannelNormalizer) -> PCASpeDetector:
        frames = np.concatenate(
            [normalizer.transform_obs(ep.obs) for ep in episodes], axis=0
        ).astype(np.float64)
        self.mean_ = frames.mean(axis=0, keepdims=True)
        centered = frames - self.mean_
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        self.components_ = vt[: self.n_components]
        return self

    def score_window_tail(self, obs_norm: np.ndarray, tail_len: int) -> np.ndarray:
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("PCASpeDetector not fitted.")
        tail = obs_norm[:, -tail_len:, :].astype(np.float64)
        c = tail - self.mean_
        recon = (c @ self.components_.T) @ self.components_
        resid = np.linalg.norm(c - recon, axis=-1)
        return resid.mean(axis=-1)


@torch.no_grad()
def extract_features_and_targets(
    model: TemporalLeJEPA,
    dataset: SlidingWindowDataset,
    device: torch.device,
    channel_weights: np.ndarray | None = None,
    batch_size: int = 256,
    n_future: int = 4,
) -> dict[str, np.ndarray]:
    """Extract frozen LeJEPA embeddings (weighted by unsupervised skill), raw stats, and targets."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    z_tail_list, raw_tail_list = [], []
    hidden_lists: dict[str, list[np.ndarray]] = {}

    tail_samples = n_future * model.patch_len
    for batch in loader:
        obs = batch["obs"].to(device)
        z = model.encoder(obs)[:, -n_future:, :, :].mean(dim=1).cpu().numpy()  # (B, C, d_c)
        if channel_weights is not None:
            z = z * channel_weights[None, :, None]
        z_tail_list.append(z.reshape(z.shape[0], -1))

        obs_tail = batch["obs"][:, -tail_samples:, :].numpy()
        raw_feat = np.concatenate([obs_tail.mean(axis=1), obs_tail.std(axis=1)], axis=1)
        raw_tail_list.append(raw_feat)

        for k, v in batch.items():
            if k.startswith("hidden_"):
                hidden_lists.setdefault(k, []).append(v.numpy())

    out: dict[str, np.ndarray] = {
        "z": np.concatenate(z_tail_list, axis=0),
        "raw": np.concatenate(raw_tail_list, axis=0),
    }
    for k, vals in hidden_lists.items():
        out[k] = np.concatenate(vals, axis=0)
    return out


@torch.no_grad()
def score_episode(
    model: TemporalLeJEPA,
    calibrator: UnsupervisedAnomalyCalibrator,
    pca_detector: PCASpeDetector,
    ep: SignalEpisode,
    normalizer: ChannelNormalizer,
    window_len: int,
    stride: int,
    n_future: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Run causal sliding-window anomaly scoring on one episode."""
    tail_len = n_future * model.patch_len
    ds = SlidingWindowDataset(
        [ep],
        window_len=window_len,
        stride=stride,
        normalizer=normalizer,
        target_tail_len=tail_len,
    )
    loader = DataLoader(ds, batch_size=256, shuffle=False)
    model.eval()

    jepa_scores, zscore_scores, pca_scores, labels = [], [], [], []
    for batch in loader:
        obs = batch["obs"].to(device)
        act = batch["act"].to(device) if "act" in batch else None
        jepa_scores.append(calibrator.score_batch(model, obs, act, n_future=n_future))

        obs_np = batch["obs"].numpy()
        zscore_scores.append(np.linalg.norm(obs_np[:, -tail_len:, :], axis=-1).mean(axis=-1))
        pca_scores.append(pca_detector.score_window_tail(obs_np, tail_len=tail_len))
        labels.append(batch["fault"].numpy())

    dt = float(ep.meta.get("dt", 0.01))
    end_indices = np.array([start + window_len - 1 for (_, start) in ds.index], dtype=np.int64)
    times = end_indices * dt

    return {
        "time": times,
        "lejepa": np.concatenate(jepa_scores, axis=0),
        "raw_z": np.concatenate(zscore_scores, axis=0),
        "pca_spe": np.concatenate(pca_scores, axis=0),
        "label": np.concatenate(labels, axis=0),
    }


# ---------------------------------------------------------------------------
# 4. Training Loop & Visualization
# ---------------------------------------------------------------------------


def train_lejepa(
    model: TemporalLeJEPA,
    train_ds: SlidingWindowDataset,
    val_ds: SlidingWindowDataset,
    device: torch.device,
    epochs: int = 35,
    batch_size: int = 256,
    lr: float = 2.0e-3,
    n_mask: int = 4,
) -> dict[str, list[float]]:
    """Train TemporalLeJEPA strictly on healthy windows with AdamW + cosine LR."""
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=True, drop_last=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    history: dict[str, list[float]] = {
        "train_pred": [],
        "train_sigreg": [],
        "val_pred": [],
        "val_sigreg": [],
        "ch_eff_rank": [],
        "z_std": [],
    }

    t0 = time.perf_counter()
    print(
        f"\nTraining Spatio-Temporal LeJEPA on {len(train_ds)} healthy windows "
        f"(epochs={epochs}, B={batch_size}, lambda={model.sigreg_lambda})..."
    )
    print(
        f"{'Epoch':>5} | {'TrPred':>8} {'TrSIG':>8} | {'VaPred':>8} {'VaSIG':>8} | "
        f"{'ChRank':>6} {'z_std':>6} | {'Time':>6}"
    )
    print("-" * 74)

    for epoch in range(1, epochs + 1):
        model.train()
        tr_pred, tr_sig, n_steps = 0.0, 0.0, 0
        for batch in train_loader:
            obs = batch["obs"].to(device)
            act = batch["act"].to(device)
            opt.zero_grad()
            out = model.forward_loss(obs, act, n_mask=n_mask)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_pred += float(out["pred_loss"].item())
            tr_sig += float(out["sigreg_loss"].item())
            n_steps += 1
        sched.step()

        model.eval()
        va_pred, va_sig, v_steps = 0.0, 0.0, 0
        z_diag_batch = None
        with torch.no_grad():
            for batch in val_loader:
                obs = batch["obs"].to(device)
                act = batch["act"].to(device)
                out = model.forward_loss(obs, act, n_mask=n_mask)
                va_pred += float(out["pred_loss"].item())
                va_sig += float(out["sigreg_loss"].item())
                v_steps += 1
                if z_diag_batch is None:
                    z_diag_batch = out["z"][:, -1, :, :]  # (B, C, d_c)

        assert z_diag_batch is not None
        # Mean per-channel effective rank across all channels (max = embed_per_ch)
        ch_ranks = [effective_rank(z_diag_batch[:, c, :]) for c in range(min(10, model.in_channels))]
        ch_erank = float(np.mean(ch_ranks))
        z_std = float(z_diag_batch.std(dim=0).mean().item())

        history["train_pred"].append(tr_pred / max(n_steps, 1))
        history["train_sigreg"].append(tr_sig / max(n_steps, 1))
        history["val_pred"].append(va_pred / max(v_steps, 1))
        history["val_sigreg"].append(va_sig / max(v_steps, 1))
        history["ch_eff_rank"].append(ch_erank)
        history["z_std"].append(z_std)

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            elapsed = time.perf_counter() - t0
            print(
                f"{epoch:5d} | {history['train_pred'][-1]:8.4f} {history['train_sigreg'][-1]:8.3f} | "
                f"{history['val_pred'][-1]:8.4f} {history['val_sigreg'][-1]:8.3f} | "
                f"{ch_erank:6.2f} {z_std:6.3f} | {elapsed:5.1f}s"
            )

    return history


def save_phase1_figure(
    out_path: Path,
    history: dict[str, list[float]],
    temporal_skill: np.ndarray,
    n_phys: int,
    probe_table: dict[str, dict[str, float]],
    example_timelines: dict[str, dict[str, np.ndarray]],
    jepa_thresh: float,
    embed_per_ch: int,
) -> None:
    """Save 2x2 summary figure covering training, distractor rejection, probes, and fault timelines."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=140)
    fig.suptitle(
        "Phase 1: Spatio-Temporal Action-Conditioned LeJEPA (Pure L_pred + lambda * SIGReg)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # --- Panel A: Training Dynamics ---
    ax = axes[0, 0]
    ep = np.arange(1, len(history["train_pred"]) + 1)
    ax.plot(ep, history["train_pred"], lw=2.0, color="#2980b9", label="Train Pred MSE")
    ax.plot(ep, history["val_pred"], lw=2.0, ls="--", color="#1abc9c", label="Val Pred MSE")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Latent Prediction MSE", color="#2980b9")
    ax.tick_params(axis="y", labelcolor="#2980b9")
    ax.grid(True, alpha=0.25)

    ax2 = ax.twinx()
    ax2.plot(
        ep,
        history["ch_eff_rank"],
        lw=2.0,
        color="#e67e22",
        label=f"Mean Channel Rank (max={embed_per_ch})",
    )
    ax2.plot(ep, history["val_sigreg"], lw=1.6, ls=":", color="#8e44ad", label="Val SIGReg T_EP")
    ax2.set_ylabel("Channel EffRank / SIGReg T_EP", color="#e67e22")
    ax2.tick_params(axis="y", labelcolor="#e67e22")

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper right")
    ax.set_title("A. Collapse-Free LeJEPA Training Dynamics")

    # --- Panel B: Unsupervised Per-Channel Predictive Skill (Physical vs Distractors) ---
    ax = axes[0, 1]
    idx = np.arange(len(temporal_skill))
    colors = ["#2980b9" if i < n_phys else "#95a5a6" for i in idx]
    ax.bar(idx, temporal_skill, color=colors, width=0.8)
    ax.axvline(n_phys - 0.5, color="#c0392b", ls="--", lw=1.2)
    ax.axhline(0.15, color="#2c3e50", ls=":", lw=1.1, label="Unsupervised Skill Floor (0.15)")
    ax.set_xticks(list(range(n_phys)) + [n_phys + (len(temporal_skill) - n_phys) // 2])
    ax.set_xticklabels(
        ["ω", "i", "u", "vib", "T"] + [f"{len(temporal_skill) - n_phys} Distractor Channels"],
        fontsize=8,
    )
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Healthy Val Latent Predictability (R^2_pred)")
    ax.set_title("B. Unsupervised Distractor Rejection (Zero Channel Labels)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, axis="y", alpha=0.25)

    # --- Panel C: Frozen Linear Probe R^2 ---
    ax = axes[1, 0]
    targets = list(probe_table.keys())
    x_pos = np.arange(len(targets))
    w = 0.26
    vals_jepa = [max(probe_table[t]["LeJEPA"], -0.1) for t in targets]
    vals_raw = [max(probe_table[t]["RawStats"], -0.1) for t in targets]
    vals_rand = [max(probe_table[t]["RandomEnc"], -0.1) for t in targets]

    ax.bar(x_pos - w, vals_jepa, width=w, color="#2980b9", label="Frozen LeJEPA z")
    ax.bar(x_pos, vals_raw, width=w, color="#e67e22", label="Raw Window Mean+Std")
    ax.bar(x_pos + w, vals_rand, width=w, color="#95a5a6", label="Untrained Encoder")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(targets, fontsize=9)
    ax.set_ylim(-0.1, 1.08)
    ax.axhline(0.0, color="#2c3e50", lw=0.8)
    ax.set_ylabel("Held-Out Linear Probe R^2")
    ax.set_title("C. Hidden Physical State Recovery (Frozen Linear Probe)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, axis="y", alpha=0.25)

    # --- Panel D: Zero-Shot Causal Latent Surprise Timelines ---
    ax = axes[1, 1]
    palette = {
        "hard_healthy": ("#27ae60", "Healthy regime shift (neg ctrl)"),
        "bearing_impulse_wear": ("#c0392b", "Bearing impulse wear"),
        "sudden_mechanical_drag": ("#8e44ad", "Sudden mechanical drag"),
        "gradual_sensor_bias_drift": ("#e67e22", "Gradual current drift"),
        "intermittent_wiring_drop": ("#2980b9", "Intermittent wiring drop"),
    }
    for key, (color, label) in palette.items():
        if key not in example_timelines:
            continue
        tl = example_timelines[key]
        ax.plot(tl["time"], np.clip(tl["lejepa"], 0.0, 12.0), lw=1.7, color=color, alpha=0.9, label=label)

    ax.axhline(jepa_thresh, color="#2c3e50", ls="--", lw=1.3, label=f"2% FPR Threshold ({jepa_thresh:.2f})")
    ax.axvline(8.0, color="#7f8c8d", ls=":", lw=1.3, label="Fault onset (t = 8.0 s)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Standardized Latent Surprise")
    ax.set_title("D. Zero-Shot Anomaly Detection Across Unseen Faults")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(True, alpha=0.25)

    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved Phase 1 diagnostic figure to: {out_path}")


# ---------------------------------------------------------------------------
# 5. Main Experiment Pipeline
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 1: Spatio-Temporal Action-Conditioned LeJEPA on a Multi-Sensor Plant."
    )
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-distractors", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--embed-per-ch", type=int, default=4)
    parser.add_argument("--sigreg-lambda", type=float, default=0.05)
    parser.add_argument("--out", type=Path, default=Path("outputs/phase1_temporal_lejepa.png"))
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    window_len = 128
    patch_len = 8
    n_future = 4
    tail_len = n_future * patch_len
    n_phys = len(PHYSICAL_CHANNELS)
    total_obs = n_phys + args.n_distractors

    print("LeJEPA-Signals | Phase 1: Spatio-Temporal Action-Conditioned LeJEPA")
    print(
        f"PyTorch {torch.__version__} | Device: {device} | "
        f"Channels: {n_phys} phys + {args.n_distractors} distractors = {total_obs}"
    )

    # 1. Simulate healthy training, validation, wear-probe, and fault test suites
    train_eps = [
        simulate_plant_episode(rng, length=2400, n_distractors=args.n_distractors, regime="healthy")
        for _ in range(40)
    ]
    val_eps = [
        simulate_plant_episode(rng, length=2400, n_distractors=args.n_distractors, regime="healthy")
        for _ in range(10)
    ]
    wear_levels = np.linspace(0.0, 1.0, 12)
    wear_train_eps = [
        simulate_plant_episode(
            rng, length=1800, n_distractors=args.n_distractors, regime="healthy", constant_wear=float(w)
        )
        for w in wear_levels[::2]
    ]
    wear_test_eps = [
        simulate_plant_episode(
            rng, length=1800, n_distractors=args.n_distractors, regime="healthy", constant_wear=float(w)
        )
        for w in wear_levels[1::2]
    ]

    fault_types = (
        "bearing_impulse_wear",
        "sudden_mechanical_drag",
        "gradual_sensor_bias_drift",
        "intermittent_wiring_drop",
    )
    hard_healthy_eps = [
        simulate_plant_episode(rng, length=2400, n_distractors=args.n_distractors, regime="hard_healthy")
        for _ in range(4)
    ]
    fault_suite: dict[str, list[SignalEpisode]] = {
        ft: [
            simulate_plant_episode(
                rng,
                length=2400,
                n_distractors=args.n_distractors,
                regime="healthy",
                fault_type=ft,
                fault_onset=800,
            )
            for _ in range(4)
        ]
        for ft in fault_types
    }

    # Fit channel normalizer and PCA baseline strictly on healthy training data
    normalizer = ChannelNormalizer().fit(train_eps)
    pca_detector = PCASpeDetector(n_components=6).fit(train_eps, normalizer)

    train_ds = SlidingWindowDataset(
        train_eps, window_len=window_len, stride=10, normalizer=normalizer, target_tail_len=tail_len
    )
    val_ds = SlidingWindowDataset(
        val_eps, window_len=window_len, stride=16, normalizer=normalizer, target_tail_len=tail_len
    )
    probe_train_ds = SlidingWindowDataset(
        train_eps[:12], window_len=window_len, stride=16, normalizer=normalizer, target_tail_len=tail_len
    )
    wear_tr_ds = SlidingWindowDataset(
        wear_train_eps, window_len=window_len, stride=16, normalizer=normalizer, target_tail_len=tail_len
    )
    wear_te_ds = SlidingWindowDataset(
        wear_test_eps, window_len=window_len, stride=16, normalizer=normalizer, target_tail_len=tail_len
    )

    # 2. Build untrained reference model and trained LeJEPA model
    untrained_model = TemporalLeJEPA(
        in_channels=total_obs,
        act_dim=len(ACTION_CHANNELS),
        window_len=window_len,
        patch_len=patch_len,
        embed_per_ch=args.embed_per_ch,
        sigreg_lambda=args.sigreg_lambda,
    ).to(device)

    model = TemporalLeJEPA(
        in_channels=total_obs,
        act_dim=len(ACTION_CHANNELS),
        window_len=window_len,
        patch_len=patch_len,
        embed_per_ch=args.embed_per_ch,
        sigreg_lambda=args.sigreg_lambda,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,} (GroupedChannelPatchEncoder + SpatioTemporalActionPredictor)")

    history = train_lejepa(
        model,
        train_ds=train_ds,
        val_ds=val_ds,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        n_mask=n_future,
    )

    # 3. Unsupervised Healthy Calibration & Distractor Rejection Diagnostic
    calibrator = UnsupervisedAnomalyCalibrator(skill_floor=0.15).fit(
        model, val_ds, device=device, n_future=n_future
    )
    assert calibrator.temporal_skill is not None and calibrator.cross_skill is not None

    print("\n" + "=" * 82)
    print("DIAGNOSTIC 1: Unsupervised Per-Channel Predictive Skill (Zero Channel Labels)")
    print("=" * 82)
    for idx, name in enumerate(PHYSICAL_CHANNELS):
        t_sk = calibrator.temporal_skill[idx]
        c_sk = (
            calibrator.cross_skill[calibrator.active_channels.index(idx)]
            if idx in calibrator.active_channels
            else 0.0
        )
        print(f"  Physical [{name:<11}] : R^2_temporal = {t_sk:.4f} | R^2_cross = {c_sk:.4f}")
    if args.n_distractors > 0:
        dist_sk = calibrator.temporal_skill[n_phys:]
        print(f"  Distractors ({args.n_distractors:2d}ch)     : mean = {dist_sk.mean():.4f} | max = {dist_sk.max():.4f}")
        print(
            f"  Unsupervised active set: {len(calibrator.active_channels)}/{total_obs} channels "
            f"(indices={calibrator.active_channels})"
        )

    # 4. Frozen Linear Probe Evaluation
    print("\n" + "=" * 82)
    print("DIAGNOSTIC 2: Frozen Linear Probe R^2 (Hidden Physical States)")
    print("=" * 82)
    # Weight frozen z by unsupervised temporal predictability skill (suppresses distractors)
    unsupervised_mask = np.where(calibrator.temporal_skill >= 0.15, calibrator.temporal_skill, 0.0)
    f_tr = extract_features_and_targets(model, probe_train_ds, device, unsupervised_mask, n_future=n_future)
    f_te = extract_features_and_targets(model, val_ds, device, unsupervised_mask, n_future=n_future)
    r_tr = extract_features_and_targets(untrained_model, probe_train_ds, device, None, n_future=n_future)
    r_te = extract_features_and_targets(untrained_model, val_ds, device, None, n_future=n_future)

    w_tr = extract_features_and_targets(model, wear_tr_ds, device, unsupervised_mask, n_future=n_future)
    w_te = extract_features_and_targets(model, wear_te_ds, device, unsupervised_mask, n_future=n_future)
    wr_tr = extract_features_and_targets(untrained_model, wear_tr_ds, device, None, n_future=n_future)
    wr_te = extract_features_and_targets(untrained_model, wear_te_ds, device, None, n_future=n_future)

    probe_table: dict[str, dict[str, float]] = {}
    print(f"{'Hidden Target':<18} | {'Frozen LeJEPA':>13} | {'Raw Mean+Std':>12} | {'Untrained Enc':>13}")
    print("-" * 66)

    for key, label in [
        ("hidden_load_torque", "Load Torque"),
        ("hidden_shaft_power", "Shaft Power"),
        ("hidden_core_temp", "Core Temp"),
    ]:
        r2_jepa, _ = fit_ridge_probe(f_tr["z"], f_tr[key], f_te["z"], f_te[key])
        r2_raw, _ = fit_ridge_probe(f_tr["raw"], f_tr[key], f_te["raw"], f_te[key])
        r2_rand, _ = fit_ridge_probe(r_tr["z"], r_tr[key], r_te["z"], r_te[key])
        probe_table[label] = {"LeJEPA": r2_jepa, "RawStats": r2_raw, "RandomEnc": r2_rand}
        print(f"{label:<18} | {r2_jepa:13.4f} | {r2_raw:12.4f} | {r2_rand:13.4f}")

    r2_wj, _ = fit_ridge_probe(w_tr["z"], w_tr["hidden_wear_level"], w_te["z"], w_te["hidden_wear_level"])
    r2_wr, _ = fit_ridge_probe(w_tr["raw"], w_tr["hidden_wear_level"], w_te["raw"], w_te["hidden_wear_level"])
    r2_w0, _ = fit_ridge_probe(wr_tr["z"], wr_tr["hidden_wear_level"], wr_te["z"], wr_te["hidden_wear_level"])
    probe_table["Wear (transfer)"] = {"LeJEPA": r2_wj, "RawStats": r2_wr, "RandomEnc": r2_w0}
    print(f"{'Wear (transfer)':<18} | {r2_wj:13.4f} | {r2_wr:12.4f} | {r2_w0:13.4f}")

    # 5. Zero-Shot Causal Latent Surprise Fault Detection
    print("\n" + "=" * 82)
    print("DIAGNOSTIC 3: Zero-Shot Anomaly Detection (Healthy Regime Shifts vs 4 Unseen Faults)")
    print("=" * 82)

    jepa_thresh = calibrator.threshold_2pct
    hard_scored = [
        score_episode(model, calibrator, pca_detector, ep, normalizer, window_len, 4, n_future, device)
        for ep in hard_healthy_eps
    ]
    hard_jepa = np.concatenate([s["lejepa"] for s in hard_scored])
    hard_raw = np.concatenate([s["raw_z"] for s in hard_scored])
    hard_pca = np.concatenate([s["pca_spe"] for s in hard_scored])
    hard_fpr = float((hard_jepa > jepa_thresh).mean())

    example_timelines: dict[str, dict[str, np.ndarray]] = {"hard_healthy": hard_scored[0]}

    print(f"Calibrated 2% FPR LeJEPA threshold (healthy val): {jepa_thresh:.3f}")
    print(f"Hard healthy regime shift FPR at threshold      : {100.0 * hard_fpr:.2f}%\n")
    print(
        f"{'Fault Scenario':<27} | {'LeJEPA AUC/AP':>14} | {'PCA-SPE AUC/AP':>14} | "
        f"{'Raw-Z AUC/AP':>14} | {'Lat(s)':>6}"
    )
    print("-" * 87)

    all_y, all_jepa, all_pca, all_raw = [], [], [], []
    for ft in fault_types:
        ft_scored = [
            score_episode(model, calibrator, pca_detector, ep, normalizer, window_len, 4, n_future, device)
            for ep in fault_suite[ft]
        ]
        example_timelines[ft] = ft_scored[0]

        ft_y = np.concatenate([np.zeros_like(hard_jepa)] + [s["label"] for s in ft_scored])
        ft_j = np.concatenate([hard_jepa] + [s["lejepa"] for s in ft_scored])
        ft_p = np.concatenate([hard_pca] + [s["pca_spe"] for s in ft_scored])
        ft_r = np.concatenate([hard_raw] + [s["raw_z"] for s in ft_scored])

        auc_j, ap_j = compute_auroc_auprc(ft_y, ft_j)
        auc_p, ap_p = compute_auroc_auprc(ft_y, ft_p)
        auc_r, ap_r = compute_auroc_auprc(ft_y, ft_r)

        latencies = []
        for s in ft_scored:
            after_onset = (s["time"] >= 8.0) & (s["lejepa"] > jepa_thresh)
            if np.any(after_onset):
                first_t = float(s["time"][np.argmax(after_onset)])
                latencies.append(max(0.0, first_t - 8.0))
        lat_str = f"{np.mean(latencies):6.2f}" if latencies else "  miss"

        print(
            f"{ft:<27} | {auc_j:6.4f} / {ap_j:5.3f} | {auc_p:6.4f} / {ap_p:5.3f} | "
            f"{auc_r:6.4f} / {ap_r:5.3f} | {lat_str}"
        )

        all_y.append(np.concatenate([s["label"] for s in ft_scored]))
        all_jepa.append(np.concatenate([s["lejepa"] for s in ft_scored]))
        all_pca.append(np.concatenate([s["pca_spe"] for s in ft_scored]))
        all_raw.append(np.concatenate([s["raw_z"] for s in ft_scored]))

    pool_y = np.concatenate([np.zeros_like(hard_jepa)] + all_y)
    pool_j = np.concatenate([hard_jepa] + all_jepa)
    pool_p = np.concatenate([hard_pca] + all_pca)
    pool_r = np.concatenate([hard_raw] + all_raw)
    o_auc_j, o_ap_j = compute_auroc_auprc(pool_y, pool_j)
    o_auc_p, o_ap_p = compute_auroc_auprc(pool_y, pool_p)
    o_auc_r, o_ap_r = compute_auroc_auprc(pool_y, pool_r)
    print("-" * 87)
    print(
        f"{'OVERALL (All 4 Faults)':<27} | {o_auc_j:6.4f} / {o_ap_j:5.3f} | "
        f"{o_auc_p:6.4f} / {o_ap_p:5.3f} | {o_auc_r:6.4f} / {o_ap_r:5.3f} |"
    )

    if not args.no_plot:
        save_phase1_figure(
            out_path=args.out,
            history=history,
            temporal_skill=calibrator.temporal_skill,
            n_phys=n_phys,
            probe_table=probe_table,
            example_timelines=example_timelines,
            jepa_thresh=jepa_thresh,
            embed_per_ch=args.embed_per_ch,
        )


if __name__ == "__main__":
    main()
