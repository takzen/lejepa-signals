"""Phase 4: Live Desk Hardware Rig — ATxmega256A3BU Xplained (USB CDC, Stage 4A).

Runs end-to-end real-time self-supervised LeJEPA representation learning and
zero-shot anomaly detection directly on live ATxmega256A3BU electronics at 50 Hz
over native USB CDC (zero extra hardware components):
  - Known excitation action u_t : PE4 LCD backlight PWM (0..255)
  - Physical channels           : PA0 onboard TEMT6000 light sensor, PA1 NTC thermistor
  - Hardware distractors        : PA2..PA5 floating/auxiliary silicon ADC channels

Workflow:
  1. Live Healthy Acquisition (40 s @ 50 Hz = 2,000 real frames from COM port)
     sweeping PE4 PWM across sines, ramps, steps, and smooth random trajectories.
     Saved to data/xmega/live_session.npz for optional offline replay (--replay).
  2. Fast Pure-PyTorch LeJEPA Training on RTX 4060 (~15 s) strictly on healthy
     live frames: L = (1 - lambda) * L_pred + lambda * L_SIGReg (no EMA, no
     stop-grad, no decoder).
  3. Unsupervised Hardware Channel Discovery (R^2_pred on healthy val): proves
     on real silicon that LeJEPA identifies the coupled physical loop (PA0) and
     rejects floating ADC noise pins (PA2..PA5) with zero channel labels.
  4. Live Closed-Loop Hardware Verification (32 s continuous @ 50 Hz using
     OnlineWindowBuffer + real-time GPU inference):
       - Segment 1 (8 s): Unseen healthy fast PWM chirp/steps (negative control)
       - Segment 2 (8 s): Live actuator brownout / 50% gain drop on PE4
       - Segment 3 (8 s): Live stuck / distorted PWM driver on PE4
       - Segment 4 (8 s): Live intermittent PWM wiring dropouts on PE4
     Optionally followed by --interactive mode for live hand-shadow (PA0) and
     finger-heat (PA1 NTC) desk testing with a real-time console alarm meter.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from adapters import (
    XMEGA_CHANNELS,
    ChannelNormalizer,
    OnlineWindowBuffer,
    SignalEpisode,
    SlidingWindowDataset,
    XMegaCDCClient,
)


# ---------------------------------------------------------------------------
# 0. Load Phase 0 & 1 Shared Primitives
# ---------------------------------------------------------------------------


def _load_script_module(filename: str, mod_name: str):
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_P0 = _load_script_module("01_sigreg_from_scratch.py", "phase0_sigreg")
_P1 = _load_script_module("02_temporal_lejepa.py", "phase1_lejepa")

effective_rank = _P0.effective_rank
TemporalLeJEPA = _P1.TemporalLeJEPA
compute_auroc_auprc = _P1.compute_auroc_auprc


# ---------------------------------------------------------------------------
# 1. Rich Multi-Regime Healthy Excitation Profiles for PE4 PWM
# ---------------------------------------------------------------------------


def make_healthy_pwm_schedule(n_steps: int, dt: float, seed: int = 42) -> np.ndarray:
    """Diverse healthy PWM profile covering sines, ramps, steps, and smooth splines."""
    rng = np.random.default_rng(seed)
    u = np.zeros(n_steps, dtype=np.float32)
    q = n_steps // 4
    t = np.arange(n_steps, dtype=np.float64) * dt

    # Quarter 1: multi-frequency smooth sine sweep
    t1 = t[:q]
    u[:q] = 127.5 + 115.0 * np.sin(2.0 * math.pi * (0.28 + 0.045 * t1) * t1)

    # Quarter 2: triangle ramps + dwell plateaus
    t2 = np.linspace(0.0, 1.0, q)
    u[q : 2 * q] = 250.0 * np.abs(2.0 * ((t2 * 3.5) % 1.0) - 1.0)

    # Quarter 3: multi-level recipe steps (low-pass smoothed slightly)
    levels = rng.choice([0.0, 45.0, 95.0, 155.0, 210.0, 255.0], size=18)
    step_raw = np.repeat(levels, max(1, q // len(levels) + 1))[:q]
    val = float(step_raw[0])
    for i in range(q):
        val = 0.72 * val + 0.28 * float(step_raw[i])
        u[2 * q + i] = val

    # Quarter 4: smooth random spline spanning [0, 255]
    rem = n_steps - 3 * q
    knots_x = np.linspace(0, rem - 1, 22)
    knots_y = rng.uniform(0.0, 255.0, size=22)
    u[3 * q :] = np.interp(np.arange(rem), knots_x, knots_y)

    return np.clip(u, 0.0, 255.0).astype(np.float32)


def make_verification_schedules(
    seg_steps: int, dt: float, seed: int = 123
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[str, int, int]]]:
    """Build 4 consecutive 8-second live test segments (commanded u, physical hw u, fault_mask).

    Notice: for faults 2-4, the commanded action u_cmd moves smoothly across normal
    healthy range [0..255] while physical PE4 PWM experiences real hardware fault
    distortions (brownout, stuck driver, intermittent wiring drop).
    """
    total = 4 * seg_steps
    t = np.arange(total, dtype=np.float64) * dt
    # Unseen rich healthy command waveform across all 4 segments
    u_cmd = 127.5 + 95.0 * np.sin(2.0 * math.pi * 0.42 * t) + 32.0 * np.cos(2.0 * math.pi * 1.15 * t)
    u_cmd = np.clip(u_cmd, 0.0, 255.0).astype(np.float32)

    u_hw = u_cmd.copy()
    fault_mask = np.zeros(total, dtype=np.float32)
    segments = [
        ("Healthy sweep (unseen)", 0, seg_steps),
        ("Actuator brownout (45%)", seg_steps, 2 * seg_steps),
        ("Stuck / distorted PWM", 2 * seg_steps, 3 * seg_steps),
        ("Intermittent PWM drop", 3 * seg_steps, 4 * seg_steps),
    ]

    # Segment 2: 45% actuator gain drop / supply brownout
    s1, e1 = segments[1][1], segments[1][2]
    u_hw[s1:e1] = 0.45 * u_cmd[s1:e1]
    fault_mask[s1:e1] = 1.0

    # Segment 3: Stuck driver at mid-duty (120) with brief inverted glitch
    s2, e2 = segments[2][1], segments[2][2]
    u_hw[s2:e2] = 120.0
    mid = (s2 + e2) // 2
    u_hw[mid : mid + 40] = 255.0 - u_cmd[mid : mid + 40]
    fault_mask[s2:e2] = 1.0

    # Segment 4: Intermittent 12-sample (240 ms) PWM wiring dropouts every ~0.9 s
    s3, e3 = segments[3][1], segments[3][2]
    rng = np.random.default_rng(seed)
    k = s3 + 20
    while k < e3 - 12:
        drop_len = int(rng.integers(10, 16))
        u_hw[k : min(e3, k + drop_len)] = 0.0
        fault_mask[k : min(e3, k + drop_len)] = 1.0
        k += int(rng.integers(38, 62))

    return u_cmd, u_hw, fault_mask, segments


# ---------------------------------------------------------------------------
# 2. Fast GPU Training & Unsupervised Hardware Calibration
# ---------------------------------------------------------------------------


def causal_context_center(
    obs: torch.Tensor, act: torch.Tensor, ctx_len: int = 48
) -> tuple[torch.Tensor, torch.Tensor]:
    """Subtract strictly-past context mean (0..ctx_len) for invariance to slow ambient drift.

    Makes physical transfer relationships (e.g., PA0 = a(t) + b * PE4) exact across
    changing room daylight and slow PCB self-heating with zero future leakage.
    """
    obs_c = obs - obs[:, :ctx_len, :].mean(dim=1, keepdim=True)
    act_c = act - act[:, :ctx_len, :].mean(dim=1, keepdim=True)
    return obs_c, act_c


def stack_windows_gpu(
    ds: SlidingWindowDataset, device: torch.device, ctx_len: int = 48
) -> tuple[torch.Tensor, torch.Tensor]:
    n = len(ds)
    t_len = ds.window_len
    c_obs = ds.episodes[0].n_obs
    c_act = ds.episodes[0].n_act
    obs = np.empty((n, t_len, c_obs), dtype=np.float32)
    act = np.empty((n, t_len, c_act), dtype=np.float32)
    for i, (ep_idx, start) in enumerate(ds.index):
        ep = ds.episodes[ep_idx]
        obs[i] = ep.obs[start : start + t_len]
        assert ep.act is not None
        act[i] = ep.act[start : start + t_len]
    return causal_context_center(
        torch.from_numpy(obs).to(device),
        torch.from_numpy(act).to(device),
        ctx_len=ctx_len,
    )


class HardwareTemporalLeJEPA(TemporalLeJEPA):
    """Lightweight Temporal LeJEPA tuned for short (30-60 s) real-hardware captures.

    Uses pure temporal block/future masking so the predictor observes the current
    ambient baseline (e.g., room daylight offset) from past context patches and
    predicts future latent states purely from learned physical dynamics + action u.
    """

    def __init__(
        self,
        in_channels: int,
        act_dim: int = 1,
        window_len: int = 64,
        patch_len: int = 8,
        embed_per_ch: int = 2,
        d_model: int = 64,
        sigreg_slices: int = 64,
        sigreg_lambda: float = 0.03,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            act_dim=act_dim,
            window_len=window_len,
            patch_len=patch_len,
            embed_per_ch=embed_per_ch,
            d_model=d_model,
            sigreg_slices=sigreg_slices,
            sigreg_lambda=sigreg_lambda,
        )
        # Lighter 2-layer Transformer avoids memorizing a single 40 s desk recording
        self.predictor = _P1.SpatioTemporalActionPredictor(
            in_channels=in_channels,
            embed_per_ch=embed_per_ch,
            n_patches=self.n_patches,
            patch_len=patch_len,
            act_dim=act_dim,
            d_model=d_model,
            n_heads=4,
            n_layers=2,
        )

    def forward_loss(
        self,
        obs: torch.Tensor,
        act: torch.Tensor | None = None,
        n_mask: int = 2,
    ) -> dict[str, torch.Tensor]:
        z = self.encoder(obs)
        bsz = obs.shape[0]
        # 75% causal future horizon + 25% interior temporal blocks
        is_fut = torch.rand(bsz, device=obs.device) < 0.75
        max_int = max(2, self.n_patches - n_mask)
        r_st = torch.randint(1, max_int, (bsz,), device=obs.device)
        starts = torch.where(is_fut, torch.full_like(r_st, self.n_patches - n_mask), r_st)
        pos = torch.arange(self.n_patches, device=obs.device).unsqueeze(0)
        t_mask = (pos >= starts.unsqueeze(1)) & (pos < (starts + n_mask).unsqueeze(1))
        mask = t_mask.unsqueeze(-1).expand(-1, -1, self.in_channels)

        z_hat = self.predictor(z, mask, act)
        pred_loss = F.mse_loss(z_hat[mask], z[mask])
        sig_loss = self.sigreg_loss(z, sample_patches=4)
        total = (1.0 - self.sigreg_lambda) * pred_loss + self.sigreg_lambda * sig_loss
        return {"loss": total, "pred_loss": pred_loss, "sigreg_loss": sig_loss, "z": z}


def train_live_lejepa(
    train_obs: torch.Tensor,
    train_act: torch.Tensor,
    val_obs: torch.Tensor,
    val_act: torch.Tensor,
    device: torch.device,
    window_len: int = 64,
    patch_len: int = 8,
    steps: int = 500,
    batch_size: int = 128,
    sigreg_lambda: float = 0.03,
    seed: int = 42,
) -> tuple[HardwareTemporalLeJEPA, dict[str, list[float]]]:
    """Train pure TemporalLeJEPA on live healthy ATxmega stream (~8 s on RTX 4060)."""
    torch.manual_seed(seed)
    n_channels = train_obs.shape[-1]
    model = HardwareTemporalLeJEPA(
        in_channels=n_channels,
        act_dim=train_act.shape[-1],
        window_len=window_len,
        patch_len=patch_len,
        embed_per_ch=2,
        d_model=64,
        sigreg_slices=64,
        sigreg_lambda=sigreg_lambda,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    gen = torch.Generator(device=device).manual_seed(seed + 7)

    n_tr = train_obs.shape[0]
    hist = {"step": [], "pred": [], "sigreg": [], "rank": []}
    t0 = time.perf_counter()

    print(
        f"\nTraining live TemporalLeJEPA on {n_tr} real ATxmega healthy windows "
        f"(steps={steps}, B={batch_size}, lambda={sigreg_lambda})...",
        flush=True,
    )
    for step in range(1, steps + 1):
        model.train()
        idx = torch.randint(0, n_tr, (batch_size,), device=device, generator=gen)
        opt.zero_grad(set_to_none=True)
        out = model.forward_loss(train_obs[idx], train_act[idx], n_mask=2)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step == 1 or step % 100 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                z_v = model.encoder(val_obs[: min(256, len(val_obs))])[:, -1, :, :]
                rk = float(np.mean([effective_rank(z_v[:, c, :]) for c in range(n_channels)]))
            hist["step"].append(step)
            hist["pred"].append(float(out["pred_loss"].item()))
            hist["sigreg"].append(float(out["sigreg_loss"].item()))
            hist["rank"].append(rk)
            print(
                f"  step {step:4d}/{steps} | pred={hist['pred'][-1]:.4f} "
                f"| sig={hist['sigreg'][-1]:6.3f} | ChRank={rk:4.2f}/2 | {time.perf_counter()-t0:4.1f}s",
                flush=True,
            )

    return model, hist


class LiveHardwareCalibrator:
    """Unsupervised per-channel predictability calibration on healthy ATxmega val windows."""

    def __init__(self, skill_floor: float = 0.20, n_future: int = 2) -> None:
        self.skill_floor = float(skill_floor)
        self.n_future = int(n_future)
        self.temporal_skill: np.ndarray | None = None
        self.active_channels: list[int] = []
        self.mu: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        self.weights: np.ndarray | None = None
        self.thresh_98: float = 0.0

    @torch.no_grad()
    def fit(
        self, model: TemporalLeJEPA, val_obs: torch.Tensor, val_act: torch.Tensor
    ) -> LiveHardwareCalibrator:
        model.eval()
        l2_c, mse_c, _ = model.temporal_channel_errors(val_obs, val_act, n_future=self.n_future)
        z_all = model.encoder(val_obs)[:, -self.n_future :, :, :]
        # Exact centered variance per channel
        z_np = z_all.cpu().numpy()
        var_c = z_np.var(axis=(0, 1)).mean(axis=-1)
        mse_np = mse_c.cpu().numpy().mean(axis=0)
        l2_np = l2_c.cpu().numpy()

        self.temporal_skill = np.clip(1.0 - mse_np / np.maximum(var_c, 1e-6), 0.0, 1.0)
        self.active_channels = [
            int(c) for c, sk in enumerate(self.temporal_skill) if sk >= self.skill_floor
        ]
        if not self.active_channels:
            self.active_channels = [int(np.argmax(self.temporal_skill))]

        act_l2 = l2_np[:, self.active_channels]
        self.mu = np.median(act_l2, axis=0)
        self.scale = np.maximum(np.quantile(act_l2, 0.95, axis=0) - self.mu, 1e-3)
        w = self.temporal_skill[self.active_channels] ** 2
        self.weights = w / max(float(w.sum()), 1e-8)

        val_scores = self._score_from_l2(act_l2)
        self.thresh_98 = float(np.quantile(val_scores, 0.98))
        return self

    def _score_from_l2(self, active_l2: np.ndarray) -> np.ndarray:
        assert self.mu is not None and self.scale is not None and self.weights is not None
        z = np.maximum((active_l2 - self.mu) / self.scale, 0.0)
        return np.sqrt((z**2 * self.weights).sum(axis=1)) + 0.35 * z.max(axis=1)

    @torch.no_grad()
    def score_window(
        self, model: TemporalLeJEPA, obs_t: torch.Tensor, act_t: torch.Tensor
    ) -> float:
        l2_c, _, _ = model.temporal_channel_errors(obs_t, act_t, n_future=self.n_future)
        act_l2 = l2_c[:, self.active_channels].cpu().numpy()
        return float(self._score_from_l2(act_l2)[0])


# ---------------------------------------------------------------------------
# 3. Live & Replay Closed-Loop Scoring + Optional Interactive Desk Loop
# ---------------------------------------------------------------------------


def run_online_scoring(
    model: TemporalLeJEPA,
    cal: LiveHardwareCalibrator,
    normalizer: ChannelNormalizer,
    obs_stream: np.ndarray,
    act_stream: np.ndarray,
    window_len: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Stream samples one-by-one through OnlineWindowBuffer (identical to live deployment)."""
    buf = OnlineWindowBuffer(
        window_len=window_len,
        n_obs=obs_stream.shape[1],
        n_act=act_stream.shape[1],
        normalizer=normalizer,
    )
    model.eval()
    n = len(obs_stream)
    jepa_scores = np.zeros(n, dtype=np.float32)
    raw_pa0_z = np.zeros(n, dtype=np.float32)
    raw_all_z = np.zeros(n, dtype=np.float32)

    infer_times_ms = []
    for k in range(n):
        buf.push(obs_stream[k], act_stream[k])
        if not buf.is_ready:
            continue
        obs_t, act_t = buf.get_tensors(device=device)
        assert act_t is not None
        obs_c, act_c = causal_context_center(obs_t, act_t, ctx_len=window_len - 16)
        t0 = time.perf_counter()
        jepa_scores[k] = cal.score_window(model, obs_c, act_c)
        if device.type == "cuda":
            torch.cuda.synchronize()
        infer_times_ms.append((time.perf_counter() - t0) * 1000.0)

        # Baselines on the same normalized tail (last 16 samples = 2 future patches)
        tail = obs_t[0, -16:, :].cpu().numpy()
        raw_pa0_z[k] = float(np.abs(tail[:, 0]).mean())
        raw_all_z[k] = float(np.linalg.norm(tail, axis=-1).mean())

    mean_ms = float(np.mean(infer_times_ms)) if infer_times_ms else 0.0
    return jepa_scores, raw_pa0_z, raw_all_z, mean_ms


def run_interactive_desk_loop(
    client: XMegaCDCClient,
    model: TemporalLeJEPA,
    cal: LiveHardwareCalibrator,
    normalizer: ChannelNormalizer,
    window_len: int,
    sample_hz: float,
    duration_sec: float,
    device: torch.device,
) -> None:
    """Interactive live anomaly meter: cover PA0 light sensor, shine light, or warm PA1 NTC."""
    print("\n" + "=" * 84)
    print(f"INTERACTIVE LIVE DESK MODE ({duration_sec:.0f} s @ {sample_hz:.0f} Hz on {client.port})")
    print("  Try covering PA0 light sensor with your hand, shining a phone light, or touching PA1 NTC!")
    print("=" * 84)

    dt = 1.0 / sample_hz
    n_steps = int(duration_sec * sample_hz)
    buf = OnlineWindowBuffer(window_len, 6, 1, normalizer)
    ntc_base = float(normalizer.obs_mean[1]) if normalizer.obs_mean is not None else 1412.0

    t0 = time.perf_counter()
    for k in range(n_steps):
        t_rel = k * dt
        u_cmd = int(np.clip(round(127.5 + 115.0 * math.sin(2.0 * math.pi * 0.35 * t_rel)), 0, 255))
        u_hw, adc = client.step_pwm(u_cmd)
        buf.push(adc, np.array([float(u_hw)], dtype=np.float32))

        if buf.is_ready and k % 5 == 0:  # Refresh terminal at 10 Hz
            obs_t, act_t = buf.get_tensors(device=device)
            assert act_t is not None
            obs_c, act_c = causal_context_center(obs_t, act_t, ctx_len=window_len - 16)
            score = cal.score_window(model, obs_c, act_c)
            ntc_delta = float(adc[1] - ntc_base)
            ratio = min(score / max(cal.thresh_98, 1e-4), 3.0)
            bar_n = int(round(ratio * 10))
            bar = "#" * min(bar_n, 30) + "." * max(0, 30 - bar_n)
            status = "ANOMALY!" if score > cal.thresh_98 * 1.15 else "OK      "
            print(
                f"\r  t={t_rel:5.1f}s | PWM={u_hw:3d} | PA0={adc[0]:4.0f} | "
                f"PA1_d={ntc_delta:+5.1f} | Surp={score:5.2f} [{bar}] {status}",
                end="",
                flush=True,
            )

        rem = t0 + (k + 1) * dt - time.perf_counter()
        if rem > 0.0:
            time.sleep(rem)
    print("\nInteractive live session complete.")


# ---------------------------------------------------------------------------
# 4. Visualization
# ---------------------------------------------------------------------------


def save_phase4_figure(
    out_path: Path,
    healthy_ep: SignalEpisode,
    temporal_skill: np.ndarray,
    verif_obs: np.ndarray,
    verif_u_cmd: np.ndarray,
    verif_u_hw: np.ndarray,
    jepa_scores: np.ndarray,
    raw_pa0_z: np.ndarray,
    raw_all_z: np.ndarray,
    fault_mask: np.ndarray,
    segments: list[tuple[str, int, int]],
    thresh: float,
    dt: float,
    window_len: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=140)
    fig.suptitle(
        "Phase 4: Live ATxmega256A3BU Xplained Hardware-in-the-Loop LeJEPA (50 Hz USB CDC)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # --- Panel A: Real Healthy Hardware Signals (first 12 s) ---
    ax = axes[0, 0]
    n_show = min(600, healthy_ep.length)
    t_h = np.arange(n_show) * dt
    assert healthy_ep.act is not None
    ax.plot(t_h, healthy_ep.obs[:n_show, 0], lw=1.6, color="#2980b9", label="PA0 Light Sensor (ADC)")
    ax.plot(t_h, healthy_ep.obs[:n_show, 2] - 1050, lw=0.9, alpha=0.6, color="#95a5a6", label="PA2..PA5 Floating ADC (shifted)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("ADC Counts (12-bit)", color="#2980b9")
    ax.tick_params(axis="y", labelcolor="#2980b9")
    ax.grid(True, alpha=0.25)

    ax2 = ax.twinx()
    ax2.plot(t_h, healthy_ep.act[:n_show, 0], lw=1.4, ls="--", color="#e67e22", label="PE4 PWM Command (0..255)")
    ax2.set_ylabel("PE4 Backlight PWM", color="#e67e22")
    ax2.tick_params(axis="y", labelcolor="#e67e22")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=8, loc="upper right")
    ax.set_title("A. Live ATxmega Healthy Stream (PE4 PWM -> PA0 Optical Loop)")

    # --- Panel B: Unsupervised Silicon Channel Discovery ---
    ax = axes[0, 1]
    idx = np.arange(len(temporal_skill))
    cols = ["#2980b9" if sk >= 0.35 else "#95a5a6" for sk in temporal_skill]
    ax.bar(idx, temporal_skill, color=cols, width=0.65)
    ax.axhline(0.35, color="#c0392b", ls="--", lw=1.2, label="Unsupervised Skill Floor (0.35)")
    ax.set_xticks(idx)
    ax.set_xticklabels(XMEGA_CHANNELS, fontsize=8.5, rotation=15)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Healthy Val Latent Predictability (R^2_pred)")
    ax.set_title("B. Unsupervised Real-Silicon Channel Discovery (Zero Labels)")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(True, axis="y", alpha=0.25)

    # --- Panel C: Continuous Live 32-second Hardware Verification Timeline ---
    ax = axes[1, 0]
    t_v = np.arange(len(jepa_scores)) * dt
    valid = np.arange(len(jepa_scores)) >= window_len
    ax.plot(t_v[valid], np.clip(jepa_scores[valid], 0.0, 18.0), lw=1.8, color="#2980b9", label="LeJEPA Latent Surprise")
    ax.axhline(thresh, color="#2c3e50", ls="--", lw=1.3, label=f"2% FPR Threshold ({thresh:.2f})")

    shade_colors = ("#27ae60", "#e67e22", "#c0392b", "#8e44ad")
    for (seg_name, s_idx, e_idx), sc in zip(segments, shade_colors):
        ax.axvspan(s_idx * dt, e_idx * dt, color=sc, alpha=0.10)
        ax.axvline(s_idx * dt, color="#7f8c8d", ls=":", lw=1.0)
        ax.text(
            0.5 * (s_idx + e_idx) * dt,
            17.2,
            seg_name.split("(")[0].strip(),
            ha="center",
            va="top",
            fontsize=7.5,
            fontweight="bold",
            color=sc,
        )
    ax.set_xlim(window_len * dt, len(jepa_scores) * dt)
    ax.set_ylim(0.0, 18.2)
    ax.set_xlabel("Live Hardware Time (s)")
    ax.set_ylabel("Standardized Latent Surprise")
    ax.set_title("C. Real-Time Live Anomaly Detection on ATxmega256A3BU")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 0.90))
    ax.grid(True, alpha=0.25)

    # --- Panel D: ROC Curve on Live Hardware (LeJEPA vs Raw Thresholds) ---
    ax = axes[1, 1]
    y_ev = fault_mask[valid]
    for label, sc, col, lw in [
        ("LeJEPA Latent Surprise", jepa_scores[valid], "#2980b9", 2.4),
        ("Raw PA0 Z-Score", raw_pa0_z[valid], "#e67e22", 1.8),
        ("Raw All-6ch Z-Score", raw_all_z[valid], "#95a5a6", 1.8),
    ]:
        auc, ap = compute_auroc_auprc(y_ev, sc)
        order = np.argsort(-sc, kind="mergesort")
        ys = (y_ev[order] > 0.5).astype(np.int32)
        tps = np.cumsum(ys)
        fps = np.cumsum(1 - ys)
        tpr = np.concatenate(([0.0], tps / max(ys.sum(), 1)))
        fpr = np.concatenate(([0.0], fps / max((1 - ys).sum(), 1)))
        ax.plot(fpr, tpr, lw=lw, color=col, label=f"{label} (AUC={auc:.3f}, AP={ap:.3f})")

    ax.plot([0, 1], [0, 1], "k:", lw=1.0, alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("D. Live Hardware ROC: Dynamics-Aware LeJEPA vs Raw Thresholds")
    ax.legend(fontsize=8.5, loc="lower right")
    ax.grid(True, alpha=0.25)

    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved Phase 4 live hardware figure to: {out_path}", flush=True)


# ---------------------------------------------------------------------------
# 5. CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 4: Live ATxmega256A3BU Xplained USB CDC LeJEPA Desk Rig."
    )
    parser.add_argument("--port", type=str, default="auto", help="COM port (default: auto-detect VID 0x03EB).")
    parser.add_argument("--hz", type=float, default=50.0, help="Live DAQ sample rate in Hz (default: 50).")
    parser.add_argument("--collect-sec", type=float, default=40.0, help="Healthy baseline capture duration (s).")
    parser.add_argument("--seg-sec", type=float, default=8.0, help="Duration of each live test segment (s).")
    parser.add_argument("--steps", type=int, default=500, help="LeJEPA GPU training steps.")
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-data", type=Path, default=Path("data/xmega/live_session.npz"))
    parser.add_argument("--replay", type=Path, default=None, help="Replay previously saved .npz session offline.")
    parser.add_argument("--interactive", action="store_true", help="Run interactive desk anomaly meter after tests.")
    parser.add_argument("--interactive-sec", type=float, default=25.0)
    parser.add_argument("--out", type=Path, default=Path("outputs/phase4_xmega_live.png"))
    parser.add_argument("--json-out", type=Path, default=Path("outputs/phase4_xmega_results.json"))
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    dt = 1.0 / args.hz
    window_len = 64  # 1.28 s @ 50 Hz
    patch_len = 8    # 160 ms per patch -> 8 patches/window

    print("LeJEPA-Signals | Phase 4: Live ATxmega256A3BU Xplained Desk Rig (Stage 4A)")
    print(f"PyTorch {torch.__version__} | Device: {device} | Target Rate: {args.hz:.0f} Hz | Window: {window_len} (8x{patch_len})", flush=True)

    n_healthy = int(round(args.collect_sec * args.hz))
    seg_steps = int(round(args.seg_sec * args.hz))
    u_healthy_sched = make_healthy_pwm_schedule(n_healthy, dt, seed=args.seed)
    u_cmd_verif, u_hw_verif, fault_mask_verif, segments = make_verification_schedules(
        seg_steps, dt, seed=args.seed + 10
    )

    client: XMegaCDCClient | None = None
    if args.replay is not None:
        print(f"Replaying recorded real ATxmega session from: {args.replay}", flush=True)
        npz = np.load(args.replay)
        healthy_ep = SignalEpisode(obs=npz["healthy_obs"], act=npz["healthy_act"], meta={"dt": dt, "actual_hz": float(npz["actual_hz"])})
        verif_obs = npz["verif_obs"]
        u_cmd_verif = npz["verif_u_cmd"]
        u_hw_verif = npz["verif_u_hw"]
        fault_mask_verif = npz["verif_fault_mask"]
    else:
        client = XMegaCDCClient(port=args.port)
        client.open()
        print(f"Connected live to ATxmega256A3BU on {client.port}!", flush=True)

        print(f"\n[1/4] Capturing {args.collect_sec:.0f} s ({n_healthy} frames) of healthy baseline excitation on PE4...", flush=True)
        healthy_ep = client.record_episode(
            n_steps=n_healthy,
            sample_hz=args.hz,
            pwm_fn=lambda k, _t: int(u_healthy_sched[k]),
            regime="healthy_live",
        )
        print(
            f"  Captured {healthy_ep.length} real frames at {healthy_ep.meta['actual_hz']:.2f} Hz | "
            f"PA0 range=[{healthy_ep.obs[:,0].min():.0f}, {healthy_ep.obs[:,0].max():.0f}] | "
            f"PA1 NTC={healthy_ep.obs[:,1].mean():.1f}+/-{healthy_ep.obs[:,1].std():.1f}",
            flush=True,
        )

    # Split healthy stream into diverse interleaved blocks so both train & val cover
    # all excitation shapes (sines, ramps, steps, splines) and ambient light drift
    assert healthy_ep.act is not None
    block_len = 250  # 5.0 s blocks
    n_blocks = healthy_ep.length // block_len
    tr_eps, va_eps = [], []
    for b_idx in range(n_blocks):
        s, e = b_idx * block_len, (b_idx + 1) * block_len
        ep_b = SignalEpisode(obs=healthy_ep.obs[s:e], act=healthy_ep.act[s:e])
        if b_idx % 4 == 3:
            va_eps.append(ep_b)
        else:
            tr_eps.append(ep_b)

    normalizer = ChannelNormalizer().fit(tr_eps)
    # 12-bit ADC quantization floor: prevent 1-LSB static channels from amplifying tiny warm-up drift
    assert normalizer.obs_std is not None
    normalizer.obs_std = np.maximum(normalizer.obs_std, 4.0).astype(np.float32)
    tr_ds = SlidingWindowDataset(tr_eps, window_len=window_len, stride=1, normalizer=normalizer, target_tail_len=16)
    va_ds = SlidingWindowDataset(va_eps, window_len=window_len, stride=2, normalizer=normalizer, target_tail_len=16)

    tr_obs_gpu, tr_act_gpu = stack_windows_gpu(tr_ds, device)
    va_obs_gpu, va_act_gpu = stack_windows_gpu(va_ds, device)

    print("\n[2/4] Training pure-PyTorch LeJEPA on RTX 4060 (strictly healthy hardware frames)...", flush=True)
    model, hist = train_live_lejepa(
        tr_obs_gpu,
        tr_act_gpu,
        va_obs_gpu,
        va_act_gpu,
        device=device,
        window_len=window_len,
        patch_len=patch_len,
        steps=args.steps,
        batch_size=128,
        sigreg_lambda=0.03,
        seed=args.seed,
    )

    # 3. Unsupervised real-silicon channel discovery
    cal = LiveHardwareCalibrator(skill_floor=0.35, n_future=2).fit(model, va_obs_gpu, va_act_gpu)
    assert cal.temporal_skill is not None

    print("\n" + "=" * 84)
    print("DIAGNOSTIC 1: Unsupervised Real-Silicon Channel Discovery (Zero Channel Labels)")
    print("=" * 84)
    for idx, (cname, sk) in enumerate(zip(XMEGA_CHANNELS, cal.temporal_skill)):
        tag = "ACTIVE (physical)" if idx in cal.active_channels else "rejected (noise/static)"
        print(f"  ch{idx} [{cname:<9}] : R^2_pred = {sk:6.4f}  | std={normalizer.obs_std[idx]:5.2f} | {tag}")
    print(f"  Calibrated 2% FPR threshold (healthy val): {cal.thresh_98:.3f}")

    # 4. Live 32-second continuous hardware verification (4 consecutive segments)
    if client is not None:
        total_v = len(u_cmd_verif)
        print(
            f"\n[3/4] Running {total_v * dt:.0f} s continuous live hardware verification on {client.port} "
            "(Healthy Sweep -> Brownout -> Stuck PWM -> Intermittent Drops)...",
            flush=True,
        )
        verif_ep = client.record_episode(
            n_steps=total_v,
            sample_hz=args.hz,
            pwm_fn=lambda k, _t: int(u_hw_verif[k]),
            recorded_u_fn=lambda k, _t, _u: float(u_cmd_verif[k]),
            fault_mask=fault_mask_verif,
            regime="live_verification",
        )
        verif_obs = verif_ep.obs
        print(f"  Live verification captured {verif_ep.length} frames at {verif_ep.meta['actual_hz']:.2f} Hz.", flush=True)

        # Save real hardware session so it can be replayed offline anytime
        args.save_data.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.save_data,
            healthy_obs=healthy_ep.obs,
            healthy_act=healthy_ep.act,
            actual_hz=np.array(healthy_ep.meta["actual_hz"], dtype=np.float32),
            verif_obs=verif_obs,
            verif_u_cmd=u_cmd_verif,
            verif_u_hw=u_hw_verif,
            verif_fault_mask=fault_mask_verif,
        )
        print(f"  Saved live ATxmega session to: {args.save_data}", flush=True)

    print("\n[4/4] Evaluating OnlineWindowBuffer streaming inference & ROC metrics...", flush=True)
    jepa_scores, raw_pa0_z, raw_all_z, mean_ms = run_online_scoring(
        model,
        cal,
        normalizer,
        obs_stream=verif_obs,
        act_stream=u_cmd_verif[:, None],
        window_len=window_len,
        device=device,
    )

    # Align fault labels with the evaluated causal future tail (16 samples = 2 patches)
    tail_len = 2 * patch_len
    tail_fault_mask = np.zeros_like(fault_mask_verif)
    for k in range(len(fault_mask_verif)):
        s0 = max(0, k - tail_len + 1)
        tail_fault_mask[k] = 1.0 if fault_mask_verif[s0 : k + 1].max() > 0.5 else 0.0

    valid = np.arange(len(jepa_scores)) >= window_len
    y_all = tail_fault_mask[valid]
    auc_j, ap_j = compute_auroc_auprc(y_all, jepa_scores[valid])
    auc_p0, ap_p0 = compute_auroc_auprc(y_all, raw_pa0_z[valid])
    auc_ra, ap_ra = compute_auroc_auprc(y_all, raw_all_z[valid])

    h_s, h_e = segments[0][1], segments[0][2]
    healthy_valid = np.arange(h_s + window_len, h_e)
    healthy_fpr = float((jepa_scores[healthy_valid] > cal.thresh_98).mean())

    print("\n" + "=" * 84)
    print("DIAGNOSTIC 2: Live ATxmega256A3BU Fault Detection Results (50 Hz Real Hardware)")
    print("=" * 84)
    print(f"Mean online GPU inference latency : {mean_ms:.2f} ms / frame  (budget @ 50 Hz: 20.0 ms)")
    print(f"Unseen healthy sweep FPR (@ 2% th): {100.0 * healthy_fpr:.2f}%\n")
    print(f"{'Live Hardware Segment':<27} | {'LeJEPA AUC/AP':>14} | {'PA0-Z AUC/AP':>14} | {'All-Z AUC/AP':>14}")
    print("-" * 79)

    seg_metrics: dict[str, dict[str, float]] = {}
    for seg_name, s_idx, e_idx in segments[1:]:
        idx_eval = np.concatenate([healthy_valid, np.arange(s_idx, e_idx)])
        ys = tail_fault_mask[idx_eval]
        aj, pj = compute_auroc_auprc(ys, jepa_scores[idx_eval])
        ap0, pp0 = compute_auroc_auprc(ys, raw_pa0_z[idx_eval])
        ara, pra = compute_auroc_auprc(ys, raw_all_z[idx_eval])
        seg_metrics[seg_name] = {
            "lejepa_auc": aj,
            "lejepa_ap": pj,
            "pa0_z_auc": ap0,
            "all_z_auc": ara,
        }
        print(f"{seg_name:<27} | {aj:6.4f} / {pj:5.3f} | {ap0:6.4f} / {pp0:5.3f} | {ara:6.4f} / {pra:5.3f}")

    print("-" * 79)
    print(
        f"{'OVERALL (All Live Faults)':<27} | {auc_j:6.4f} / {ap_j:5.3f} | "
        f"{auc_p0:6.4f} / {ap_p0:5.3f} | {auc_ra:6.4f} / {ap_ra:5.3f}"
    )

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "sample_hz": float(healthy_ep.meta["actual_hz"]),
        "inference_ms": mean_ms,
        "final_ch_rank": hist["rank"][-1],
        "channel_skill": {c: float(s) for c, s in zip(XMEGA_CHANNELS, cal.temporal_skill)},
        "active_channels": cal.active_channels,
        "threshold_98": cal.thresh_98,
        "healthy_sweep_fpr": healthy_fpr,
        "overall": {
            "lejepa_auc": auc_j,
            "lejepa_ap": ap_j,
            "pa0_z_auc": auc_p0,
            "all_z_auc": auc_ra,
        },
        "segments": seg_metrics,
    }
    args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 4 results JSON to: {args.json_out}", flush=True)

    if not args.no_plot:
        save_phase4_figure(
            out_path=args.out,
            healthy_ep=healthy_ep,
            temporal_skill=cal.temporal_skill,
            verif_obs=verif_obs,
            verif_u_cmd=u_cmd_verif,
            verif_u_hw=u_hw_verif,
            jepa_scores=jepa_scores,
            raw_pa0_z=raw_pa0_z,
            raw_all_z=raw_all_z,
            fault_mask=tail_fault_mask,
            segments=segments,
            thresh=cal.thresh_98,
            dt=dt,
            window_len=window_len,
        )

    if args.interactive:
        if client is None:
            client = XMegaCDCClient(port=args.port)
            client.open()
            print(f"\nConnected live to ATxmega256A3BU on {client.port} for interactive desk mode!", flush=True)
        try:
            run_interactive_desk_loop(
                client,
                model,
                cal,
                normalizer,
                window_len=window_len,
                sample_hz=args.hz,
                duration_sec=args.interactive_sec,
                device=device,
            )
        finally:
            client.close()
            client = None

    if client is not None:
        client.close()


if __name__ == "__main__":
    main()
