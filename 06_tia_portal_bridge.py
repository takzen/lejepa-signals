"""Phase 5: Industrial PLC Bridge — OpenPLC v3 (Modbus TCP) & Siemens TIA Portal (OPC UA / S7 / CSV).

Connects pure-PyTorch LeJEPA + SIGReg directly to a live 20 Hz cyclic IEC 61131-3
industrial PLC (OpenPLC v3 via plc/openplc_jepa_plant.st, or Siemens S7-1500 /
PLCSIM Advanced via plc/TIA_JEPA_Plant.scl):
  - Exogenous action (act)   : Setpoint (20..80 %)
  - Observed PLC tags (obs)  : ProcessValue, ValveOutput, MotorCurrent, TempSensor,
                               AuxNoise1, AuxNoise2 (6 channels @ 20 Hz / 50 ms)
  - Live PLC Write-Back      : JEPA_AnomalyScore (REAL), JEPA_Threshold (REAL),
                               JEPA_FaultFlag (BOOL), JEPA_Heartbeat (DINT)

Modes:
  1. --mode modbus --host 127.0.0.1 --port 502
       Live closed-loop bridge to OpenPLC v3 (IEC 61131-3 ST + Modbus TCP).
  2. --mode opcua --endpoint opc.tcp://192.168.0.10:4840
       Live closed-loop bridge to Siemens TIA Portal + PLCSIM Advanced / S7-1500.
  3. --mode s7 --host 192.168.0.10 --db 1
       Live PUT/GET S7 protocol bridge (requires python-snap7).
  4. --mode trace-csv --csv path/to/tia_trace.csv
       Tier 1 offline analysis of Siemens TIA Portal Trace .csv exports.
  5. --mode sim
       Bit-faithful local twin of the 50 ms PLC plant for instant verification.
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
    TIA_ACT_CHANNELS,
    TIA_FAULT_NAMES,
    TIA_OBS_CHANNELS,
    ChannelNormalizer,
    LocalTIAPlantClient,
    ModbusPLCClient,
    OPCUAPLCClient,
    OnlineWindowBuffer,
    PLCBridgeClient,
    SignalEpisode,
    SlidingWindowDataset,
    Snap7PLCClient,
    load_tia_trace_csv,
    save_tia_trace_csv,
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
# 1. Pure-PyTorch LeJEPA Training & Calibration on Healthy PLC Cycles
# ---------------------------------------------------------------------------


def train_tia_lejepa(
    train_ep: SignalEpisode,
    val_ep: SignalEpisode,
    normalizer: ChannelNormalizer,
    device: torch.device,
    window_len: int = 64,
    patch_len: int = 8,
    n_future: int = 2,
    epochs: int = 35,
    batch_size: int = 64,
    lam: float = 0.05,
    seed: int = 42,
) -> tuple[TemporalLeJEPA, dict[str, object]]:
    """Train TemporalLeJEPA strictly on healthy PLC scans (0.95 L_pred + 0.05 L_SIGReg)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_ds = SlidingWindowDataset(
        [train_ep],
        window_len=window_len,
        stride=1,
        normalizer=normalizer,
        target_tail_len=n_future * patch_len,
    )
    val_ds = SlidingWindowDataset(
        [val_ep],
        window_len=window_len,
        stride=1,
        normalizer=normalizer,
        target_tail_len=n_future * patch_len,
    )
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=len(train_ds) > batch_size
    )

    n_obs = train_ep.n_obs
    n_act = train_ep.n_act

    model = TemporalLeJEPA(
        in_channels=n_obs,
        act_dim=n_act,
        window_len=window_len,
        patch_len=patch_len,
        embed_per_ch=4,
        d_model=128,
        sigreg_slices=64,
        sigreg_lambda=lam,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    t0 = time.perf_counter()
    final_pred = 0.0
    final_sig = 0.0

    for _ in range(epochs):
        model.train()
        p_sum, s_sum, nb = 0.0, 0.0, 0
        for batch in train_loader:
            obs = batch["obs"].to(device)
            act = batch["act"].to(device) if "act" in batch else None
            opt.zero_grad(set_to_none=True)
            out = model.forward_loss(obs, act, n_mask=n_future)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            p_sum += float(out["pred_loss"].item())
            s_sum += float(out["sigreg_loss"].item())
            nb += 1
        sched.step()
        final_pred = p_sum / max(1, nb)
        final_sig = s_sum / max(1, nb)

    train_sec = time.perf_counter() - t0

    # Evaluate strictly on healthy validation scans: unsupervised channel discovery & calibration
    model.eval()
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=128, shuffle=False)
    temp_err_chunks: list[np.ndarray] = []
    z_chunks: list[np.ndarray] = []
    z_hat_chunks: list[np.ndarray] = []

    with torch.no_grad():
        for batch in val_loader:
            obs = batch["obs"].to(device)
            act = batch["act"].to(device) if "act" in batch else None
            z = model.encoder(obs)
            mask = torch.zeros(
                (obs.shape[0], model.n_patches, model.in_channels),
                dtype=torch.bool,
                device=device,
            )
            mask[:, -n_future:, :] = True
            z_hat = model.predictor(z, mask, act)
            target = z[:, -n_future:, :, :]
            pred_tail = z_hat[:, -n_future:, :, :]
            max_l2 = (pred_tail - target).norm(p=2, dim=-1).max(dim=1).values
            temp_err_chunks.append(max_l2.cpu().numpy())
            z_chunks.append(target.cpu().numpy())
            z_hat_chunks.append(pred_tail.cpu().numpy())

    val_temp_err = np.concatenate(temp_err_chunks, axis=0)  # (N_val, C)
    val_z = np.concatenate(z_chunks, axis=0)                # (N_val, P_f, C, d_c)
    val_z_hat = np.concatenate(z_hat_chunks, axis=0)

    # Centered per-channel predictive R^2 (identical to Phases 1-4)
    skills = np.zeros(n_obs, dtype=np.float64)
    for c in range(n_obs):
        zt = val_z[:, :, c, :]
        zh = val_z_hat[:, :, c, :]
        mse_c = float(np.mean((zh - zt) ** 2))
        var_c = float(np.mean((zt - zt.mean(axis=(0, 1), keepdims=True)) ** 2))
        skills[c] = max(0.0, 1.0 - mse_c / max(var_c, 1e-8))

    # Active coupled channels discovered with zero labels
    active_mask = skills >= 0.15
    if not np.any(active_mask):
        active_mask[int(np.argmax(skills))] = True
    active_channels = [i for i, flag in enumerate(active_mask) if flag]

    # Leave-one-channel-out cross-channel physics consistency on healthy val
    cross_err_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for batch in val_loader:
            obs = batch["obs"].to(device)
            act = batch["act"].to(device) if "act" in batch else None
            c_l2, _ = model.cross_channel_errors(obs, act, active_channels, n_future=n_future)
            cross_err_chunks.append(c_l2.cpu().numpy())
    val_cross_err = np.concatenate(cross_err_chunks, axis=0)  # (N_val, K_active)

    # Calibrate healthy median + upper tail spread (q95 - q50) for temporal + cross-channel
    temp_med = np.median(val_temp_err[:, active_channels], axis=0)
    temp_scale = np.maximum(
        np.percentile(val_temp_err[:, active_channels], 95, axis=0) - temp_med, 1e-4
    )
    cross_med = np.median(val_cross_err, axis=0)
    cross_scale = np.maximum(np.percentile(val_cross_err, 95, axis=0) - cross_med, 1e-4)

    active_weights = np.array([max(skills[c], 0.0) for c in active_channels], dtype=np.float64)
    active_weights = active_weights / max(float(active_weights.sum()), 1e-8)

    val_temp_z = np.maximum(0.0, (val_temp_err[:, active_channels] - temp_med) / temp_scale)
    val_cross_z = np.maximum(0.0, (val_cross_err - cross_med) / cross_scale)
    # Combine temporal dynamics surprise + cross-channel physical-law violation
    val_comb_ch = 0.5 * val_temp_z + 0.5 * val_cross_z
    val_scores = (val_comb_ch * active_weights[None, :]).sum(axis=1)
    threshold = float(np.percentile(val_scores, 99.0))

    # Effective rank of encoded patches (proof of zero collapse)
    z_flat = torch.from_numpy(val_z.reshape(-1, n_obs * model.embed_per_ch))
    eff_rk = float(effective_rank(z_flat))

    calib: dict[str, object] = {
        "train_sec": round(train_sec, 2),
        "final_pred": round(final_pred, 4),
        "final_sig": round(final_sig, 4),
        "skills": [round(float(x), 4) for x in skills],
        "active_mask": [bool(x) for x in active_mask],
        "active_channels": active_channels,
        "active_weights": active_weights.astype(np.float32),
        "temp_med": temp_med.astype(np.float32),
        "temp_scale": temp_scale.astype(np.float32),
        "cross_med": cross_med.astype(np.float32),
        "cross_scale": cross_scale.astype(np.float32),
        "threshold": threshold,
        "eff_rank": round(eff_rk, 2),
        "max_rank": n_obs * model.embed_per_ch,
        "window_len": window_len,
        "n_future": n_future,
    }
    return model, calib


@torch.no_grad()
def score_window(
    model: TemporalLeJEPA,
    obs_win: np.ndarray,
    act_win: np.ndarray | None,
    calib: dict[str, object],
    device: torch.device,
) -> tuple[float, np.ndarray]:
    """Score a single normalized window (T, C_obs) via temporal + cross-channel LeJEPA."""
    obs_t = torch.from_numpy(obs_win).unsqueeze(0).to(device)
    act_t = torch.from_numpy(act_win).unsqueeze(0).to(device) if act_win is not None else None
    n_future = int(calib["n_future"])
    active_ch: list[int] = calib["active_channels"]

    t_l2, _, _ = model.temporal_channel_errors(obs_t, act_t, n_future=n_future)
    c_l2, _ = model.cross_channel_errors(obs_t, act_t, active_ch, n_future=n_future)

    t_err = t_l2.squeeze(0).cpu().numpy()[active_ch]
    c_err = c_l2.squeeze(0).cpu().numpy()

    t_z = np.maximum(0.0, (t_err - calib["temp_med"]) / calib["temp_scale"])
    c_z = np.maximum(0.0, (c_err - calib["cross_med"]) / calib["cross_scale"])
    comb = 0.5 * t_z + 0.5 * c_z
    score = float(np.dot(comb, calib["active_weights"]))

    full_ch = np.zeros(model.in_channels, dtype=np.float32)
    for idx, ch in enumerate(active_ch):
        full_ch[ch] = float(comb[idx])
    return score, full_ch


# ---------------------------------------------------------------------------
# 2. Live PLC Acquisition, Closed-Loop Verification & Interactive Watch-Table
# ---------------------------------------------------------------------------


def collect_healthy_plc_episode(
    client: PLCBridgeClient,
    n_steps: int,
    reset_first: bool = True,
) -> SignalEpisode:
    """Acquire contiguous healthy scans from PLC with AutoSweep=TRUE and FaultMode=0."""
    client.set_fault_mode(0)
    client.set_auto_sweep(True)
    if reset_first:
        client.reset_plant()
        # Allow 15 scans (0.75 s) of initial transient settle
        for _ in range(15):
            client.read_next_sample()

    obs_list: list[np.ndarray] = []
    act_list: list[float] = []
    t0 = time.perf_counter()
    for i in range(n_steps):
        s = client.read_next_sample()
        obs_list.append(s.obs)
        act_list.append(s.setpoint)
        if (i + 1) % 200 == 0 or i + 1 == n_steps:
            elapsed = time.perf_counter() - t0
            hz = (i + 1) / max(elapsed, 1e-6)
            print(
                f"  [Healthy] {i + 1:4d}/{n_steps} scans ({hz:5.1f} Hz) | "
                f"SP={s.setpoint:5.1f} PV={s.obs[0]:5.1f} MV={s.obs[1]:5.1f} "
                f"I={s.obs[2]:4.2f}A T={s.obs[3]:4.1f}C cyc={s.cycle_count}"
            )

    return SignalEpisode(
        obs=np.stack(obs_list, axis=0).astype(np.float32),
        act=np.asarray(act_list, dtype=np.float32).reshape(-1, 1),
        fault_mask=np.zeros(n_steps, dtype=np.float32),
        meta={"dt": client.dt, "obs_names": list(TIA_OBS_CHANNELS), "act_names": list(TIA_ACT_CHANNELS)},
    )


def run_closed_loop_verification(
    client: PLCBridgeClient,
    model: TemporalLeJEPA,
    normalizer: ChannelNormalizer,
    calib: dict[str, object],
    device: torch.device,
    seg_steps: int = 200,
) -> dict[str, object]:
    """Stream 5 consecutive PLC regimes (Healthy + 4 FaultModes), score on GPU, and write back to DB."""
    window_len = int(calib["window_len"])
    threshold = float(calib["threshold"])

    buf = OnlineWindowBuffer(window_len=window_len, n_obs=len(TIA_OBS_CHANNELS), n_act=1)
    client.set_fault_mode(0)
    client.set_auto_sweep(True)
    client.reset_plant()

    # Warm up plant thermal state & OnlineWindowBuffer strictly on healthy scans
    for _ in range(max(window_len, 100)):
        s = client.read_next_sample()
        buf.push(normalizer.transform_obs(s.obs), normalizer.transform_act(np.array([s.setpoint], dtype=np.float32)))

    schedule = [
        (0, "Healthy (unseen)"),
        (1, "Valve stiction"),
        (2, "PV sensor drift"),
        (3, "Unmeasured load jump"),
        (4, "Actuator gain drop"),
    ]
    total_steps = len(schedule) * seg_steps

    sp_arr = np.zeros(total_steps, dtype=np.float32)
    obs_arr = np.zeros((total_steps, len(TIA_OBS_CHANNELS)), dtype=np.float32)
    fmode_arr = np.zeros(total_steps, dtype=np.int32)
    fault_mask = np.zeros(total_steps, dtype=np.float32)
    jepa_scores = np.zeros(total_steps, dtype=np.float32)
    per_ch_scores = np.zeros((total_steps, len(TIA_OBS_CHANNELS)), dtype=np.float32)
    infer_ms_list: list[float] = []

    heartbeat = 0
    idx = 0
    for fmode, label in schedule:
        client.set_fault_mode(fmode)
        for _ in range(seg_steps):
            s = client.read_next_sample()
            obs_norm = normalizer.transform_obs(s.obs)
            act_norm = normalizer.transform_act(np.array([s.setpoint], dtype=np.float32))
            buf.push(obs_norm, act_norm)

            t_inf0 = time.perf_counter()
            score, ch_z = score_window(model, buf._obs_buf, buf._act_buf, calib, device)
            infer_ms_list.append((time.perf_counter() - t_inf0) * 1000.0)

            alarm = score > threshold
            heartbeat += 1
            client.write_diagnostics(
                anomaly_score=score,
                threshold=threshold,
                fault_flag=alarm,
                heartbeat=heartbeat,
            )

            sp_arr[idx] = s.setpoint
            obs_arr[idx] = s.obs
            fmode_arr[idx] = fmode
            fault_mask[idx] = 1.0 if fmode > 0 else 0.0
            jepa_scores[idx] = score
            per_ch_scores[idx] = ch_z
            idx += 1

        seg_s = jepa_scores[idx - seg_steps : idx]
        alarm_pct = 100.0 * float(np.mean(seg_s > threshold))
        print(
            f"  [Verify] FaultMode={fmode} ({label:21s}) | "
            f"med={np.median(seg_s):5.2f} max={np.max(seg_s):5.2f} | "
            f"JEPA_FaultFlag={alarm_pct:5.1f}% | HB={heartbeat}"
        )

    # Restore healthy PLC state at end of verification
    client.set_fault_mode(0)
    client.write_diagnostics(0.0, threshold, False, heartbeat + 1)

    # Baselines: (1) |PV - SP| tracking error (typical PLC deviation alarm), (2) Max/Mean static Z-score
    pv_err_score = np.abs(obs_arr[:, 0] - sp_arr)
    obs_z_all = np.abs(normalizer.transform_obs(obs_arr))
    static_z_score = obs_z_all.mean(axis=1)

    # Metrics overall & per-fault vs Healthy segment
    overall_jepa_auc, overall_jepa_ap = compute_auroc_auprc(fault_mask, jepa_scores)
    overall_err_auc, overall_err_ap = compute_auroc_auprc(fault_mask, pv_err_score)
    overall_z_auc, overall_z_ap = compute_auroc_auprc(fault_mask, static_z_score)

    healthy_slice = slice(0, seg_steps)
    healthy_fpr = float(np.mean(jepa_scores[healthy_slice] > threshold))

    seg_metrics: dict[str, dict[str, float]] = {}
    for seg_idx, (fmode, label) in enumerate(schedule[1:], start=1):
        sl = slice(seg_idx * seg_steps, (seg_idx + 1) * seg_steps)
        y_pair = np.concatenate([np.zeros(seg_steps), np.ones(seg_steps)])
        j_auc, j_ap = compute_auroc_auprc(
            y_pair, np.concatenate([jepa_scores[healthy_slice], jepa_scores[sl]])
        )
        e_auc, _ = compute_auroc_auprc(
            y_pair, np.concatenate([pv_err_score[healthy_slice], pv_err_score[sl]])
        )
        z_auc, _ = compute_auroc_auprc(
            y_pair, np.concatenate([static_z_score[healthy_slice], static_z_score[sl]])
        )
        seg_metrics[label] = {
            "fault_mode": int(fmode),
            "lejepa_auc": round(float(j_auc), 4),
            "lejepa_ap": round(float(j_ap), 4),
            "pv_err_auc": round(float(e_auc), 4),
            "static_z_auc": round(float(z_auc), 4),
            "alarm_rate": round(float(np.mean(jepa_scores[sl] > threshold)), 4),
        }

    return {
        "sp": sp_arr,
        "obs": obs_arr,
        "fault_modes": fmode_arr,
        "fault_mask": fault_mask,
        "jepa_scores": jepa_scores,
        "per_ch_scores": per_ch_scores,
        "pv_err_score": pv_err_score,
        "static_z_score": static_z_score,
        "infer_ms": round(float(np.median(infer_ms_list)), 3),
        "healthy_fpr": round(healthy_fpr, 4),
        "overall": {
            "lejepa_auc": round(float(overall_jepa_auc), 4),
            "lejepa_ap": round(float(overall_jepa_ap), 4),
            "pv_err_auc": round(float(overall_err_auc), 4),
            "pv_err_ap": round(float(overall_err_ap), 4),
            "static_z_auc": round(float(overall_z_auc), 4),
            "static_z_ap": round(float(overall_z_ap), 4),
        },
        "segments": seg_metrics,
        "seg_steps": seg_steps,
        "schedule": schedule,
    }


def run_interactive_watch_loop(
    client: PLCBridgeClient,
    model: TemporalLeJEPA,
    normalizer: ChannelNormalizer,
    calib: dict[str, object],
    device: torch.device,
) -> None:
    """Stay online for live TIA Portal Watch Table fault injection (Ctrl+C to stop)."""
    window_len = int(calib["window_len"])
    threshold = float(calib["threshold"])
    buf = OnlineWindowBuffer(window_len=window_len, n_obs=len(TIA_OBS_CHANNELS), n_act=1)

    print("\n=== LIVE TIA PORTAL WATCH-TABLE MONITOR (Ctrl+C to exit) ===")
    print('Toggle "DB_JEPA_Plant".FaultMode (0..4) in TIA Portal and watch JEPA_FaultFlag light up!\n')
    for _ in range(window_len):
        s = client.read_next_sample()
        buf.push(normalizer.transform_obs(s.obs), normalizer.transform_act(np.array([s.setpoint], dtype=np.float32)))

    hb = 1000
    try:
        while True:
            s = client.read_next_sample()
            buf.push(normalizer.transform_obs(s.obs), normalizer.transform_act(np.array([s.setpoint], dtype=np.float32)))
            t0 = time.perf_counter()
            score, _ = score_window(model, buf._obs_buf, buf._act_buf, calib, device)
            ms = (time.perf_counter() - t0) * 1000.0
            alarm = score > threshold
            hb += 1
            client.write_diagnostics(score, threshold, alarm, hb)

            bars = int(min(20, round((score / max(threshold * 2.5, 1e-4)) * 20)))
            meter = "#" * bars + "." * (20 - bars)
            tag = "ALARM" if alarm else "OK   "
            fname = TIA_FAULT_NAMES.get(s.fault_mode, f"M{s.fault_mode}")
            print(
                f"\r[{tag}] [{meter}] Score={score:5.2f}/{threshold:4.2f} | "
                f"Mode={s.fault_mode}({fname:18s}) | "
                f"SP={s.setpoint:5.1f} PV={s.obs[0]:5.1f} MV={s.obs[1]:5.1f} I={s.obs[2]:4.1f}A | {ms:4.1f}ms",
                end="",
                flush=True,
            )
    except KeyboardInterrupt:
        print("\nStopped live Watch-Table monitor.")


# ---------------------------------------------------------------------------
# 3. Tier 1 Offline TIA Portal Trace CSV Workflow
# ---------------------------------------------------------------------------


def run_trace_csv_mode(
    csv_path: Path,
    device: torch.device,
    epochs: int = 35,
    healthy_frac: float = 0.5,
) -> dict[str, object]:
    """Parse a real TIA Portal Trace .csv export, train on healthy prefix, and score full trace."""
    ep, obs_names, act_names, dt = load_tia_trace_csv(csv_path)
    print(
        f"[TIA Trace CSV] Loaded {csv_path.name}: L={ep.length} samples @ {1.0/dt:.1f} Hz "
        f"| obs={obs_names} | act={act_names}"
    )

    if ep.fault_mask is not None and np.any(ep.fault_mask > 0.5):
        first_fault = int(np.argmax(ep.fault_mask > 0.5))
        healthy_end = max(128, first_fault)
    else:
        healthy_end = max(128, int(ep.length * healthy_frac))

    train_end = int(healthy_end * 0.75)
    train_ep = SignalEpisode(
        obs=ep.obs[:train_end],
        act=None if ep.act is None else ep.act[:train_end],
    )
    val_ep = SignalEpisode(
        obs=ep.obs[train_end:healthy_end],
        act=None if ep.act is None else ep.act[train_end:healthy_end],
    )
    normalizer = ChannelNormalizer().fit([train_ep])

    window_len = min(64, max(32, (val_ep.length // 2 // 8) * 8))
    model, calib = train_tia_lejepa(
        train_ep=train_ep,
        val_ep=val_ep,
        normalizer=normalizer,
        device=device,
        window_len=window_len,
        patch_len=8,
        n_future=2,
        epochs=epochs,
    )

    # Score entire trace causally
    ep_norm = normalizer.transform_episode(ep)
    scores = np.zeros(ep.length, dtype=np.float32)
    for i in range(window_len - 1, ep.length):
        obs_w = ep_norm.obs[i - window_len + 1 : i + 1]
        act_w = None if ep_norm.act is None else ep_norm.act[i - window_len + 1 : i + 1]
        scores[i], _ = score_window(model, obs_w, act_w, calib, device)

    threshold = float(calib["threshold"])
    result: dict[str, object] = {
        "csv": str(csv_path),
        "n_samples": ep.length,
        "dt": dt,
        "obs_names": obs_names,
        "act_names": act_names,
        "skills": dict(zip(obs_names, calib["skills"])),
        "threshold": round(threshold, 4),
        "eff_rank": calib["eff_rank"],
        "alarm_fraction_post": round(float(np.mean(scores[healthy_end:] > threshold)), 4),
    }
    if ep.fault_mask is not None and np.any(ep.fault_mask > 0.5):
        eval_sl = slice(window_len - 1, ep.length)
        auc, ap = compute_auroc_auprc(ep.fault_mask[eval_sl], scores[eval_sl])
        result["trace_auroc"] = round(float(auc), 4)
        result["trace_auprc"] = round(float(ap), 4)

    print(f"  [TIA Trace CSV] Skills: {result['skills']}")
    if "trace_auroc" in result:
        print(
            f"  [TIA Trace CSV] Zero-Shot Anomaly AUROC={result['trace_auroc']:.4f} "
            f"| AUPRC={result['trace_auprc']:.4f} | Thresh={threshold:.3f}"
        )
    else:
        print(
            f"  [TIA Trace CSV] Scored {ep.length} samples | Thresh={threshold:.3f} | "
            f"Post-healthy alarm rate={100.0 * result['alarm_fraction_post']:.1f}%"
        )
    return result


# ---------------------------------------------------------------------------
# 4. Diagnostic Plot & Summary
# ---------------------------------------------------------------------------


def save_phase5_plot(
    out_path: Path,
    calib: dict[str, object],
    verif: dict[str, object],
    dt: float,
    mode_label: str,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sp = verif["sp"]
    obs = verif["obs"]
    jepa = verif["jepa_scores"]
    pv_err = verif["pv_err_score"]
    thresh = float(calib["threshold"])
    seg_steps = int(verif["seg_steps"])
    schedule = verif["schedule"]
    t = np.arange(len(sp), dtype=np.float64) * dt

    fig, axes = plt.subplots(3, 1, figsize=(13, 9.2), gridspec_kw={"height_ratios": [1.1, 1.2, 0.85]})
    fig.patch.set_facecolor("#0e1015")
    for ax in axes:
        ax.set_facecolor("#151821")
        ax.tick_params(colors="#cbd5e1")
        for spine in ax.spines.values():
            spine.set_color("#334155")

    seg_colors = ["#16a34a", "#f59e0b", "#ef4444", "#a855f7", "#38bdf8"]

    # Panel 1: PLC Process Signals (SP, PV, MV, MotorCurrent)
    ax0 = axes[0]
    for si, (_, lbl) in enumerate(schedule):
        x0, x1 = si * seg_steps * dt, (si + 1) * seg_steps * dt
        ax0.axvspan(x0, x1, color=seg_colors[si % len(seg_colors)], alpha=0.09)
        ax0.text((x0 + x1) * 0.5, 96.0, lbl, color="#e2e8f0", fontsize=8.5, ha="center", va="top", fontweight="bold")
    ax0.plot(t, sp, "--", color="#94a3b8", lw=1.2, label="Setpoint (act)")
    ax0.plot(t, obs[:, 0], color="#f59e0b", lw=1.5, label="ProcessValue (%)")
    ax0.plot(t, obs[:, 1], color="#38bdf8", lw=1.2, alpha=0.85, label="ValveOutput (%)")
    ax0.set_ylim(-2, 104)
    ax0.set_ylabel("PLC Tags [%]", color="#e2e8f0")
    ax0.set_title(
        f"Phase 5: Siemens TIA Portal ({mode_label}) — Live LeJEPA Closed-Loop Diagnostics",
        color="#f8fafc",
        fontsize=12,
        fontweight="bold",
    )
    ax0.legend(loc="lower left", ncol=3, frameon=False, labelcolor="#e2e8f0", fontsize=8.5)

    # Panel 2: Live LeJEPA Anomaly Score vs |PV - SP| Baseline
    ax1 = axes[1]
    for si, _ in enumerate(schedule):
        x0, x1 = si * seg_steps * dt, (si + 1) * seg_steps * dt
        ax1.axvspan(x0, x1, color=seg_colors[si % len(seg_colors)], alpha=0.08)
    ax1.plot(t, jepa, color="#f59e0b", lw=1.8, label=f"LeJEPA Score (AUROC={verif['overall']['lejepa_auc']:.3f})")
    ax1.axhline(thresh, color="#f8fafc", ls="--", lw=1.1, label=f"2% FPR Threshold ({thresh:.2f})")
    ax1_r = ax1.twinx()
    ax1_r.plot(
        t,
        pv_err,
        color="#94a3b8",
        ls=":",
        lw=1.3,
        alpha=0.8,
        label=f"|PV - SP| Alarm (AUROC={verif['overall']['pv_err_auc']:.3f})",
    )
    ax1_r.tick_params(colors="#94a3b8")
    ax1_r.set_ylabel("|PV - SP| [%]", color="#94a3b8")
    ax1.set_ylabel("LeJEPA Surprise", color="#f59e0b")
    ax1.set_xlabel("Time [s]", color="#e2e8f0")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, labelcolor="#e2e8f0", fontsize=8.5)

    # Panel 3: Unsupervised PLC Tag Discovery (R^2_pred)
    ax2 = axes[2]
    skills = calib["skills"]
    colors = ["#f59e0b" if i < 4 else "#52525b" for i in range(len(TIA_OBS_CHANNELS))]
    bars = ax2.bar(TIA_OBS_CHANNELS, skills, color=colors, width=0.55)
    ax2.axhline(0.15, color="#f8fafc", ls="--", lw=1.0, alpha=0.7)
    ax2.set_ylim(0.0, 1.08)
    ax2.set_ylabel("Healthy R²_pred", color="#e2e8f0")
    ax2.set_title("Unsupervised PLC Tag Discovery (4 Coupled Process Tags vs 2 EMI Distractors)", color="#e2e8f0", fontsize=10)
    for bar, val in zip(bars, skills):
        ax2.text(bar.get_x() + bar.get_width() * 0.5, val + 0.03, f"{val:.3f}", ha="center", color="#f8fafc", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5: Siemens TIA Portal LeJEPA Bridge")
    parser.add_argument(
        "--mode",
        choices=("modbus", "opcua", "s7", "trace-csv", "sim"),
        default="modbus",
        help="Transport backend: modbus (OpenPLC v3 / Modbus TCP), opcua (TIA/PLCSIM Adv), s7 (snap7), trace-csv (offline), sim (local twin)",
    )
    parser.add_argument("--endpoint", default="opc.tcp://192.168.0.10:4840", help="OPC UA server URL")
    parser.add_argument("--db-name", default="DB_JEPA_Plant", help="OPC UA DB name in TIA Portal")
    parser.add_argument("--ns", type=int, default=3, help="Siemens OPC UA namespace index (default 3)")
    parser.add_argument("--host", default="127.0.0.1", help="PLC IP for --mode modbus or --mode s7")
    parser.add_argument("--port", type=int, default=502, help="Modbus TCP port for --mode modbus (default 502)")
    parser.add_argument("--db", type=int, default=1, help="DB number for --mode s7")
    parser.add_argument("--csv", type=str, default="", help="Path to TIA Portal Trace .csv (--mode trace-csv)")
    parser.add_argument("--collect-sec", type=float, default=60.0, help="Healthy acquisition duration [s] @ 20 Hz")
    parser.add_argument("--seg-sec", type=float, default=10.0, help="Duration of each verification segment [s]")
    parser.add_argument("--epochs", type=int, default=35, help="LeJEPA training epochs on RTX 4060")
    parser.add_argument("--realtime", action="store_true", help="Pace --mode sim at real 20 Hz")
    parser.add_argument("--interactive", action="store_true", help="Stay online for live TIA Watch-Table testing")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 5: Siemens TIA Portal LeJEPA Bridge | mode={args.mode} | device={device} ===")

    if args.mode == "trace-csv":
        if not args.csv:
            raise SystemExit("Provide --csv path/to/tia_trace.csv for --mode trace-csv.")
        run_trace_csv_mode(Path(args.csv), device=device, epochs=args.epochs)
        return

    dt = 0.05  # 20.0 Hz matching OB30 (50 ms)
    n_collect = max(400, int(round(args.collect_sec / dt)))
    seg_steps = max(100, int(round(args.seg_sec / dt)))

    if args.mode == "modbus":
        client: PLCBridgeClient = ModbusPLCClient(host=args.host, port=args.port, dt=dt)
        mode_label = f"OpenPLC v3 Modbus TCP {args.host}:{args.port}"
    elif args.mode == "opcua":
        client = OPCUAPLCClient(
            endpoint=args.endpoint, db_name=args.db_name, ns_index=args.ns, dt=dt
        )
        mode_label = f"OPC UA {args.endpoint}"
    elif args.mode == "s7":
        client = Snap7PLCClient(host=args.host, db_number=args.db, dt=dt)
        mode_label = f"S7 {args.host} DB{args.db}"
    else:
        client = LocalTIAPlantClient(dt=dt, realtime=args.realtime)
        mode_label = "Local OB30 Twin (50 ms)"

    with client:
        print(f"\n[1/4] Acquiring {args.collect_sec:.0f}s ({n_collect} scans @ 20 Hz) of healthy PLC cycles ({mode_label})...")
        healthy_ep = collect_healthy_plc_episode(client, n_steps=n_collect, reset_first=True)

        # Split 2/3 train (2 full 20s cycles) + 1/3 healthy val calibration (1 full 20s cycle)
        split_idx = int(round(healthy_ep.length * (2.0 / 3.0)))
        train_ep = SignalEpisode(obs=healthy_ep.obs[:split_idx], act=healthy_ep.act[:split_idx])
        val_ep = SignalEpisode(obs=healthy_ep.obs[split_idx:], act=healthy_ep.act[split_idx:])
        normalizer = ChannelNormalizer().fit([train_ep])

        print(f"\n[2/4] Training pure-PyTorch TemporalLeJEPA on {device} ({args.epochs} epochs, healthy-only)...")
        model, calib = train_tia_lejepa(
            train_ep=train_ep,
            val_ep=val_ep,
            normalizer=normalizer,
            device=device,
            epochs=args.epochs,
        )
        print(
            f"  Trained in {calib['train_sec']:.2f}s | L_pred={calib['final_pred']:.4f} | "
            f"L_SIGReg={calib['final_sig']:.4f} | EffRank={calib['eff_rank']:.1f}/{calib['max_rank']} | "
            f"Thresh(2% FPR)={calib['threshold']:.3f}"
        )
        print("  Unsupervised PLC Tag Discovery (Healthy R²_pred):")
        for name, sk, act in zip(TIA_OBS_CHANNELS, calib["skills"], calib["active_mask"]):
            role = "ACTIVE (coupled)" if act else "IGNORED (noise) "
            print(f"    {name:14s}: R² = {sk:.4f}  [{role}]")

        print(f"\n[3/4] Running 5-regime closed-loop verification ({5 * args.seg_sec:.0f}s) with live DB write-back...")
        verif = run_closed_loop_verification(
            client=client,
            model=model,
            normalizer=normalizer,
            calib=calib,
            device=device,
            seg_steps=seg_steps,
        )

        print("\n[4/4] Verification Summary (LeJEPA vs Standard PLC Alarms):")
        ov = verif["overall"]
        print(
            f"  Overall Zero-Shot AUROC : LeJEPA={ov['lejepa_auc']:.4f} (AP={ov['lejepa_ap']:.4f}) | "
            f"|PV-SP|={ov['pv_err_auc']:.4f} | Static-Z={ov['static_z_auc']:.4f}"
        )
        print(
            f"  Healthy FPR             : {100.0 * verif['healthy_fpr']:.2f}% | "
            f"GPU Inference Latency: {verif['infer_ms']:.2f} ms/scan (budget: 50.0 ms)"
        )
        for lbl, m in verif["segments"].items():
            print(
                f"    Mode {m['fault_mode']} ({lbl:21s}): "
                f"LeJEPA={m['lejepa_auc']:.4f} | |PV-SP|={m['pv_err_auc']:.4f} | "
                f"Static-Z={m['static_z_auc']:.4f} | Alarm={100.0 * m['alarm_rate']:5.1f}%"
            )

        # Save outputs, session archive, and sample European TIA Trace CSV
        out_dir = Path("outputs")
        data_dir = Path("data/tia")
        out_dir.mkdir(parents=True, exist_ok=True)
        data_dir.mkdir(parents=True, exist_ok=True)

        plot_path = out_dir / "phase5_tia_bridge.png"
        save_phase5_plot(plot_path, calib, verif, dt=dt, mode_label=mode_label)

        # Save full healthy+verification trace as genuine TIA Trace CSV for Tier 1 testing
        full_obs = np.concatenate([healthy_ep.obs, verif["obs"]], axis=0)
        full_act = np.concatenate([healthy_ep.act, verif["sp"].reshape(-1, 1)], axis=0)
        full_fmode = np.concatenate(
            [np.zeros(healthy_ep.length, dtype=np.int32), verif["fault_modes"]], axis=0
        )
        csv_out = save_tia_trace_csv(
            data_dir / "sample_tia_trace.csv",
            SignalEpisode(obs=full_obs, act=full_act, fault_mask=(full_fmode > 0).astype(np.float32)),
            dt=dt,
            fault_modes=full_fmode,
        )

        np.savez_compressed(
            data_dir / "tia_session.npz",
            dt=np.float32(dt),
            mode=np.array(args.mode),
            healthy_obs=healthy_ep.obs,
            healthy_act=healthy_ep.act,
            verif_sp=verif["sp"],
            verif_obs=verif["obs"],
            verif_fault_modes=verif["fault_modes"],
            verif_jepa_scores=verif["jepa_scores"],
            verif_pv_err=verif["pv_err_score"],
            verif_static_z=verif["static_z_score"],
            threshold=np.float32(calib["threshold"]),
            skills=np.asarray(calib["skills"], dtype=np.float32),
        )

        summary = {
            "mode": args.mode,
            "mode_label": mode_label,
            "dt": dt,
            "train_sec": calib["train_sec"],
            "infer_ms": verif["infer_ms"],
            "eff_rank": calib["eff_rank"],
            "threshold": round(float(calib["threshold"]), 4),
            "healthy_fpr": verif["healthy_fpr"],
            "skills": dict(zip(TIA_OBS_CHANNELS, calib["skills"])),
            "overall": verif["overall"],
            "segments": verif["segments"],
        }
        json_path = out_dir / "phase5_tia_results.json"
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved: {plot_path}, {json_path}, {csv_out}")

        if args.interactive:
            run_interactive_watch_loop(client, model, normalizer, calib, device)


if __name__ == "__main__":
    main()
