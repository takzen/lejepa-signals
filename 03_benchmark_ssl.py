"""Phase 2: Head-to-Head SSL Ablation Benchmark on Multi-Channel Signals.

Fair, apples-to-apples comparison of 4 self-supervised paradigms sharing the exact
same GroupedChannelPatchEncoder, SpatioTemporalActionPredictor trunk, 2D
spatio-temporal masking, optimizer, step budget, and unsupervised evaluation:
  1. LeJEPA (SIGReg)  : single encoder, 1 hyperparameter (lambda), O(N) Epps-Pulley.
  2. VICReg-TS        : single encoder, 3 weights (sim, var, cov), O(D^2) covariance.
  3. EMA-JEPA         : I-JEPA style cosine-EMA target encoder + LayerNorm + stop-grad.
  4. MAE (Waveform)   : raw waveform MSE decoder on identical backbone.

Three controlled stress-test suites:
  Suite 1 - Noise Invariance: Clean (5 phys + 0 distractors) vs Heavy Distractor
            Noise (5 phys + 64 distractors = 69 channels, 92.8% noise).
  Suite 2 - Hyperparameter Sensitivity: 1D sweep over lambda for LeJEPA vs
            2D grid sweep over (var_w, cov_w) for VICReg-TS (32 distractors).
  Suite 3 - Small-Batch Edge Regime: B in {16, 32, 128} at fixed gradient-step
            budget across all 4 SSL methods (32 distractors).
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from adapters import ChannelNormalizer, SignalEpisode, SlidingWindowDataset


# ---------------------------------------------------------------------------
# 0. Import Single-Source Components from Phases 0 & 1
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

EppsPulley = _P0.EppsPulley
effective_rank = _P0.effective_rank

PHYSICAL_CHANNELS = _P1.PHYSICAL_CHANNELS
ACTION_CHANNELS = _P1.ACTION_CHANNELS
simulate_plant_episode = _P1.simulate_plant_episode
GroupedChannelPatchEncoder = _P1.GroupedChannelPatchEncoder
SpatioTemporalActionPredictor = _P1.SpatioTemporalActionPredictor
fit_ridge_probe = _P1.fit_ridge_probe
compute_auroc_auprc = _P1.compute_auroc_auprc


# ---------------------------------------------------------------------------
# 1. Shared 2D Spatio-Temporal Mask Sampler & 4 SSL Models
# ---------------------------------------------------------------------------


def sample_spatiotemporal_mask(
    batch_size: int,
    n_patches: int,
    in_channels: int,
    n_mask: int,
    device: torch.device,
    channel_mask_prob: float = 0.25,
) -> torch.Tensor:
    """Identical 2D (time x channel) mask across all 4 SSL methods."""
    mask = torch.zeros((batch_size, n_patches, in_channels), dtype=torch.bool, device=device)

    half = batch_size // 2
    if half > 0:
        is_future = torch.rand(half, device=device) < 0.5
        max_int = max(2, n_patches - n_mask)
        r_starts = torch.randint(1, max_int, (half,), device=device)
        starts = torch.where(is_future, torch.full_like(r_starts, n_patches - n_mask), r_starts)
        pos = torch.arange(n_patches, device=device).unsqueeze(0)
        t_mask = (pos >= starts.unsqueeze(1)) & (pos < (starts + n_mask).unsqueeze(1))
        mask[:half] = t_mask.unsqueeze(-1).expand(-1, -1, in_channels)

    rem = batch_size - half
    if rem > 0:
        ch_mask = torch.rand((rem, 1, in_channels), device=device) < channel_mask_prob
        none_masked = ~ch_mask.any(dim=-1, keepdim=True)
        rand_ch = torch.randint(0, in_channels, (rem, 1, 1), device=device)
        fallback = torch.zeros_like(ch_mask).scatter_(-1, rand_ch, True)
        ch_mask = torch.where(none_masked, fallback, ch_mask)
        mask[half:] = ch_mask.expand(-1, n_patches, -1)

    return mask


class BaseSignalSSL(nn.Module):
    """Common interface for LeJEPA, VICReg-TS, EMA-JEPA, and MAE."""

    def __init__(
        self,
        in_channels: int,
        act_dim: int = 1,
        window_len: int = 128,
        patch_len: int = 8,
        embed_per_ch: int = 4,
        d_model: int = 128,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.act_dim = int(act_dim)
        self.window_len = int(window_len)
        self.patch_len = int(patch_len)
        self.n_patches = self.window_len // self.patch_len
        self.embed_per_ch = int(embed_per_ch)
        self.d_model = int(d_model)

        self.encoder = GroupedChannelPatchEncoder(
            in_channels=in_channels,
            patch_len=patch_len,
            hidden_per_ch=8,
            embed_per_ch=embed_per_ch,
        )

    def post_step_update(self, progress: float) -> None:
        """Optional hook called after optimizer.step() (used by EMA-JEPA)."""

    @torch.no_grad()
    def encode_features(self, obs: torch.Tensor) -> torch.Tensor:
        """Return frozen patch embeddings (B, N_p, C, d_c) for probing."""
        return self.encoder(obs)

    def _target_for_eval(self, obs: torch.Tensor) -> torch.Tensor:
        """Target tensor (B, N_p, C, D_tgt) against which predictor output is compared."""
        return self.encoder(obs)

    def _predict_masked(
        self,
        z_online: torch.Tensor,
        mask: torch.Tensor,
        act: torch.Tensor | None,
    ) -> torch.Tensor:
        raise NotImplementedError

    @torch.no_grad()
    def temporal_channel_errors(
        self,
        obs: torch.Tensor,
        act: torch.Tensor | None = None,
        n_future: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Causal future prediction error per channel over last n_future patches.

        Returns (max_l2, mse_c, tgt_mean_c, tgt_sq_c) so exact centered Var(target)
        is computed fairly even for uncentered regularizers (e.g., VICReg-TS).
        """
        z_in = self.encoder(obs)
        target = self._target_for_eval(obs)
        mask = torch.zeros(
            (obs.shape[0], self.n_patches, self.in_channels),
            dtype=torch.bool,
            device=obs.device,
        )
        mask[:, -n_future:, :] = True
        pred = self._predict_masked(z_in, mask, act)

        tgt_tail = target[:, -n_future:, :, :]
        diff = pred[:, -n_future:, :, :] - tgt_tail
        max_l2 = diff.norm(p=2, dim=-1).max(dim=1).values
        mse_c = diff.square().mean(dim=(1, 3))
        tgt_mean_c = tgt_tail.mean(dim=1)             # (B, C, D_tgt)
        tgt_sq_c = tgt_tail.square().mean(dim=1)      # (B, C, D_tgt)
        return max_l2, mse_c, tgt_mean_c, tgt_sq_c

    @torch.no_grad()
    def cross_channel_errors(
        self,
        obs: torch.Tensor,
        act: torch.Tensor | None,
        channels: Sequence[int],
        n_future: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Leave-one-channel-out consistency error for selected channels."""
        z_in = self.encoder(obs)
        target = self._target_for_eval(obs)
        bsz = obs.shape[0]
        k_ch = len(channels)
        if k_ch == 0:
            empty = torch.zeros((bsz, 0), device=obs.device, dtype=z_in.dtype)
            return empty, empty

        z_rep = (
            z_in.unsqueeze(1)
            .expand(bsz, k_ch, self.n_patches, self.in_channels, self.embed_per_ch)
            .reshape(bsz * k_ch, self.n_patches, self.in_channels, self.embed_per_ch)
        )
        act_rep = (
            act.unsqueeze(1)
            .expand(bsz, k_ch, self.window_len, -1)
            .reshape(bsz * k_ch, self.window_len, -1)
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

        pred_flat = self._predict_masked(z_rep, mask_flat, act_rep)
        d_tgt = pred_flat.shape[-1]
        pred = pred_flat.reshape(bsz, k_ch, self.n_patches, self.in_channels, d_tgt)

        ch_idx = torch.tensor(channels, device=obs.device, dtype=torch.long)
        k_idx = torch.arange(k_ch, device=obs.device, dtype=torch.long)
        pred_sel = (
            pred[:, :, -n_future:, :, :]
            .permute(0, 2, 1, 3, 4)[:, :, k_idx, ch_idx, :]
            .permute(0, 2, 1, 3)
        )
        tgt_sel = target[:, -n_future:, ch_idx, :].permute(0, 2, 1, 3)

        diff = pred_sel - tgt_sel
        l2_mean = diff.norm(p=2, dim=-1).mean(dim=-1)
        mse_val = diff.square().mean(dim=(2, 3))
        return l2_mean, mse_val


class LeJEPAModel(BaseSignalSSL):
    """Method 1: Pure LeJEPA (SIGReg), 1 hyperparameter (lambda), single encoder."""

    def __init__(
        self,
        in_channels: int,
        act_dim: int = 1,
        window_len: int = 128,
        patch_len: int = 8,
        embed_per_ch: int = 4,
        d_model: int = 128,
        sigreg_lambda: float = 0.05,
        sigreg_slices: int = 32,
        sigreg_patches: int = 2,
    ) -> None:
        super().__init__(in_channels, act_dim, window_len, patch_len, embed_per_ch, d_model)
        self.sigreg_lambda = float(sigreg_lambda)
        self.sigreg_slices = int(sigreg_slices)
        self.sigreg_patches = int(sigreg_patches)
        self.predictor = SpatioTemporalActionPredictor(
            in_channels, embed_per_ch, self.n_patches, patch_len, act_dim, d_model, 4, 3
        )
        self.epps_pulley = EppsPulley(t_max=3.0, n_points=17)

    def _predict_masked(self, z_online, mask, act):
        return self.predictor(z_online, mask, act)

    def forward_loss(self, obs: torch.Tensor, act: torch.Tensor | None, n_mask: int = 4) -> dict[str, torch.Tensor]:
        z = self.encoder(obs)
        mask = sample_spatiotemporal_mask(obs.shape[0], self.n_patches, self.in_channels, n_mask, obs.device)
        z_hat = self.predictor(z, mask, act)
        pred_loss = F.mse_loss(z_hat[mask], z[mask])

        idx = torch.randperm(self.n_patches, device=obs.device)[: self.sigreg_patches]
        z_flat = z[:, idx, :, :].reshape(obs.shape[0], -1, self.embed_per_ch)
        dirs = F.normalize(
            torch.randn((self.embed_per_ch, self.sigreg_slices), device=obs.device, dtype=z.dtype),
            p=2,
            dim=0,
            eps=1e-12,
        )
        sig_loss = self.epps_pulley(torch.matmul(z_flat, dirs)).mean()
        total = (1.0 - self.sigreg_lambda) * pred_loss + self.sigreg_lambda * sig_loss
        return {"loss": total, "pred_loss": pred_loss, "reg_loss": sig_loss, "z": z}


class VICRegTSModel(BaseSignalSSL):
    """Method 2: VICReg-TS (3 weights: sim_w, var_w, cov_w), single encoder."""

    def __init__(
        self,
        in_channels: int,
        act_dim: int = 1,
        window_len: int = 128,
        patch_len: int = 8,
        embed_per_ch: int = 4,
        d_model: int = 128,
        sim_w: float = 1.0,
        var_w: float = 1.0,
        cov_w: float = 0.04,
    ) -> None:
        super().__init__(in_channels, act_dim, window_len, patch_len, embed_per_ch, d_model)
        self.sim_w = float(sim_w)
        self.var_w = float(var_w)
        self.cov_w = float(cov_w)
        self.predictor = SpatioTemporalActionPredictor(
            in_channels, embed_per_ch, self.n_patches, patch_len, act_dim, d_model, 4, 3
        )

    def _predict_masked(self, z_online, mask, act):
        return self.predictor(z_online, mask, act)

    def forward_loss(self, obs: torch.Tensor, act: torch.Tensor | None, n_mask: int = 4) -> dict[str, torch.Tensor]:
        z = self.encoder(obs)
        mask = sample_spatiotemporal_mask(obs.shape[0], self.n_patches, self.in_channels, n_mask, obs.device)
        z_hat = self.predictor(z, mask, act)
        sim_loss = F.mse_loss(z_hat[mask], z[mask])

        # Vectorized per-(patch, channel) variance & off-diagonal covariance across batch B
        bsz = obs.shape[0]
        idx = torch.randperm(self.n_patches, device=obs.device)[:4]
        z_sub = z[:, idx, :, :].reshape(bsz, -1, self.embed_per_ch)  # (B, K, D)
        zc = z_sub - z_sub.mean(dim=0, keepdim=True)
        std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
        var_loss = F.relu(1.0 - std).mean()

        cov = torch.einsum("bkd,bke->kde", zc, zc) / max(bsz - 1, 1)
        eye = torch.eye(self.embed_per_ch, device=obs.device, dtype=z.dtype).unsqueeze(0)
        off_diag = cov * (1.0 - eye)
        cov_loss = (off_diag.square().sum(dim=(1, 2)) / self.embed_per_ch).mean()

        reg_loss = self.var_w * var_loss + self.cov_w * cov_loss
        total = self.sim_w * sim_loss + reg_loss
        return {"loss": total, "pred_loss": sim_loss, "reg_loss": reg_loss, "z": z}


class EMAJEPAModel(BaseSignalSSL):
    """Method 3: I-JEPA style momentum target encoder + LayerNorm + stop-gradient."""

    def __init__(
        self,
        in_channels: int,
        act_dim: int = 1,
        window_len: int = 128,
        patch_len: int = 8,
        embed_per_ch: int = 4,
        d_model: int = 128,
        ema_start: float = 0.985,
        ema_end: float = 0.996,
    ) -> None:
        super().__init__(in_channels, act_dim, window_len, patch_len, embed_per_ch, d_model)
        self.ema_start = float(ema_start)
        self.ema_end = float(ema_end)
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.predictor = SpatioTemporalActionPredictor(
            in_channels, embed_per_ch, self.n_patches, patch_len, act_dim, d_model, 4, 3
        )

    @torch.no_grad()
    def post_step_update(self, progress: float) -> None:
        # Cosine momentum schedule (Assran et al., I-JEPA 2023)
        tau = self.ema_end - (self.ema_end - self.ema_start) * 0.5 * (1.0 + math.cos(math.pi * progress))
        for p_o, p_t in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_t.data.mul_(tau).add_(p_o.data, alpha=1.0 - tau)

    @torch.no_grad()
    def _target_for_eval(self, obs: torch.Tensor) -> torch.Tensor:
        z_t = self.target_encoder(obs)
        return F.layer_norm(z_t, (self.embed_per_ch,))

    def _predict_masked(self, z_online, mask, act):
        return self.predictor(z_online, mask, act)

    def forward_loss(self, obs: torch.Tensor, act: torch.Tensor | None, n_mask: int = 4) -> dict[str, torch.Tensor]:
        z_online = self.encoder(obs)
        with torch.no_grad():
            z_tgt = F.layer_norm(self.target_encoder(obs), (self.embed_per_ch,))
        mask = sample_spatiotemporal_mask(obs.shape[0], self.n_patches, self.in_channels, n_mask, obs.device)
        z_hat = self.predictor(z_online, mask, act)
        pred_loss = F.mse_loss(z_hat[mask], z_tgt[mask])
        zero = torch.zeros((), device=obs.device, dtype=obs.dtype)
        return {"loss": pred_loss, "pred_loss": pred_loss, "reg_loss": zero, "z": z_online}


class WaveformMAEModel(BaseSignalSSL):
    """Method 4: Masked Autoencoder decoding raw waveforms on the identical trunk."""

    def __init__(
        self,
        in_channels: int,
        act_dim: int = 1,
        window_len: int = 128,
        patch_len: int = 8,
        embed_per_ch: int = 4,
        d_model: int = 128,
    ) -> None:
        super().__init__(in_channels, act_dim, window_len, patch_len, embed_per_ch, d_model)
        # Identical Transformer trunk, output head reconstructs raw patch waveform (P samples/ch)
        self.decoder = SpatioTemporalActionPredictor(
            in_channels, embed_per_ch, self.n_patches, patch_len, act_dim, d_model, 4, 3
        )
        self.decoder.out_head = nn.Linear(d_model, in_channels * patch_len)

    def _obs_to_patches(self, obs: torch.Tensor) -> torch.Tensor:
        # (B, T, C) -> (B, N_p, C, P)
        bsz, _, n_ch = obs.shape
        return obs.reshape(bsz, self.n_patches, self.patch_len, n_ch).permute(0, 1, 3, 2)

    @torch.no_grad()
    def _target_for_eval(self, obs: torch.Tensor) -> torch.Tensor:
        return self._obs_to_patches(obs)

    def _predict_masked(self, z_online: torch.Tensor, mask: torch.Tensor, act: torch.Tensor | None) -> torch.Tensor:
        bsz, n_patches, n_ch, d_c = z_online.shape
        mask_f = mask.unsqueeze(-1).to(z_online.dtype)
        slot_in = torch.cat([z_online * (1.0 - mask_f), mask_f], dim=-1).reshape(
            bsz, n_patches, n_ch * (d_c + 1)
        )
        tokens = self.decoder.in_proj(slot_in)
        if self.decoder.act_proj is not None and act is not None:
            act_patches = act.reshape(bsz, n_patches, self.patch_len * self.act_dim)
            tokens = tokens + self.decoder.act_proj(act_patches)
        tokens = tokens + self.decoder.pos_emb[:, :n_patches, :]
        h = self.decoder.transformer(tokens)
        out = self.decoder.out_head(self.decoder.out_norm(h))
        return out.reshape(bsz, n_patches, n_ch, self.patch_len)

    def forward_loss(self, obs: torch.Tensor, act: torch.Tensor | None, n_mask: int = 4) -> dict[str, torch.Tensor]:
        z = self.encoder(obs)
        mask = sample_spatiotemporal_mask(obs.shape[0], self.n_patches, self.in_channels, n_mask, obs.device)
        x_hat = self._predict_masked(z, mask, act)
        x_true = self._obs_to_patches(obs)
        recon_loss = F.mse_loss(x_hat[mask], x_true[mask])
        zero = torch.zeros((), device=obs.device, dtype=obs.dtype)
        return {"loss": recon_loss, "pred_loss": recon_loss, "reg_loss": zero, "z": z}


# ---------------------------------------------------------------------------
# 2. Fast GPU-Resident Dataset Bundle & Unified Evaluation Protocol
# ---------------------------------------------------------------------------


@dataclass
class BenchmarkBundle:
    """All pre-simulated, pre-stacked datasets for one distractor level."""

    n_distractors: int
    n_channels: int
    train_obs: torch.Tensor       # (N_tr, T, C) on device
    train_act: torch.Tensor       # (N_tr, T, 1) on device
    val_obs: np.ndarray
    val_act: np.ndarray
    val_hid: dict[str, np.ndarray]
    probe_obs: np.ndarray
    probe_hid: dict[str, np.ndarray]
    wear_tr_obs: np.ndarray
    wear_tr_hid: dict[str, np.ndarray]
    wear_te_obs: np.ndarray
    wear_te_hid: dict[str, np.ndarray]
    hard_obs: np.ndarray
    hard_act: np.ndarray
    fault_eval: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]  # (obs, act, y)


def _stack_dataset(ds: SlidingWindowDataset) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    n = len(ds)
    t_len = ds.window_len
    c_obs = ds.episodes[0].n_obs
    c_act = ds.episodes[0].n_act
    obs = np.empty((n, t_len, c_obs), dtype=np.float32)
    act = np.empty((n, t_len, c_act), dtype=np.float32)
    hidden_keys = list(ds.episodes[0].hidden.keys())
    hidden = {k: np.empty(n, dtype=np.float32) for k in hidden_keys}
    fault = np.empty(n, dtype=np.float32)
    for i, (ep_idx, start) in enumerate(ds.index):
        ep = ds.episodes[ep_idx]
        end = start + t_len
        tail = end - ds.target_tail_len
        obs[i] = ep.obs[start:end]
        assert ep.act is not None
        act[i] = ep.act[start:end]
        if ep.fault_mask is not None:
            fault[i] = 1.0 if ep.fault_mask[tail:end].mean() > 0.0 else 0.0
        for k in hidden_keys:
            hidden[k][i] = float(ep.hidden[k][tail:end].mean())
    hidden["fault"] = fault
    return obs, act, hidden


def build_benchmark_bundle(
    n_distractors: int,
    seed: int,
    device: torch.device,
    n_train_eps: int = 32,
    window_len: int = 128,
    tail_len: int = 32,
) -> BenchmarkBundle:
    rng = np.random.default_rng(seed)
    train_eps = [
        simulate_plant_episode(rng, length=2400, n_distractors=n_distractors, regime="healthy")
        for _ in range(n_train_eps)
    ]
    val_eps = [
        simulate_plant_episode(rng, length=2400, n_distractors=n_distractors, regime="healthy")
        for _ in range(8)
    ]
    wear_levels = np.linspace(0.0, 1.0, 10)
    wear_tr_eps = [
        simulate_plant_episode(rng, length=1800, n_distractors=n_distractors, constant_wear=float(w))
        for w in wear_levels[::2]
    ]
    wear_te_eps = [
        simulate_plant_episode(rng, length=1800, n_distractors=n_distractors, constant_wear=float(w))
        for w in wear_levels[1::2]
    ]

    fault_types = (
        "bearing_impulse_wear",
        "sudden_mechanical_drag",
        "gradual_sensor_bias_drift",
        "intermittent_wiring_drop",
    )
    hard_healthy_eps = [
        simulate_plant_episode(rng, length=2400, n_distractors=n_distractors, regime="hard_healthy")
        for _ in range(3)
    ]
    fault_suite = {
        ft: [
            simulate_plant_episode(
                rng,
                length=2400,
                n_distractors=n_distractors,
                regime="healthy",
                fault_type=ft,
                fault_onset=800,
            )
            for _ in range(3)
        ]
        for ft in fault_types
    }

    normalizer = ChannelNormalizer().fit(train_eps)
    train_ds = SlidingWindowDataset(train_eps, window_len=window_len, stride=10, normalizer=normalizer, target_tail_len=tail_len)
    val_ds = SlidingWindowDataset(val_eps, window_len=window_len, stride=16, normalizer=normalizer, target_tail_len=tail_len)
    probe_tr_ds = SlidingWindowDataset(train_eps[:10], window_len=window_len, stride=16, normalizer=normalizer, target_tail_len=tail_len)
    wear_tr_ds = SlidingWindowDataset(wear_tr_eps, window_len=window_len, stride=16, normalizer=normalizer, target_tail_len=tail_len)
    wear_te_ds = SlidingWindowDataset(wear_te_eps, window_len=window_len, stride=16, normalizer=normalizer, target_tail_len=tail_len)
    hard_ds = SlidingWindowDataset(hard_healthy_eps, window_len=window_len, stride=16, normalizer=normalizer, target_tail_len=tail_len)

    # Pre-stack training windows onto GPU once
    obs_tr_np, act_tr_np, _ = _stack_dataset(train_ds)
    train_obs = torch.from_numpy(obs_tr_np).to(device)
    train_act = torch.from_numpy(act_tr_np).to(device)

    val_obs, val_act, val_hid = _stack_dataset(val_ds)
    probe_obs, _, probe_hid = _stack_dataset(probe_tr_ds)
    wear_tr_obs, _, wear_tr_hid = _stack_dataset(wear_tr_ds)
    wear_te_obs, _, wear_te_hid = _stack_dataset(wear_te_ds)
    hard_obs, hard_act, _ = _stack_dataset(hard_ds)

    fault_eval: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for ft, eps in fault_suite.items():
        fds = SlidingWindowDataset(eps, window_len=window_len, stride=16, normalizer=normalizer, target_tail_len=tail_len)
        fo, fa, fh = _stack_dataset(fds)
        fault_eval[ft] = (fo, fa, fh["fault"])

    return BenchmarkBundle(
        n_distractors=n_distractors,
        n_channels=len(PHYSICAL_CHANNELS) + n_distractors,
        train_obs=train_obs,
        train_act=train_act,
        val_obs=val_obs,
        val_act=val_act,
        val_hid=val_hid,
        probe_obs=probe_obs,
        probe_hid=probe_hid,
        wear_tr_obs=wear_tr_obs,
        wear_tr_hid=wear_tr_hid,
        wear_te_obs=wear_te_obs,
        wear_te_hid=wear_te_hid,
        hard_obs=hard_obs,
        hard_act=hard_act,
        fault_eval=fault_eval,
    )


class UnifiedUnsupervisedCalibrator:
    """Identical healthy-val unsupervised anomaly calibrator for ALL 4 SSL methods."""

    def __init__(self, skill_floor: float = 0.15) -> None:
        self.skill_floor = float(skill_floor)
        self.temporal_skill: np.ndarray | None = None
        self.cross_skill: np.ndarray | None = None
        self.active_channels: list[int] = []
        self.temp_mu: np.ndarray | None = None
        self.temp_sd: np.ndarray | None = None
        self.cross_mu: np.ndarray | None = None
        self.cross_sd: np.ndarray | None = None
        self.temp_w: np.ndarray | None = None
        self.cross_w: np.ndarray | None = None
        self.thresh_2pct: float = 0.0

    @torch.no_grad()
    def fit(
        self,
        model: BaseSignalSSL,
        val_obs_np: np.ndarray,
        val_act_np: np.ndarray,
        device: torch.device,
        n_future: int = 4,
    ) -> UnifiedUnsupervisedCalibrator:
        model.eval()
        l2_list, mse_list, mean_list, sq_list = [], [], [], []
        bs = 512
        for i in range(0, len(val_obs_np), bs):
            o = torch.from_numpy(val_obs_np[i : i + bs]).to(device)
            a = torch.from_numpy(val_act_np[i : i + bs]).to(device)
            l2_c, mse_c, tm_c, tsq_c = model.temporal_channel_errors(o, a, n_future=n_future)
            l2_list.append(l2_c.cpu().numpy())
            mse_list.append(mse_c.cpu().numpy())
            mean_list.append(tm_c.cpu().numpy())
            sq_list.append(tsq_c.cpu().numpy())

        l2_t = np.concatenate(l2_list, axis=0)
        mse_t = np.concatenate(mse_list, axis=0)
        tm_all = np.concatenate(mean_list, axis=0)     # (N, C, D_tgt)
        tsq_all = np.concatenate(sq_list, axis=0)      # (N, C, D_tgt)
        # Exact centered Var(target) per channel (fair for uncentered regularizers like VICReg)
        mu_tgt = tm_all.mean(axis=0)                   # (C, D_tgt)
        var_tgt = np.maximum(tsq_all.mean(axis=0) - mu_tgt**2, 0.0).mean(axis=-1)  # (C,)

        self.temporal_skill = np.clip(
            1.0 - mse_t.mean(axis=0) / np.maximum(var_tgt, 1e-6), 0.0, 1.0
        )
        self.active_channels = [int(c) for c, sk in enumerate(self.temporal_skill) if sk >= self.skill_floor]
        if not self.active_channels:
            self.active_channels = [int(np.argmax(self.temporal_skill))]
        if len(self.active_channels) > 10:
            order = np.argsort(-self.temporal_skill)[:10]
            self.active_channels = sorted(int(c) for c in order)

        cl2_list, cmse_list = [], []
        for i in range(0, len(val_obs_np), bs):
            o = torch.from_numpy(val_obs_np[i : i + bs]).to(device)
            a = torch.from_numpy(val_act_np[i : i + bs]).to(device)
            cl2, cmse = model.cross_channel_errors(o, a, self.active_channels, n_future=n_future)
            cl2_list.append(cl2.cpu().numpy())
            cmse_list.append(cmse.cpu().numpy())

        cl2_all = np.concatenate(cl2_list, axis=0)
        cmse_all = np.concatenate(cmse_list, axis=0)
        active_var = var_tgt[self.active_channels]
        self.cross_skill = np.clip(
            1.0 - cmse_all.mean(axis=0) / np.maximum(active_var, 1e-6), 0.0, 1.0
        )

        act_l2_t = l2_t[:, self.active_channels]
        self.temp_mu = np.median(act_l2_t, axis=0)
        self.temp_sd = np.maximum(np.quantile(act_l2_t, 0.95, axis=0) - self.temp_mu, 1e-3)
        self.cross_mu = np.median(cl2_all, axis=0)
        self.cross_sd = np.maximum(np.quantile(cl2_all, 0.95, axis=0) - self.cross_mu, 1e-3)

        tw = self.temporal_skill[self.active_channels] ** 2
        self.temp_w = tw / max(float(tw.sum()), 1e-8)
        cw = self.cross_skill**2
        self.cross_w = cw / max(float(cw.sum()), 1e-8) if float(cw.sum()) > 1e-8 else np.zeros_like(cw)

        val_scores = self._combine(act_l2_t, cl2_all)
        self.thresh_2pct = float(np.quantile(val_scores, 0.98))
        return self

    def _combine(self, active_temp_l2: np.ndarray, cross_l2: np.ndarray) -> np.ndarray:
        assert self.temp_mu is not None and self.temp_sd is not None
        assert self.cross_mu is not None and self.cross_sd is not None
        assert self.temp_w is not None and self.cross_w is not None
        assert self.cross_skill is not None

        zt = np.maximum((active_temp_l2 - self.temp_mu) / self.temp_sd, 0.0)
        zc = np.maximum((cross_l2 - self.cross_mu) / self.cross_sd, 0.0)
        st = np.sqrt((zt**2 * self.temp_w).sum(axis=1)) + 0.35 * zt.max(axis=1)
        sc = np.sqrt((zc**2 * self.cross_w).sum(axis=1)) + 0.35 * (zc * (self.cross_skill >= 0.20)).max(axis=1)
        return 0.5 * st + 0.5 * sc

    @torch.no_grad()
    def score_arrays(
        self,
        model: BaseSignalSSL,
        obs_np: np.ndarray,
        act_np: np.ndarray,
        device: torch.device,
        n_future: int = 4,
    ) -> np.ndarray:
        model.eval()
        scores = []
        bs = 512
        for i in range(0, len(obs_np), bs):
            o = torch.from_numpy(obs_np[i : i + bs]).to(device)
            a = torch.from_numpy(act_np[i : i + bs]).to(device)
            l2_t, _, _, _ = model.temporal_channel_errors(o, a, n_future=n_future)
            cl2, _ = model.cross_channel_errors(o, a, self.active_channels, n_future=n_future)
            scores.append(self._combine(l2_t[:, self.active_channels].cpu().numpy(), cl2.cpu().numpy()))
        return np.concatenate(scores, axis=0)


@dataclass
class RunMetrics:
    method: str
    tag: str
    n_distractors: int
    batch_size: int
    steps: int
    train_sec: float
    peak_vram_mb: float
    ch_eff_rank: float
    active_phys_found: int
    active_dist_leaked: int
    probe_load: float
    probe_power: float
    probe_temp: float
    probe_wear: float
    probe_mean: float
    auc_bearing: float
    auc_drag: float
    auc_drift: float
    auc_drop: float
    auc_overall: float
    ap_overall: float
    hard_fpr: float


def train_and_evaluate(
    method_name: str,
    tag: str,
    model: BaseSignalSSL,
    bundle: BenchmarkBundle,
    device: torch.device,
    steps: int = 1200,
    batch_size: int = 128,
    lr: float = 2.5e-3,
    seed: int = 42,
    n_future: int = 4,
) -> RunMetrics:
    """Train one SSL model for a fixed optimizer step budget and run full evaluation."""
    torch.manual_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    n_train = bundle.train_obs.shape[0]
    gen = torch.Generator(device=device).manual_seed(seed + 101)
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        mem_base = torch.cuda.memory_allocated(device)

    t0 = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, n_train, (batch_size,), device=device, generator=gen)
        obs = bundle.train_obs[idx]
        act = bundle.train_act[idx]

        opt.zero_grad(set_to_none=True)
        out = model.forward_loss(obs, act, n_mask=n_future)
        loss = out["loss"]
        if not torch.isfinite(loss):
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        model.post_step_update(step / steps)
        sched.step()

    if is_cuda:
        torch.cuda.synchronize()
        peak_vram_mb = max(0.0, (torch.cuda.max_memory_allocated(device) - mem_base) / (1024.0**2))
    else:
        peak_vram_mb = 0.0
    train_sec = time.perf_counter() - t0

    # --- Evaluation (using pre-stacked arrays for fast zero-overhead scoring) ---
    model.eval()
    val_obs, val_act, val_hid = bundle.val_obs, bundle.val_act, bundle.val_hid
    pr_obs, pr_hid = bundle.probe_obs, bundle.probe_hid
    wtr_obs, wtr_hid = bundle.wear_tr_obs, bundle.wear_tr_hid
    wte_obs, wte_hid = bundle.wear_te_obs, bundle.wear_te_hid

    # Per-channel effective rank on physical channels (healthy validation batch)
    with torch.no_grad():
        z_diag = model.encode_features(torch.from_numpy(val_obs[:256]).to(device))[:, -1, :, :]
        ch_ranks = [effective_rank(z_diag[:, c, :]) for c in range(len(PHYSICAL_CHANNELS))]
        ch_eff_rank = float(np.mean(ch_ranks))

    # Unsupervised healthy-val calibration (identical across all 4 methods)
    cal = UnifiedUnsupervisedCalibrator(skill_floor=0.15).fit(model, val_obs, val_act, device, n_future=n_future)
    assert cal.temporal_skill is not None
    n_phys = len(PHYSICAL_CHANNELS)
    active_phys = sum(1 for c in cal.active_channels if c < n_phys)
    active_dist = sum(1 for c in cal.active_channels if c >= n_phys)

    # Frozen linear probes (weighted by unsupervised temporal predictability skill)
    skill_w = np.where(cal.temporal_skill >= 0.15, cal.temporal_skill, 0.0)
    if skill_w.sum() <= 1e-6:
        skill_w = np.ones_like(cal.temporal_skill)

    @torch.no_grad()
    def extract_z(obs_np: np.ndarray) -> np.ndarray:
        zs = []
        for i in range(0, len(obs_np), 256):
            o = torch.from_numpy(obs_np[i : i + 256]).to(device)
            z = model.encode_features(o)[:, -n_future:, :, :].mean(dim=1).cpu().numpy()
            z = z * skill_w[None, :, None]
            zs.append(z.reshape(z.shape[0], -1))
        return np.concatenate(zs, axis=0)

    z_pr, z_va = extract_z(pr_obs), extract_z(val_obs)
    z_wtr, z_wte = extract_z(wtr_obs), extract_z(wte_obs)

    r2_load, _ = fit_ridge_probe(z_pr, pr_hid["load_torque"], z_va, val_hid["load_torque"])
    r2_power, _ = fit_ridge_probe(z_pr, pr_hid["shaft_power"], z_va, val_hid["shaft_power"])
    r2_temp, _ = fit_ridge_probe(z_pr, pr_hid["core_temp"], z_va, val_hid["core_temp"])
    r2_wear, _ = fit_ridge_probe(z_wtr, wtr_hid["wear_level"], z_wte, wte_hid["wear_level"])
    r2_mean = float(np.mean([r2_load, r2_power, r2_temp, r2_wear]))

    # Zero-shot fault detection on pre-stacked hard-healthy and fault windows
    hard_s = cal.score_arrays(model, bundle.hard_obs, bundle.hard_act, device, n_future=n_future)
    hard_fpr = float((hard_s > cal.thresh_2pct).mean())

    per_fault_auc: dict[str, float] = {}
    all_y, all_s = [], []
    for ft, (fo, fa, fy) in bundle.fault_eval.items():
        fs = cal.score_arrays(model, fo, fa, device, n_future=n_future)
        y_cat = np.concatenate([np.zeros_like(hard_s), fy])
        s_cat = np.concatenate([hard_s, fs])
        auc_ft, _ = compute_auroc_auprc(y_cat, s_cat)
        per_fault_auc[ft] = auc_ft
        all_y.append(fy)
        all_s.append(fs)

    pool_y = np.concatenate([np.zeros_like(hard_s)] + all_y)
    pool_s = np.concatenate([hard_s] + all_s)
    auc_all, ap_all = compute_auroc_auprc(pool_y, pool_s)

    return RunMetrics(
        method=method_name,
        tag=tag,
        n_distractors=bundle.n_distractors,
        batch_size=batch_size,
        steps=steps,
        train_sec=train_sec,
        peak_vram_mb=peak_vram_mb,
        ch_eff_rank=ch_eff_rank,
        active_phys_found=active_phys,
        active_dist_leaked=active_dist,
        probe_load=r2_load,
        probe_power=r2_power,
        probe_temp=r2_temp,
        probe_wear=r2_wear,
        probe_mean=r2_mean,
        auc_bearing=per_fault_auc["bearing_impulse_wear"],
        auc_drag=per_fault_auc["sudden_mechanical_drag"],
        auc_drift=per_fault_auc["gradual_sensor_bias_drift"],
        auc_drop=per_fault_auc["intermittent_wiring_drop"],
        auc_overall=auc_all,
        ap_overall=ap_all,
        hard_fpr=hard_fpr,
    )


def build_method(
    method: str,
    n_channels: int,
    **kwargs,
) -> BaseSignalSSL:
    if method == "LeJEPA":
        return LeJEPAModel(in_channels=n_channels, **kwargs)
    if method == "VICReg-TS":
        return VICRegTSModel(in_channels=n_channels, **kwargs)
    if method == "EMA-JEPA":
        return EMAJEPAModel(in_channels=n_channels, **kwargs)
    if method == "MAE":
        return WaveformMAEModel(in_channels=n_channels, **kwargs)
    raise ValueError(f"Unknown method: {method}")


# ---------------------------------------------------------------------------
# 3. Three Benchmark Suites
# ---------------------------------------------------------------------------


def run_suite1_clean_vs_noisy(
    device: torch.device,
    steps: int,
    seed: int,
) -> list[RunMetrics]:
    """Suite 1: Clean (0 distractors) vs Heavy Noise (64 distractors = 69 ch)."""
    print("\n" + "=" * 96)
    print(f"SUITE 1: Clean (5ch) vs Heavy Distractor Noise (5 phys + 64 noise = 69ch) | steps={steps}, B=128")
    print("=" * 96)

    methods = ("LeJEPA", "VICReg-TS", "EMA-JEPA", "MAE")
    results: list[RunMetrics] = []

    header = (
        f"{'Regime':<10} {'Method':<10} | {'Probe R2':>8} (L/P/T/W)           | "
        f"{'AUROC':>6} {'AUPRC':>6} (brg/drg/drf/drp) | {'Rank':>4} {'Act':>5} {'Time':>5} {'VRAM':>6}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)

    for n_dist, label in ((0, "Clean(5)"), (64, "Noise(69)")):
        bundle = build_benchmark_bundle(n_distractors=n_dist, seed=seed, device=device)
        for mname in methods:
            torch.manual_seed(seed)
            model = build_method(mname, bundle.n_channels)
            res = train_and_evaluate(
                mname, label, model, bundle, device, steps=steps, batch_size=128, seed=seed
            )
            results.append(res)
            print(
                f"{label:<10} {mname:<10} | {res.probe_mean:8.4f} "
                f"({res.probe_load:+.2f}/{res.probe_power:+.2f}/{res.probe_temp:+.2f}/{res.probe_wear:+.2f}) | "
                f"{res.auc_overall:6.4f} {res.ap_overall:6.4f} "
                f"({res.auc_bearing:.2f}/{res.auc_drag:.2f}/{res.auc_drift:.2f}/{res.auc_drop:.2f}) | "
                f"{res.ch_eff_rank:4.2f} {res.active_phys_found}/{res.active_dist_leaked:<2d} "
                f"{res.train_sec:4.1f}s {res.peak_vram_mb:5.1f}M",
                flush=True,
            )
            if mname == "MAE" and n_dist > 0:
                # Also report classical uncalibrated raw-waveform MAE MSE (across all channels)
                model.eval()
                with torch.no_grad():
                    def raw_mae_err(o_np: np.ndarray, a_np: np.ndarray) -> np.ndarray:
                        errs = []
                        for i in range(0, len(o_np), 256):
                            o = torch.from_numpy(o_np[i : i + 256]).to(device)
                            a = torch.from_numpy(a_np[i : i + 256]).to(device)
                            _, mse_c, _, _ = model.temporal_channel_errors(o, a, n_future=4)
                            errs.append(mse_c.mean(dim=-1).cpu().numpy())
                        return np.concatenate(errs, axis=0)

                    h_raw = raw_mae_err(bundle.hard_obs, bundle.hard_act)
                    fy_all, fs_all = [], []
                    for _, (fo, fa, fy) in bundle.fault_eval.items():
                        fy_all.append(fy)
                        fs_all.append(raw_mae_err(fo, fa))
                    raw_auc, raw_ap = compute_auroc_auprc(
                        np.concatenate([np.zeros_like(h_raw)] + fy_all),
                        np.concatenate([h_raw] + fs_all),
                    )
                print(
                    f"  [Note] Uncalibrated raw-waveform MAE (global MSE over all {bundle.n_channels}ch): "
                    f"AUROC={raw_auc:.4f}, AUPRC={raw_ap:.4f}",
                    flush=True,
                )
        del bundle
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return results


def run_suite2_hparam_sensitivity(
    bundle_32: BenchmarkBundle,
    device: torch.device,
    steps: int,
    seed: int,
) -> tuple[list[RunMetrics], list[RunMetrics]]:
    """Suite 2: 1-knob LeJEPA lambda sweep vs 2D (var_w, cov_w) VICReg-TS grid."""
    print("\n" + "=" * 96)
    print(f"SUITE 2: Hyperparameter Sensitivity (32 distractors = 37ch, steps={steps}, B=128)")
    print("=" * 96)

    # 1D sweep for LeJEPA (single hyperparameter lambda)
    lambdas = (0.005, 0.02, 0.05, 0.15, 0.35)
    lejepa_sweep: list[RunMetrics] = []
    print("LeJEPA (1 hyperparameter: lambda):")
    for lam in lambdas:
        torch.manual_seed(seed)
        model = LeJEPAModel(in_channels=bundle_32.n_channels, sigreg_lambda=lam)
        res = train_and_evaluate(
            "LeJEPA", f"lam={lam:g}", model, bundle_32, device, steps=steps, batch_size=128, seed=seed
        )
        lejepa_sweep.append(res)
        print(
            f"  lam={lam:<6g} | Probe R2={res.probe_mean:+.4f} | AUROC={res.auc_overall:.4f} | "
            f"Rank={res.ch_eff_rank:.2f} | Act={res.active_phys_found}/{res.active_dist_leaked} | {res.train_sec:.1f}s",
            flush=True,
        )

    # 2D sweep for VICReg-TS (var_w x cov_w, sim_w=1.0)
    var_ws = (0.05, 1.0, 10.0)
    cov_ws = (0.01, 0.5, 5.0)
    vicreg_sweep: list[RunMetrics] = []
    print("\nVICReg-TS (3 hyperparameters: sim_w=1.0, sweeping var_w x cov_w):")
    for vw in var_ws:
        for cw in cov_ws:
            torch.manual_seed(seed)
            model = VICRegTSModel(
                in_channels=bundle_32.n_channels, sim_w=1.0, var_w=vw, cov_w=cw
            )
            res = train_and_evaluate(
                "VICReg-TS",
                f"v={vw:g},c={cw:g}",
                model,
                bundle_32,
                device,
                steps=steps,
                batch_size=128,
                seed=seed,
            )
            vicreg_sweep.append(res)
            print(
                f"  var={vw:<4g} cov={cw:<4g} | Probe R2={res.probe_mean:+.4f} | "
                f"AUROC={res.auc_overall:.4f} | Rank={res.ch_eff_rank:.2f} | "
                f"Act={res.active_phys_found}/{res.active_dist_leaked} | {res.train_sec:.1f}s",
                flush=True,
            )

    return lejepa_sweep, vicreg_sweep


def run_suite3_small_batch(
    bundle_32: BenchmarkBundle,
    device: torch.device,
    steps: int,
    seed: int,
) -> list[RunMetrics]:
    """Suite 3: Small-batch edge/industrial regime (B = 16, 32, 128 at fixed step budget)."""
    print("\n" + "=" * 96)
    print(f"SUITE 3: Small-Batch Regime Stress Test (32 distractors = 37ch, steps={steps})")
    print("=" * 96)

    methods = ("LeJEPA", "VICReg-TS", "EMA-JEPA", "MAE")
    batches = (16, 32, 128)
    results: list[RunMetrics] = []

    header = f"{'B':>4} {'Method':<10} | {'Probe R2':>8} | {'AUROC':>6} {'AUPRC':>6} | {'Rank':>4} {'Act':>5} {'Time':>5}"
    print(header, flush=True)
    print("-" * len(header), flush=True)

    for bsz in batches:
        for mname in methods:
            torch.manual_seed(seed)
            model = build_method(mname, bundle_32.n_channels)
            res = train_and_evaluate(
                mname, f"B={bsz}", model, bundle_32, device, steps=steps, batch_size=bsz, seed=seed
            )
            results.append(res)
            print(
                f"{bsz:4d} {mname:<10} | {res.probe_mean:+8.4f} | {res.auc_overall:6.4f} {res.ap_overall:6.4f} | "
                f"{res.ch_eff_rank:4.2f} {res.active_phys_found}/{res.active_dist_leaked:<2d} {res.train_sec:4.1f}s",
                flush=True,
            )
        print("-" * len(header), flush=True)

    return results


# ---------------------------------------------------------------------------
# 4. Publication-Quality 2x2 Summary Visualization
# ---------------------------------------------------------------------------


def save_benchmark_figure(
    out_path: Path,
    suite1: list[RunMetrics],
    lejepa_sweep: list[RunMetrics],
    vicreg_sweep: list[RunMetrics],
    suite3: list[RunMetrics],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=140)
    fig.suptitle(
        "Phase 2: Head-to-Head SSL Benchmark (LeJEPA vs VICReg-TS vs EMA-JEPA vs Waveform MAE)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    methods = ("LeJEPA", "VICReg-TS", "EMA-JEPA", "MAE")
    colors = {
        "LeJEPA": "#2980b9",
        "VICReg-TS": "#e67e22",
        "EMA-JEPA": "#8e44ad",
        "MAE": "#7f8c8d",
    }

    # --- Panel A: Suite 1 (Clean vs Heavy 64-Distractor Noise: Fault AUROC & Probe R^2) ---
    ax = axes[0, 0]
    x = np.arange(len(methods))
    w = 0.20

    def get_s1(tag: str, m: str, field: str) -> float:
        for r in suite1:
            if r.tag == tag and r.method == m:
                return getattr(r, field)
        return float("nan")

    auc_clean = [get_s1("Clean(5)", m, "auc_overall") for m in methods]
    auc_noisy = [get_s1("Noise(69)", m, "auc_overall") for m in methods]
    r2_clean = [max(get_s1("Clean(5)", m, "probe_mean"), 0.0) for m in methods]
    r2_noisy = [max(get_s1("Noise(69)", m, "probe_mean"), 0.0) for m in methods]

    ax.bar(x - 1.5 * w, auc_clean, width=w, color="#2980b9", alpha=0.55, label="AUROC (Clean 5ch)")
    ax.bar(x - 0.5 * w, auc_noisy, width=w, color="#2980b9", label="AUROC (64 Distractors / 69ch)")
    ax.bar(x + 0.5 * w, r2_clean, width=w, color="#16a085", alpha=0.55, label="Probe R^2 (Clean 5ch)")
    ax.bar(x + 1.5 * w, r2_noisy, width=w, color="#16a085", label="Probe R^2 (64 Distractors / 69ch)")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=9.5)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score (higher is better)")
    ax.set_title("A. Clean (5ch) vs Heavy Noise (5 phys + 64 distractors)")
    ax.legend(fontsize=7.5, loc="lower left", ncol=2)
    ax.grid(True, axis="y", alpha=0.25)

    # --- Panel B: Suite 2a — LeJEPA 1D Hyperparameter Sensitivity ---
    ax = axes[0, 1]
    lams = [float(r.tag.split("=")[1]) for r in lejepa_sweep]
    ax.plot(lams, [r.auc_overall for r in lejepa_sweep], "o-", lw=2.2, color="#2980b9", label="Fault AUROC")
    ax.plot(lams, [r.probe_mean for r in lejepa_sweep], "s--", lw=2.0, color="#16a085", label="Mean Probe R^2")
    ax.plot(
        lams,
        [r.ch_eff_rank / 4.0 for r in lejepa_sweep],
        "^:",
        lw=1.8,
        color="#e67e22",
        label="Normalized Rank (EffRank / 4)",
    )
    ax.set_xscale("log")
    ax.set_xticks(lams)
    ax.set_xticklabels([f"{v:g}" for v in lams])
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("LeJEPA single weight lambda (log scale)")
    ax.set_ylabel("Metric value")
    ax.set_title("B. LeJEPA 1-Knob Sensitivity (lambda sweep, 32 distractors)")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(True, which="both", alpha=0.25)

    # --- Panel C: Suite 2b — VICReg-TS 2D Hyperparameter Sensitivity Heatmap ---
    ax = axes[1, 0]
    var_ws = (0.05, 1.0, 10.0)
    cov_ws = (0.01, 0.5, 5.0)
    grid_auc = np.zeros((len(var_ws), len(cov_ws)))
    grid_r2 = np.zeros((len(var_ws), len(cov_ws)))
    grid_rk = np.zeros((len(var_ws), len(cov_ws)))
    for i, vw in enumerate(var_ws):
        for j, cw in enumerate(cov_ws):
            tag = f"v={vw:g},c={cw:g}"
            for r in vicreg_sweep:
                if r.tag == tag:
                    grid_auc[i, j] = r.auc_overall
                    grid_r2[i, j] = r.probe_mean
                    grid_rk[i, j] = r.ch_eff_rank

    im = ax.imshow(grid_auc, cmap="YlGnBu", vmin=0.50, vmax=0.98, aspect="auto")
    ax.set_xticks(range(len(cov_ws)))
    ax.set_xticklabels([f"{c:g}" for c in cov_ws])
    ax.set_yticks(range(len(var_ws)))
    ax.set_yticklabels([f"{v:g}" for v in var_ws])
    ax.set_xlabel("VICReg cov_w (sim_w = 1.0)")
    ax.set_ylabel("VICReg var_w")
    ax.set_title("C. VICReg-TS 2D Grid Sensitivity (AUROC / R^2 / Rank)")
    for i in range(len(var_ws)):
        for j in range(len(cov_ws)):
            txt_col = "white" if grid_auc[i, j] > 0.78 else "black"
            ax.text(
                j,
                i,
                f"AUC {grid_auc[i, j]:.3f}\nR² {grid_r2[i, j]:.2f}\nRk {grid_rk[i, j]:.1f}",
                ha="center",
                va="center",
                color=txt_col,
                fontsize=8.5,
                fontweight="bold",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Fault AUROC")

    # --- Panel D: Suite 3 — Small-Batch Regime (B = 16, 32, 128) ---
    ax = axes[1, 1]
    batches = (16, 32, 128)
    markers = {"LeJEPA": "o", "VICReg-TS": "s", "EMA-JEPA": "^", "MAE": "D"}
    for mname in methods:
        aucs = [next(r.auc_overall for r in suite3 if r.method == mname and r.batch_size == b) for b in batches]
        r2s = [next(r.probe_mean for r in suite3 if r.method == mname and r.batch_size == b) for b in batches]
        ax.plot(batches, aucs, f"{markers[mname]}-", lw=2.2, color=colors[mname], label=f"{mname} AUROC")
        ax.plot(batches, r2s, f"{markers[mname]}--", lw=1.4, alpha=0.65, color=colors[mname], label=f"{mname} R²")

    ax.set_xscale("log", base=2)
    ax.set_xticks(batches)
    ax.set_xticklabels([str(b) for b in batches])
    ax.set_ylim(0.35, 1.02)
    ax.set_xlabel("Batch size B (fixed optimizer step budget, 32 distractors)")
    ax.set_ylabel("AUROC (solid) / Mean Probe R^2 (dashed)")
    ax.set_title("D. Small-Batch Edge Regime Stability (B = 16, 32, 128)")
    ax.legend(fontsize=7.2, loc="lower right", ncol=2)
    ax.grid(True, which="both", alpha=0.25)

    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved Phase 2 benchmark figure to: {out_path}", flush=True)


# ---------------------------------------------------------------------------
# 5. CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 2: Head-to-Head SSL Ablation Benchmark (LeJEPA vs VICReg vs EMA-JEPA vs MAE)."
    )
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps-main", type=int, default=1200, help="Steps for Suite 1 (Clean vs 64-Noise).")
    parser.add_argument("--steps-sweep", type=int, default=700, help="Steps for Suites 2 & 3.")
    parser.add_argument("--quick", action="store_true", help="Fast smoke test with reduced steps.")
    parser.add_argument("--out", type=Path, default=Path("outputs/phase2_ssl_benchmark.png"))
    parser.add_argument("--json-out", type=Path, default=Path("outputs/phase2_benchmark_results.json"))
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick:
        args.steps_main = 150
        args.steps_sweep = 100

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    t_start = time.perf_counter()
    print("LeJEPA-Signals | Phase 2: Head-to-Head SSL Ablation Benchmark")
    print(f"PyTorch {torch.__version__} | Device: {device} | steps_main={args.steps_main}, steps_sweep={args.steps_sweep}", flush=True)

    suite1 = run_suite1_clean_vs_noisy(device=device, steps=args.steps_main, seed=args.seed)

    # Shared 32-distractor bundle for Suites 2 & 3
    bundle_32 = build_benchmark_bundle(n_distractors=32, seed=args.seed, device=device)
    lejepa_sweep, vicreg_sweep = run_suite2_hparam_sensitivity(
        bundle_32=bundle_32, device=device, steps=args.steps_sweep, seed=args.seed
    )
    suite3 = run_suite3_small_batch(
        bundle_32=bundle_32, device=device, steps=args.steps_sweep, seed=args.seed
    )

    # Save structured JSON metrics
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "suite1_clean_vs_noisy": [asdict(r) for r in suite1],
        "suite2_lejepa_sweep": [asdict(r) for r in lejepa_sweep],
        "suite2_vicreg_sweep": [asdict(r) for r in vicreg_sweep],
        "suite3_small_batch": [asdict(r) for r in suite3],
    }
    args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved raw metrics JSON to: {args.json_out}", flush=True)

    if not args.no_plot:
        save_benchmark_figure(
            out_path=args.out,
            suite1=suite1,
            lejepa_sweep=lejepa_sweep,
            vicreg_sweep=vicreg_sweep,
            suite3=suite3,
        )

    print(f"\nTotal Phase 2 wall-clock time: {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
