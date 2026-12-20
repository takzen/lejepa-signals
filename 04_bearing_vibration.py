"""Phase 3: Real Public Industrial Validation — CWRU Bearing Vibration Benchmark.

Trains pure-PyTorch LeJEPA (SIGReg) and an identical-backbone Waveform MAE
strictly on healthy baseline dual-channel (Drive-End + Fan-End, 12 kHz) bearing
vibration recordings across motor loads 0, 1, 2 HP (zero fault labels, holding
out 3 HP as a completely unseen operating load).

Evaluates:
  1. Zero-shot unsupervised anomaly detection across all 9 bearing fault modes
     (Inner Race, Ball, Outer Race @ 6:00 x {0.007", 0.014", 0.021"}) and all
     4 loads (0..3 HP), with dedicated checks on:
       - Unseen 3 HP motor load (100.mat Normal vs 3 HP faults),
       - Subtle low-amplitude faults (OR014, B007, B021),
       - Amplitude-Matched stress test (rescaling faults to exact healthy RMS so
         static RMS alarms drop to ~0.50 AUROC by construction).
  2. Few-shot (5 / 10 / 25 shots per class) and full linear-probe 10-class fault
     classification on frozen healthy-only representations:
       - Chronological non-overlapping split (zero temporal leakage),
       - Cross-load generalization (probe trained on 0,1,2 HP -> tested on 3 HP),
     comparing Frozen LeJEPA vs Frozen MAE vs Raw Log-FFT Spectrum vs Random Enc.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
import urllib.request
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.stats import kurtosis as scipy_kurtosis
import torch
import torch.nn as nn
import torch.nn.functional as F

from adapters import ChannelNormalizer, SignalEpisode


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

EppsPulley = _P0.EppsPulley
effective_rank = _P0.effective_rank
compute_auroc_auprc = _P1.compute_auroc_auprc


# ---------------------------------------------------------------------------
# 1. Official CWRU 12 kHz Drive-End Dataset Registry & Downloader
# ---------------------------------------------------------------------------

CWRU_BASE_URL = "https://engineering.case.edu/sites/default/files/{fid}.mat"

# 10 canonical classes x 4 motor loads (0, 1, 2, 3 HP) = 40 official 12 kHz recordings
CWRU_CLASSES: dict[str, tuple[int, int, int, int]] = {
    "Normal": (97, 98, 99, 100),
    "IR007": (105, 106, 107, 108),
    "B007": (118, 119, 120, 121),
    "OR007": (130, 131, 132, 133),
    "IR014": (169, 170, 171, 172),
    "B014": (185, 186, 187, 188),
    "OR014": (197, 198, 199, 200),
    "IR021": (209, 210, 211, 212),
    "B021": (222, 223, 224, 225),
    "OR021": (234, 235, 236, 237),
}
CLASS_NAMES: tuple[str, ...] = tuple(CWRU_CLASSES.keys())
CLASS_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}
LOADS_HP: tuple[int, ...] = (0, 1, 2, 3)


def ensure_cwru_downloaded(data_dir: Path) -> None:
    """Download any missing CWRU .mat files from Case Western Reserve University."""
    data_dir.mkdir(parents=True, exist_ok=True)
    all_ids = [fid for fids in CWRU_CLASSES.values() for fid in fids]
    missing = [fid for fid in all_ids if not (data_dir / f"{fid}.mat").exists()]
    if not missing:
        return
    print(f"Downloading {len(missing)} missing CWRU .mat files to {data_dir}...", flush=True)
    for fid in missing:
        url = CWRU_BASE_URL.format(fid=fid)
        dst = data_dir / f"{fid}.mat"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            dst.write_bytes(resp.read())


def load_cwru_recording(data_dir: Path, fid: int) -> np.ndarray:
    """Load synchronized (L, 2) [DE_time, FE_time] vibration stream for file ID fid.

    Explicitly selects X{fid:03d}_DE_time and X{fid:03d}_FE_time to handle the
    known CWRU quirk where 99.mat also contains X098 arrays.
    """
    mat = loadmat(data_dir / f"{fid}.mat")
    de_key = f"X{fid:03d}_DE_time"
    fe_key = f"X{fid:03d}_FE_time"
    if de_key not in mat:
        de_key = next(k for k in mat if k.endswith("_DE_time"))
    if fe_key not in mat:
        fe_key = next(k for k in mat if k.endswith("_FE_time"))
    de = np.asarray(mat[de_key], dtype=np.float32).ravel()
    fe = np.asarray(mat[fe_key], dtype=np.float32).ravel()
    n = min(len(de), len(fe))
    return np.stack([de[:n], fe[:n]], axis=1)


def extract_windows(
    signal: np.ndarray,
    window_len: int,
    stride: int,
    max_windows: int | None = None,
) -> np.ndarray:
    """Slice contiguous (L, C) stream into (N, window_len, C) windows."""
    n_total = len(signal)
    if n_total < window_len:
        raise ValueError(f"Signal length {n_total} < window_len {window_len}")
    starts = np.arange(0, n_total - window_len + 1, stride, dtype=np.int64)
    if max_windows is not None and len(starts) > max_windows:
        # Uniformly subsample across the recording without bias
        sel = np.linspace(0, len(starts) - 1, max_windows, dtype=np.int64)
        starts = starts[sel]
    out = np.empty((len(starts), window_len, signal.shape[1]), dtype=np.float32)
    for i, s in enumerate(starts):
        out[i] = signal[s : s + window_len]
    return out


# ---------------------------------------------------------------------------
# 2. Multi-Scale Dual-Channel Vibration LeJEPA & Identical-Backbone MAE
# ---------------------------------------------------------------------------


class VibrationPatchEncoder1D(nn.Module):
    """Patch-isolated grouped 1D Conv encoder for 12 kHz vibration: (B, T, C) -> (B, N_p, C, d_c).

    Each 64-sample patch (5.33 ms @ 12 kHz) is encoded independently per channel
    using multi-scale strided convolutions capturing both resonant waveform phase
    and high-frequency impact envelope energy.
    """

    def __init__(
        self,
        in_channels: int = 2,
        patch_len: int = 64,
        embed_per_ch: int = 16,
    ) -> None:
        super().__init__()
        if patch_len % 16 != 0:
            raise ValueError(f"patch_len must be divisible by 16, got {patch_len}")
        self.in_channels = int(in_channels)
        self.patch_len = int(patch_len)
        self.embed_per_ch = int(embed_per_ch)
        c = self.in_channels

        self.conv = nn.Sequential(
            nn.Conv1d(c, c * 24, kernel_size=7, stride=2, padding=3, groups=c),
            nn.GELU(),
            nn.Conv1d(c * 24, c * 32, kernel_size=5, stride=2, padding=2, groups=c),
            nn.GELU(),
            nn.Conv1d(c * 32, c * 48, kernel_size=3, stride=2, padding=1, groups=c),
            nn.GELU(),
            nn.Conv1d(c * 48, c * 48, kernel_size=3, stride=2, padding=1, groups=c),
            nn.GELU(),
        )
        reduced = patch_len // 16  # 4 for patch_len=64
        # Concatenate spatial features + rectified envelope mean per channel
        self.head = nn.Conv1d(
            c * 48 * (reduced + 1),
            c * embed_per_ch,
            kernel_size=1,
            groups=c,
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, n_ch = obs.shape
        n_patches = seq_len // self.patch_len
        x = obs.reshape(bsz * n_patches, self.patch_len, n_ch).transpose(1, 2)  # (B*Np, C, P)
        h = self.conv(x)  # (B*Np, C*48, 4)
        # Reshape per channel to combine flattened temporal map + abs-envelope mean
        h_ch = h.reshape(bsz * n_patches, n_ch, 48, -1)
        env = h_ch.abs().mean(dim=-1, keepdim=True)  # (B*Np, C, 48, 1)
        h_cat = torch.cat([h_ch, env], dim=-1).reshape(bsz * n_patches, n_ch * 48 * (h_ch.shape[-1] + 1), 1)
        z = self.head(h_cat).squeeze(-1)  # (B*Np, C*d_c)
        return z.reshape(bsz, n_patches, n_ch, self.embed_per_ch)


class VibrationTransformerTrunk(nn.Module):
    """Spatio-temporal Transformer predictor operating over 2D (patch x channel) masks."""

    def __init__(
        self,
        in_channels: int,
        embed_per_ch: int,
        n_patches: int,
        out_per_ch: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.embed_per_ch = int(embed_per_ch)
        self.n_patches = int(n_patches)
        self.out_per_ch = int(out_per_ch)

        self.in_proj = nn.Linear(in_channels * (embed_per_ch + 1), d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.tx = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.out_head = nn.Linear(d_model, in_channels * out_per_ch)

    def forward(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        bsz, n_patches, n_ch, d_c = z.shape
        mask_f = mask.unsqueeze(-1).to(z.dtype)
        slot_in = torch.cat([z * (1.0 - mask_f), mask_f], dim=-1).reshape(
            bsz, n_patches, n_ch * (d_c + 1)
        )
        tok = self.in_proj(slot_in) + self.pos_emb[:, :n_patches, :]
        h = self.tx(tok)
        out = self.out_head(self.out_norm(h))
        return out.reshape(bsz, n_patches, n_ch, self.out_per_ch)


def sample_vibration_mask(
    batch_size: int,
    n_patches: int,
    in_channels: int,
    n_mask: int,
    device: torch.device,
) -> torch.Tensor:
    """70% contiguous temporal block masking + 30% cross-channel (DE <-> FE) masking."""
    mask = torch.zeros((batch_size, n_patches, in_channels), dtype=torch.bool, device=device)
    n_temp = int(0.70 * batch_size)
    if n_temp > 0:
        is_fut = torch.rand(n_temp, device=device) < 0.5
        max_int = max(2, n_patches - n_mask)
        r_starts = torch.randint(1, max_int, (n_temp,), device=device)
        starts = torch.where(is_fut, torch.full_like(r_starts, n_patches - n_mask), r_starts)
        pos = torch.arange(n_patches, device=device).unsqueeze(0)
        t_mask = (pos >= starts.unsqueeze(1)) & (pos < (starts + n_mask).unsqueeze(1))
        mask[:n_temp] = t_mask.unsqueeze(-1).expand(-1, -1, in_channels)

    n_cross = batch_size - n_temp
    if n_cross > 0:
        # Mask one of the two accelerometers across the second half of the window
        ch = torch.randint(0, in_channels, (n_cross,), device=device)
        row = torch.arange(n_temp, batch_size, device=device)
        mask[row, n_patches // 2 :, ch] = True
    return mask


class VibrationLeJEPA(nn.Module):
    """Pure LeJEPA (SIGReg) for real 12 kHz dual-channel vibration: no EMA, no stop-grad, no decoder."""

    def __init__(
        self,
        in_channels: int = 2,
        window_len: int = 1024,
        patch_len: int = 64,
        embed_per_ch: int = 16,
        sigreg_lambda: float = 0.05,
        sigreg_slices: int = 128,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.window_len = int(window_len)
        self.patch_len = int(patch_len)
        self.n_patches = self.window_len // self.patch_len
        self.embed_per_ch = int(embed_per_ch)
        self.sigreg_lambda = float(sigreg_lambda)
        self.sigreg_slices = int(sigreg_slices)

        self.encoder = VibrationPatchEncoder1D(in_channels, patch_len, embed_per_ch)
        self.predictor = VibrationTransformerTrunk(
            in_channels, embed_per_ch, self.n_patches, out_per_ch=embed_per_ch, d_model=128
        )
        self.epps_pulley = EppsPulley(t_max=3.0, n_points=17)

    def forward_loss(self, obs: torch.Tensor, n_mask: int = 4) -> dict[str, torch.Tensor]:
        z = self.encoder(obs)  # (B, N_p, C, d_c)
        mask = sample_vibration_mask(obs.shape[0], self.n_patches, self.in_channels, n_mask, obs.device)
        z_hat = self.predictor(z, mask)
        pred_loss = F.mse_loss(z_hat[mask], z[mask])

        idx = torch.randperm(self.n_patches, device=obs.device)[:4]
        z_flat = z[:, idx, :, :].reshape(obs.shape[0], -1, self.embed_per_ch)
        dirs = F.normalize(
            torch.randn((self.embed_per_ch, self.sigreg_slices), device=obs.device, dtype=z.dtype),
            p=2,
            dim=0,
            eps=1e-12,
        )
        sig_loss = self.epps_pulley(torch.matmul(z_flat, dirs)).mean()
        total = (1.0 - self.sigreg_lambda) * pred_loss + self.sigreg_lambda * sig_loss
        return {"loss": total, "pred_loss": pred_loss, "sigreg_loss": sig_loss, "z": z}

    @torch.no_grad()
    def anomaly_components(self, obs: torch.Tensor, n_future: int = 4) -> torch.Tensor:
        """Return 4-component raw surprise vector (B, 4): [temp_DE, temp_FE, cross_DE, cross_FE]."""
        bsz = obs.shape[0]
        z = self.encoder(obs)

        # 1. Causal future temporal prediction error
        m_t = torch.zeros((bsz, self.n_patches, self.in_channels), dtype=torch.bool, device=obs.device)
        m_t[:, -n_future:, :] = True
        z_hat_t = self.predictor(z, m_t)
        err_t = (z_hat_t[:, -n_future:, :, :] - z[:, -n_future:, :, :]).norm(p=2, dim=-1).mean(dim=1)  # (B, 2)

        # 2. Cross-channel consistency (DE from FE, and FE from DE)
        err_c_list = []
        for ch in range(self.in_channels):
            m_c = torch.zeros((bsz, self.n_patches, self.in_channels), dtype=torch.bool, device=obs.device)
            m_c[:, self.n_patches // 2 :, ch] = True
            z_hat_c = self.predictor(z, m_c)
            diff_c = z_hat_c[:, self.n_patches // 2 :, ch, :] - z[:, self.n_patches // 2 :, ch, :]
            err_c_list.append(diff_c.norm(p=2, dim=-1).mean(dim=1, keepdim=True))
        err_c = torch.cat(err_c_list, dim=1)  # (B, 2)
        return torch.cat([err_t, err_c], dim=1)  # (B, 4)


class VibrationMAE(nn.Module):
    """Identical-backbone Masked Autoencoder decoding raw 64-sample vibration waveforms."""

    def __init__(
        self,
        in_channels: int = 2,
        window_len: int = 1024,
        patch_len: int = 64,
        embed_per_ch: int = 16,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.window_len = int(window_len)
        self.patch_len = int(patch_len)
        self.n_patches = self.window_len // self.patch_len
        self.embed_per_ch = int(embed_per_ch)

        self.encoder = VibrationPatchEncoder1D(in_channels, patch_len, embed_per_ch)
        self.decoder = VibrationTransformerTrunk(
            in_channels, embed_per_ch, self.n_patches, out_per_ch=patch_len, d_model=128
        )

    def _to_patches(self, obs: torch.Tensor) -> torch.Tensor:
        return obs.reshape(obs.shape[0], self.n_patches, self.patch_len, self.in_channels).permute(0, 1, 3, 2)

    def forward_loss(self, obs: torch.Tensor, n_mask: int = 4) -> dict[str, torch.Tensor]:
        z = self.encoder(obs)
        mask = sample_vibration_mask(obs.shape[0], self.n_patches, self.in_channels, n_mask, obs.device)
        x_hat = self.decoder(z, mask)
        x_true = self._to_patches(obs)
        loss = F.mse_loss(x_hat[mask], x_true[mask])
        return {"loss": loss, "pred_loss": loss, "sigreg_loss": torch.zeros_like(loss), "z": z}

    @torch.no_grad()
    def anomaly_components(self, obs: torch.Tensor, n_future: int = 4) -> torch.Tensor:
        bsz = obs.shape[0]
        z = self.encoder(obs)
        x_true = self._to_patches(obs)

        m_t = torch.zeros((bsz, self.n_patches, self.in_channels), dtype=torch.bool, device=obs.device)
        m_t[:, -n_future:, :] = True
        x_hat_t = self.decoder(z, m_t)
        err_t = (x_hat_t[:, -n_future:, :, :] - x_true[:, -n_future:, :, :]).norm(p=2, dim=-1).mean(dim=1)

        err_c_list = []
        for ch in range(self.in_channels):
            m_c = torch.zeros((bsz, self.n_patches, self.in_channels), dtype=torch.bool, device=obs.device)
            m_c[:, self.n_patches // 2 :, ch] = True
            x_hat_c = self.decoder(z, m_c)
            diff_c = x_hat_c[:, self.n_patches // 2 :, ch, :] - x_true[:, self.n_patches // 2 :, ch, :]
            err_c_list.append(diff_c.norm(p=2, dim=-1).mean(dim=1, keepdim=True))
        err_c = torch.cat(err_c_list, dim=1)
        return torch.cat([err_t, err_c], dim=1)


# ---------------------------------------------------------------------------
# 3. Classical Vibration Baselines, Feature Extraction & Linear Probing
# ---------------------------------------------------------------------------


def extract_fft_features(windows: np.ndarray, n_bins: int = 128) -> np.ndarray:
    """Log-power FFT magnitude spectrum pooled into n_bins frequency bands per channel.

    Args:
        windows: (N, T, C) normalized vibration windows.
    Returns:
        (N, C * n_bins) classic spectral feature matrix.
    """
    n, t_len, n_ch = windows.shape
    hann = np.hanning(t_len).astype(np.float32)[None, :, None]
    spec = np.abs(np.fft.rfft(windows * hann, axis=1))[:, 1:, :]  # drop DC, (N, T//2, C)
    # Pool adjacent frequency bins evenly into n_bins bands
    usable = (spec.shape[1] // n_bins) * n_bins
    pooled = spec[:, :usable, :].reshape(n, n_bins, usable // n_bins, n_ch).mean(axis=2)
    log_mag = np.log1p(pooled)
    return log_mag.transpose(0, 2, 1).reshape(n, n_ch * n_bins).astype(np.float32)


@torch.no_grad()
def extract_frozen_encoder_features(
    encoder: nn.Module,
    windows: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    """Pool frozen patch embeddings (B, N_p, C, d_c) -> (B, 3 * C * d_c) via [mean, std, max|z|]."""
    encoder.eval()
    feats = []
    for i in range(0, len(windows), batch_size):
        x = torch.from_numpy(windows[i : i + batch_size]).to(device)
        z = encoder(x)  # (B, N_p, C, d_c)
        z_flat = z.reshape(z.shape[0], z.shape[1], -1)  # (B, N_p, C*d_c)
        pooled = torch.cat(
            [z_flat.mean(dim=1), z_flat.std(dim=1), z_flat.abs().max(dim=1).values],
            dim=1,
        )
        feats.append(pooled.cpu().numpy())
    return np.concatenate(feats, axis=0)


class HealthyStandardizedScorer:
    """Standardizes multi-component anomaly scores using healthy validation median & tail width."""

    def __init__(self) -> None:
        self.med: np.ndarray | None = None
        self.scale: np.ndarray | None = None

    def fit(self, healthy_comps: np.ndarray) -> HealthyStandardizedScorer:
        self.med = np.median(healthy_comps, axis=0)
        self.scale = np.maximum(np.quantile(healthy_comps, 0.95, axis=0) - self.med, 1e-4)
        return self

    def score(self, comps: np.ndarray) -> np.ndarray:
        assert self.med is not None and self.scale is not None
        z = np.maximum((comps - self.med) / self.scale, 0.0)
        return np.sqrt((z**2).mean(axis=1)) + 0.35 * z.max(axis=1)


@torch.no_grad()
def compute_model_anomaly_comps(
    model: nn.Module,
    windows: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(windows), batch_size):
        x = torch.from_numpy(windows[i : i + batch_size]).to(device)
        out.append(model.anomaly_components(x).cpu().numpy())
    return np.concatenate(out, axis=0)


def fit_eval_linear_classifier(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    n_classes: int,
    alphas: Sequence[float] = (1e-2, 1e-1, 1.0, 10.0, 100.0, 500.0),
) -> tuple[float, np.ndarray]:
    """Closed-form L2-regularized multi-class linear probe (Ridge classifier) with shuffled CV.

    Returns (accuracy, test_predictions).
    """
    n = len(x_train)
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    split = max(n_classes, int(0.8 * n))
    tr_idx, va_idx = perm[:split], perm[split:]
    if len(va_idx) == 0:
        va_idx = tr_idx

    mean = x_train[tr_idx].mean(axis=0, keepdims=True)
    std = np.maximum(x_train[tr_idx].std(axis=0, keepdims=True), 1e-6)

    def prep(arr: np.ndarray) -> np.ndarray:
        z = (arr - mean) / std
        return np.concatenate([z, np.ones((len(arr), 1), dtype=np.float64)], axis=1)

    y_oh_all = np.eye(n_classes, dtype=np.float64)[y_train]
    x_tr = prep(x_train[tr_idx].astype(np.float64))
    y_tr = y_oh_all[tr_idx]
    x_va = prep(x_train[va_idx].astype(np.float64))
    y_va = y_train[va_idx]

    d = x_tr.shape[1]
    reg = np.eye(d, dtype=np.float64)
    reg[-1, -1] = 0.0
    xtx = x_tr.T @ x_tr
    xty = x_tr.T @ y_tr

    best_alpha, best_acc = float(alphas[0]), -1.0
    for alpha in alphas:
        w = np.linalg.solve(xtx + alpha * reg, xty)
        pred_va = np.argmax(x_va @ w, axis=1)
        acc = float((pred_va == y_va).mean())
        # Prefer stronger L2 regularization on exact validation accuracy ties (max margin)
        if acc >= best_acc:
            best_acc = acc
            best_alpha = float(alpha)

    x_full = prep(x_train.astype(np.float64))
    w_full = np.linalg.solve(x_full.T @ x_full + best_alpha * reg, x_full.T @ y_oh_all)
    x_te = prep(x_test.astype(np.float64))
    preds = np.argmax(x_te @ w_full, axis=1)
    acc_te = float((preds == y_test).mean())
    return acc_te, preds


def eval_few_shot_trials(
    x_pool: np.ndarray,
    y_pool: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    n_classes: int,
    shots: int | None,
    trials: int = 10,
    seed: int = 42,
) -> tuple[float, float, np.ndarray]:
    """Evaluate k-shot (or full when shots is None) linear probe across random draws."""
    if shots is None:
        acc, preds = fit_eval_linear_classifier(x_pool, y_pool, x_test, y_test, n_classes)
        return acc, 0.0, preds

    rng = np.random.default_rng(seed)
    accs = []
    last_preds = np.zeros_like(y_test)
    for _ in range(trials):
        idx_list = []
        for c in range(n_classes):
            c_idx = np.where(y_pool == c)[0]
            chosen = rng.choice(c_idx, size=min(shots, len(c_idx)), replace=False)
            idx_list.append(chosen)
        sub = np.concatenate(idx_list)
        acc, last_preds = fit_eval_linear_classifier(
            x_pool[sub], y_pool[sub], x_test, y_test, n_classes
        )
        accs.append(acc)
    return float(np.mean(accs)), float(np.std(accs)), last_preds


# ---------------------------------------------------------------------------
# 4. Training Loop & Visualization
# ---------------------------------------------------------------------------


def train_ssl_healthy(
    name: str,
    model: nn.Module,
    train_obs: torch.Tensor,
    val_obs: torch.Tensor,
    device: torch.device,
    steps: int = 1800,
    batch_size: int = 128,
    lr: float = 2.0e-3,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Train LeJEPA or MAE strictly on healthy 0,1,2 HP vibration windows."""
    torch.manual_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    n_tr = train_obs.shape[0]
    gen = torch.Generator(device=device).manual_seed(seed + 13)
    hist = {"step": [], "pred": [], "sigreg": [], "rank": []}
    t0 = time.perf_counter()

    print(f"\nTraining {name} on {n_tr} (0,1,2 HP) windows ({steps} steps, B={batch_size})...")
    for step in range(1, steps + 1):
        model.train()
        idx = torch.randint(0, n_tr, (batch_size,), device=device, generator=gen)
        opt.zero_grad(set_to_none=True)
        out = model.forward_loss(train_obs[idx], n_mask=4)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step == 1 or step % 300 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                z_v = model.encoder(val_obs[:256])[:, -1, :, :]  # (256, 2, 16)
                rk = float(np.mean([effective_rank(z_v[:, c, :]) for c in range(z_v.shape[1])]))
            hist["step"].append(step)
            hist["pred"].append(float(out["pred_loss"].item()))
            hist["sigreg"].append(float(out["sigreg_loss"].item()))
            hist["rank"].append(rk)
            print(
                f"  step {step:4d}/{steps} | pred={hist['pred'][-1]:.4f} "
                f"| sig={hist['sigreg'][-1]:6.3f} | ChRank={rk:5.2f}/16 | {time.perf_counter()-t0:4.1f}s",
                flush=True,
            )
    return hist


def save_phase3_figure(
    out_path: Path,
    anomaly_summary: dict[str, dict[str, float]],
    fewshot_cross: dict[str, dict[str, tuple[float, float]]],
    conf_matrix: np.ndarray,
    pca_2d: tuple[np.ndarray, np.ndarray],
) -> None:
    """Save 2x2 publication-grade summary figure for Phase 3 CWRU."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=140)
    fig.suptitle(
        "Phase 3: Real CWRU 12 kHz Bearing Vibration — Healthy-Only LeJEPA (0,1,2 HP -> Unseen 3 HP)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # --- Panel A: Zero-Shot Anomaly Detection (Standard, Unseen 3HP, Hard Subtle, Amplitude-Matched) ---
    ax = axes[0, 0]
    scenarios = ["All Loads\n(0-3 HP)", "Unseen Load\n(3 HP)", "Subtle Faults\n(OR14/B07/B21)", "Amplitude-\nMatched"]
    scen_keys = ["all_loads", "unseen_3hp", "subtle_faults", "amp_matched"]
    detectors = ["LeJEPA", "MAE", "FFT-Resid", "RMS", "Kurtosis"]
    det_colors = ["#2980b9", "#7f8c8d", "#16a085", "#e67e22", "#8e44ad"]
    x = np.arange(len(scenarios))
    w = 0.16
    for i, (det, col) in enumerate(zip(detectors, det_colors)):
        vals = [anomaly_summary[k][det] for k in scen_keys]
        ax.bar(x + (i - 2) * w, vals, width=w, color=col, label=det)
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontsize=8.5)
    ax.set_ylim(0.40, 1.04)
    ax.axhline(0.50, color="#c0392b", ls=":", lw=1.0, alpha=0.6)
    ax.set_ylabel("Zero-Shot AUROC")
    ax.set_title("A. Zero-Shot Anomaly Detection (Trained Strictly on Healthy 0-2 HP)")
    ax.legend(fontsize=8, loc="lower left", ncol=3)
    ax.grid(True, axis="y", alpha=0.25)

    # --- Panel B: Cross-Load Few-Shot & Full Linear Probe (0,1,2 HP -> Unseen 3 HP, 10 Classes) ---
    ax = axes[0, 1]
    shot_labels = ["5-shot", "10-shot", "25-shot", "Full"]
    xs = np.arange(len(shot_labels))
    styles = {
        "LeJEPA (Fleet SSL)": ("o-", "#1f618d", 2.5),
        "LeJEPA (Healthy)": ("o--", "#3498db", 2.1),
        "MAE (Healthy)": ("s--", "#7f8c8d", 1.9),
        "Raw Log-FFT": ("^-.", "#16a085", 2.0),
        "Untrained Enc": ("D:", "#e67e22", 1.7),
    }
    for feat_name, (fmt, col, lw) in styles.items():
        if feat_name not in fewshot_cross:
            continue
        means = [100.0 * fewshot_cross[feat_name][sl][0] for sl in shot_labels]
        stds = [100.0 * fewshot_cross[feat_name][sl][1] for sl in shot_labels]
        ax.errorbar(xs, means, yerr=stds, fmt=fmt, color=col, lw=lw, capsize=3, label=feat_name)
    ax.set_xticks(xs)
    ax.set_xticklabels(shot_labels, fontsize=9.5)
    ax.set_ylim(40.0, 103.0)
    ax.set_ylabel("Unseen 3 HP 10-Class Accuracy (%)")
    ax.set_title("B. Cross-Load Few-Shot & Linear Probe (0-2 HP -> Unseen 3 HP)")
    ax.legend(fontsize=8.0, loc="lower right")
    ax.grid(True, alpha=0.25)

    # --- Panel C: 10-Class Confusion Matrix on Unseen 3 HP (Frozen LeJEPA Fleet SSL Full Probe) ---
    ax = axes[1, 0]
    cm_norm = conf_matrix / np.maximum(conf_matrix.sum(axis=1, keepdims=True), 1)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(CLASS_NAMES, fontsize=8)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class (Unseen 3 HP)")
    ax.set_title("C. Frozen LeJEPA (Unlabeled Fleet SSL) Confusion Matrix (3 HP)")
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            v = cm_norm[i, j]
            if v >= 0.01:
                ax.text(
                    j,
                    i,
                    f"{v * 100:.0f}",
                    ha="center",
                    va="center",
                    color="white" if v > 0.5 else "black",
                    fontsize=7.5,
                )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Recall")

    # --- Panel D: 2D PCA Projection of Frozen LeJEPA (Unlabeled Fleet SSL) Embeddings on Unseen 3 HP ---
    ax = axes[1, 1]
    coords, labels = pca_2d
    cmap = plt.get_cmap("tab10")
    for c_idx, cname in enumerate(CLASS_NAMES):
        m = labels == c_idx
        ax.scatter(
            coords[m, 0],
            coords[m, 1],
            s=14,
            alpha=0.7,
            color=cmap(c_idx),
            label=cname,
        )
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.set_title("D. Frozen LeJEPA (Unlabeled Fleet SSL) Latent Space (Unseen 3 HP)")
    ax.legend(fontsize=7.5, loc="best", ncol=2, markerscale=1.4)
    ax.grid(True, alpha=0.25)

    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved Phase 3 diagnostic figure to: {out_path}", flush=True)


# ---------------------------------------------------------------------------
# 5. Main Benchmark Pipeline
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 3: Real Public Industrial Vibration Benchmark (CWRU Bearing Dataset)."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/cwru"))
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--sigreg-lambda", type=float, default=0.05)
    parser.add_argument("--out", type=Path, default=Path("outputs/phase3_cwru_bearing.png"))
    parser.add_argument("--json-out", type=Path, default=Path("outputs/phase3_cwru_results.json"))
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

    window_len = 1024  # 85.3 ms @ 12 kHz = ~2.5 shaft revolutions
    patch_len = 64     # 5.33 ms per patch -> 16 patches/window

    print("LeJEPA-Signals | Phase 3: Real CWRU 12 kHz Bearing Vibration Benchmark")
    print(f"PyTorch {torch.__version__} | Device: {device} | Window={window_len} (16x{patch_len}) | Channels=2 (DE+FE)", flush=True)

    # 1. Ensure all 40 official CWRU .mat files are present and load them
    ensure_cwru_downloaded(args.data_dir)
    raw_streams: dict[tuple[str, int], np.ndarray] = {}
    for cname, fids in CWRU_CLASSES.items():
        for hp, fid in zip(LOADS_HP, fids):
            raw_streams[(cname, hp)] = load_cwru_recording(args.data_dir, fid)

    # 2. Fit ChannelNormalizer STRICTLY on healthy 0, 1, 2 HP training segments (first 80%)
    healthy_train_eps: list[SignalEpisode] = []
    healthy_val_raw: list[np.ndarray] = []
    for hp in (0, 1, 2):
        sig = raw_streams[("Normal", hp)]
        cut = int(0.80 * len(sig))
        healthy_train_eps.append(SignalEpisode(obs=sig[:cut]))
        # Leave 2048-sample chronological gap before validation tail
        healthy_val_raw.append(sig[cut + 2048 :])

    normalizer = ChannelNormalizer().fit(healthy_train_eps)
    print(
        f"Healthy (0-2 HP) ChannelNormalizer | mean={np.round(normalizer.obs_mean, 4)} "
        f"| std={np.round(normalizer.obs_std, 4)}",
        flush=True,
    )

    # Slice healthy SSL training & validation windows
    tr_wins = np.concatenate(
        [extract_windows(normalizer.transform_obs(ep.obs), window_len, stride=128) for ep in healthy_train_eps],
        axis=0,
    )
    va_wins = np.concatenate(
        [extract_windows(normalizer.transform_obs(arr), window_len, stride=256) for arr in healthy_val_raw],
        axis=0,
    )
    train_obs_gpu = torch.from_numpy(tr_wins).to(device)
    val_obs_gpu = torch.from_numpy(va_wins).to(device)

    # 3. Train LeJEPA and identical-backbone MAE STRICTLY on healthy 0, 1, 2 HP streams
    untrained_enc = VibrationPatchEncoder1D(in_channels=2, patch_len=patch_len, embed_per_ch=16).to(device)
    lejepa = VibrationLeJEPA(
        in_channels=2, window_len=window_len, patch_len=patch_len, embed_per_ch=16, sigreg_lambda=args.sigreg_lambda
    ).to(device)
    mae = VibrationMAE(
        in_channels=2, window_len=window_len, patch_len=patch_len, embed_per_ch=16
    ).to(device)
    print(
        f"Parameters | LeJEPA: {sum(p.numel() for p in lejepa.parameters()):,} "
        f"| MAE: {sum(p.numel() for p in mae.parameters()):,}",
        flush=True,
    )

    hist_jepa = train_ssl_healthy("LeJEPA (SIGReg)", lejepa, train_obs_gpu, val_obs_gpu, device, steps=args.steps, batch_size=args.batch_size, seed=args.seed)
    hist_mae = train_ssl_healthy("Waveform MAE", mae, train_obs_gpu, val_obs_gpu, device, steps=args.steps, batch_size=args.batch_size, seed=args.seed)

    # 4. Build non-overlapping chronological evaluation windows for ALL 10 classes x 4 loads
    # Each recording split: first 48% (probe pool) | 2048 gap | last 48% (test)
    pool_x, pool_y, pool_hp = [], [], []
    test_x, test_y, test_hp = [], [], []
    for cname in CLASS_NAMES:
        c_idx = CLASS_TO_IDX[cname]
        for hp in LOADS_HP:
            sig = normalizer.transform_obs(raw_streams[(cname, hp)])
            mid = len(sig) // 2
            left = sig[: mid - 1024]
            right = sig[mid + 1024 :]
            # Cap Normal windows so classes are balanced (~100 windows/file/half)
            w_left = extract_windows(left, window_len, stride=512, max_windows=110)
            w_right = extract_windows(right, window_len, stride=512, max_windows=110)
            pool_x.append(w_left)
            pool_y.append(np.full(len(w_left), c_idx, dtype=np.int64))
            pool_hp.append(np.full(len(w_left), hp, dtype=np.int64))
            test_x.append(w_right)
            test_y.append(np.full(len(w_right), c_idx, dtype=np.int64))
            test_hp.append(np.full(len(w_right), hp, dtype=np.int64))

    pool_x_arr = np.concatenate(pool_x, axis=0)
    pool_y_arr = np.concatenate(pool_y, axis=0)
    pool_hp_arr = np.concatenate(pool_hp, axis=0)
    test_x_arr = np.concatenate(test_x, axis=0)
    test_y_arr = np.concatenate(test_y, axis=0)
    test_hp_arr = np.concatenate(test_hp, axis=0)

    # ------------------------------------------------------------------
    # TASK 1: Zero-Shot Unsupervised Anomaly Detection
    # ------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("TASK 1: Zero-Shot Unsupervised Anomaly Detection (Trained Strictly on Healthy 0-2 HP)")
    print("=" * 90)

    # Calibrate healthy scorers strictly on healthy 0-2 HP validation windows
    jepa_scorer = HealthyStandardizedScorer().fit(compute_model_anomaly_comps(lejepa, va_wins, device))
    mae_scorer = HealthyStandardizedScorer().fit(compute_model_anomaly_comps(mae, va_wins, device))

    # Classical FFT residual baseline: mean healthy log-FFT spectrum
    va_fft = extract_fft_features(va_wins, n_bins=128)
    fft_mean = va_fft.mean(axis=0, keepdims=True)
    fft_std = np.maximum(va_fft.std(axis=0, keepdims=True), 1e-4)

    def score_all_detectors(windows: np.ndarray) -> dict[str, np.ndarray]:
        s_jepa = jepa_scorer.score(compute_model_anomaly_comps(lejepa, windows, device))
        s_mae = mae_scorer.score(compute_model_anomaly_comps(mae, windows, device))
        w_fft = extract_fft_features(windows, n_bins=128)
        s_fft = np.linalg.norm((w_fft - fft_mean) / fft_std, axis=1)
        s_rms = np.sqrt(np.mean(windows**2, axis=(1, 2)))
        s_kurt = np.abs(scipy_kurtosis(windows, axis=1)).mean(axis=1)
        return {
            "LeJEPA": s_jepa,
            "MAE": s_mae,
            "FFT-Resid": s_fft,
            "RMS": s_rms,
            "Kurtosis": s_kurt,
        }

    # Evaluate on held-out chronological test windows across all 4 loads
    scores_std = score_all_detectors(test_x_arr)

    # Amplitude-matched stress test: rescale every window (normal & fault) to unit per-channel std
    # so static RMS threshold alarms become blind (AUROC ~ 0.50)
    win_std = np.maximum(test_x_arr.std(axis=1, keepdims=True), 1e-6)
    test_x_amp_matched = (test_x_arr - test_x_arr.mean(axis=1, keepdims=True)) / win_std
    scores_amp = score_all_detectors(test_x_amp_matched)

    y_anom = (test_y_arr != CLASS_TO_IDX["Normal"]).astype(np.float32)
    mask_3hp = test_hp_arr == 3
    subtle_ids = {CLASS_TO_IDX["Normal"], CLASS_TO_IDX["OR014"], CLASS_TO_IDX["B007"], CLASS_TO_IDX["B021"]}
    mask_subtle = np.isin(test_y_arr, list(subtle_ids))

    scenarios_spec = [
        ("all_loads", "All Loads (0-3 HP, 9 faults)", np.ones(len(y_anom), dtype=bool), scores_std),
        ("unseen_3hp", "Unseen Load (3 HP only)", mask_3hp, scores_std),
        ("subtle_faults", "Subtle Faults (OR014/B007/B021)", mask_subtle, scores_std),
        ("amp_matched", "Amplitude-Matched (unit RMS)", np.ones(len(y_anom), dtype=bool), scores_amp),
    ]

    detectors = ("LeJEPA", "MAE", "FFT-Resid", "RMS", "Kurtosis")
    anomaly_summary: dict[str, dict[str, float]] = {}

    header = f"{'Scenario':<32} | " + " | ".join(f"{d:>9}" for d in detectors)
    print(header)
    print("-" * len(header))
    for skey, sname, smask, sc_dict in scenarios_spec:
        anomaly_summary[skey] = {}
        row = []
        for det in detectors:
            auc, _ = compute_auroc_auprc(y_anom[smask], sc_dict[det][smask])
            anomaly_summary[skey][det] = auc
            row.append(f"{auc:9.4f}")
        print(f"{sname:<32} | " + " | ".join(row))

    # Per-fault-family zero-shot AUROC on Unseen 3 HP + Amplitude-Matched
    print("\nPer-Fault-Type Zero-Shot AUROC on Unseen 3 HP (Standard / Amplitude-Matched):")
    norm_3 = (test_hp_arr == 3) & (test_y_arr == CLASS_TO_IDX["Normal"])
    for fam, members in [
        ("Inner Race (IR007/14/21)", ("IR007", "IR014", "IR021")),
        ("Ball       (B007/14/21) ", ("B007", "B014", "B021")),
        ("Outer Race (OR007/14/21)", ("OR007", "OR014", "OR021")),
    ]:
        f_mask = (test_hp_arr == 3) & np.isin(test_y_arr, [CLASS_TO_IDX[m] for m in members])
        comb = norm_3 | f_mask
        a_j_std, _ = compute_auroc_auprc(y_anom[comb], scores_std["LeJEPA"][comb])
        a_j_amp, _ = compute_auroc_auprc(y_anom[comb], scores_amp["LeJEPA"][comb])
        a_m_amp, _ = compute_auroc_auprc(y_anom[comb], scores_amp["MAE"][comb])
        a_r_amp, _ = compute_auroc_auprc(y_anom[comb], scores_amp["RMS"][comb])
        print(
            f"  {fam} | LeJEPA: {a_j_std:.4f} (std) / {a_j_amp:.4f} (amp-match) "
            f"| MAE amp: {a_m_amp:.4f} | RMS amp: {a_r_amp:.4f}"
        )

    # ------------------------------------------------------------------
    # TASK 2: Few-Shot & Linear-Probe 10-Class Fault Classification
    # ------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("TASK 2: Frozen 10-Class Linear Probe & Few-Shot Classification")
    print("=" * 90)

    # Also train an Unlabeled-Fleet LeJEPA (zero labels, exposed to unlabeled 0,1,2 HP
    # pool halves so Conv1D filters observe the full 0-6 kHz bandwidth; 3 HP stays 100% unseen!)
    mask_tr_012 = pool_hp_arr != 3
    fleet_raw_012 = pool_x_arr[mask_tr_012]
    # Scale down by fleet std so SIGReg starts near O(1) variance across all unlabeled streams
    fleet_scale = float(np.maximum(fleet_raw_012.std(), 1e-4))
    fleet_train_gpu = torch.from_numpy((fleet_raw_012 / fleet_scale).astype(np.float32)).to(device)
    fleet_val_gpu = torch.from_numpy((test_x_arr[test_hp_arr != 3][:512] / fleet_scale).astype(np.float32)).to(device)
    lejepa_fleet = VibrationLeJEPA(
        in_channels=2, window_len=window_len, patch_len=patch_len, embed_per_ch=16, sigreg_lambda=args.sigreg_lambda
    ).to(device)
    hist_fleet = train_ssl_healthy(
        "LeJEPA (Unlabeled 0-2 HP Fleet SSL)",
        lejepa_fleet,
        fleet_train_gpu,
        fleet_val_gpu,
        device,
        steps=args.steps,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    feature_extractors: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "LeJEPA (Fleet SSL)": (
            extract_frozen_encoder_features(lejepa_fleet.encoder, pool_x_arr / fleet_scale, device),
            extract_frozen_encoder_features(lejepa_fleet.encoder, test_x_arr / fleet_scale, device),
        ),
        "LeJEPA (Healthy)": (
            extract_frozen_encoder_features(lejepa.encoder, pool_x_arr, device),
            extract_frozen_encoder_features(lejepa.encoder, test_x_arr, device),
        ),
        "MAE (Healthy)": (
            extract_frozen_encoder_features(mae.encoder, pool_x_arr, device),
            extract_frozen_encoder_features(mae.encoder, test_x_arr, device),
        ),
        "Raw Log-FFT": (
            extract_fft_features(pool_x_arr, n_bins=128),
            extract_fft_features(test_x_arr, n_bins=128),
        ),
        "Untrained Enc": (
            extract_frozen_encoder_features(untrained_enc, pool_x_arr, device),
            extract_frozen_encoder_features(untrained_enc, test_x_arr, device),
        ),
    }

    shot_configs: list[tuple[str, int | None]] = [
        ("5-shot", 5),
        ("10-shot", 10),
        ("25-shot", 25),
        ("Full", None),
    ]

    # Split A: Chronological Within-Load (all 4 loads, non-overlapping halves)
    print("\nSplit A — Chronological Non-Overlapping Split (All 4 Loads, 10 Classes):")
    print(f"{'Feature Extractor':<20} | {'5-shot':>13} | {'10-shot':>13} | {'25-shot':>13} | {'Full':>8}")
    print("-" * 78)
    fewshot_chrono: dict[str, dict[str, tuple[float, float]]] = {}
    for fname, (fp, ft) in feature_extractors.items():
        fewshot_chrono[fname] = {}
        cols = []
        for sl, k in shot_configs:
            m_acc, s_acc, _ = eval_few_shot_trials(fp, pool_y_arr, ft, test_y_arr, len(CLASS_NAMES), k, trials=10, seed=args.seed)
            fewshot_chrono[fname][sl] = (m_acc, s_acc)
            cols.append(f"{100*m_acc:5.2f} +/- {100*s_acc:4.2f}" if k is not None else f"{100*m_acc:7.2f}%")
        print(f"{fname:<20} | " + " | ".join(cols))

    # Split B: Cross-Load Domain Generalization (Train linear probe on 0,1,2 HP -> Test on Unseen 3 HP)
    print("\nSplit B — Cross-Load Domain Transfer (Probe on 0,1,2 HP -> Test on Unseen 3 HP, 10 Classes):")
    print(f"{'Feature Extractor':<20} | {'5-shot':>13} | {'10-shot':>13} | {'25-shot':>13} | {'Full':>8}")
    print("-" * 78)
    mask_te_3 = test_hp_arr == 3
    fewshot_cross: dict[str, dict[str, tuple[float, float]]] = {}
    jepa_3hp_preds = np.zeros(int(mask_te_3.sum()), dtype=np.int64)

    for fname, (fp, ft) in feature_extractors.items():
        fewshot_cross[fname] = {}
        cols = []
        for sl, k in shot_configs:
            m_acc, s_acc, preds = eval_few_shot_trials(
                fp[mask_tr_012],
                pool_y_arr[mask_tr_012],
                ft[mask_te_3],
                test_y_arr[mask_te_3],
                len(CLASS_NAMES),
                k,
                trials=10,
                seed=args.seed,
            )
            fewshot_cross[fname][sl] = (m_acc, s_acc)
            if fname == "LeJEPA (Fleet SSL)" and k is None:
                jepa_3hp_preds = preds
            cols.append(f"{100*m_acc:5.2f} +/- {100*s_acc:4.2f}" if k is not None else f"{100*m_acc:7.2f}%")
        print(f"{fname:<20} | " + " | ".join(cols))

    # Build confusion matrix & 2D PCA of Frozen LeJEPA (Fleet SSL) embeddings on Unseen 3 HP
    y_true_3 = test_y_arr[mask_te_3]
    cm = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    for yt, yp in zip(y_true_3, jepa_3hp_preds):
        cm[yt, yp] += 1

    z_3hp = feature_extractors["LeJEPA (Fleet SSL)"][1][mask_te_3].astype(np.float64)
    z_3hp_c = (z_3hp - z_3hp.mean(axis=0, keepdims=True)) / np.maximum(z_3hp.std(axis=0, keepdims=True), 1e-6)
    _, _, vt = np.linalg.svd(z_3hp_c, full_matrices=False)
    pca_coords = z_3hp_c @ vt[:2].T

    # Save structured JSON results
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "final_rank": {
            "LeJEPA_healthy": hist_jepa["rank"][-1],
            "LeJEPA_fleet": hist_fleet["rank"][-1],
            "MAE_healthy": hist_mae["rank"][-1],
        },
        "anomaly_auroc": anomaly_summary,
        "fewshot_chrono": {
            f: {k: {"mean": v[0], "std": v[1]} for k, v in d.items()} for f, d in fewshot_chrono.items()
        },
        "fewshot_cross_3hp": {
            f: {k: {"mean": v[0], "std": v[1]} for k, v in d.items()} for f, d in fewshot_cross.items()
        },
    }
    args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 3 metrics JSON to: {args.json_out}", flush=True)

    if not args.no_plot:
        save_phase3_figure(
            out_path=args.out,
            anomaly_summary=anomaly_summary,
            fewshot_cross=fewshot_cross,
            conf_matrix=cm,
            pca_2d=(pca_coords, y_true_3),
        )


if __name__ == "__main__":
    main()
