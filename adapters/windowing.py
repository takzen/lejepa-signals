"""Pluggable signal windowing and normalization interface for Phases 1-5.

All offline simulators, public vibration datasets (CWRU), live USB CDC
microcontroller streams (ATxmega256A3BU), and live PLC telemetry bridges
(Siemens TIA Portal) feed the same tensor convention:
    obs: (B, T, C_obs)
    act: (B, T, C_act)  [optional]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class SignalEpisode:
    """Single contiguous multi-channel time-series recording.

    Attributes:
        obs: Observed sensor array of shape (L, C_obs), float32.
        act: Optional known control/action array of shape (L, C_act), float32.
        hidden: Optional dictionary of ground-truth hidden states, each shape (L,).
        fault_mask: Optional binary fault indicator of shape (L,), 1.0 during fault.
        meta: Free-form metadata (regime name, fault type, sampling rate, etc.).
    """

    obs: np.ndarray
    act: np.ndarray | None = None
    hidden: dict[str, np.ndarray] = field(default_factory=dict)
    fault_mask: np.ndarray | None = None
    meta: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.obs = np.asarray(self.obs, dtype=np.float32)
        if self.obs.ndim != 2:
            raise ValueError(f"obs must have shape (L, C_obs), got {self.obs.shape}")
        length = self.obs.shape[0]
        if self.act is not None:
            self.act = np.asarray(self.act, dtype=np.float32)
            if self.act.ndim != 2 or self.act.shape[0] != length:
                raise ValueError(
                    f"act must have shape ({length}, C_act), got {self.act.shape}"
                )
        if self.fault_mask is not None:
            self.fault_mask = np.asarray(self.fault_mask, dtype=np.float32)
            if self.fault_mask.shape != (length,):
                raise ValueError(
                    f"fault_mask must have shape ({length},), got {self.fault_mask.shape}"
                )
        for key, val in list(self.hidden.items()):
            arr = np.asarray(val, dtype=np.float32)
            if arr.shape[0] != length:
                raise ValueError(
                    f"hidden['{key}'] length {arr.shape[0]} != obs length {length}"
                )
            self.hidden[key] = arr

    @property
    def length(self) -> int:
        return int(self.obs.shape[0])

    @property
    def n_obs(self) -> int:
        return int(self.obs.shape[1])

    @property
    def n_act(self) -> int:
        return 0 if self.act is None else int(self.act.shape[1])


class ChannelNormalizer:
    """Per-channel z-score normalizer fitted strictly on healthy training data."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = float(eps)
        self.obs_mean: np.ndarray | None = None
        self.obs_std: np.ndarray | None = None
        self.act_mean: np.ndarray | None = None
        self.act_std: np.ndarray | None = None

    def fit(self, episodes: Sequence[SignalEpisode]) -> ChannelNormalizer:
        if not episodes:
            raise ValueError("Cannot fit ChannelNormalizer on an empty episode list.")

        obs_all = np.concatenate([ep.obs for ep in episodes], axis=0)
        self.obs_mean = obs_all.mean(axis=0, dtype=np.float64).astype(np.float32)
        self.obs_std = np.maximum(
            obs_all.std(axis=0, dtype=np.float64), self.eps
        ).astype(np.float32)

        if episodes[0].act is not None:
            act_all = np.concatenate(
                [ep.act for ep in episodes if ep.act is not None], axis=0
            )
            self.act_mean = act_all.mean(axis=0, dtype=np.float64).astype(np.float32)
            self.act_std = np.maximum(
                act_all.std(axis=0, dtype=np.float64), self.eps
            ).astype(np.float32)
        return self

    def transform_obs(self, obs: np.ndarray) -> np.ndarray:
        if self.obs_mean is None or self.obs_std is None:
            raise RuntimeError("ChannelNormalizer must be fitted before transform.")
        return ((obs - self.obs_mean) / self.obs_std).astype(np.float32, copy=False)

    def transform_act(self, act: np.ndarray) -> np.ndarray:
        if self.act_mean is None or self.act_std is None:
            raise RuntimeError("Action statistics not fitted on ChannelNormalizer.")
        return ((act - self.act_mean) / self.act_std).astype(np.float32, copy=False)

    def transform_episode(self, ep: SignalEpisode) -> SignalEpisode:
        obs_norm = self.transform_obs(ep.obs)
        act_norm = None if ep.act is None else self.transform_act(ep.act)
        return SignalEpisode(
            obs=obs_norm,
            act=act_norm,
            hidden=ep.hidden,
            fault_mask=ep.fault_mask,
            meta=ep.meta,
        )


class SlidingWindowDataset(Dataset):
    """Extracts fixed-length sliding windows (T, C_obs) + optional (T, C_act).

    Also exposes window-aligned hidden targets (mean over the final patch or full
    window) and fault labels for downstream probing and anomaly evaluation.
    """

    def __init__(
        self,
        episodes: Sequence[SignalEpisode],
        window_len: int,
        stride: int = 1,
        normalizer: ChannelNormalizer | None = None,
        target_tail_len: int | None = None,
    ) -> None:
        super().__init__()
        self.window_len = int(window_len)
        self.stride = int(stride)
        self.target_tail_len = (
            int(target_tail_len) if target_tail_len is not None else self.window_len
        )

        self.episodes: list[SignalEpisode] = [
            normalizer.transform_episode(ep) if normalizer is not None else ep
            for ep in episodes
        ]
        self.index: list[tuple[int, int]] = []
        for ep_idx, ep in enumerate(self.episodes):
            max_start = ep.length - self.window_len
            if max_start < 0:
                continue
            for start in range(0, max_start + 1, self.stride):
                self.index.append((ep_idx, start))

        if not self.index:
            raise ValueError(
                f"No windows extracted (window_len={window_len}, episodes={len(episodes)})."
            )

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ep_idx, start = self.index[idx]
        ep = self.episodes[ep_idx]
        end = start + self.window_len

        item: dict[str, torch.Tensor] = {
            "obs": torch.from_numpy(ep.obs[start:end]),
        }
        if ep.act is not None:
            item["act"] = torch.from_numpy(ep.act[start:end])

        tail_start = end - self.target_tail_len
        if ep.fault_mask is not None:
            # Fault label is positive if any sample in the evaluated future tail is faulty
            fault_frac = float(ep.fault_mask[tail_start:end].mean())
            item["fault"] = torch.tensor(1.0 if fault_frac > 0.0 else 0.0, dtype=torch.float32)
            item["fault_frac"] = torch.tensor(fault_frac, dtype=torch.float32)

        for key, arr in ep.hidden.items():
            item[f"hidden_{key}"] = torch.tensor(
                float(arr[tail_start:end].mean()), dtype=torch.float32
            )

        return item


class OnlineWindowBuffer:
    """Fixed-capacity ring buffer producing (1, T, C_obs) tensors for live streams.

    Designed for Phase 4 (ATxmega256A3BU USB CDC) and Phase 5 (Siemens TIA Portal).
    """

    def __init__(
        self,
        window_len: int,
        n_obs: int,
        n_act: int = 0,
        normalizer: ChannelNormalizer | None = None,
    ) -> None:
        self.window_len = int(window_len)
        self.n_obs = int(n_obs)
        self.n_act = int(n_act)
        self.normalizer = normalizer
        self._obs_buf = np.zeros((self.window_len, self.n_obs), dtype=np.float32)
        self._act_buf = (
            np.zeros((self.window_len, self.n_act), dtype=np.float32)
            if self.n_act > 0
            else None
        )
        self._count = 0

    @property
    def is_ready(self) -> bool:
        return self._count >= self.window_len

    def reset(self) -> None:
        self._obs_buf.fill(0.0)
        if self._act_buf is not None:
            self._act_buf.fill(0.0)
        self._count = 0

    def push(self, obs_sample: np.ndarray, act_sample: np.ndarray | None = None) -> None:
        obs_vec = np.asarray(obs_sample, dtype=np.float32).reshape(self.n_obs)
        if self._count < self.window_len:
            self._obs_buf[self._count] = obs_vec
        else:
            self._obs_buf[:-1] = self._obs_buf[1:]
            self._obs_buf[-1] = obs_vec

        if self._act_buf is not None:
            if act_sample is None:
                raise ValueError("act_sample is required when n_act > 0.")
            act_vec = np.asarray(act_sample, dtype=np.float32).reshape(self.n_act)
            if self._count < self.window_len:
                self._act_buf[self._count] = act_vec
            else:
                self._act_buf[:-1] = self._act_buf[1:]
                self._act_buf[-1] = act_vec

        self._count += 1

    def get_tensors(
        self, device: torch.device | str = "cpu"
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not self.is_ready:
            raise RuntimeError(
                f"Buffer has only {self._count}/{self.window_len} samples."
            )
        obs = (
            self.normalizer.transform_obs(self._obs_buf)
            if self.normalizer is not None
            else self._obs_buf.copy()
        )
        obs_t = torch.from_numpy(obs).unsqueeze(0).to(device)
        if self._act_buf is None:
            return obs_t, None
        act = (
            self.normalizer.transform_act(self._act_buf)
            if self.normalizer is not None
            else self._act_buf.copy()
        )
        act_t = torch.from_numpy(act).unsqueeze(0).to(device)
        return obs_t, act_t
