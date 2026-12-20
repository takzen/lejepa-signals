"""Shared signal adapters, windowing, and normalization utilities for LeJEPA-Signals."""

from .windowing import (
    ChannelNormalizer,
    OnlineWindowBuffer,
    SignalEpisode,
    SlidingWindowDataset,
)

__all__ = [
    "ChannelNormalizer",
    "OnlineWindowBuffer",
    "SignalEpisode",
    "SlidingWindowDataset",
]
