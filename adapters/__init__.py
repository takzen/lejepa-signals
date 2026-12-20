"""Shared signal adapters, windowing, and normalization utilities for LeJEPA-Signals."""

from .windowing import (
    ChannelNormalizer,
    OnlineWindowBuffer,
    SignalEpisode,
    SlidingWindowDataset,
)
from .xmega_cdc import (
    XMEGA_ACTIONS,
    XMEGA_CHANNELS,
    XMegaCDCClient,
    find_xmega_port,
)

__all__ = [
    "ChannelNormalizer",
    "OnlineWindowBuffer",
    "SignalEpisode",
    "SlidingWindowDataset",
    "XMEGA_ACTIONS",
    "XMEGA_CHANNELS",
    "XMegaCDCClient",
    "find_xmega_port",
]
