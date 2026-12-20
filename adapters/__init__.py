"""Shared signal adapters, windowing, and normalization utilities for LeJEPA-Signals."""

from .tia_portal import (
    TIA_ACT_CHANNELS,
    TIA_FAULT_NAMES,
    TIA_OBS_CHANNELS,
    LocalTIAPlantClient,
    ModbusPLCClient,
    OPCUAPLCClient,
    PLCBridgeClient,
    PLCSample,
    Snap7PLCClient,
    load_tia_trace_csv,
    save_tia_trace_csv,
)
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
    "LocalTIAPlantClient",
    "ModbusPLCClient",
    "OPCUAPLCClient",
    "OnlineWindowBuffer",
    "PLCBridgeClient",
    "PLCSample",
    "SignalEpisode",
    "SlidingWindowDataset",
    "Snap7PLCClient",
    "TIA_ACT_CHANNELS",
    "TIA_FAULT_NAMES",
    "TIA_OBS_CHANNELS",
    "XMEGA_ACTIONS",
    "XMEGA_CHANNELS",
    "XMegaCDCClient",
    "find_xmega_port",
    "load_tia_trace_csv",
    "save_tia_trace_csv",
]
