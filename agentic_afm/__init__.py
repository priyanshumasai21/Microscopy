"""Autonomous Agentic AFM: artifact catcher, safety-gated closed-loop control and
cross-correlative spectroscopy on an AFM digital twin."""

from agentic_afm.simulator_env import (  # noqa: F401
    CHANNELS,
    AFMSimulatorEnv,
    FaultSpec,
    FaultType,
    SampleSurface,
    ScanLine,
    ScanParams,
    SpectroscopyResult,
    generate_synthetic_sample,
    load_dtmicroscope_sample,
)

__version__ = "0.1.0"
