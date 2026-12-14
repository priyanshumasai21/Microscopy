"""Shared fixtures."""

from __future__ import annotations

import pytest

from agentic_afm.artifact_detector import ArtifactDetector, train_detector


@pytest.fixture(scope="session")
def shared_detector() -> ArtifactDetector:
    """One detector for the whole run, trained across the full safety envelope (~25 s)."""
    return train_detector(n_frames=150, n_pixels=96, seed=0)
