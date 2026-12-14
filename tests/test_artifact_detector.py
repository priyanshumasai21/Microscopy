"""Tests for agentic_afm.artifact_detector."""

from __future__ import annotations

import importlib.util
import json

import numpy as np
import pytest

from agentic_afm.artifact_detector import (
    CLASSES,
    FEATURE_NAMES,
    ArtifactDetector,
    EventTracker,
    LineFeatureExtractor,
    ThresholdDetector,
    evaluate_detector,
    frames_to_arrays,
    simulate_labeled_frame,
    train_detector,
)
from agentic_afm.simulator_env import AFMSimulatorEnv

N = 64
HAS_TORCH = importlib.util.find_spec("torch") is not None


@pytest.fixture(scope="module")
def detector() -> ArtifactDetector:
    return train_detector(n_frames=40, n_pixels=N, seed=0)


@pytest.fixture(scope="module")
def test_frames():
    return [simulate_labeled_frame(900 + i, n_pixels=N) for i in range(12)]


def frame_with(fault: str, magnitude: float, start: int = 20, duration=None, seed: int = 77):
    return simulate_labeled_frame(seed, n_pixels=N, fault=fault, magnitude=magnitude,
                                  start_line=start, duration_lines=duration, randomize_params=False)


def feats_of(env: AFMSimulatorEnv) -> np.ndarray:
    ext = LineFeatureExtractor()
    return np.array([ext(line)[0] for line in env.stream_lines()])


def col(name: str) -> int:
    return FEATURE_NAMES.index(name)


# ----------------------------------------------------------------------- features
class TestFeatures:
    def test_shapes(self):
        env = AFMSimulatorEnv(n_pixels=N, seed=0)
        ext = LineFeatureExtractor()
        f, s = ext(env.next_line())
        assert f.shape == (len(FEATURE_NAMES),)
        assert s.shape == (6, 128)
        assert np.all(np.isfinite(f)) and np.all(np.isfinite(s))

    @pytest.mark.parametrize("fault,mag,feature,direction", [
        ("pid_ringing", 8.0, "osc_tr", -1),          # negative autocorrelation
        ("parachuting", 10.0, "sat_frac_tr", +1),    # error pinned at A_free - A_sp
        ("tip_contamination", 1.5, "inline_step", +1),
        ("thermal_drift", 2.0, "drift_slope_abs", +1),
    ])
    def test_each_fault_moves_its_signature_feature(self, fault, mag, feature, direction):
        clean = feats_of(AFMSimulatorEnv(n_pixels=N, seed=0))
        env = AFMSimulatorEnv(n_pixels=N, seed=0)
        env.inject_fault(fault, magnitude=mag, start_line=0)
        bad = feats_of(env)
        i = col(feature)
        assert direction * (np.mean(bad[10:, i]) - np.mean(clean[10:, i])) > 0


# ------------------------------------------------------------------------ labels
class TestLabels:
    def test_labels_follow_fault_onset(self):
        fr = frame_with("tip_contamination", 1.5, start=20, duration=10)
        assert np.all(fr.labels[:20] == 0)
        assert np.all(fr.labels[30:] == 0)
        assert np.sum(fr.labels[20:30] == CLASSES.index("tip_contamination")) >= 8
        assert np.all(fr.severity[fr.labels == 0] == 0)
        assert np.all((fr.severity >= 0) & (fr.severity <= 1))

    def test_clean_frame_is_all_none(self):
        fr = simulate_labeled_frame(5, n_pixels=N, fault=None)
        assert np.all(fr.labels == 0) and fr.fault is None

    def test_arrays(self):
        frames = [frame_with("pid_ringing", 8.0)]
        x, s, y, sev = frames_to_arrays(frames)
        assert x.shape == (N, len(FEATURE_NAMES)) and s.shape == (N, 6, 128)
        assert y.shape == sev.shape == (N,)


# ------------------------------------------------------------------ event tracker
def test_event_tracker_hysteresis():
    t = EventTracker(k_on=2, k_off=2, instant_conf=0.99)
    p_bad = np.array([0.2, 0.0, 0.0, 0.0, 0.8])
    p_ok = np.array([0.9, 0.0, 0.0, 0.0, 0.1])
    assert t.update(0, False, p_ok, 0) is None
    assert t.update(1, True, p_bad, 0.5) is None           # one flag: not yet an event
    ev = t.update(2, True, p_bad, 0.7)
    assert ev is not None and ev.rows == [1, 2] and ev.artifact_type == "pid_ringing"
    t.update(3, False, p_ok, 0)
    assert ev.open
    t.update(4, False, p_ok, 0)
    assert not ev.open and len(t.events) == 1


# ---------------------------------------------------------------------- detector
class TestArtifactDetector:
    def test_unfitted_raises(self):
        with pytest.raises(RuntimeError):
            ArtifactDetector().predict(np.zeros((1, len(FEATURE_NAMES))))
        with pytest.raises(ValueError):
            ArtifactDetector(backend="svm")

    def test_beats_threshold_baseline(self, detector, test_frames):
        ours = evaluate_detector(detector, test_frames)
        base = evaluate_detector(ThresholdDetector(), test_frames)
        assert ours["f1"] > 0.75
        assert ours["false_positive_rate"] < 0.08
        assert ours["event_type_accuracy"] >= 0.75
        assert ours["f1"] > base["f1"]
        assert base["event_type_accuracy"] == 0.0           # baseline cannot type artifacts

    @pytest.mark.parametrize("fault,mag", [("pid_ringing", 8.0), ("parachuting", 10.0),
                                           ("tip_contamination", 1.5), ("thermal_drift", 2.5)])
    def test_online_detection_types_fault(self, detector, fault, mag):
        fr = frame_with(fault, mag, start=20, duration=12 if fault == "tip_contamination" else None)
        detector.reset()
        results = [detector.update(line) for line in fr.lines]
        assert not any(r.line_is_corrupted for r in results[:15])   # quiet before onset
        events = detector.events
        assert events, "no artifact event raised"
        ev = events[0]
        assert ev.artifact_type == fault
        assert ev.start_row >= 18
        assert 0.0 < ev.severity_score <= 1.0 and 0.0 < ev.confidence <= 1.0
        mid = results[ev.start_row + 1]
        assert mid.artifact_type == fault and mid.corrupted_row_indices
        json.dumps(mid.to_dict())

    def test_detect_window(self, detector):
        fr = frame_with("pid_ringing", 8.0, start=30)
        res = detector.detect_window(fr.lines[25:45])
        assert res.artifact_type == "pid_ringing"
        assert min(res.corrupted_row_indices) >= 28
        clean = detector.detect_window(fr.lines[:20])
        assert clean.artifact_type == "none" and clean.corrupted_row_indices == []
        assert detector.detect_window([]).artifact_type == "none"

    def test_save_load_roundtrip(self, detector, tmp_path):
        path = tmp_path / "det.pkl"
        detector.save(path)
        loaded = ArtifactDetector.load(path)
        x, s, _, _ = frames_to_arrays([frame_with("parachuting", 10.0)])
        np.testing.assert_allclose(detector.predict(x, s)[0], loaded.predict(x, s)[0])

    def test_feature_importances(self, detector):
        imp = detector.feature_importances([frame_with("pid_ringing", 8.0),
                                            frame_with("parachuting", 10.0)])
        assert set(imp) == set(FEATURE_NAMES)


class TestThresholdBaseline:
    def test_flags_streaks_as_unknown(self):
        fr = frame_with("tip_contamination", 1.5, start=20, duration=10)
        det = ThresholdDetector()
        results = [det.update(line) for line in fr.lines]
        assert any(r.line_is_corrupted for r in results[20:30])
        assert all(r.artifact_type in ("none", "unknown") for r in results)
        assert det.events and det.events[0].artifact_type == "unknown"


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
def test_cnn_backend(tmp_path):
    det = train_detector(n_frames=12, n_pixels=N, backend="cnn", epochs=4, seed=1)
    fr = frame_with("pid_ringing", 8.0)
    det.reset()
    res = [det.update(line) for line in fr.lines]
    assert set(res[-1].class_probabilities) == set(CLASSES)
    assert abs(sum(res[-1].class_probabilities.values()) - 1.0) < 1e-4
    det.save(tmp_path / "cnn.pkl")
    loaded = ArtifactDetector.load(tmp_path / "cnn.pkl")
    x, s, _, _ = frames_to_arrays([fr])
    np.testing.assert_allclose(det.predict(x, s)[0], loaded.predict(x, s)[0], atol=1e-5)
