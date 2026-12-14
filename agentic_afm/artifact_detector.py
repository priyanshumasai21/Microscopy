"""Online, row-by-row AFM artifact detection.

Every incoming ``ScanLine`` is turned into a small physics-informed feature
vector (and, for the CNN backend, a multi-channel 1-D signal). A classifier
maps it to one of five classes (``none`` plus the four fault types) and a
regression head estimates severity. An event tracker turns per-line
predictions into artifact events with their corrupted row indices, which is
what the closed-loop agent acts on.

Backends:
  * ``gbm`` (default): scikit-learn histogram gradient boosting on the
    features. Trains in seconds, needs no GPU, exposes feature importances.
  * ``cnn``: a lightweight PyTorch 1-D CNN over the raw line signals, fused
    with the same features. Optional; needs ``torch``.

Training labels come from a *clean twin*: each faulty training frame is
re-simulated with identical parameters and no faults, and a line counts as
corrupted only if the fault measurably degraded it. Lines where a fault is
"active" but harmless (e.g. parachuting on a row without falling edges) are
therefore labelled clean, which is what an operator would want.

The ``ThresholdDetector`` baseline (self-calibrating error-RMS / trace-retrace
thresholds, no artifact typing) shares the same online API for the benchmark.
"""

from __future__ import annotations

import pickle
from collections import deque
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from scipy import ndimage

from agentic_afm.simulator_env import (
    AFMSimulatorEnv,
    FaultType,
    ScanLine,
    ScanParams,
    generate_synthetic_sample,
)

CLASSES: tuple[str, ...] = ("none",) + tuple(f.value for f in FaultType)
CLASS_INDEX = {c: i for i, c in enumerate(CLASSES)}
A_FREE_NM = AFMSimulatorEnv.A_FREE_NM
SIGNAL_LENGTH = 128
SIGNAL_CHANNELS = ("err_trace", "err_retrace", "trace_minus_retrace", "row_diff", "phase_diff",
                   "height_hp")

FEATURE_NAMES: tuple[str, ...] = (
    "err_rms_tr", "err_rms_re", "err_p99_tr", "err_p99_re", "sat_frac_tr", "sat_frac_re",
    "err_pos_asym", "osc_tr", "osc_re", "hf_ratio_tr", "tr_re_mismatch", "row_offset_jump",
    "inline_step", "drift_slope", "drift_slope_abs", "phase_jump", "phase_noise", "err_mean_tr",
    "scan_rate_hz", "setpoint_ratio", "loop_gain", "err_rms_ratio", "mismatch_ratio",
    "step_ratio",
)


# --------------------------------------------------------------------------- #
# Feature extraction
# --------------------------------------------------------------------------- #
def _resample(x: np.ndarray, n: int = SIGNAL_LENGTH) -> np.ndarray:
    if x.size == n:
        return x.astype(np.float32)
    return np.interp(np.linspace(0, x.size - 1, n), np.arange(x.size), x).astype(np.float32)


def _min_autocorr(x: np.ndarray, max_lag: int = 30) -> float:
    """Most negative normalised autocorrelation for lags 2..max_lag (ringing -> strongly negative)."""
    x = x - x.mean()
    denom = float(np.dot(x, x))
    if denom <= 1e-12:
        return 0.0
    max_lag = min(max_lag, x.size // 2)
    ac = [np.dot(x[:-k], x[k:]) / denom for k in range(2, max_lag)]
    return float(min(ac)) if ac else 0.0


class LineFeatureExtractor:
    """Stateful per-line feature extractor.

    Row-to-row features use the most recent acquisition of the row above (so
    rescans compare against their neighbour, not against whatever came
    before them in time). Adaptive ratios compare against a rolling median of
    recent lines, which makes the features transfer across samples and scan
    settings.
    """

    def __init__(self, a_free_nm: float = A_FREE_NM, history: int = 12):
        self.a_free = a_free_nm
        self.history = history
        self.reset()

    def reset(self) -> None:
        self._rows: dict[int, ScanLine] = {}
        self._offset_diffs: deque[float] = deque(maxlen=8)
        self._recent: deque[np.ndarray] = deque(maxlen=self.history)
        self._last_row: int | None = None

    def __call__(self, line: ScanLine) -> tuple[np.ndarray, np.ndarray]:
        tr, re = line.trace, line.retrace
        p = line.params
        headroom = max(self.a_free * (1.0 - p.setpoint_ratio), 1e-3)

        err_tr, err_re = tr["error"], re["error"]
        h_tr, h_re = tr["height"], re["height"]
        prev = self._rows.get(line.row - 1)

        err_rms_tr = float(np.sqrt(np.mean(err_tr ** 2)))
        err_rms_re = float(np.sqrt(np.mean(err_re ** 2)))
        err_p99_tr = float(np.percentile(err_tr, 99) / headroom)
        err_p99_re = float(np.percentile(err_re, 99) / headroom)
        sat_tr = float(np.mean(err_tr > 0.6 * headroom))
        sat_re = float(np.mean(err_re > 0.6 * headroom))
        asym = float(np.mean(np.clip(err_tr, 0, None)) - np.mean(np.clip(err_re, 0, None)))
        osc_tr = _min_autocorr(err_tr)
        osc_re = _min_autocorr(err_re)
        d2 = np.diff(err_tr, 2)
        hf_ratio = float(np.sum(d2 ** 2) / (np.sum((err_tr - err_tr.mean()) ** 2) + 1e-9))
        mismatch_sig = (h_tr - np.median(h_tr)) - (h_re - np.median(h_re))
        mismatch = float(np.mean(np.abs(mismatch_sig)))

        if prev is not None:
            d = h_tr - prev.trace["height"]
            offset = float(np.median(d))
            filt = ndimage.median_filter(d - offset, size=9, mode="nearest")
            inline_step = float(np.max(filt) - np.min(filt))
            dphase = tr["phase"] - prev.trace["phase"]
            phase_jump = float(abs(np.median(dphase)))
            row_diff = d - offset
            phase_diff = dphase - np.median(dphase)
            if self._last_row == line.row - 1:  # only consecutive rows measure drift
                self._offset_diffs.append(offset)
        else:
            offset, inline_step, phase_jump = 0.0, 0.0, 0.0
            row_diff = np.zeros_like(h_tr)
            phase_diff = np.zeros_like(h_tr)
        drift_slope = float(np.mean(self._offset_diffs)) if len(self._offset_diffs) >= 3 else 0.0
        phase_noise = float(np.std(np.diff(tr["phase"])) / np.sqrt(2))

        if self._recent:
            ref = np.median(np.array(self._recent), axis=0)
            err_ratio = err_rms_tr / (ref[0] + 1e-6)
            mism_ratio = mismatch / (ref[1] + 1e-6)
            step_ratio = inline_step / (ref[2] + 1e-6)
        else:
            err_ratio = mism_ratio = step_ratio = 1.0

        feats = np.array([
            err_rms_tr, err_rms_re, err_p99_tr, err_p99_re, sat_tr, sat_re, asym, osc_tr, osc_re,
            hf_ratio, mismatch, abs(offset), inline_step, drift_slope, abs(drift_slope), phase_jump,
            phase_noise, float(np.mean(err_tr)), p.scan_rate_hz, p.setpoint_ratio,
            p.p_gain * p.i_gain, err_ratio, mism_ratio, step_ratio,
        ], dtype=np.float32)

        hp = h_tr - ndimage.gaussian_filter1d(h_tr, 6)
        signals = np.stack([
            _resample(err_tr / headroom), _resample(err_re / headroom), _resample(mismatch_sig),
            _resample(row_diff), _resample(phase_diff / 10.0), _resample(hp),
        ])

        self._rows[line.row] = line
        self._recent.append(np.array([err_rms_tr, mismatch, inline_step]))
        self._last_row = line.row
        return feats, signals


# --------------------------------------------------------------------------- #
# Labelled data from the simulator (clean-twin labelling)
# --------------------------------------------------------------------------- #
FAULT_RANGES: dict[FaultType, tuple[float, float]] = {
    FaultType.TIP_CONTAMINATION: (0.6, 1.5),
    FaultType.THERMAL_DRIFT: (0.8, 3.0),
    FaultType.PARACHUTING: (4.0, 12.0),
    FaultType.PID_RINGING: (3.0, 10.0),
}


def line_corruption_nm(line: ScanLine, clean: ScanLine) -> float:
    """How much worse a line is than its fault-free twin (nm).

    The larger of the shape error (RMSE after offset removal) and half the
    peak error (99th percentile of |deviation|, which catches overshoots
    concentrated near edges, e.g. ringing), plus half the extra line offset,
    so Z-drift ramps and full-line streaks count even though they are flat.
    """
    def dev(l: ScanLine) -> tuple[float, np.ndarray]:
        d = l.trace["height"] - l.ground_truth["height"]
        off = float(np.median(d))
        return off, np.abs(d - off)

    off_f, dev_f = dev(line)
    off_c, dev_c = dev(clean)
    rmse_excess = max(line.height_rmse_nm - clean.height_rmse_nm, 0.0)
    peak_excess = max(float(np.percentile(dev_f, 99) - np.percentile(dev_c, 99)), 0.0)
    return max(rmse_excess, 0.5 * peak_excess) + 0.5 * abs(off_f - off_c)


@dataclass
class LabeledFrame:
    lines: list[ScanLine]
    labels: np.ndarray          # class index per line
    severity: np.ndarray        # 0..1 per line
    corruption_nm: np.ndarray
    fault: dict[str, Any] | None
    seed: int


def simulate_labeled_frame(seed: int, n_pixels: int = 96, fault: FaultType | str | None = "random",
                           magnitude: float | None = None, start_line: int | None = None,
                           duration_lines: int | None = None, params: ScanParams | None = None,
                           corruption_threshold_nm: float = 0.06,
                           randomize_params: bool = True) -> LabeledFrame:
    """Scan one frame with (at most) one fault and label every line via a clean twin."""
    rng = np.random.default_rng(seed)
    sample = generate_synthetic_sample(n_pixels=n_pixels, seed=seed,
                                       n_defects=int(rng.integers(6, 16)),
                                       n_particles=int(rng.integers(2, 8)),
                                       step_height_nm=float(rng.uniform(1.2, 3.0)),
                                       n_steps=int(rng.integers(2, 6)))
    if params is None:
        params = ScanParams()
        if randomize_params:
            # Cover the whole safety envelope: a remedy moves the instrument away from
            # nominal settings (e.g. low gains after ringing), and the detector must not
            # mistake the new, clean regime for an artifact.
            p_gain, i_gain = np.exp(rng.uniform(np.log(0.15), np.log(1.6), size=2))
            if p_gain * i_gain > 2.5:
                scale = np.sqrt(2.5 / (p_gain * i_gain))
                p_gain, i_gain = p_gain * scale, i_gain * scale
            params = ScanParams(scan_rate_hz=float(np.exp(rng.uniform(np.log(0.3), np.log(3.5)))),
                                setpoint_ratio=float(rng.uniform(0.38, 0.85)),
                                p_gain=float(p_gain), i_gain=float(i_gain))
    if fault == "random":
        fault = None if rng.random() < 0.2 else list(FaultType)[int(rng.integers(0, 4))]
    ftype = FaultType.parse(fault) if fault is not None else None

    env = AFMSimulatorEnv(sample=sample, seed=seed, params=params)
    twin = AFMSimulatorEnv(sample=sample, seed=seed, params=params)
    spec = None
    if ftype is not None:
        lo, hi = FAULT_RANGES[ftype]
        if magnitude is not None:
            mag = float(magnitude)
        elif ftype is FaultType.PID_RINGING:
            # Ringing depends on the *effective* loop gain P*I*magnitude: sample that, so the
            # fault actually rings whatever the (randomised) base gains are.
            mag = float(rng.uniform(2.5, 10.0) / (params.p_gain * params.i_gain))
        else:
            mag = float(rng.uniform(lo, hi))
        start = int(start_line if start_line is not None
                    else rng.integers(n_pixels // 8, n_pixels // 2))
        if duration_lines is None and ftype is FaultType.TIP_CONTAMINATION:
            duration_lines = int(rng.integers(5, 20))
        elif duration_lines is None and rng.random() < 0.4:
            duration_lines = int(rng.integers(10, n_pixels // 2))
        spec = env.inject_fault(ftype, magnitude=mag, start_line=start,
                                duration_lines=duration_lines).to_dict()

    lines = list(env.stream_lines())
    clean = list(twin.stream_lines())
    corr = np.array([line_corruption_nm(a, b) for a, b in zip(lines, clean)])
    labels = np.zeros(len(lines), dtype=np.int64)
    for i, line in enumerate(lines):
        if line.active_faults and corr[i] > corruption_threshold_nm:
            labels[i] = CLASS_INDEX[line.active_faults[0]]
    severity = np.clip(corr / 2.0, 0.0, 1.0) * (labels > 0)
    return LabeledFrame(lines, labels, severity, corr, spec, seed)


def frames_to_arrays(frames: Iterable[LabeledFrame], a_free_nm: float = A_FREE_NM):
    feats, sigs, labels, sev = [], [], [], []
    for fr in frames:
        ext = LineFeatureExtractor(a_free_nm)
        for line, lab, s in zip(fr.lines, fr.labels, fr.severity):
            f, sg = ext(line)
            feats.append(f)
            sigs.append(sg)
            labels.append(lab)
            sev.append(s)
    return (np.array(feats), np.array(sigs, dtype=np.float32), np.array(labels),
            np.array(sev, dtype=np.float32))


# --------------------------------------------------------------------------- #
# Detection results and event tracking
# --------------------------------------------------------------------------- #
@dataclass
class DetectionResult:
    """Detector output for the latest line, plus the current/last artifact event."""

    row: int
    artifact_type: str                     # "none" or a FaultType value ("unknown" for baselines)
    confidence: float
    corrupted_row_indices: list[int]
    severity_score: float                  # 0 (cosmetic) .. 1 (frame-ruining)
    line_is_corrupted: bool
    class_probabilities: dict[str, float] = field(default_factory=dict)
    event_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["confidence"] = round(self.confidence, 4)
        d["severity_score"] = round(self.severity_score, 4)
        d["class_probabilities"] = {k: round(v, 4) for k, v in self.class_probabilities.items()}
        return d


@dataclass
class ArtifactEvent:
    event_id: int
    artifact_type: str
    rows: list[int]
    confidence: float
    severity_score: float
    open: bool = True

    @property
    def start_row(self) -> int:
        return min(self.rows)

    @property
    def end_row(self) -> int:
        return max(self.rows)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.update(start_row=self.start_row, end_row=self.end_row)
        return d


class EventTracker:
    """Hysteresis over per-line flags: ``k_on`` flagged lines open an event, ``k_off`` clean lines close it."""

    def __init__(self, k_on: int = 2, k_off: int = 3, instant_conf: float = 0.9):
        self.k_on, self.k_off, self.instant_conf = k_on, k_off, instant_conf
        self.reset()

    def reset(self) -> None:
        self.events: list[ArtifactEvent] = []
        self._pending: list[tuple[int, np.ndarray, float]] = []
        self._clean_run = 0
        self._current: ArtifactEvent | None = None
        self._probs: list[np.ndarray] = []
        self._sevs: list[float] = []

    def _summarise(self, ev: ArtifactEvent) -> None:
        mean_p = np.mean(self._probs, axis=0)
        k = int(np.argmax(mean_p[1:]) + 1) if mean_p.size > 1 else 0
        ev.artifact_type = CLASSES[k] if mean_p.size > 1 else ev.artifact_type
        ev.confidence = float(mean_p[k]) if mean_p.size > 1 else float(mean_p[0])
        ev.severity_score = float(np.percentile(self._sevs, 90))

    def update(self, row: int, flagged: bool, probs: np.ndarray, severity: float,
               default_type: str = "unknown") -> ArtifactEvent | None:
        if flagged:
            self._clean_run = 0
            if self._current is not None:
                if row not in self._current.rows:
                    self._current.rows.append(row)
                self._probs.append(probs)
                self._sevs.append(severity)
                self._summarise(self._current)
            else:
                self._pending.append((row, probs, severity))
                strong = probs.size > 1 and float(1 - probs[0]) >= self.instant_conf
                if len(self._pending) >= self.k_on or strong:
                    ev = ArtifactEvent(len(self.events) + 1, default_type,
                                       sorted({r for r, _, _ in self._pending}), 0.0, 0.0)
                    self._probs = [p for _, p, _ in self._pending]
                    self._sevs = [s for _, _, s in self._pending]
                    self._summarise(ev)
                    self.events.append(ev)
                    self._current = ev
                    self._pending = []
        else:
            self._pending = []
            if self._current is not None:
                self._clean_run += 1
                if self._clean_run >= self.k_off:
                    self._current.open = False
                    self._current = None
        return self._current if self._current is not None else (self.events[-1] if self.events else None)


# --------------------------------------------------------------------------- #
# Optional PyTorch backend
# --------------------------------------------------------------------------- #
def _torch():
    try:
        import torch  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise ImportError("backend='cnn' needs PyTorch: pip install torch") from exc
    return torch


def _build_line_cnn(n_features: int, n_classes: int = len(CLASSES)):
    torch = _torch()
    nn = torch.nn

    class LineCNN(nn.Module):
        """1-D CNN over the line signals, fused with physics features; class + severity heads."""

        def __init__(self):
            super().__init__()
            c = len(SIGNAL_CHANNELS)
            self.conv = nn.Sequential(
                nn.Conv1d(c, 24, 7, padding=3), nn.ReLU(),
                nn.Conv1d(24, 32, 5, padding=2, stride=2), nn.ReLU(),
                nn.Conv1d(32, 32, 5, padding=2, stride=2), nn.ReLU(),
            )
            self.head = nn.Sequential(nn.Linear(64 + n_features, 64), nn.ReLU(), nn.Dropout(0.1))
            self.cls = nn.Linear(64, n_classes)
            self.sev = nn.Linear(64, 1)

        def forward(self, sig, feat):
            h = self.conv(sig)
            h = torch.cat([h.mean(-1), h.amax(-1), feat], dim=1)
            h = self.head(h)
            return self.cls(h), torch.sigmoid(self.sev(h)).squeeze(-1)

    return LineCNN()


# --------------------------------------------------------------------------- #
# Detectors
# --------------------------------------------------------------------------- #
class ArtifactDetector:
    """Trainable online artifact detector.

    ``update(line)`` is the streaming entry point; ``detect_window(lines)``
    analyses a batch (used by the MCP ``detect_scan_artifact`` tool).
    """

    def __init__(self, backend: str = "gbm", flag_threshold: float = 0.5, k_on: int = 2,
                 k_off: int = 3, a_free_nm: float = A_FREE_NM, seed: int = 0):
        if backend not in ("gbm", "cnn"):
            raise ValueError("backend must be 'gbm' or 'cnn'")
        self.backend = backend
        self.flag_threshold = flag_threshold
        self.k_on, self.k_off = k_on, k_off
        self.a_free = a_free_nm
        self.seed = seed
        self._clf = None
        self._reg = None
        self._net = None
        self._feat_mu = None
        self._feat_sd = None
        self.training_report: dict[str, Any] = {}
        self.reset()

    # ------------------------------------------------------------- training
    @property
    def is_fitted(self) -> bool:
        return self._clf is not None or self._net is not None

    def fit(self, features: np.ndarray, labels: np.ndarray, severity: np.ndarray,
            signals: np.ndarray | None = None, epochs: int = 25) -> "ArtifactDetector":
        self._feat_mu = features.mean(axis=0)
        self._feat_sd = features.std(axis=0) + 1e-6
        if self.backend == "gbm":
            from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

            counts = np.bincount(labels, minlength=len(CLASSES)).astype(float)
            weights = (counts.sum() / (len(CLASSES) * np.maximum(counts, 1)))[labels]
            self._clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1,
                                                       max_leaf_nodes=31, random_state=self.seed)
            self._clf.fit(features, labels, sample_weight=weights)
            self._reg = HistGradientBoostingRegressor(max_iter=150, random_state=self.seed)
            self._reg.fit(features, severity)
        else:
            if signals is None:
                raise ValueError("backend='cnn' needs the line signals")
            self._fit_cnn(features, labels, severity, signals, epochs)
        return self

    def _fit_cnn(self, features, labels, severity, signals, epochs):
        torch = _torch()
        torch.manual_seed(self.seed)
        self._net = _build_line_cnn(features.shape[1])
        x_f = torch.tensor((features - self._feat_mu) / self._feat_sd, dtype=torch.float32)
        x_s = torch.tensor(signals, dtype=torch.float32)
        y = torch.tensor(labels, dtype=torch.long)
        s = torch.tensor(severity, dtype=torch.float32)
        counts = np.bincount(labels, minlength=len(CLASSES)).astype(float)
        w = torch.tensor(counts.sum() / (len(CLASSES) * np.maximum(counts, 1)), dtype=torch.float32)
        opt = torch.optim.Adam(self._net.parameters(), lr=2e-3, weight_decay=1e-4)
        ce = torch.nn.CrossEntropyLoss(weight=w)
        n = len(y)
        gen = torch.Generator().manual_seed(self.seed)
        self._net.train()
        for _ in range(epochs):
            perm = torch.randperm(n, generator=gen)
            for i in range(0, n, 256):
                idx = perm[i:i + 256]
                logits, sev = self._net(x_s[idx], x_f[idx])
                loss = ce(logits, y[idx]) + 2.0 * torch.mean((sev - s[idx]) ** 2)
                opt.zero_grad()
                loss.backward()
                opt.step()
        self._net.eval()

    def predict(self, features: np.ndarray, signals: np.ndarray | None = None
                ) -> tuple[np.ndarray, np.ndarray]:
        """Class probabilities (n, 5) and severity (n,) for a batch of lines."""
        if not self.is_fitted:
            raise RuntimeError("detector is not trained: use train_detector() or load()")
        features = np.atleast_2d(features)
        if self.backend == "gbm":
            # Streaming predicts one line at a time: OpenMP threads only add overhead there, and
            # oversubscribe badly when several simulations share the CPU.
            from threadpoolctl import threadpool_limits

            with threadpool_limits(1 if features.shape[0] <= 256 else None, user_api="openmp"):
                probs = np.zeros((features.shape[0], len(CLASSES)))
                probs[:, self._clf.classes_] = self._clf.predict_proba(features)
                sev = np.clip(self._reg.predict(features), 0, 1)
            return probs, sev
        torch = _torch()
        with torch.no_grad():
            x_f = torch.tensor((features - self._feat_mu) / self._feat_sd, dtype=torch.float32)
            x_s = torch.tensor(np.asarray(signals, dtype=np.float32).reshape(
                features.shape[0], len(SIGNAL_CHANNELS), SIGNAL_LENGTH))
            logits, sev = self._net(x_s, x_f)
            return torch.softmax(logits, -1).numpy(), sev.numpy()

    # ------------------------------------------------------------ streaming
    def reset(self) -> None:
        """Forget stream history (call at the start of every frame)."""
        self.extractor = LineFeatureExtractor(self.a_free)
        self.tracker = EventTracker(self.k_on, self.k_off)

    @property
    def events(self) -> list[ArtifactEvent]:
        return self.tracker.events

    def update(self, line: ScanLine) -> DetectionResult:
        feats, sigs = self.extractor(line)
        probs, sev = self.predict(feats[None], sigs[None])
        probs, sev = probs[0], float(sev[0])
        flagged = bool(1.0 - probs[0] >= self.flag_threshold)
        line_type = CLASSES[int(np.argmax(probs[1:]) + 1)] if flagged else "none"
        ev = self.tracker.update(line.row, flagged, probs, sev)
        cprobs = {c: float(p) for c, p in zip(CLASSES, probs)}
        if ev is not None and ev.open:
            return DetectionResult(line.row, ev.artifact_type, ev.confidence, sorted(ev.rows),
                                   ev.severity_score, flagged, cprobs, ev.event_id)
        return DetectionResult(line.row, line_type, float(probs.max()), [line.row] if flagged else [],
                               sev if flagged else 0.0, flagged, cprobs, None)

    def detect_window(self, lines: Sequence[ScanLine]) -> DetectionResult:
        """Analyse a batch of lines from scratch (stream state is left untouched)."""
        if not lines:
            return DetectionResult(-1, "none", 1.0, [], 0.0, False, {})
        ext = LineFeatureExtractor(self.a_free)
        fs, ss = zip(*(ext(line) for line in lines))
        probs, sev = self.predict(np.array(fs), np.array(ss))
        flagged = (1.0 - probs[:, 0]) >= self.flag_threshold
        rows = sorted({line.row for line, f in zip(lines, flagged) if f})
        mean_p = probs.mean(axis=0)
        if not rows:
            return DetectionResult(lines[-1].row, "none", float(mean_p[0]), [], 0.0, False,
                                   {c: float(p) for c, p in zip(CLASSES, mean_p)})
        fp = probs[flagged].mean(axis=0)
        k = int(np.argmax(fp[1:]) + 1)
        return DetectionResult(lines[-1].row, CLASSES[k], float(fp[k]), rows,
                               float(np.percentile(sev[flagged], 90)), bool(flagged[-1]),
                               {c: float(p) for c, p in zip(CLASSES, fp)})

    def feature_importances(self, frames: Sequence[LabeledFrame] | None = None) -> dict[str, float]:
        """Permutation importances (gbm backend) on the given or training validation frames."""
        if self.backend != "gbm" or not self.is_fitted:
            return {}
        from sklearn.inspection import permutation_importance

        frames = frames or [simulate_labeled_frame(10_000 + i) for i in range(4)]
        x, _, y, _ = frames_to_arrays(frames, self.a_free)
        imp = permutation_importance(self._clf, x, y, n_repeats=3, random_state=self.seed)
        return dict(sorted(zip(FEATURE_NAMES, imp.importances_mean.round(4).tolist()),
                           key=lambda kv: -kv[1]))

    # --------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        state = {k: v for k, v in self.__dict__.items() if k not in ("extractor", "tracker", "_net")}
        if self._net is not None:
            state["_net_state"] = {k: v.cpu() for k, v in self._net.state_dict().items()}
            state["_net_nfeat"] = int(self._feat_mu.size)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(state, fh)

    @classmethod
    def load(cls, path: str | Path) -> "ArtifactDetector":
        with open(path, "rb") as fh:
            state = pickle.load(fh)
        det = cls.__new__(cls)
        net_state = state.pop("_net_state", None)
        nfeat = state.pop("_net_nfeat", None)
        det.__dict__.update(state)
        det._net = None
        if net_state is not None:
            det._net = _build_line_cnn(nfeat)
            det._net.load_state_dict(net_state)
            det._net.eval()
        det.reset()
        return det


class ThresholdDetector:
    """Simple heuristic baseline: self-calibrated thresholds, no artifact typing.

    The first ``n_calibration`` lines set the reference error RMS, trace/retrace
    mismatch and row-step level. Later lines are flagged when any of them
    exceeds ``k_sigma`` robust standard deviations above the reference.
    """

    def __init__(self, n_calibration: int = 8, k_sigma: float = 4.0, k_on: int = 2, k_off: int = 3,
                 a_free_nm: float = A_FREE_NM):
        self.n_calibration = n_calibration
        self.k_sigma = k_sigma
        self.k_on, self.k_off = k_on, k_off
        self.a_free = a_free_nm
        self.reset()

    def reset(self) -> None:
        self.extractor = LineFeatureExtractor(self.a_free)
        self.tracker = EventTracker(self.k_on, self.k_off, instant_conf=2.0)
        self._calib: list[np.ndarray] = []
        self._mu = self._sd = None

    @property
    def events(self) -> list[ArtifactEvent]:
        return self.tracker.events

    _IDX = [FEATURE_NAMES.index(n) for n in ("err_rms_tr", "tr_re_mismatch", "inline_step")]

    def _score(self, feats: np.ndarray) -> np.ndarray:
        return feats[self._IDX]

    def update(self, line: ScanLine) -> DetectionResult:
        feats, _ = self.extractor(line)
        v = self._score(feats)
        if self._mu is None:
            self._calib.append(v)
            if len(self._calib) >= self.n_calibration:
                arr = np.array(self._calib)
                self._mu = np.median(arr, axis=0)
                self._sd = 1.4826 * np.median(np.abs(arr - self._mu), axis=0) + 0.05 * self._mu + 1e-3
            return DetectionResult(line.row, "none", 0.5, [], 0.0, False, {})
        z = (v - self._mu) / self._sd
        flagged = bool(np.max(z) > self.k_sigma)
        conf = float(1.0 / (1.0 + np.exp(-(np.max(z) - self.k_sigma))))
        sev = float(np.clip(np.max(z) / (10 * self.k_sigma), 0, 1)) if flagged else 0.0
        probs = np.array([1.0 - conf, conf])
        ev = self.tracker.update(line.row, flagged, probs, sev, default_type="unknown")
        if ev is not None and ev.open:
            ev.artifact_type = "unknown"
            return DetectionResult(line.row, "unknown", ev.confidence, sorted(ev.rows),
                                   ev.severity_score, flagged, {}, ev.event_id)
        return DetectionResult(line.row, "unknown" if flagged else "none", conf,
                               [line.row] if flagged else [], sev, flagged, {})


# --------------------------------------------------------------------------- #
# Training / evaluation helpers
# --------------------------------------------------------------------------- #
def train_detector(n_frames: int = 400, n_pixels: int = 96, backend: str = "gbm", seed: int = 0,
                   epochs: int = 25) -> ArtifactDetector:
    """Train on simulator frames (seeds ``seed .. seed+n_frames-1``)."""
    frames = [simulate_labeled_frame(seed + i, n_pixels=n_pixels) for i in range(n_frames)]
    x, s, y, sev = frames_to_arrays(frames)
    det = ArtifactDetector(backend=backend, seed=seed).fit(x, y, sev, signals=s, epochs=epochs)
    det.training_report = {"n_frames": n_frames, "n_lines": int(len(y)), "n_pixels": n_pixels,
                           "class_counts": {c: int(n) for c, n in
                                            zip(CLASSES, np.bincount(y, minlength=len(CLASSES)))}}
    return det


DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "artifact_detector_gbm.pkl"


def pretrained_detector(path: str | Path = DEFAULT_MODEL_PATH, backend: str = "gbm",
                        **train_kwargs: Any) -> ArtifactDetector:
    """Load a cached detector, training and caching one on first use."""
    path = Path(path)
    if path.exists():
        return ArtifactDetector.load(path)
    det = train_detector(backend=backend, **train_kwargs)
    det.save(path)
    return det


def evaluate_detector(detector: ArtifactDetector | ThresholdDetector, frames: Sequence[LabeledFrame]
                      ) -> dict[str, Any]:
    """Line-level detection metrics plus per-event typing accuracy and latency."""
    tp = fp = fn = tn = 0
    typed_ok = typed_n = 0
    latencies: list[int] = []
    for fr in frames:
        detector.reset()
        preds = [detector.update(line) for line in fr.lines]
        truth = fr.labels > 0
        flagged = np.array([p.line_is_corrupted for p in preds])
        tp += int(np.sum(flagged & truth))
        fp += int(np.sum(flagged & ~truth))
        fn += int(np.sum(~flagged & truth))
        tn += int(np.sum(~flagged & ~truth))
        if truth.any() and fr.fault is not None:
            first_bad = int(np.argmax(truth))
            true_type = fr.fault["kind"]
            hit = [i for i, p in enumerate(preds) if i >= first_bad and p.event_id is not None]
            if hit:
                latencies.append(hit[0] - first_bad)
                typed_n += 1
                typed_ok += int(preds[hit[0] + min(3, len(preds) - 1 - hit[0])].artifact_type
                                == true_type)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-9),
        "false_positive_rate": fp / max(fp + tn, 1),
        "event_type_accuracy": typed_ok / max(typed_n, 1),
        "events_detected": typed_n,
        "mean_latency_lines": float(np.mean(latencies)) if latencies else float("nan"),
    }
