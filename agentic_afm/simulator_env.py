"""AFM digital-twin environment with line streaming, fault injection and point spectroscopy.

The environment scans a ground-truth sample row by row through a closed-loop
Z-feedback model, the same way a tapping-mode AFM does. Every acquired line
carries four channels for trace and retrace:

* ``height``    measured topography (nm), i.e. where the Z-piezo put the tip
* ``phase``     cantilever phase (deg), material contrast plus feedback coupling
* ``amplitude`` cantilever oscillation amplitude (nm)
* ``error``     amplitude error ``A - A_setpoint`` (nm), the feedback error signal

Two sample backends are available:

* ``generate_synthetic_sample`` builds a terraced, two-domain surface with
  particles and point defects. Defect sites and domain boundaries are known
  exactly, which the benchmark needs for scoring.
* ``load_dtmicroscope_sample`` loads a real AFM dataset through
  ``pycroscopy/DTMicroscope`` (``AFM_Microscope``) and derives the mechanical
  and ferroelectric property maps from it.

Physics model (phenomenological but self-consistent):

* Z feedback is a second-order closed loop. Below the tuned gain its natural
  frequency scales with ``sqrt(P*I)`` (low gains blur edges). Above it the
  frequency stays pinned at the loop's phase-crossover frequency while the
  damping falls as ``1/(P*I)``, so excess gain rings at a fixed frequency,
  as a real loop does when it nears instability. The loop is discretised
  exactly (zero-order hold) per pixel, so any scan rate is numerically stable.
* A falling edge can only be followed at the rate the amplitude headroom
  ``A_free - A_setpoint`` allows. If the edge is faster, the tip "parachutes":
  amplitude saturates at ``A_free`` and the height shows a sloped tail.
* Faults change the instrument state (gain drift, tip debris, thermal drift,
  lower recovery rate). Parameter updates can counteract them, which is what
  the agentic controller has to learn to do.

Faults are scheduled on the *acquisition clock* (number of lines acquired),
not on the row index, so a transient fault such as tip contamination is gone
when the agent goes back and rescans the corrupted rows.
"""

from __future__ import annotations

import copy
import enum
import os
import sys
from dataclasses import dataclass, field, asdict
from typing import Any, Iterable, Iterator

import numpy as np
from scipy import ndimage
from scipy.linalg import expm

CHANNELS: tuple[str, ...] = ("height", "phase", "amplitude", "error")
CHANNEL_UNITS: dict[str, str] = {"height": "nm", "phase": "deg", "amplitude": "nm", "error": "nm"}


# --------------------------------------------------------------------------- #
# Data containers
# --------------------------------------------------------------------------- #
class FaultType(str, enum.Enum):
    """Artifact families the fault-injection engine can produce."""

    TIP_CONTAMINATION = "tip_contamination"  # horizontal streaks / tip jumps
    THERMAL_DRIFT = "thermal_drift"          # lateral + Z piezo/thermal drift
    PARACHUTING = "parachuting"              # tip loses contact after step edges
    PID_RINGING = "pid_ringing"              # feedback oscillation after edges

    @classmethod
    def parse(cls, value: "FaultType | str") -> "FaultType":
        if isinstance(value, cls):
            return value
        aliases = {"tip_jump": cls.TIP_CONTAMINATION, "contamination": cls.TIP_CONTAMINATION,
                   "drift": cls.THERMAL_DRIFT, "ringing": cls.PID_RINGING,
                   "parachute": cls.PARACHUTING}
        key = str(value).strip().lower()
        if key in aliases:
            return aliases[key]
        return cls(key)


@dataclass
class ScanParams:
    """User-settable acquisition parameters (the knobs an agent can turn)."""

    scan_rate_hz: float = 1.0        # lines per second (trace + retrace)
    setpoint_ratio: float = 0.7      # A_setpoint / A_free, lower = harder tapping
    p_gain: float = 1.0              # proportional gain (normalised, 1 = tuned)
    i_gain: float = 1.0              # integral gain (normalised, 1 = tuned)
    drift_correction: bool = False   # feature-tracking drift compensation

    def copy(self) -> "ScanParams":
        return copy.copy(self)


@dataclass
class FaultSpec:
    """A scheduled fault.

    ``start_line`` and ``duration_lines`` are on the acquisition clock
    (``AFMSimulatorEnv.n_lines_acquired``). ``duration_lines=None`` means the
    fault persists until it is cleared.
    """

    kind: FaultType
    start_line: int
    duration_lines: int | None = None
    magnitude: float = 1.0
    params: dict[str, Any] = field(default_factory=dict)
    fault_id: int = 0

    def active_at(self, line_number: int) -> bool:
        if line_number < self.start_line:
            return False
        return self.duration_lines is None or line_number < self.start_line + self.duration_lines

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["kind"] = self.kind.value
        return d


@dataclass
class ScanLine:
    """One acquired scan line (trace + retrace for all channels)."""

    row: int
    line_number: int                    # position on the acquisition clock
    timestamp_s: float                  # instrument time at the end of the line
    trace: dict[str, np.ndarray]
    retrace: dict[str, np.ndarray]
    params: ScanParams
    active_faults: list[str]
    ground_truth: dict[str, np.ndarray]  # artifact-free height / phase for this row
    is_rescan: bool = False

    @property
    def height_rmse_nm(self) -> float:
        """RMS deviation of measured from true height (after removing the line offset)."""
        diff = self.trace["height"] - self.ground_truth["height"]
        return float(np.sqrt(np.mean((diff - np.median(diff)) ** 2)))

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly representation (arrays become lists)."""
        return {
            "row": self.row,
            "line_number": self.line_number,
            "timestamp_s": round(self.timestamp_s, 4),
            "is_rescan": self.is_rescan,
            "active_faults": list(self.active_faults),
            "params": asdict(self.params),
            "trace": {k: v.round(4).tolist() for k, v in self.trace.items()},
            "retrace": {k: v.round(4).tolist() for k, v in self.retrace.items()},
        }


@dataclass
class SpectroscopyResult:
    """A single point-spectroscopy acquisition."""

    x: float
    y: float
    mode: str
    independent: np.ndarray            # z (nm) or bias (V)
    independent_label: str
    forward: np.ndarray                # approach / increasing-bias branch
    backward: np.ndarray               # retract / decreasing-bias branch
    response_label: str
    duration_s: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": self.x, "y": self.y, "mode": self.mode, "duration_s": self.duration_s,
            "independent_label": self.independent_label, "response_label": self.response_label,
            "independent": self.independent.round(4).tolist(),
            "forward": self.forward.round(4).tolist(),
            "backward": self.backward.round(4).tolist(),
            "metadata": self.metadata,
        }


@dataclass
class SampleSurface:
    """Ground-truth sample: topography plus the local property maps spectroscopy probes."""

    height_nm: np.ndarray
    phase_deg: np.ndarray
    modulus_gpa: np.ndarray
    adhesion_nn: np.ndarray
    d33_pm_per_v: np.ndarray
    coercive_v: np.ndarray
    defect_sites: list[tuple[int, int]]      # (row, col)
    boundary_mask: np.ndarray                # domain boundaries (bool)
    pixel_size_nm: float = 10.0
    name: str = "synthetic"
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        return self.height_nm.shape  # type: ignore[return-value]

    @property
    def defect_mask(self) -> np.ndarray:
        mask = np.zeros(self.shape, dtype=bool)
        for r, c in self.defect_sites:
            mask[r, c] = True
        return mask

    def interest_mask(self, radius_px: int = 2) -> np.ndarray:
        """Pixels worth a spectroscopy point: defects and domain boundaries, dilated."""
        mask = self.defect_mask | self.boundary_mask
        if radius_px > 0:
            mask = ndimage.binary_dilation(mask, iterations=radius_px)
        return mask


# --------------------------------------------------------------------------- #
# Sample backends
# --------------------------------------------------------------------------- #
def generate_synthetic_sample(n_pixels: int = 128, seed: int = 0, n_defects: int = 12,
                              n_particles: int = 6, step_height_nm: float = 2.0,
                              n_steps: int = 4, pixel_size_nm: float = 10.0) -> SampleSurface:
    """Terraced two-domain ferroelectric-like surface with particles and point defects.

    The terraces step *down* along +x, so the forward (left-to-right) trace
    meets falling edges: the geometry on which parachuting shows up.
    """
    rng = np.random.default_rng(seed)
    n = int(n_pixels)
    yy, xx = np.mgrid[0:n, 0:n].astype(float)

    # Vicinal terraces with slightly tilted, wavy step edges, descending along +x.
    tilt = 0.15
    coord = (xx + tilt * yy + 2.0 * np.sin(2 * np.pi * yy / n * 1.5)) / n
    height = -step_height_nm * np.floor(coord * n_steps)

    # Ferroelectric-like domains from a smoothed random field.
    field_ = ndimage.gaussian_filter(rng.standard_normal((n, n)), sigma=n / 12, mode="wrap")
    domains = field_ > 0
    boundary = ndimage.binary_dilation(domains) ^ ndimage.binary_erosion(domains)
    height += 0.3 * domains  # small domain-dependent height contrast

    # Particles: stiff, weakly adhering oxide nanoparticles. They look like defects
    # in topography but not in force spectroscopy, which tests the learner.
    particle_mask = np.zeros((n, n), dtype=float)
    for _ in range(n_particles):
        r0, c0 = rng.uniform(0.1 * n, 0.9 * n, size=2)
        sigma = rng.uniform(1.5, 3.0) * n / 128
        amp = rng.uniform(3.0, 6.0)
        bump = np.exp(-((yy - r0) ** 2 + (xx - c0) ** 2) / (2 * sigma ** 2))
        height += amp * bump
        particle_mask = np.maximum(particle_mask, bump)

    # Point defects: shallow pits that are mechanically soft and switch easily.
    defect_sites: list[tuple[int, int]] = []
    margin = max(3, n // 20)
    while len(defect_sites) < n_defects:
        r, c = (int(v) for v in rng.integers(margin, n - margin, size=2))
        if all(abs(r - r2) + abs(c - c2) > 6 for r2, c2 in defect_sites):
            defect_sites.append((r, c))
    defect_field = np.zeros((n, n))
    for r, c in defect_sites:
        pit = np.exp(-((yy - r) ** 2 + (xx - c) ** 2) / (2 * 1.2 ** 2))
        height -= 1.5 * pit
        defect_field = np.maximum(defect_field, pit)

    # Fine roughness.
    height += ndimage.gaussian_filter(rng.standard_normal((n, n)), 1.0) * 0.15

    # Property maps.
    modulus = np.where(domains, 5.0, 2.0)
    modulus = modulus * (1 + 3.0 * particle_mask) * (1 - 0.75 * defect_field)
    adhesion = np.where(domains, 1.5, 3.0) * (1 - 0.5 * particle_mask) + 5.0 * defect_field
    d33 = np.where(domains, 8.0, -8.0) * (1 - 0.6 * defect_field)
    coercive = 3.0 * (1 - 0.3 * boundary.astype(float)) * (1 - 0.5 * defect_field)
    phase = np.where(domains, 60.0, 40.0) + 35.0 * particle_mask - 10.0 * defect_field

    return SampleSurface(
        height_nm=height, phase_deg=phase, modulus_gpa=modulus, adhesion_nn=adhesion,
        d33_pm_per_v=d33, coercive_v=coercive, defect_sites=defect_sites,
        boundary_mask=boundary, pixel_size_nm=pixel_size_nm, name=f"synthetic(seed={seed})",
        extra={"domains": domains, "particle_mask": particle_mask > 0.5},
    )


def _import_dtmicroscope():
    """Import DTMicroscope's AFM class, honouring ``DTMICROSCOPE_PATH`` for source checkouts."""
    path = os.environ.get("DTMICROSCOPE_PATH")
    if path and path not in sys.path:
        sys.path.insert(0, path)
    try:
        from DTMicroscope.base.afm import AFM_Microscope  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on optional install
        raise ImportError(
            "DTMicroscope is not importable. Run scripts/setup_dtmicroscope.sh and set "
            "DTMICROSCOPE_PATH, or use the built-in synthetic sample."
        ) from exc
    return AFM_Microscope


def load_dtmicroscope_sample(data_path: str, data_source: str = "Compound_Dataset_1",
                             height_channel: str = "HeightRetrace",
                             phase_channel: str = "Phase1Retrace",
                             n_defects: int = 15) -> SampleSurface:
    """Build a ``SampleSurface`` from a DTMicroscope AFM digital-twin dataset.

    Topography and phase come straight from the dataset. Property maps are
    derived from the phase contrast (two-phase segmentation), and "defects"
    are the strongest local topographic outliers, so the benchmark still has a
    target list on real data.
    """
    AFM_Microscope = _import_dtmicroscope()
    mic = AFM_Microscope(data_path=data_path)
    mic.setup_microscope(data_source=data_source)

    height = np.asarray(mic.get_scan(channels=[height_channel])[0], dtype=float)
    if np.nanmax(np.abs(height)) < 1e-3:  # stored in metres
        height = height * 1e9
    phase = np.asarray(mic.get_scan(channels=[phase_channel])[0], dtype=float)

    # Plane-level the topography so terraces are not dominated by sample tilt.
    n_r, n_c = height.shape
    yy, xx = np.mgrid[0:n_r, 0:n_c]
    design = np.c_[xx.ravel(), yy.ravel(), np.ones(xx.size)]
    coef, *_ = np.linalg.lstsq(design, height.ravel(), rcond=None)
    height = height - (design @ coef).reshape(height.shape)

    phase_s = ndimage.gaussian_filter(phase, 2.0)
    domains = phase_s > np.median(phase_s)
    boundary = ndimage.binary_dilation(domains) ^ ndimage.binary_erosion(domains)

    residual = height - ndimage.gaussian_filter(height, 4.0)
    score = np.abs(residual)
    peaks = (score == ndimage.maximum_filter(score, size=9)) & (score > 3 * score.std())
    peaks[:4, :] = peaks[-4:, :] = peaks[:, :4] = peaks[:, -4:] = False
    rr, cc = np.nonzero(peaks)
    order = np.argsort(score[rr, cc])[::-1][:n_defects]
    defect_sites = [(int(rr[i]), int(cc[i])) for i in order]
    defect_field = np.zeros_like(height)
    for r, c in defect_sites:
        defect_field = np.maximum(defect_field, np.exp(-((yy - r) ** 2 + (xx - c) ** 2) / 2.9))

    pixel_nm = float(abs(mic.x_coords[1] - mic.x_coords[0]) * 1e9) if len(mic.x_coords) > 1 else 10.0
    return SampleSurface(
        height_nm=height, phase_deg=phase,
        modulus_gpa=np.where(domains, 5.0, 2.0) * (1 - 0.75 * defect_field),
        adhesion_nn=np.where(domains, 1.5, 3.0) + 5.0 * defect_field,
        d33_pm_per_v=np.where(domains, 8.0, -8.0) * (1 - 0.6 * defect_field),
        coercive_v=3.0 * (1 - 0.3 * boundary) * (1 - 0.5 * defect_field),
        defect_sites=defect_sites, boundary_mask=boundary, pixel_size_nm=pixel_nm,
        name=f"DTMicroscope:{os.path.basename(data_path)}",
        extra={"domains": domains, "dt_microscope": mic},
    )


# --------------------------------------------------------------------------- #
# Feedback-loop physics
# --------------------------------------------------------------------------- #
def _zoh_matrices(wn: float, zeta: float, dt: float) -> tuple[float, ...]:
    """Exact zero-order-hold discretisation of z'' = wn^2 (u - z) - 2 zeta wn z'."""
    m = np.zeros((3, 3))
    m[0, 1] = 1.0
    m[1, 0] = -wn ** 2
    m[1, 1] = -2.0 * zeta * wn
    m[1, 2] = wn ** 2
    e = expm(m * dt)
    return e[0, 0], e[0, 1], e[1, 0], e[1, 1], e[0, 2], e[1, 2]


def track_profile(target: np.ndarray, dt: float, wn: float, zeta: float,
                  max_drop_per_px: float) -> np.ndarray:
    """Follow ``target`` with the closed-loop Z actuator.

    Downward motion is limited to ``max_drop_per_px`` nm per pixel; beyond
    that the tip is out of contact (parachuting) and falls at that rate.
    """
    a11, a12, a21, a22, b1, b2 = _zoh_matrices(wn, zeta, dt)
    z, v = float(target[0]), 0.0
    out = np.empty_like(target, dtype=float)
    for k, u in enumerate(target):
        z_new = a11 * z + a12 * v + b1 * u
        v_new = a21 * z + a22 * v + b2 * u
        if z_new < z - max_drop_per_px:      # cannot follow the falling surface
            z_new = z - max_drop_per_px
            v_new = -max_drop_per_px / dt
        z, v = z_new, v_new
        out[k] = z
    return out


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
class AFMSimulatorEnv:
    """Streaming AFM digital twin with fault injection and point spectroscopy.

    Typical use::

        env = AFMSimulatorEnv(n_pixels=128, seed=0)
        env.inject_fault("pid_ringing", magnitude=6.0, start_line=40)
        for line in env.stream_lines():
            ...                       # detector / agent inspects each line
        env.update_params(p_gain=0.5, i_gain=0.5)
        env.rescan_line_window(40, 60)
        curve = env.acquire_point_spectroscopy(64, 64, mode="force_distance")
    """

    A_FREE_NM = 20.0                 # free oscillation amplitude
    BASE_BANDWIDTH_HZ = 60.0         # closed-loop bandwidth at P*I = 1 (= ringing frequency)
    BASE_ZETA = 0.75                 # damping at P*I = 1
    RECOVERY_RATE_PER_S = 100.0      # out-of-contact fall rate per nm of amplitude headroom per unit I gain
    TIP_RADIUS_NM = 10.0
    MOVE_TIME_S = 0.05               # stage move before a spectroscopy point
    SPECTRO_TIME_S = {"force_distance": 0.5, "piezoresponse": 2.0}

    def __init__(self, sample: SampleSurface | None = None, n_pixels: int = 128, seed: int = 0,
                 params: ScanParams | None = None, noise_nm: float = 0.05,
                 phase_noise_deg: float = 0.2):
        self.sample = sample if sample is not None else generate_synthetic_sample(n_pixels, seed)
        self.seed = seed
        self.noise_nm = noise_nm
        self.phase_noise_deg = phase_noise_deg
        self._initial_params = (params or ScanParams()).copy()
        self.reset()

    # ----------------------------------------------------------------- state
    def reset(self, params: ScanParams | None = None) -> None:
        """Start a fresh frame: clears images, faults, clock and drift state."""
        self.rng = np.random.default_rng(self.seed)
        self.params = (params or self._initial_params).copy()
        self.faults: list[FaultSpec] = []
        self._next_fault_id = 1
        self.n_lines_acquired = 0
        self.elapsed_s = 0.0
        self.spectroscopy_log: list[SpectroscopyResult] = []
        self.line_log: list[ScanLine] = []
        self._drift_offset = np.zeros(3)  # dx px, dy px, dz nm
        n_r, n_c = self.sample.shape
        self._images = {f"{d}_{c}": np.full((n_r, n_c), np.nan) for d in ("trace", "retrace")
                        for c in CHANNELS}
        self._row_acquired = np.zeros(n_r, dtype=bool)
        self._next_row = 0

    @property
    def shape(self) -> tuple[int, int]:
        return self.sample.shape

    @property
    def n_rows(self) -> int:
        return self.sample.shape[0]

    @property
    def frame_complete(self) -> bool:
        return bool(self._row_acquired.all())

    @property
    def line_time_s(self) -> float:
        return 1.0 / self.params.scan_rate_hz

    # ----------------------------------------------------------- parameters
    def update_params(self, **changes: Any) -> ScanParams:
        """Change scan parameters. No safety clamping here: that is the MCP layer's job."""
        for key, value in changes.items():
            if not hasattr(self.params, key):
                raise KeyError(f"Unknown scan parameter '{key}'")
            if key == "drift_correction":
                value = bool(value)
                if value and not self.params.drift_correction:
                    self._drift_offset[:] = 0.0  # re-registration on enabling tracking
            else:
                value = float(value)
                if value <= 0:
                    raise ValueError(f"{key} must be positive, got {value}")
            setattr(self.params, key, value)
        return self.params.copy()

    # --------------------------------------------------------------- faults
    def inject_fault(self, kind: FaultType | str, magnitude: float = 1.0,
                     duration_lines: int | None = None, start_line: int | None = None,
                     **params: Any) -> FaultSpec:
        """Schedule a fault on the acquisition clock.

        Default durations: tip contamination is transient (12 lines, the tip
        sheds the debris); drift, ringing and parachuting persist until the
        fault is cleared or counteracted by parameter changes.

        Magnitudes:
          * tip_contamination: apparent height jump per streak (nm), default 1 -> ~3 nm
          * thermal_drift: drift speed; 1 -> 0.15 px/line lateral, 0.05 nm/line Z
          * parachuting: factor by which the tip's recovery rate drops (e.g. 8)
          * pid_ringing: factor by which effective loop gain rises (e.g. 6)
        """
        ftype = FaultType.parse(kind)
        if duration_lines is None and ftype is FaultType.TIP_CONTAMINATION:
            duration_lines = int(params.pop("default_duration", 12))
        spec = FaultSpec(kind=ftype,
                         start_line=self.n_lines_acquired if start_line is None else int(start_line),
                         duration_lines=duration_lines, magnitude=float(magnitude), params=params,
                         fault_id=self._next_fault_id)
        self._next_fault_id += 1
        self.faults.append(spec)
        return spec

    def clear_faults(self, kind: FaultType | str | None = None) -> int:
        """Remove scheduled faults (all, or one kind). Returns how many were removed."""
        before = len(self.faults)
        if kind is None:
            self.faults = []
        else:
            ftype = FaultType.parse(kind)
            self.faults = [f for f in self.faults if f.kind is not ftype]
        return before - len(self.faults)

    def active_faults(self, line_number: int | None = None) -> list[FaultSpec]:
        ln = self.n_lines_acquired if line_number is None else line_number
        return [f for f in self.faults if f.active_at(ln)]

    # ------------------------------------------------------------- scanning
    def _loop_dynamics(self, gain_multiplier: float = 1.0) -> tuple[float, float, float]:
        p = self.params
        loop_gain = p.p_gain * p.i_gain * gain_multiplier
        wn = 2 * np.pi * self.BASE_BANDWIDTH_HZ * np.sqrt(min(loop_gain, 1.0))
        zeta = float(np.clip(self.BASE_ZETA / loop_gain, 0.02, 5.0))
        dt = 1.0 / (2.0 * p.scan_rate_hz * self.shape[1])   # trace + retrace share a line period
        return wn, zeta, dt

    def scan_line(self, row: int, is_rescan: bool = False) -> ScanLine:
        """Acquire one trace/retrace pair at ``row`` and advance the instrument clock."""
        n_r, n_c = self.shape
        if not 0 <= row < n_r:
            raise IndexError(f"row {row} outside 0..{n_r - 1}")
        p = self.params
        line_number = self.n_lines_acquired
        active = self.active_faults(line_number)
        kinds = {f.kind for f in active}

        gain_mult = 1.0
        recovery_mult = 1.0
        for f in active:
            if f.kind is FaultType.PID_RINGING:
                gain_mult *= max(f.magnitude, 1.0)
            elif f.kind is FaultType.PARACHUTING:
                recovery_mult /= max(f.magnitude, 1.0)

        # Thermal drift accumulates on the acquisition clock.
        for f in active:
            if f.kind is FaultType.THERMAL_DRIFT:
                rate = np.array([f.params.get("vx_px", 0.15), f.params.get("vy_px", 0.05),
                                 f.params.get("vz_nm", 0.05)]) * f.magnitude
                if p.drift_correction:
                    # Feature tracking re-registers every line: a bounded residual of
                    # one line's worth of drift x 10%, not an accumulating offset.
                    self._drift_offset = rate * 0.1
                else:
                    self._drift_offset += rate
        dx, dy, dz = self._drift_offset

        cols = np.arange(n_c, dtype=float)
        if dx or dy:
            coords = np.vstack([np.full(n_c, row + dy), cols + dx])
            surface = ndimage.map_coordinates(self.sample.height_nm, coords, order=1, mode="nearest")
            phase_gt_seen = ndimage.map_coordinates(self.sample.phase_deg, coords, order=1, mode="nearest")
        else:
            surface = self.sample.height_nm[row].astype(float).copy()
            phase_gt_seen = self.sample.phase_deg[row].astype(float).copy()

        # Tip contamination: blunter tip (dilation) plus apparent height jumps
        # when debris attaches or shifts. A jump can happen mid-line (tip jump),
        # leaving a step that line flattening cannot remove.
        contam_offset = np.zeros(n_c)
        contam_phase = 0.0
        for f in active:
            if f.kind is FaultType.TIP_CONTAMINATION:
                width = int(f.params.get("tip_broadening_px", 5))
                surface = ndimage.grey_dilation(surface, size=width)
                jump = self.rng.choice([-1.0, 1.0]) * f.magnitude * self.rng.uniform(2.0, 4.0)
                jump_col = int(self.rng.integers(0, n_c)) if self.rng.random() < 0.6 else 0
                contam_offset[jump_col:] += jump
                contam_phase += -15.0 * f.magnitude

        wn, zeta, dt = self._loop_dynamics(gain_mult)
        headroom = self.A_FREE_NM * (1.0 - p.setpoint_ratio)
        max_drop = self.RECOVERY_RATE_PER_S * headroom * p.i_gain * recovery_mult * dt  # nm per pixel

        def acquire(profile: np.ndarray, phase_profile: np.ndarray,
                    forward: bool) -> dict[str, np.ndarray]:
            noisy = profile + self.rng.normal(0, self.noise_nm, profile.size)
            z = track_profile(noisy, dt, wn, zeta, max_drop)
            err_raw = z - profile                     # >0: tip above surface, amplitude grows
            amp_sp = p.setpoint_ratio * self.A_FREE_NM
            amplitude = np.clip(amp_sp + err_raw, 0.0, self.A_FREE_NM)
            amplitude += self.rng.normal(0, 0.02, amplitude.size)
            phase = (phase_profile + 20.0 * (amplitude - amp_sp) / self.A_FREE_NM + contam_phase
                     + self.rng.normal(0, self.phase_noise_deg, profile.size))
            if FaultType.TIP_CONTAMINATION in kinds:
                phase += self.rng.normal(0, 3.0, profile.size)
            height = z + dz + (contam_offset if forward else contam_offset[::-1])
            return {"height": height, "phase": phase, "amplitude": amplitude,
                    "error": amplitude - amp_sp}

        trace = acquire(surface, phase_gt_seen, forward=True)
        retrace_rev = acquire(surface[::-1], phase_gt_seen[::-1], forward=False)
        retrace = {k: v[::-1].copy() for k, v in retrace_rev.items()}

        self.n_lines_acquired += 1
        self.elapsed_s += self.line_time_s
        line = ScanLine(
            row=row, line_number=line_number, timestamp_s=self.elapsed_s, trace=trace,
            retrace=retrace, params=p.copy(), active_faults=sorted(k.value for k in kinds),
            ground_truth={"height": self.sample.height_nm[row].copy(),
                          "phase": self.sample.phase_deg[row].copy()},
            is_rescan=is_rescan,
        )
        for ch in CHANNELS:
            self._images[f"trace_{ch}"][row] = trace[ch]
            self._images[f"retrace_{ch}"][row] = retrace[ch]
        self._row_acquired[row] = True
        self.line_log.append(line)
        return line

    def next_line(self) -> ScanLine | None:
        """Acquire the next row of the uniform raster, or ``None`` when the frame is done."""
        if self._next_row >= self.n_rows:
            return None
        line = self.scan_line(self._next_row)
        self._next_row += 1
        return line

    def stream_lines(self, rows: Iterable[int] | None = None) -> Iterator[ScanLine]:
        """Generator over scan lines: the remaining raster by default, or the given rows."""
        if rows is None:
            while (line := self.next_line()) is not None:
                yield line
        else:
            for r in rows:
                yield self.scan_line(int(r))

    def rescan_line_window(self, start_row: int, end_row: int) -> list[ScanLine]:
        """Re-acquire rows ``start_row..end_row`` (inclusive) with the current parameters."""
        lo, hi = sorted((int(start_row), int(end_row)))
        lo, hi = max(lo, 0), min(hi, self.n_rows - 1)
        return [self.scan_line(r, is_rescan=True) for r in range(lo, hi + 1)]

    def get_latest_lines(self, n: int = 1) -> list[ScanLine]:
        return self.line_log[-n:] if n > 0 else []

    def image(self, channel: str = "height", direction: str = "trace") -> np.ndarray:
        """Assembled image from the most recent acquisition of each row (NaN where unscanned)."""
        key = f"{direction}_{channel}"
        if key not in self._images:
            raise KeyError(f"Unknown channel/direction '{key}'")
        return self._images[key].copy()

    def ground_truth(self, channel: str = "height") -> np.ndarray:
        if channel == "height":
            return self.sample.height_nm.copy()
        if channel == "phase":
            return self.sample.phase_deg.copy()
        raise KeyError(f"No ground truth for channel '{channel}'")

    # --------------------------------------------------------- spectroscopy
    def acquire_point_spectroscopy(self, x: float, y: float, mode: str = "force_distance",
                                   n_points: int = 200) -> SpectroscopyResult:
        """Acquire a spectroscopy curve at pixel coordinates (x=column, y=row).

        Modes:
          * ``force_distance``: DMT approach/retract F(z) curve (nN vs nm)
          * ``piezoresponse``: switching-spectroscopy PFM hysteresis loop (pm vs V)
          * ``dt_native``: the DTMicroscope dataset's own point-cloud spectrum
            (only for samples loaded with ``load_dtmicroscope_sample``)
        """
        n_r, n_c = self.shape
        if not (0 <= x <= n_c - 1 and 0 <= y <= n_r - 1):
            raise ValueError(f"(x={x}, y={y}) is outside the {n_c}x{n_r} scan area")
        # Drift moves the sample under the tip for spectroscopy too.
        dx, dy, _ = self._drift_offset
        xs = float(np.clip(x + dx, 0, n_c - 1))
        ys = float(np.clip(y + dy, 0, n_r - 1))
        r, c = int(round(ys)), int(round(xs))
        s = self.sample

        defect_dist = min((np.hypot(r - dr, c - dc) for dr, dc in s.defect_sites), default=np.inf)
        meta: dict[str, Any] = {
            "sampled_pixel": [r, c],
            "is_defect": bool(defect_dist <= 2.0),
            "near_boundary": bool(s.interest_mask(2)[r, c] and not defect_dist <= 2.0),
            "local_modulus_gpa": float(s.modulus_gpa[r, c]),
            "local_adhesion_nn": float(s.adhesion_nn[r, c]),
            "local_d33_pm_per_v": float(s.d33_pm_per_v[r, c]),
            "local_coercive_v": float(s.coercive_v[r, c]),
        }

        if mode == "force_distance":
            result = self._force_distance(x, y, r, c, n_points, meta)
        elif mode == "piezoresponse":
            result = self._piezoresponse(x, y, r, c, n_points, meta)
        elif mode == "dt_native":
            result = self._dt_native(x, y, r, c, meta)
        else:
            raise ValueError(f"Unknown spectroscopy mode '{mode}'")

        self.elapsed_s += self.MOVE_TIME_S + result.duration_s
        self.spectroscopy_log.append(result)
        return result

    def _force_distance(self, x, y, r, c, n_points, meta) -> SpectroscopyResult:
        e_mod = float(self.sample.modulus_gpa[r, c])
        f_adh = float(self.sample.adhesion_nn[r, c])
        radius = self.TIP_RADIUS_NM
        z = np.linspace(10.0, -3.0, n_points)            # piezo position relative to contact (nm)
        delta = np.clip(-z, 0.0, None)                    # indentation
        hertz = (4.0 / 3.0) * e_mod * np.sqrt(radius) * delta ** 1.5  # nN (GPa * nm^2)

        # Approach: vdW attraction just before contact, snap-in, then DMT repulsion.
        approach = hertz - np.where(z > 0, f_adh * np.exp(-z / 0.3), f_adh)
        approach[z > 1.5] = 0.0
        # Retract: adhesion holds the tip in contact until the pull-off point.
        pull_off_z = 0.25 * f_adh / max(e_mod, 0.1)       # stickier/softer -> later pull-off
        retract = hertz - f_adh
        retract[z > pull_off_z] = 0.0
        noise = self.rng.normal(0, 0.1, (2, n_points))
        meta = dict(meta, pull_off_force_nn=f_adh, tip_radius_nm=radius)
        return SpectroscopyResult(
            x=float(x), y=float(y), mode="force_distance", independent=z,
            independent_label="z (nm)", forward=approach + noise[0], backward=retract + noise[1],
            response_label="force (nN)", duration_s=self.SPECTRO_TIME_S["force_distance"], metadata=meta)

    def _piezoresponse(self, x, y, r, c, n_points, meta) -> SpectroscopyResult:
        d33 = float(self.sample.d33_pm_per_v[r, c])
        vc = float(self.sample.coercive_v[r, c])
        imprint = 0.2
        v = np.linspace(-10.0, 10.0, n_points)
        width = 0.8
        sat = abs(d33) * 10.0                              # saturated response, pm
        up = sat * np.tanh((v - vc - imprint) / width)     # switches at +Vc on the rising sweep
        down = sat * np.tanh((v + vc - imprint) / width)   # switches at -Vc on the falling sweep
        noise = self.rng.normal(0, 0.02 * sat + 0.1, (2, n_points))
        meta = dict(meta, imprint_v=imprint)
        return SpectroscopyResult(
            x=float(x), y=float(y), mode="piezoresponse", independent=v,
            independent_label="bias (V)", forward=up + noise[0], backward=down + noise[1],
            response_label="piezoresponse (pm)", duration_s=self.SPECTRO_TIME_S["piezoresponse"],
            metadata=meta)

    def _dt_native(self, x, y, r, c, meta) -> SpectroscopyResult:
        mic = self.sample.extra.get("dt_microscope")
        if mic is None:
            raise ValueError("mode='dt_native' needs a sample loaded with load_dtmicroscope_sample")
        loc = (float(mic.x_coords[c]), float(mic.y_coords[r]))
        spec_x, spec_y = mic.get_spectrum(location=loc)
        spec_x = np.asarray(spec_x, dtype=float)
        spec_y = np.asarray(spec_y, dtype=float).reshape(-1)
        n = min(spec_x.size, spec_y.size)
        return SpectroscopyResult(
            x=float(x), y=float(y), mode="dt_native", independent=spec_x[:n],
            independent_label="spectral axis", forward=spec_y[:n], backward=spec_y[:n].copy(),
            response_label="response (a.u.)", duration_s=self.SPECTRO_TIME_S["force_distance"],
            metadata=dict(meta, dt_location_m=list(loc)))
