"""Tip-protection safety layer for agent-issued instrument commands.

Every command an agent sends goes through ``TipProtectionLayer`` before it
reaches the instrument. Each parameter has two envelopes:

* **soft bounds**: outside them the value is *clamped* to the nearest safe
  value, and the agent is told why.
* **hard bounds**: outside them the whole command is *rejected* and nothing
  changes. These are values no sensible remedy needs and that risk the tip.

There are also per-command step limits (feedback transients) and
cross-parameter checks (tip speed vs. feedback bandwidth). Every decision
carries a plain-language physics explanation, written to the lab notebook and
returned to the agent so it can adjust its plan.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

from agentic_afm.simulator_env import ScanParams


@dataclass
class TipSafetyLimits:
    # Lateral tip speed v = 2 * L * f (trace + retrace). Above ~10 um/s the
    # Z loop of a tapping-mode AFM cannot follow typical topography.
    max_tip_speed_um_s: float = 10.0
    min_scan_rate_hz: float = 0.05            # below: thermal drift dominates the frame
    hard_max_rate_factor: float = 2.0          # reject above this multiple of the speed limit

    setpoint_soft: tuple[float, float] = (0.35, 0.92)
    setpoint_hard: tuple[float, float] = (0.20, 0.98)
    max_setpoint_step: float = 0.20            # per command

    gain_soft: tuple[float, float] = (0.10, 2.5)   # each of P and I (1.0 = tuned)
    gain_hard: tuple[float, float] = (0.02, 6.0)
    loop_gain_soft_max: float = 2.5            # P*I; damping ratio ~0.75/(P*I) -> 0.3
    loop_gain_hard_max: float = 5.0            # damping < 0.15: sustained oscillation
    max_gain_step_factor: float = 2.5          # per command, either direction

    max_spectroscopy_points_per_frame: int = 200   # tip-wear budget
    max_rescan_rows_per_call: int = 32

    # Cantilever constants, used only for the force estimate in explanations.
    cantilever_k_n_per_m: float = 40.0
    quality_factor: float = 400.0
    free_amplitude_nm: float = 20.0


@dataclass
class SafetyViolation:
    parameter: str
    requested: Any
    limit: Any
    action: str          # "clamped" | "rejected"
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SafetyDecision:
    approved: bool
    requested: dict[str, Any]
    applied: dict[str, Any]
    violations: list[SafetyViolation] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def clamped(self) -> list[SafetyViolation]:
        return [v for v in self.violations if v.action == "clamped"]

    @property
    def rejected(self) -> list[SafetyViolation]:
        return [v for v in self.violations if v.action == "rejected"]

    @property
    def summary(self) -> str:
        if not self.approved:
            return "REJECTED: " + " | ".join(v.reason for v in self.rejected)
        if self.clamped:
            return "APPROVED WITH CLAMPING: " + " | ".join(v.reason for v in self.clamped)
        return "APPROVED: all values within the safe envelope."

    def to_dict(self) -> dict[str, Any]:
        return {"approved": self.approved, "summary": self.summary, "requested": self.requested,
                "applied": self.applied, "violations": [v.to_dict() for v in self.violations],
                "info": self.info}


class TipProtectionLayer:
    """Validates scan-parameter, spectroscopy and rescan commands."""

    PARAMS = ("scan_rate_hz", "setpoint_ratio", "p_gain", "i_gain", "drift_correction")

    def __init__(self, limits: TipSafetyLimits | None = None, scan_size_nm: float = 1280.0):
        self.limits = limits or TipSafetyLimits()
        self.scan_size_nm = scan_size_nm

    # ------------------------------------------------------------ helpers
    def max_scan_rate_hz(self, loop_gain: float = 1.0) -> float:
        """Speed limit, lowered when the loop is detuned below its tuned bandwidth."""
        v = self.limits.max_tip_speed_um_s * math.sqrt(min(loop_gain, 1.0))
        return v / (2.0 * self.scan_size_nm * 1e-3)

    def tip_speed_um_s(self, scan_rate_hz: float) -> float:
        return 2.0 * self.scan_size_nm * 1e-3 * scan_rate_hz

    def mean_tapping_force_nn(self, setpoint_ratio: float) -> float:
        """Energy-balance estimate of the mean tip-sample force, k*sqrt(A0^2 - Asp^2)/Q."""
        lim = self.limits
        a0 = lim.free_amplitude_nm
        asp = setpoint_ratio * a0
        return lim.cantilever_k_n_per_m * math.sqrt(max(a0 ** 2 - asp ** 2, 0.0)) / lim.quality_factor

    @staticmethod
    def damping_ratio(loop_gain: float) -> float:
        return 0.75 / max(loop_gain, 1e-9)

    # ------------------------------------------------------ scan parameters
    def check_scan_params(self, current: ScanParams, requested: dict[str, Any]) -> SafetyDecision:
        lim = self.limits
        req = {k: v for k, v in requested.items() if v is not None}
        violations: list[SafetyViolation] = []
        applied: dict[str, Any] = {}

        for key in req:
            if key not in self.PARAMS:
                violations.append(SafetyViolation(
                    key, req[key], list(self.PARAMS), "rejected",
                    f"'{key}' is not a controllable scan parameter."))
        numeric = {}
        for key in ("scan_rate_hz", "setpoint_ratio", "p_gain", "i_gain"):
            if key in req:
                try:
                    val = float(req[key])
                except (TypeError, ValueError):
                    val = float("nan")
                if not math.isfinite(val) or val <= 0:
                    violations.append(SafetyViolation(
                        key, req[key], "> 0", "rejected",
                        f"{key}={req[key]!r} is not a finite positive number; an undefined "
                        "set-point would drive the Z piezo to a rail and crash the tip."))
                else:
                    numeric[key] = val

        # --- setpoint ratio
        if "setpoint_ratio" in numeric:
            r = numeric["setpoint_ratio"]
            lo_h, hi_h = lim.setpoint_hard
            lo_s, hi_s = lim.setpoint_soft
            if r < lo_h:
                violations.append(SafetyViolation(
                    "setpoint_ratio", r, lo_h, "rejected",
                    f"A_sp/A_free={r:.2f} drives the tip into permanent hard contact (mean force "
                    f"~{self.mean_tapping_force_nn(r):.1f} nN concentrated on a ~10 nm apex); "
                    "this blunts the tip and plastically deforms soft samples."))
            elif r > hi_h:
                violations.append(SafetyViolation(
                    "setpoint_ratio", r, hi_h, "rejected",
                    f"A_sp/A_free={r:.2f} leaves almost no amplitude reduction, so the tip barely "
                    "interacts with the surface; the loop will extend the piezo searching for it and "
                    "crash on the next rising edge."))
            else:
                if r < lo_s:
                    violations.append(SafetyViolation(
                        "setpoint_ratio", r, lo_s, "clamped",
                        f"A_sp/A_free={r:.2f} is in the strongly repulsive regime (tip wear, sample "
                        f"damage); clamped to {lo_s:.2f}, which still gives "
                        f"{(1 - lo_s) * lim.free_amplitude_nm:.0f} nm of amplitude headroom against "
                        "parachuting."))
                    r = lo_s
                elif r > hi_s:
                    violations.append(SafetyViolation(
                        "setpoint_ratio", r, hi_s, "clamped",
                        f"A_sp/A_free={r:.2f} gives too little amplitude headroom "
                        f"({(1 - r) * lim.free_amplitude_nm:.1f} nm) to recover on falling edges; "
                        f"clamped to {hi_s:.2f}."))
                    r = hi_s
                step = r - current.setpoint_ratio
                if abs(step) > lim.max_setpoint_step:
                    r_new = current.setpoint_ratio + math.copysign(lim.max_setpoint_step, step)
                    violations.append(SafetyViolation(
                        "setpoint_ratio", r, round(r_new, 3), "clamped",
                        f"A set-point jump of {step:+.2f} in one command produces a force transient "
                        f"before the loop settles; limited to {lim.max_setpoint_step:.2f} per command "
                        "(issue another command to continue)."))
                    r = r_new
                applied["setpoint_ratio"] = round(r, 4)

        # --- gains
        for key, label in (("p_gain", "P"), ("i_gain", "I")):
            if key not in numeric:
                continue
            g = numeric[key]
            cur = getattr(current, key)
            if g > lim.gain_hard[1] or g < lim.gain_hard[0]:
                violations.append(SafetyViolation(
                    key, g, lim.gain_hard, "rejected",
                    f"{label} gain {g:g} is outside the hard envelope {lim.gain_hard}: too high and "
                    "the loop self-oscillates and hammers the tip; too low and the tip cannot retract "
                    "over rising edges and crashes."))
                continue
            lo, hi = lim.gain_soft
            if g > hi or g < lo:
                g_new = min(max(g, lo), hi)
                violations.append(SafetyViolation(
                    key, g, g_new, "clamped",
                    f"{label} gain {g:g} clamped to {g_new:g} (soft envelope {lim.gain_soft})."))
                g = g_new
            ratio = g / cur
            f = lim.max_gain_step_factor
            if ratio > f or ratio < 1 / f:
                g_new = cur * (f if ratio > 1 else 1 / f)
                violations.append(SafetyViolation(
                    key, g, round(g_new, 4), "clamped",
                    f"Changing {label} by x{ratio:.2f} in one step excites a loop transient; limited "
                    f"to x{f if ratio > 1 else 1 / f:.2f} per command."))
                g = g_new
            applied[key] = round(g, 4)

        p_new = applied.get("p_gain", current.p_gain)
        i_new = applied.get("i_gain", current.i_gain)
        loop_gain = p_new * i_new
        if not any(v.action == "rejected" for v in violations):
            if loop_gain > lim.loop_gain_hard_max:
                violations.append(SafetyViolation(
                    "loop_gain", round(loop_gain, 3), lim.loop_gain_hard_max, "rejected",
                    f"P*I={loop_gain:.2f} gives a damping ratio of ~{self.damping_ratio(loop_gain):.2f}: "
                    "the Z loop would ring continuously (PID oscillation) and tap the tip into the "
                    "surface every cycle."))
            elif loop_gain > lim.loop_gain_soft_max:
                scale = math.sqrt(lim.loop_gain_soft_max / loop_gain)
                applied["p_gain"] = round(p_new * scale, 4)
                applied["i_gain"] = round(i_new * scale, 4)
                violations.append(SafetyViolation(
                    "loop_gain", round(loop_gain, 3), lim.loop_gain_soft_max, "clamped",
                    f"P*I={loop_gain:.2f} (damping ~{self.damping_ratio(loop_gain):.2f}) would ring on "
                    f"every edge; both gains scaled by {scale:.2f} to P*I={lim.loop_gain_soft_max}."))
                loop_gain = lim.loop_gain_soft_max

        # --- scan rate (depends on the post-clamp loop gain)
        if "scan_rate_hz" in numeric:
            f_req = numeric["scan_rate_hz"]
            f_max = self.max_scan_rate_hz(loop_gain)
            v = self.tip_speed_um_s(f_req)
            if f_req > lim.hard_max_rate_factor * f_max:
                violations.append(SafetyViolation(
                    "scan_rate_hz", f_req, round(f_max, 3), "rejected",
                    f"{f_req:g} Hz over {self.scan_size_nm / 1000:.2f} um is a tip speed of {v:.1f} um/s, "
                    f"more than {lim.hard_max_rate_factor:g}x what the feedback bandwidth can track "
                    f"({f_max:.2f} Hz max at P*I={loop_gain:.2f}); the tip would strike step edges "
                    "before the loop retracts it."))
            elif f_req > f_max:
                violations.append(SafetyViolation(
                    "scan_rate_hz", f_req, round(f_max, 3), "clamped",
                    f"Tip speed {v:.1f} um/s exceeds the {lim.max_tip_speed_um_s * math.sqrt(min(loop_gain, 1)):.1f} "
                    f"um/s the Z loop can follow at P*I={loop_gain:.2f}; clamped to {f_max:.2f} Hz."))
                applied["scan_rate_hz"] = round(f_max, 4)
            elif f_req < lim.min_scan_rate_hz:
                violations.append(SafetyViolation(
                    "scan_rate_hz", f_req, lim.min_scan_rate_hz, "clamped",
                    f"{f_req:g} Hz makes one frame take so long that thermal drift dominates; clamped "
                    f"to {lim.min_scan_rate_hz:g} Hz."))
                applied["scan_rate_hz"] = lim.min_scan_rate_hz
            else:
                applied["scan_rate_hz"] = f_req
        elif loop_gain < 1.0 and current.scan_rate_hz > self.max_scan_rate_hz(loop_gain):
            # Lowering gains also lowers the safe speed: slow down to match.
            f_max = self.max_scan_rate_hz(loop_gain)
            violations.append(SafetyViolation(
                "scan_rate_hz", current.scan_rate_hz, round(f_max, 3), "clamped",
                f"Lower gains reduce the loop bandwidth; the current {current.scan_rate_hz:g} Hz is "
                f"now too fast, so it is reduced to {f_max:.2f} Hz."))
            applied["scan_rate_hz"] = round(f_max, 4)

        if "drift_correction" in req:
            applied["drift_correction"] = bool(req["drift_correction"])

        approved = not any(v.action == "rejected" for v in violations)
        final_rate = applied.get("scan_rate_hz", current.scan_rate_hz)
        final_sp = applied.get("setpoint_ratio", current.setpoint_ratio)
        info = {
            "loop_gain": round(loop_gain, 4),
            "damping_ratio_est": round(self.damping_ratio(loop_gain), 3),
            "max_safe_scan_rate_hz": round(self.max_scan_rate_hz(loop_gain), 3),
            "tip_speed_um_s": round(self.tip_speed_um_s(final_rate), 3),
            "mean_tapping_force_nn_est": round(self.mean_tapping_force_nn(final_sp), 3),
        }
        return SafetyDecision(approved, req, applied if approved else {}, violations, info)

    # --------------------------------------------------------- spectroscopy
    def check_spectroscopy(self, x: float, y: float, mode: str, shape: tuple[int, int],
                           n_points_this_frame: int, tip_contaminated: bool,
                           corrupted_rows: set[int] | None = None) -> SafetyDecision:
        lim = self.limits
        req = {"x": x, "y": y, "mode": mode}
        v: list[SafetyViolation] = []
        n_r, n_c = shape
        if not (0 <= x <= n_c - 1 and 0 <= y <= n_r - 1):
            v.append(SafetyViolation("position", [x, y], [n_c - 1, n_r - 1], "rejected",
                                     "Target lies outside the scanned area: the tip would land on "
                                     "unimaged terrain (unknown particles or edges)."))
        if mode not in ("force_distance", "piezoresponse", "dt_native"):
            v.append(SafetyViolation("mode", mode, ["force_distance", "piezoresponse"], "rejected",
                                     f"Unknown spectroscopy mode '{mode}'."))
        if tip_contaminated:
            v.append(SafetyViolation(
                "tip_state", "contaminated", "clean", "rejected",
                "The detector reports tip contamination: debris on the apex changes the contact "
                "radius (biasing modulus and adhesion) and can be pressed into the sample. Wait for "
                "the tip to clear (rescan a few lines) before indenting."))
        if n_points_this_frame >= lim.max_spectroscopy_points_per_frame:
            v.append(SafetyViolation(
                "tip_wear_budget", n_points_this_frame, lim.max_spectroscopy_points_per_frame,
                "rejected", "Per-frame indentation budget exhausted; every contact blunts the apex."))
        info = {}
        if corrupted_rows and int(round(y)) in corrupted_rows:
            info["warning"] = ("Target row is flagged as corrupted in the current image; the "
                               "position may be misregistered.")
        approved = not v
        return SafetyDecision(approved, req, req if approved else {}, v, info)

    # -------------------------------------------------------------- rescans
    def check_rescan(self, start_row: int, end_row: int, n_rows: int) -> SafetyDecision:
        lim = self.limits
        req = {"start_row": start_row, "end_row": end_row}
        lo, hi = sorted((int(start_row), int(end_row)))
        v: list[SafetyViolation] = []
        if hi < 0 or lo > n_rows - 1:
            v.append(SafetyViolation("rows", [lo, hi], [0, n_rows - 1], "rejected",
                                     "Requested rows lie entirely outside the frame."))
            return SafetyDecision(False, req, {}, v)
        lo_c, hi_c = max(lo, 0), min(hi, n_rows - 1)
        if (lo_c, hi_c) != (lo, hi):
            v.append(SafetyViolation("rows", [lo, hi], [lo_c, hi_c], "clamped",
                                     "Window trimmed to the frame."))
        if hi_c - lo_c + 1 > lim.max_rescan_rows_per_call:
            hi_new = lo_c + lim.max_rescan_rows_per_call - 1
            v.append(SafetyViolation(
                "rows", [lo_c, hi_c], [lo_c, hi_new], "clamped",
                f"At most {lim.max_rescan_rows_per_call} rows per rescan call: check that the fix "
                "worked before spending more scan time."))
            hi_c = hi_new
        return SafetyDecision(True, req, {"start_row": lo_c, "end_row": hi_c}, v)
