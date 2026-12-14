"""Safety-gated MCP server for the AFM digital twin.

Architecture::

    LLM agent (Claude, ...) ──MCP──> afm_mcp_server ──> AFMController
          │                                              ├─ AFMSimulatorEnv   (instrument)
          └──MCP──> Valency (literature)                 ├─ ArtifactDetector  (diagnosis)
                                                         ├─ TipProtectionLayer(safety)
                                                         ├─ SpectroscopyActiveLearner
                                                         ├─ LiteratureService (Valency / curated)
                                                         └─ LabNotebook (experiment_log.md + metrics.json)

``AFMController`` is plain Python and returns JSON-ready dicts, so the
benchmark and the Streamlit dashboard drive exactly the same code path as an
LLM agent does over MCP. ``build_server`` wraps it as MCP tools.

Run as an MCP server::

    python -m agentic_afm.afm_mcp_server                      # stdio (Claude Desktop / Code)
    python -m agentic_afm.afm_mcp_server --transport streamable-http --port 8765
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

from agentic_afm.active_learner import SpectroscopyActiveLearner, properties_from_result
from agentic_afm.artifact_detector import ArtifactDetector, pretrained_detector
from agentic_afm.lab_notebook import LabNotebook
from agentic_afm.literature import REFERENCES, LiteratureService
from agentic_afm.safety import TipProtectionLayer, TipSafetyLimits
from agentic_afm.simulator_env import CHANNELS, AFMSimulatorEnv, FaultType, ScanLine, ScanParams

SERVER_INSTRUCTIONS = """\
You control an AFM (atomic force microscope) digital twin through safety-gated tools.
Typical closed loop:
1. scan_next_lines to advance the raster; each line is screened by an artifact detector.
2. If an artifact is reported, call detect_scan_artifact for the diagnosis and suggested fix, and
   query_troubleshooting_literature for the physics and references. If a Valency literature tool is
   available, run the returned valency_query and file the papers you use with
   record_literature_reference.
3. Apply the fix with update_scan_params. A safety layer may clamp or reject values and explains why.
4. rescan_line_window over the corrupted rows only, and check that it reports them clean.
5. When the frame is done, use propose_spectroscopy_targets then acquire_point_spectroscopy.
Every action is written to the autonomous lab notebook.
"""


def _downsample(x: np.ndarray, max_points: int) -> list[float]:
    if max_points <= 0 or x.size <= max_points:
        return np.round(x, 4).tolist()
    idx = np.linspace(0, x.size - 1, max_points).round().astype(int)
    return np.round(x[idx], 4).tolist()


def suggest_remedy(artifact_type: str, params: ScanParams) -> dict[str, Any]:
    """Concrete next parameter change for a diagnosed artifact (before safety checks)."""
    if artifact_type == FaultType.PID_RINGING.value:
        return {"update": {"p_gain": round(params.p_gain * 0.7, 3), "i_gain": round(params.i_gain * 0.7, 3)},
                "rationale": "Halve the loop gain P*I to restore damping; repeat if the ringing persists."}
    if artifact_type == FaultType.PARACHUTING.value:
        return {"update": {"setpoint_ratio": round(max(params.setpoint_ratio - 0.15, 0.35), 3),
                           "scan_rate_hz": round(params.scan_rate_hz * 0.5, 3)},
                "rationale": "More amplitude headroom and a slower approach to falling edges."}
    if artifact_type == FaultType.THERMAL_DRIFT.value:
        return {"update": {"drift_correction": True},
                "rationale": "Enable feature-tracking drift compensation, then rescan."}
    if artifact_type == FaultType.TIP_CONTAMINATION.value:
        return {"update": {},
                "rationale": "No parameter change: keep scanning until the streaks stop (debris is shed), "
                             "then rescan the streaked rows. No spectroscopy meanwhile."}
    return {"update": {}, "rationale": "No artifact: no change needed."}


class AFMController:
    """Instrument + detector + safety + notebook, exposed as JSON-returning tool methods."""

    def __init__(self, env: AFMSimulatorEnv | None = None, detector: ArtifactDetector | None = None,
                 safety: TipProtectionLayer | None = None, notebook: LabNotebook | None = None,
                 literature: LiteratureService | None = None, out_dir: str | Path | None = None,
                 n_pixels: int = 128, seed: int = 0,
                 detector_factory: Callable[[], ArtifactDetector] = pretrained_detector,
                 on_event: Callable[[dict[str, Any]], None] | None = None):
        self.env = env or AFMSimulatorEnv(n_pixels=n_pixels, seed=seed)
        self._detector = detector
        self._detector_factory = detector_factory
        scan_size_nm = self.env.shape[1] * self.env.sample.pixel_size_nm
        self.safety = safety or TipProtectionLayer(TipSafetyLimits(), scan_size_nm=scan_size_nm)
        if notebook is None:
            out = Path(out_dir or Path("outputs") / datetime.now().strftime("run_%Y%m%d_%H%M%S"))
            notebook = LabNotebook(out, meta={"sample": self.env.sample.name,
                                              "pixels": f"{self.env.shape[0]}x{self.env.shape[1]}",
                                              "scan size": f"{scan_size_nm / 1000:.2f} um"})
        self.notebook = notebook
        self.literature = literature or LiteratureService.from_env()
        self.on_event = on_event
        self.pending_corrupted_rows: set[int] = set()
        self._logged_events: set[int] = set()
        self.learner: SpectroscopyActiveLearner | None = None
        self._learner_stamp: int = -1
        self._spectro_props: list[tuple[float, float, dict[str, float]]] = []
        self.tool_calls: list[dict[str, Any]] = []
        self.last_detection: dict[str, Any] | None = None
        self._params_changed_at_line = 0   # acquisition clock of the last parameter change

    # ---------------------------------------------------------------- utils
    @property
    def detector(self) -> ArtifactDetector:
        if self._detector is None:
            thread = getattr(self, "_detector_thread", None)
            if thread is not None:
                thread.join()                      # background load still running: wait for it
            if self._detector is None:
                self._detector = self._detector_factory()
        return self._detector

    def load_detector_in_background(self) -> None:
        """Load (or train, ~1 min the first time) the detector without blocking server start-up.

        MCP clients give a server only a few seconds to answer the handshake; tool calls that
        need the detector simply wait for this thread.
        """
        import threading

        if self._detector is not None:
            return

        def work() -> None:
            self._detector = self._detector_factory()

        self._detector_thread = threading.Thread(target=work, name="detector-load", daemon=True)
        self._detector_thread.start()

    def _record(self, tool: str, args: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        call = {"tool": tool, "args": args, "t_instrument_s": round(self.env.elapsed_s, 3),
                "ok": result.get("ok", True), "summary": result.get("summary", "")}
        self.tool_calls.append(call)
        if self.on_event:
            self.on_event({**call, "result": result})
        return result

    def _log(self, kind: str, summary: str, details: dict[str, Any] | None = None,
             tool: str | None = None) -> None:
        self.notebook.log(kind, summary, details, instrument_time_s=self.env.elapsed_s, tool=tool)
        self.notebook.update_metrics(lines_acquired=self.env.n_lines_acquired,
                                     instrument_time_s=round(self.env.elapsed_s, 3),
                                     current_params=self.env.params.__dict__.copy(),
                                     pending_corrupted_rows=sorted(self.pending_corrupted_rows))

    @property
    def tip_contaminated(self) -> bool:
        ev = next((e for e in reversed(self.detector.events) if e.open), None)
        if ev is not None and ev.artifact_type == FaultType.TIP_CONTAMINATION.value:
            return True
        return bool(self.last_detection
                    and self.last_detection.get("artifact_type") == FaultType.TIP_CONTAMINATION.value
                    and self.last_detection.get("line_is_corrupted"))

    def _line_payload(self, line: ScanLine, channels: list[str], max_points: int) -> dict[str, Any]:
        return {"row": line.row, "line_number": line.line_number, "timestamp_s": round(line.timestamp_s, 3),
                "is_rescan": line.is_rescan,
                "trace": {c: _downsample(line.trace[c], max_points) for c in channels},
                "retrace": {c: _downsample(line.retrace[c], max_points) for c in channels},
                "stats": {"error_rms_nm": round(float(np.sqrt(np.mean(line.trace["error"] ** 2))), 4),
                          "trace_retrace_mismatch_nm": round(float(np.mean(np.abs(
                              (line.trace["height"] - np.median(line.trace["height"]))
                              - (line.retrace["height"] - np.median(line.retrace["height"]))))), 4)}}

    # ---------------------------------------------------------------- tools
    def get_instrument_status(self) -> dict[str, Any]:
        env = self.env
        res = {
            "ok": True, "summary": f"{env.n_lines_acquired} lines acquired, t={env.elapsed_s:.1f} s",
            "frame_shape": list(env.shape), "rows_scanned": int(env._row_acquired.sum()),
            "next_row": env._next_row, "frame_complete": env.frame_complete,
            "lines_acquired": env.n_lines_acquired, "instrument_time_s": round(env.elapsed_s, 3),
            "params": env.params.__dict__.copy(),
            "safe_envelope": {
                "max_scan_rate_hz": round(self.safety.max_scan_rate_hz(env.params.p_gain * env.params.i_gain), 3),
                "setpoint_ratio": self.safety.limits.setpoint_soft,
                "gain_each": self.safety.limits.gain_soft,
                "loop_gain_max": self.safety.limits.loop_gain_soft_max},
            "open_artifact_events": [e.to_dict() for e in self.detector.events if e.open],
            "pending_corrupted_rows": sorted(self.pending_corrupted_rows),
            "tip_contaminated": self.tip_contaminated,
            "spectroscopy_points": len(env.spectroscopy_log),
            "notebook": str(self.notebook.log_path),
        }
        return self._record("get_instrument_status", {}, res)

    def scan_next_lines(self, n: int = 8) -> dict[str, Any]:
        """Advance the raster by up to ``n`` rows; every line goes through the online detector."""
        n = int(max(1, min(n, 64)))
        per_line = []
        new_events = []
        for _ in range(n):
            line = self.env.next_line()
            if line is None:
                break
            det = self.detector.update(line).to_dict()
            self.last_detection = det
            if det["line_is_corrupted"]:
                self.pending_corrupted_rows.update(det["corrupted_row_indices"])
            per_line.append({"row": line.row, "artifact_type": det["artifact_type"],
                             "corrupted": det["line_is_corrupted"],
                             "confidence": round(det["confidence"], 3)})
            ev_id = det.get("event_id")
            if ev_id is not None and ev_id not in self._logged_events:
                self._logged_events.add(ev_id)
                remedy = suggest_remedy(det["artifact_type"], self.env.params)
                new_events.append({**det, "suggested_remedy": remedy})
                self.notebook.metrics["diagnoses"].append(
                    {"event_id": ev_id, "type": det["artifact_type"], "row": line.row,
                     "confidence": round(det["confidence"], 3), "t_s": round(self.env.elapsed_s, 2)})
                self._log("diagnosis",
                          f"Online detector opened event #{ev_id}: **{det['artifact_type']}** at row "
                          f"{line.row} (confidence {det['confidence']:.2f}, severity "
                          f"{det['severity_score']:.2f}). Suggested: {remedy['rationale']}",
                          {"detection": det, "suggested_remedy": remedy}, tool="scan_next_lines")
        if not per_line:
            res = {"ok": True, "summary": "Frame already complete; use rescan_line_window or reset_frame.",
                   "lines": [], "frame_complete": True}
            return self._record("scan_next_lines", {"n": n}, res)
        n_bad = sum(p["corrupted"] for p in per_line)
        summary = (f"Scanned rows {per_line[0]['row']}–{per_line[-1]['row']}: {n_bad} flagged"
                   + (f"; NEW ARTIFACT: {', '.join(e['artifact_type'] for e in new_events)}" if new_events else ""))
        self.notebook.update_metrics(lines_acquired=self.env.n_lines_acquired,
                                     instrument_time_s=round(self.env.elapsed_s, 3),
                                     pending_corrupted_rows=sorted(self.pending_corrupted_rows))
        res = {"ok": True, "summary": summary, "lines": per_line, "new_artifact_events": new_events,
               "pending_corrupted_rows": sorted(self.pending_corrupted_rows),
               "frame_complete": self.env.frame_complete, "instrument_time_s": round(self.env.elapsed_s, 3)}
        return self._record("scan_next_lines", {"n": n}, res)

    def get_latest_scan_lines(self, n: int = 4, channels: list[str] | None = None,
                              max_points: int = 64) -> dict[str, Any]:
        channels = [c for c in (channels or list(CHANNELS)) if c in CHANNELS]
        lines = self.env.get_latest_lines(int(max(0, min(n, 32))))
        res = {"ok": True, "summary": f"{len(lines)} most recent lines", "channels": channels,
               "units": {c: "nm" if c != "phase" else "deg" for c in channels},
               "lines": [self._line_payload(l, channels, max_points) for l in lines]}
        return self._record("get_latest_scan_lines", {"n": n, "channels": channels}, res)

    def detect_scan_artifact(self, n_lines: int = 24, since_last_change: bool = True) -> dict[str, Any]:
        """Diagnose the most recent ``n_lines`` (in acquisition order) and suggest a remedy.

        By default only lines acquired *after* the last parameter change count: judging a fix on
        lines recorded before it leads to over-correction (e.g. cutting gains again and again).
        """
        lines = self.env.get_latest_lines(int(max(2, min(n_lines, 128))))
        if since_last_change:
            lines = [l for l in lines if l.line_number >= self._params_changed_at_line]
        if len(lines) < 3:
            res = {"ok": True, "artifact_type": "insufficient_data", "corrupted_row_indices": [],
                   "summary": (f"Only {len(lines)} line(s) acquired since the last parameter change; "
                               "scan at least 3 more lines before re-diagnosing."),
                   "lines_considered": len(lines)}
            return self._record("detect_scan_artifact", {"n_lines": n_lines}, res)
        lines = sorted(lines, key=lambda l: (l.row, l.line_number))
        result = self.detector.detect_window(lines).to_dict()
        remedy = suggest_remedy(result["artifact_type"], self.env.params)
        if result["artifact_type"] != "none":
            self.pending_corrupted_rows.update(result["corrupted_row_indices"])
        summary = (f"Diagnosis: {result['artifact_type']} (confidence {result['confidence']:.2f}, severity "
                   f"{result['severity_score']:.2f}) on rows {result['corrupted_row_indices'][:12]}"
                   f"{'…' if len(result['corrupted_row_indices']) > 12 else ''}")
        self._log("diagnosis", summary + f". Suggested: {remedy['rationale']}",
                  {"detection": result, "suggested_remedy": remedy, "window_rows": [lines[0].row, lines[-1].row]
                   if lines else []}, tool="detect_scan_artifact")
        res = {"ok": True, "summary": summary, **result, "suggested_remedy": remedy,
               "lines_considered": len(lines),
               "pending_corrupted_rows": sorted(self.pending_corrupted_rows)}
        return self._record("detect_scan_artifact", {"n_lines": n_lines}, res)

    def update_scan_params(self, scan_rate_hz: float | None = None, setpoint_ratio: float | None = None,
                           p_gain: float | None = None, i_gain: float | None = None,
                           drift_correction: bool | None = None, reason: str = "") -> dict[str, Any]:
        requested = {k: v for k, v in dict(scan_rate_hz=scan_rate_hz, setpoint_ratio=setpoint_ratio,
                                          p_gain=p_gain, i_gain=i_gain,
                                          drift_correction=drift_correction).items() if v is not None}
        before = self.env.params.__dict__.copy()
        decision = self.safety.check_scan_params(self.env.params, requested)
        for v in decision.violations:
            self.notebook.bump(f"safety.{v.action}")
        if decision.approved:
            self.notebook.bump("safety.approved")
            if decision.applied:
                self.env.update_params(**decision.applied)
                self.notebook.bump("param_updates")
                self._params_changed_at_line = self.env.n_lines_acquired
        after = self.env.params.__dict__.copy()
        changed = {k: [before[k], after[k]] for k in after if before[k] != after[k]}
        self._log("safety", decision.summary, decision.to_dict(), tool="update_scan_params")
        if changed:
            self._log("param_update",
                      "Parameters changed: " + ", ".join(f"{k} {a} → {b}" for k, (a, b) in changed.items())
                      + (f". Reason: {reason}" if reason else ""),
                      {"before": before, "after": after, "reason": reason}, tool="update_scan_params")
        res = {"ok": decision.approved, "summary": decision.summary, "safety": decision.to_dict(),
               "changed": changed, "params": after}
        return self._record("update_scan_params", {**requested, "reason": reason}, res)

    def rescan_line_window(self, start_row: int, end_row: int, reason: str = "") -> dict[str, Any]:
        n_rows = self.env.n_rows
        decision = self.safety.check_rescan(start_row, end_row, n_rows)
        if not decision.approved:
            self._log("safety", decision.summary, decision.to_dict(), tool="rescan_line_window")
            res = {"ok": False, "summary": decision.summary, "safety": decision.to_dict()}
            return self._record("rescan_line_window", {"start_row": start_row, "end_row": end_row}, res)
        lo, hi = decision.applied["start_row"], decision.applied["end_row"]
        before = {r: self.env.line_log and next((l for l in reversed(self.env.line_log) if l.row == r), None)
                  for r in range(lo, hi + 1)}
        lines = self.env.rescan_line_window(lo, hi)
        check = self.detector.detect_window(lines).to_dict()
        still_bad = set(check["corrupted_row_indices"])
        fixed = [r for r in range(lo, hi + 1) if r not in still_bad]
        self.pending_corrupted_rows.difference_update(fixed)
        self.pending_corrupted_rows.update(still_bad)
        # Ground truth is only available in simulation; reported separately for the benchmark.
        gt = {"rmse_before_nm": round(float(np.mean([b.height_rmse_nm for b in before.values() if b])), 4)
              if any(before.values()) else None,
              "rmse_after_nm": round(float(np.mean([l.height_rmse_nm for l in lines])), 4)}
        self.notebook.metrics["lines_rescanned"] += len(lines)
        self.notebook.metrics["rows_rescanned"] = sorted(set(self.notebook.metrics["rows_rescanned"]) |
                                                          set(range(lo, hi + 1)))
        summary = (f"Rescanned rows {lo}–{hi} ({len(lines)} lines, {len(lines) * self.env.line_time_s:.1f} s): "
                   f"{len(fixed)} now clean, {len(still_bad)} still flagged"
                   + (f" ({check['artifact_type']})" if still_bad else ""))
        self._log("rescan", summary + (f". Reason: {reason}" if reason else ""),
                  {"rows": [lo, hi], "post_check": check, "simulation_ground_truth": gt,
                   "safety": decision.to_dict()}, tool="rescan_line_window")
        res = {"ok": True, "summary": summary, "rows": [lo, hi], "clean_rows": fixed,
               "still_corrupted_rows": sorted(still_bad), "post_check": check,
               "simulation_ground_truth": gt, "safety": decision.to_dict(),
               "pending_corrupted_rows": sorted(self.pending_corrupted_rows)}
        return self._record("rescan_line_window", {"start_row": start_row, "end_row": end_row,
                                                   "reason": reason}, res)

    def _ensure_learner(self, objective: str) -> SpectroscopyActiveLearner:
        stamp = self.env.n_lines_acquired
        if (self.learner is None or self._learner_stamp != stamp or self.learner.objective != objective):
            self.learner = SpectroscopyActiveLearner(self.env.image("height"), self.env.image("phase"),
                                                     corrupted_rows=sorted(self.pending_corrupted_rows),
                                                     objective=objective)
            for x, y, props in self._spectro_props:
                self.learner.tell(x, y, props)
            self._learner_stamp = stamp
        return self.learner

    def propose_spectroscopy_targets(self, n: int = 5, objective: str = "soft_sticky") -> dict[str, Any]:
        if not np.isfinite(self.env.image("height")).any():
            res = {"ok": False, "summary": "Nothing scanned yet: acquire some lines first.", "targets": []}
            return self._record("propose_spectroscopy_targets", {"n": n, "objective": objective}, res)
        learner = self._ensure_learner(objective)
        props = learner.propose(int(max(1, min(n, 20))))
        res = {"ok": True,
               "summary": (f"{len(props)} targets proposed ({objective})" if props else
                           "Stopping rule: no unexplored location is plausibly interesting."),
               "targets": [p.to_dict() for p in props], "stopped": not props,
               "learned_feature_weights": learner.feature_weights,
               "excluded_corrupted_rows": sorted(self.pending_corrupted_rows)}
        return self._record("propose_spectroscopy_targets", {"n": n, "objective": objective}, res)

    def acquire_point_spectroscopy(self, x: float, y: float, mode: str = "force_distance",
                                   max_points: int = 80) -> dict[str, Any]:
        decision = self.safety.check_spectroscopy(
            x, y, mode, self.env.shape, len(self.env.spectroscopy_log), self.tip_contaminated,
            self.pending_corrupted_rows)
        args = {"x": x, "y": y, "mode": mode}
        if not decision.approved:
            for _ in decision.rejected:
                self.notebook.bump("safety.rejected")
            self._log("safety", decision.summary, decision.to_dict(), tool="acquire_point_spectroscopy")
            return self._record("acquire_point_spectroscopy", args,
                                {"ok": False, "summary": decision.summary, "safety": decision.to_dict()})
        result = self.env.acquire_point_spectroscopy(x, y, mode=mode)
        props = properties_from_result(result)
        self._spectro_props.append((float(x), float(y), props))
        if self.learner is not None and self.learner.valid[int(round(y)), int(round(x))]:
            self.learner.tell(x, y, props)
        sim_truth = {k: result.metadata[k] for k in ("is_defect", "near_boundary") if k in result.metadata}
        self.notebook.bump("spectroscopy.points")
        self.notebook.bump(f"spectroscopy.by_mode.{mode}")
        if sim_truth.get("is_defect"):
            self.notebook.bump("spectroscopy.sim_defect_hits")
        summary = (f"{mode} at (x={x:g}, y={y:g}): " +
                   ", ".join(f"{k}={v:.3g}" for k, v in props.items()))
        self._log("spectroscopy", summary, {"properties": props, "simulation_ground_truth": sim_truth,
                                            "safety": decision.to_dict()}, tool="acquire_point_spectroscopy")
        res = {"ok": True, "summary": summary, "properties": props, "duration_s": result.duration_s,
               "curve": {"x_label": result.independent_label, "y_label": result.response_label,
                         "x": _downsample(result.independent, max_points),
                         "forward": _downsample(result.forward, max_points),
                         "backward": _downsample(result.backward, max_points)},
               "simulation_ground_truth": sim_truth, "safety": decision.to_dict()}
        if "warning" in decision.info:
            res["warning"] = decision.info["warning"]
        return self._record("acquire_point_spectroscopy", args, res)

    async def query_troubleshooting_literature_async(self, artifact_type: str, question: str = ""
                                                     ) -> dict[str, Any]:
        try:
            out = await self.literature.query(artifact_type, question)
        except KeyError as exc:
            res = {"ok": False, "summary": str(exc)}
            return self._record("query_troubleshooting_literature", {"artifact_type": artifact_type}, res)
        self.notebook.bump("literature_queries")
        for ref in out["references"]:
            self.notebook.add_reference(ref)
        remedy = suggest_remedy(out["topic"], self.env.params) if out["topic"] in {f.value for f in FaultType} else None
        cites = "; ".join(r["citation"].split(",")[0] + f" ({r['key'].split('_')[-1]})" for r in out["references"])
        self._log("literature",
                  f"Troubleshooting lookup for **{out['topic']}** (source: {out['source']}). "
                  f"Cause: {out['physical_cause']} References: {cites}.",
                  {k: out[k] for k in ("topic", "source", "valency_status", "valency_query", "remedies")}
                  | {"valency": out.get("valency")}, tool="query_troubleshooting_literature")
        res = {"ok": True, "summary": f"{out['topic']}: {len(out['references'])} references ({out['source']})",
               **out, "suggested_remedy": remedy}
        return self._record("query_troubleshooting_literature",
                            {"artifact_type": artifact_type, "question": question}, res)

    def query_troubleshooting_literature(self, artifact_type: str, question: str = "") -> dict[str, Any]:
        return asyncio.run(self.query_troubleshooting_literature_async(artifact_type, question))

    def record_literature_reference(self, title: str, finding: str, authors: str = "", year: str = "",
                                    doi: str = "", url: str = "", artifact_type: str = "",
                                    source: str = "valency") -> dict[str, Any]:
        ref = {"title": title, "authors": authors, "year": year, "doi": doi or None, "url": url or None,
               "finding": finding, "artifact_type": artifact_type, "source": source,
               "citation": f"{authors} ({year}). {title}".strip()}
        new = self.notebook.add_reference(ref)
        self._log("literature", f"Reference filed ({source}) for {artifact_type or 'general'}: "
                                f"*{title}* — {finding}", ref, tool="record_literature_reference")
        res = {"ok": True, "summary": ("Reference recorded" if new else "Reference already on file"),
               "total_references": len(self.notebook.references)}
        return self._record("record_literature_reference", {"title": title}, res)

    def get_lab_notebook(self, n_entries: int = 20) -> dict[str, Any]:
        res = {"ok": True, "summary": f"{len(self.notebook.entries)} notebook entries",
               "log_path": str(self.notebook.log_path), "metrics_path": str(self.notebook.metrics_path),
               "metrics": self.notebook.metrics,
               "entries": [{k: e[k] for k in ("index", "utc", "kind", "instrument_time_s", "summary")}
                           for e in self.notebook.entries[-int(max(1, n_entries)):]]}
        return self._record("get_lab_notebook", {"n_entries": n_entries}, res)

    def inject_fault(self, fault_type: str, magnitude: float | None = None,
                     duration_lines: int | None = None) -> dict[str, Any]:
        """SIMULATION ONLY: schedule a fault starting with the next line (demo / judge control)."""
        defaults = {"tip_contamination": 1.2, "thermal_drift": 2.0, "parachuting": 8.0, "pid_ringing": 6.0}
        ftype = FaultType.parse(fault_type)
        mag = float(magnitude if magnitude is not None else defaults[ftype.value])
        spec = self.env.inject_fault(ftype, magnitude=mag, duration_lines=duration_lines)
        self.notebook.metrics["faults_injected"].append(spec.to_dict())
        self._log("fault_injection", f"[simulation] Injected {ftype.value} (magnitude {mag:g}) at line "
                                     f"{spec.start_line}.", spec.to_dict(), tool="inject_fault")
        res = {"ok": True, "summary": f"Injected {ftype.value}", "fault": spec.to_dict()}
        return self._record("inject_fault", {"fault_type": fault_type, "magnitude": magnitude}, res)

    def reset_frame(self) -> dict[str, Any]:
        """Start a new frame with the current parameters (faults and images cleared)."""
        params = self.env.params.copy()
        self.env.reset(params)
        self.detector.reset()
        self.pending_corrupted_rows.clear()
        self._logged_events.clear()
        self.learner, self._spectro_props, self.last_detection = None, [], None
        self._params_changed_at_line = 0
        self._log("scan", "New frame started (images, faults and detector state cleared).",
                  {"params": params.__dict__}, tool="reset_frame")
        return self._record("reset_frame", {}, {"ok": True, "summary": "Frame reset"})

    def finalize(self) -> dict[str, Any]:
        self.notebook.finalize()
        return {"ok": True, "log_path": str(self.notebook.log_path),
                "metrics_path": str(self.notebook.metrics_path)}


# --------------------------------------------------------------------------- #
# MCP wiring
# --------------------------------------------------------------------------- #
def build_server(controller: AFMController):
    """Expose ``controller`` as an MCP server (mcp>=2, ``MCPServer``)."""
    from mcp.server.mcpserver import MCPServer

    server = MCPServer("afm-digital-twin", instructions=SERVER_INSTRUCTIONS,
                       description="Safety-gated AFM digital twin with artifact detection, "
                                   "spectroscopy and an autonomous lab notebook.")
    c = controller

    @server.tool()
    def get_instrument_status() -> dict[str, Any]:
        """Scan progress, current parameters, safe envelope, open artifact events and pending corrupted rows."""
        return c.get_instrument_status()

    @server.tool()
    def scan_next_lines(n: int = 8) -> dict[str, Any]:
        """Acquire the next n rows of the raster (max 64). Each line is screened by the online artifact
        detector; new artifact events come back with a suggested remedy."""
        return c.scan_next_lines(n)

    @server.tool()
    def get_latest_scan_lines(n: int = 4, channels: list[str] | None = None, max_points: int = 64) -> dict[str, Any]:
        """Most recent n scan lines (trace and retrace), downsampled to max_points per channel.
        Channels: height (nm), phase (deg), amplitude (nm), error (nm, amplitude error signal)."""
        return c.get_latest_scan_lines(n, channels, max_points)

    @server.tool()
    def detect_scan_artifact(n_lines: int = 24, since_last_change: bool = True) -> dict[str, Any]:
        """Diagnose the most recent n_lines: artifact_type (tip_contamination, thermal_drift, parachuting,
        pid_ringing or none), confidence, corrupted_row_indices, severity_score and a suggested remedy.
        By default only lines acquired after the last parameter change are used, so a fix is judged on
        fresh data; returns 'insufficient_data' until 3 such lines exist."""
        return c.detect_scan_artifact(n_lines, since_last_change)

    @server.tool()
    def update_scan_params(scan_rate_hz: float | None = None, setpoint_ratio: float | None = None,
                           p_gain: float | None = None, i_gain: float | None = None,
                           drift_correction: bool | None = None, reason: str = "") -> dict[str, Any]:
        """Change scan parameters through the tip-protection safety layer. Gains are normalised
        (1.0 = tuned); setpoint_ratio = A_setpoint / A_free. Unsafe values are clamped or rejected with a
        physics explanation; read `safety` in the result."""
        return c.update_scan_params(scan_rate_hz, setpoint_ratio, p_gain, i_gain, drift_correction, reason)

    @server.tool()
    def rescan_line_window(start_row: int, end_row: int, reason: str = "") -> dict[str, Any]:
        """Re-acquire rows start_row..end_row (inclusive, max 32 per call) with the current parameters and
        re-check them with the detector. Rescan only corrupted rows to save time."""
        return c.rescan_line_window(start_row, end_row, reason)

    @server.tool()
    def propose_spectroscopy_targets(n: int = 5, objective: str = "soft_sticky") -> dict[str, Any]:
        """Gaussian-process active learner: next n spectroscopy points (x=column, y=row) that maximise
        expected interest. objective: soft_sticky (defects via F(z)), low_coercive (domain walls via
        PFM) or anomaly. Returns no targets once its stopping rule fires."""
        return c.propose_spectroscopy_targets(n, objective)

    @server.tool()
    def acquire_point_spectroscopy(x: float, y: float, mode: str = "force_distance") -> dict[str, Any]:
        """Point spectroscopy at pixel (x=column, y=row). mode: force_distance (F(z): adhesion, modulus) or
        piezoresponse (SS-PFM loop: coercive voltage). Refused while the tip is contaminated."""
        return c.acquire_point_spectroscopy(x, y, mode)

    @server.tool()
    async def query_troubleshooting_literature(artifact_type: str, question: str = "") -> dict[str, Any]:
        """Physics, remedies and references for an artifact type (or 'spectroscopy'). Returns a
        `valency_query`: run it with your Valency literature tools and file the papers you use with
        record_literature_reference. Uses Valency server-side if VALENCY_MCP_URL is configured."""
        return await c.query_troubleshooting_literature_async(artifact_type, question)

    @server.tool()
    def record_literature_reference(title: str, finding: str, authors: str = "", year: str = "",
                                    doi: str = "", url: str = "", artifact_type: str = "",
                                    source: str = "valency") -> dict[str, Any]:
        """File a paper (e.g. found with Valency) in the lab notebook with the finding it supports."""
        return c.record_literature_reference(title, finding, authors, year, doi, url, artifact_type, source)

    @server.tool()
    def get_lab_notebook(n_entries: int = 20) -> dict[str, Any]:
        """Latest autonomous lab-notebook entries plus live metrics and file paths."""
        return c.get_lab_notebook(n_entries)

    @server.tool()
    def inject_fault(fault_type: str, magnitude: float | None = None, duration_lines: int | None = None) -> dict[str, Any]:
        """SIMULATION ONLY (demo control): inject tip_contamination | thermal_drift | parachuting |
        pid_ringing starting with the next line."""
        return c.inject_fault(fault_type, magnitude, duration_lines)

    @server.tool()
    def reset_frame() -> dict[str, Any]:
        """Start a new frame with the current parameters."""
        return c.reset_frame()

    @server.tool()
    def finalize_notebook() -> dict[str, Any]:
        """Write the reference list and final metrics to experiment_log.md."""
        return c.finalize()

    return server


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--pixels", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=None, help="lab notebook directory (default outputs/run_<time>)")
    ap.add_argument("--dtmicroscope-dataset", default=None, help="use a DTMicroscope .h5 sample")
    args = ap.parse_args(argv)

    env = None
    if args.dtmicroscope_dataset:
        from agentic_afm.simulator_env import load_dtmicroscope_sample
        env = AFMSimulatorEnv(sample=load_dtmicroscope_sample(args.dtmicroscope_dataset), seed=args.seed)
    controller = AFMController(env=env, n_pixels=args.pixels, seed=args.seed, out_dir=args.out_dir)
    controller.load_detector_in_background()
    server = build_server(controller)
    if args.transport == "stdio":
        server.run("stdio")
    else:
        server.run("streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
