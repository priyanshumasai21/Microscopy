"""Deterministic closed-loop agent that drives ``AFMController`` through its tools.

It stands in for an LLM agent in the benchmark and the dashboard: same tools, same
safety layer, same notebook, but reproducible. Policy:

1. Scan in small chunks; the controller screens every line.
2. On a new artifact event: look up the literature (once per artifact type), apply the
   suggested remedy through ``update_scan_params``, then judge it on fresh lines with
   ``detect_scan_artifact`` and repeat (bounded) while the same artifact persists.
   Tip contamination gets no parameter change: the agent keeps scanning until the debris
   is shed and holds spectroscopy meanwhile (the safety layer would refuse it anyway).
3. After the frame: rescan the pending corrupted rows, plus every row acquired between the
   artifact's onset and the last parameter change of its fix (those lines were taken with
   settings the agent itself later superseded, flagged or not), in contiguous windows,
   re-checking each, with a bounded number of passes.
4. Spectroscopy: Gaussian-process active learning with early stopping, within a budget.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from agentic_afm.afm_mcp_server import AFMController


def contiguous_windows(rows: list[int], max_len: int = 32, gap: int = 1) -> list[tuple[int, int]]:
    """Group sorted rows into (start, end) windows, merging gaps up to ``gap`` rows."""
    rows = sorted(set(rows))
    windows: list[tuple[int, int]] = []
    for r in rows:
        if windows and r - windows[-1][1] <= gap + 1 and r - windows[-1][0] < max_len:
            windows[-1] = (windows[-1][0], r)
        else:
            windows.append((r, r))
    return windows


@dataclass
class AgentReport:
    events_handled: list[dict[str, Any]] = field(default_factory=list)
    param_updates: int = 0
    rescan_passes: int = 0
    rows_rescanned: int = 0
    unresolved_rows: list[int] = field(default_factory=list)
    superseded_rows: list[int] = field(default_factory=list)
    spectroscopy_points: int = 0
    spectroscopy_stopped_early: bool = False
    literature_topics: list[str] = field(default_factory=list)


class ClosedLoopAgent:
    def __init__(self, controller: AFMController, chunk_lines: int = 4, max_fix_iterations: int = 4,
                 verify_lines: int = 4, max_rescan_passes: int = 2, spectroscopy_budget: int = 25,
                 spectroscopy_mode: str = "force_distance", objective: str = "soft_sticky",
                 use_literature: bool = True, step_callback: Callable[[str, dict], None] | None = None):
        self.c = controller
        self.chunk = chunk_lines
        self.max_fix_iterations = max_fix_iterations
        self.verify_lines = max(verify_lines, 3)
        self.max_rescan_passes = max_rescan_passes
        self.budget = spectroscopy_budget
        self.mode = spectroscopy_mode
        self.objective = objective
        self.use_literature = use_literature
        self.step_callback = step_callback
        self.report = AgentReport()
        self._fixing: dict[str, Any] | None = None
        self.superseded_rows: set[int] = set()

    def _emit(self, phase: str, payload: dict[str, Any]) -> None:
        if self.step_callback:
            self.step_callback(phase, payload)

    # ------------------------------------------------------------- scanning
    def _start_fix(self, event: dict[str, Any]) -> None:
        kind = event["artifact_type"]
        self.report.events_handled.append({"type": kind, "row": event["row"],
                                           "confidence": event["confidence"]})
        if self.use_literature and kind not in self.report.literature_topics:
            self.c.query_troubleshooting_literature(kind)
            self.report.literature_topics.append(kind)
        update = event["suggested_remedy"]["update"]
        if update:
            self._close_fix()
            res = self.c.update_scan_params(**update, reason=f"remedy for {kind} at row {event['row']}")
            self.report.param_updates += int(bool(res["changed"]))
            log = self.c.env.line_log
            onset = min(event.get("corrupted_row_indices") or [event["row"]])
            start = next((i for i in range(len(log) - 1, -1, -1) if log[i].row == onset), len(log) - 1)
            self._fixing = {"type": kind, "iterations": 1, "lines_at_change": self.c.env.n_lines_acquired,
                            "log_start": start, "log_at_change": len(log)}
        self._emit("fix", {"event": event})

    def _verify_fix(self) -> None:
        fx = self._fixing
        if fx is None or self.c.env.n_lines_acquired - fx["lines_at_change"] < self.verify_lines:
            return
        diag = self.c.detect_scan_artifact(n_lines=self.verify_lines * 2)
        if diag["artifact_type"] == fx["type"] and fx["iterations"] < self.max_fix_iterations:
            update = diag["suggested_remedy"]["update"]
            res = self.c.update_scan_params(**update, reason=f"{fx['type']} persists (iteration "
                                                             f"{fx['iterations'] + 1})")
            self.report.param_updates += int(bool(res["changed"]))
            fx["iterations"] += 1
            fx["lines_at_change"] = self.c.env.n_lines_acquired
            fx["log_at_change"] = len(self.c.env.line_log)
            if not res["changed"]:          # safety layer allowed no further change: stop trying
                self._close_fix()
        else:
            self._close_fix()
        self._emit("verify", {"diagnosis": diag})

    def _close_fix(self) -> None:
        fx = self._fixing
        if fx is not None:
            log = self.c.env.line_log
            self.superseded_rows.update(l.row for l in log[fx["log_start"]:fx["log_at_change"]])
        self._fixing = None

    def scan_frame(self) -> None:
        while not self.c.env.frame_complete:
            out = self.c.scan_next_lines(self.chunk)
            self._emit("scan", out)
            for ev in out.get("new_artifact_events", []):
                if self._fixing is None or ev["artifact_type"] != self._fixing["type"]:
                    self._start_fix(ev)
            self._verify_fix()
        self._close_fix()

    # --------------------------------------------------------------- rescans
    def repair_rows(self) -> None:
        self.report.superseded_rows = sorted(self.superseded_rows)
        for i in range(self.max_rescan_passes):
            pending = sorted(self.c.pending_corrupted_rows | (self.superseded_rows if i == 0 else set()))
            if not pending:
                break
            self.report.rescan_passes += 1
            for lo, hi in contiguous_windows(pending):
                res = self.c.rescan_line_window(lo, hi, reason="repair corrupted rows")
                if res["ok"]:
                    self.report.rows_rescanned += hi - lo + 1
                self._emit("rescan", res)
        self.report.unresolved_rows = sorted(self.c.pending_corrupted_rows)

    # ---------------------------------------------------------- spectroscopy
    def spectroscopy(self) -> None:
        n = 0
        while n < self.budget:
            prop = self.c.propose_spectroscopy_targets(1, objective=self.objective)
            if not prop["ok"] or not prop["targets"]:
                self.report.spectroscopy_stopped_early = n < self.budget
                break
            t = prop["targets"][0]
            res = self.c.acquire_point_spectroscopy(t["x"], t["y"], mode=self.mode)
            self._emit("spectroscopy", res)
            if not res["ok"]:
                break
            n += 1
        self.report.spectroscopy_points = n

    def run(self, spectroscopy: bool = True) -> AgentReport:
        self.scan_frame()
        self.repair_rows()
        if spectroscopy:
            self.spectroscopy()
        return self.report
