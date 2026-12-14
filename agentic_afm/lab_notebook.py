"""Autonomous lab notebook: a timestamped Markdown log plus a live metrics file.

Every diagnosis, safety decision, parameter change, rescan, spectroscopy point
and literature reference is appended to ``experiment_log.md`` as it happens.
``metrics.json`` is rewritten after each entry, so a dashboard or a judge can
watch both files during a run.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


class LabNotebook:
    ICONS = {"diagnosis": "🔍", "safety": "🛡️", "param_update": "🎛️", "rescan": "🔁",
             "spectroscopy": "📈", "literature": "📚", "scan": "🧭", "fault_injection": "⚡",
             "note": "📝"}

    def __init__(self, out_dir: str | Path, title: str = "Autonomous AFM experiment",
                 meta: dict[str, Any] | None = None):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.out_dir / "experiment_log.md"
        self.metrics_path = self.out_dir / "metrics.json"
        self.entries: list[dict[str, Any]] = []
        self.references: list[dict[str, Any]] = []
        self.metrics: dict[str, Any] = {
            "started_utc": self._now(), "lines_acquired": 0, "lines_rescanned": 0,
            "rows_rescanned": [], "instrument_time_s": 0.0, "diagnoses": [],
            "param_updates": 0, "safety": {"approved": 0, "clamped": 0, "rejected": 0},
            "spectroscopy": {"points": 0, "by_mode": {}, "sim_defect_hits": 0},
            "literature_queries": 0, "references": 0, "faults_injected": [],
        }
        self._lock = threading.Lock()
        header = [f"# {title}", "", f"Started: {self.metrics['started_utc']}", ""]
        if meta:
            header += ["| Setting | Value |", "|---|---|"]
            header += [f"| {k} | {v} |" for k, v in meta.items()]
            header.append("")
        header += ["## Log", ""]
        self.log_path.write_text("\n".join(header), encoding="utf-8")
        self._write_metrics()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def _write_metrics(self) -> None:
        self.metrics_path.write_text(json.dumps(_jsonable(self.metrics), indent=2), encoding="utf-8")

    def log(self, kind: str, summary: str, details: dict[str, Any] | None = None,
            instrument_time_s: float | None = None, tool: str | None = None) -> dict[str, Any]:
        """Append one entry to the notebook and refresh metrics.json."""
        with self._lock:
            entry = {"index": len(self.entries) + 1, "utc": self._now(), "kind": kind, "tool": tool,
                     "instrument_time_s": None if instrument_time_s is None else round(instrument_time_s, 3),
                     "summary": summary, "details": _jsonable(details or {})}
            self.entries.append(entry)
            if instrument_time_s is not None:
                self.metrics["instrument_time_s"] = round(instrument_time_s, 3)
            icon = self.ICONS.get(kind, "•")
            t = f"t={instrument_time_s:.1f} s" if instrument_time_s is not None else ""
            lines = [f"### {entry['index']}. {icon} {kind.replace('_', ' ').title()} "
                     f"<sub>{entry['utc']} {t}{' · ' + tool if tool else ''}</sub>", "", summary, ""]
            if details:
                lines += ["<details><summary>details</summary>", "", "```json",
                          json.dumps(entry["details"], indent=2)[:4000], "```", "</details>", ""]
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
            self._write_metrics()
            return entry

    def update_metrics(self, **changes: Any) -> None:
        with self._lock:
            self.metrics.update(_jsonable(changes))
            self._write_metrics()

    def bump(self, path: str, by: int = 1) -> None:
        """Increment a (dotted) counter in metrics, e.g. ``safety.rejected``."""
        with self._lock:
            node = self.metrics
            *parents, leaf = path.split(".")
            for p in parents:
                node = node.setdefault(p, {})
            node[leaf] = node.get(leaf, 0) + by
            self._write_metrics()

    def add_reference(self, ref: dict[str, Any]) -> bool:
        """Register a reference once (by DOI/URL or title). Returns True if new."""
        key = (ref.get("doi") or ref.get("url") or ref.get("title") or ref.get("citation") or "").lower()
        with self._lock:
            if any((r.get("doi") or r.get("url") or r.get("title") or r.get("citation") or "").lower()
                   == key for r in self.references):
                return False
            self.references.append(_jsonable(ref))
            self.metrics["references"] = len(self.references)
            self._write_metrics()
            return True

    def finalize(self) -> None:
        """Append the reference list and a metrics summary to the Markdown log."""
        with self._lock:
            lines = ["", "## References", ""]
            if not self.references:
                lines.append("_None recorded._")
            for i, r in enumerate(self.references, 1):
                cite = r.get("citation") or f"{r.get('authors', '')} ({r.get('year', '')}). {r.get('title', '')}"
                link = r.get("doi") and f" https://doi.org/{r['doi']}" or (r.get("url") and f" {r['url']}") or ""
                lines.append(f"{i}. {cite}{link} <sub>[{r.get('source', 'agent')}]</sub>")
            lines += ["", "## Final metrics", "", "```json",
                      json.dumps(_jsonable(self.metrics), indent=2), "```", ""]
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write("\n".join(lines))
            self.metrics["finished_utc"] = self._now()
            self._write_metrics()
