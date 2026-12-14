"""Ablation benchmark: naive raster vs. threshold heuristic vs. agentic closed loop.

For every scenario (no fault plus the four injected artifacts) and every seed, each
method images the same sample and then spends a spectroscopy budget:

* ``naive``: uniform raster at nominal settings, no detection; spectroscopy on a grid.
* ``threshold``: self-calibrated threshold detector. On the first alarm it halves the scan
  rate (through the safety layer); at the end it rescans the flagged rows once. Spectroscopy
  on the strongest image-residual blobs.
* ``agentic``: ``ClosedLoopAgent`` driving ``AFMController`` (ML detector, literature lookup,
  safety-gated remedies verified on fresh lines, targeted rescans, GP active learning with
  early stopping).
* ``operator_redo`` (reference): naive raster, then an operator who knows the fault applies
  the right fix and re-acquires the *whole* frame. This is the conventional workflow and the
  denominator of "time saved".

Metrics, all from simulation ground truth:

* ``time_s``: total instrument time (lines, rescans, spectroscopy); ``time_saved_pct`` vs.
  ``operator_redo`` on the same scenario and seed.
* ``corrupted_lines_recovered_pct``: of the rows the fault corrupts in an uncorrected raster
  (the naive run of the same scenario and seed), the share that is clean in the method's final
  image, whether the method prevented the damage or rescanned it. A line is corrupted when it is
  measurably worse than the same row scanned fault-free (the clean-twin criterion used to train
  the detector). ``rescan_success_pct`` is the narrower figure: rows corrupted in the method's
  own first pass that its final image has clean.
* ``ssim`` / ``psnr_db``: final height image vs. the true topography.
* ``defect_hit_rate_pct`` / ``defect_coverage_pct``: spectroscopy points within 2 px of a defect,
  and distinct defects probed.

Usage::

    python -m agentic_afm.benchmark                 # 3 seeds, 128 px (~3 min)
    python -m agentic_afm.benchmark --quick         # 1 seed, 64 px smoke run
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from agentic_afm.active_learner import defect_coverage, grid_points
from agentic_afm.afm_mcp_server import AFMController
from agentic_afm.agent import ClosedLoopAgent, contiguous_windows
from agentic_afm.artifact_detector import (
    ArtifactDetector,
    ThresholdDetector,
    line_corruption_nm,
    pretrained_detector,
)
from agentic_afm.lab_notebook import LabNotebook
from agentic_afm.literature import LiteratureService
from agentic_afm.safety import TipProtectionLayer
from agentic_afm.simulator_env import AFMSimulatorEnv, FaultType, SampleSurface, ScanLine, ScanParams

SCENARIOS: dict[str, dict[str, Any] | None] = {
    "none": None,
    FaultType.TIP_CONTAMINATION.value: {"magnitude": 1.2, "duration_lines": 15},
    FaultType.THERMAL_DRIFT.value: {"magnitude": 2.0, "duration_lines": None},
    FaultType.PARACHUTING.value: {"magnitude": 8.0, "duration_lines": None},
    FaultType.PID_RINGING.value: {"magnitude": 6.0, "duration_lines": None},
}
METHODS = ("naive", "threshold", "agentic", "operator_redo")
CORRUPTION_THRESHOLD_NM = 0.06


@dataclass
class RunResult:
    method: str
    scenario: str
    seed: int
    time_s: float
    scan_time_s: float
    spectroscopy_time_s: float
    lines_acquired: int
    lines_rescanned: int
    initially_corrupted_rows: int
    final_corrupted_rows: int
    corrupted_lines_recovered_pct: float | None
    rescan_success_pct: float | None
    ssim: float
    psnr_db: float
    spectroscopy_points: int
    defect_hit_rate_pct: float
    defect_coverage_pct: float
    final_params: dict[str, Any]
    time_saved_pct: float | None = None
    notes: str = ""
    # Kept for export, excluded from tables.
    final_corrupted_set: list[int] = field(default_factory=list, repr=False)
    images: dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    spectra: list[dict[str, Any]] = field(default_factory=list, repr=False)

    def row(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("images")
        d.pop("final_corrupted_set")
        d.pop("spectra")
        return d


# --------------------------------------------------------------------------- #
# Scenario set-up and scoring
# --------------------------------------------------------------------------- #
def make_env(sample: SampleSurface, seed: int, scenario: str, start_line: int) -> AFMSimulatorEnv:
    env = AFMSimulatorEnv(sample=sample, seed=seed)
    spec = SCENARIOS[scenario]
    if spec is not None:
        env.inject_fault(scenario, magnitude=spec["magnitude"], start_line=start_line,
                         duration_lines=spec["duration_lines"])
    return env


def clean_reference(sample: SampleSurface, seed: int) -> list[ScanLine]:
    """Fault-free scan at nominal settings: the per-row 'what clean looks like'."""
    return list(AFMSimulatorEnv(sample=sample, seed=seed).stream_lines())


def latest_lines(env: AFMSimulatorEnv) -> dict[int, ScanLine]:
    out: dict[int, ScanLine] = {}
    for line in env.line_log:
        out[line.row] = line
    return out


def first_pass_lines(env: AFMSimulatorEnv) -> dict[int, ScanLine]:
    out: dict[int, ScanLine] = {}
    for line in env.line_log:
        out.setdefault(line.row, line)
    return out


def corrupted_rows(lines: dict[int, ScanLine], ref: list[ScanLine]) -> set[int]:
    return {r for r, line in lines.items()
            if line_corruption_nm(line, ref[r]) > CORRUPTION_THRESHOLD_NM}


def image_quality(env: AFMSimulatorEnv) -> tuple[float, float]:
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    gt = env.ground_truth("height")
    img = env.image("height")
    img = np.where(np.isfinite(img), img, np.nanmean(img))
    rng = float(gt.max() - gt.min())
    return (float(structural_similarity(gt, img, data_range=rng)),
            float(peak_signal_noise_ratio(gt, img, data_range=rng)))


def score(method: str, scenario: str, seed: int, env: AFMSimulatorEnv, ref: list[ScanLine],
          notes: str = "") -> RunResult:
    spectro_time = sum(r.duration_s + env.MOVE_TIME_S for r in env.spectroscopy_log)
    initial = corrupted_rows(first_pass_lines(env), ref)
    final = corrupted_rows(latest_lines(env), ref)
    recovered = (100.0 * len(initial - final) / len(initial)) if initial else None
    ssim, psnr = image_quality(env)
    pts = [(int(round(r.x)), int(round(r.y))) for r in env.spectroscopy_log]
    hits = [bool(r.metadata.get("is_defect")) for r in env.spectroscopy_log]
    images = {"height": env.image("height"), "error": env.image("error"),
              "phase": env.image("phase")}
    spectra = [{"x": r.x, "y": r.y, "mode": r.mode, "z": r.independent, "forward": r.forward,
                "backward": r.backward, "is_defect": bool(r.metadata.get("is_defect"))}
               for r in env.spectroscopy_log]
    return RunResult(
        method=method, scenario=scenario, seed=seed, time_s=round(env.elapsed_s, 2),
        scan_time_s=round(env.elapsed_s - spectro_time, 2), spectroscopy_time_s=round(spectro_time, 2),
        lines_acquired=env.n_lines_acquired, lines_rescanned=env.n_lines_acquired - env.n_rows,
        initially_corrupted_rows=len(initial), final_corrupted_rows=len(final),
        corrupted_lines_recovered_pct=None, rescan_success_pct=None if recovered is None else round(recovered, 1),
        final_corrupted_set=sorted(final),
        ssim=round(ssim, 4), psnr_db=round(psnr, 2), spectroscopy_points=len(pts),
        defect_hit_rate_pct=round(100.0 * float(np.mean(hits)), 1) if hits else 0.0,
        defect_coverage_pct=round(100.0 * defect_coverage(pts, env.sample.defect_sites), 1),
        final_params=env.params.__dict__.copy(), notes=notes, images=images, spectra=spectra)


# --------------------------------------------------------------------------- #
# Methods
# --------------------------------------------------------------------------- #
def run_naive(env: AFMSimulatorEnv, budget: int) -> str:
    list(env.stream_lines())
    for x, y in grid_points(env.shape, budget):
        env.acquire_point_spectroscopy(x, y)
    return "single raster, grid spectroscopy"


def blob_heuristic_points(height: np.ndarray, n: int, spacing: int = 3) -> list[tuple[int, int]]:
    """Strongest |height - smoothed height| local maxima: a simple 'look at the bumps' heuristic."""
    h = np.where(np.isfinite(height), height, np.nanmedian(height))
    h = h - np.median(h, axis=1, keepdims=True)
    resid = np.abs(h - ndimage.gaussian_filter(h, 3.0))
    peaks = resid == ndimage.maximum_filter(resid, size=2 * spacing + 1)
    rr, cc = np.nonzero(peaks)
    order = np.argsort(resid[rr, cc])[::-1][:n]
    return [(int(cc[i]), int(rr[i])) for i in order]


def run_threshold(env: AFMSimulatorEnv, budget: int, safety: TipProtectionLayer) -> str:
    det = ThresholdDetector()
    flagged: set[int] = set()
    slowed = False
    for line in env.stream_lines():
        res = det.update(line)
        if res.line_is_corrupted:
            flagged.update(res.corrupted_row_indices)
            if not slowed:            # generic operator reflex: slow down when the image looks bad
                decision = safety.check_scan_params(env.params, {"scan_rate_hz": env.params.scan_rate_hz / 2})
                if decision.approved and decision.applied:
                    env.update_params(**decision.applied)
                slowed = True
    for lo, hi in contiguous_windows(sorted(flagged)):
        env.rescan_line_window(lo, hi)
    for x, y in blob_heuristic_points(env.image("height"), budget):
        env.acquire_point_spectroscopy(x, y)
    return f"{len(flagged)} rows flagged; slowed={slowed}"


def oracle_fix(scenario: str) -> dict[str, Any]:
    """What an expert operator who knows the fault would set for the redo."""
    if scenario == FaultType.PID_RINGING.value:
        g = 1.0 / np.sqrt(SCENARIOS[scenario]["magnitude"])
        return {"p_gain": float(g), "i_gain": float(g)}
    if scenario == FaultType.PARACHUTING.value:
        return {"setpoint_ratio": 0.5, "scan_rate_hz": 0.5}
    if scenario == FaultType.THERMAL_DRIFT.value:
        return {"drift_correction": True}
    return {}


def run_operator_redo(env: AFMSimulatorEnv, budget: int, scenario: str) -> str:
    list(env.stream_lines())
    if scenario != "none":
        fix = oracle_fix(scenario)
        if fix:
            env.update_params(**fix)
        env.rescan_line_window(0, env.n_rows - 1)
    for x, y in grid_points(env.shape, budget):
        env.acquire_point_spectroscopy(x, y)
    return "full-frame re-acquisition with the correct fix" if scenario != "none" else "no redo needed"


def run_agentic(env: AFMSimulatorEnv, budget: int, detector: ArtifactDetector, notebook_dir: Path) -> str:
    detector.reset()
    ctrl = AFMController(env=env, detector=detector, out_dir=notebook_dir,
                         literature=LiteratureService(None))
    agent = ClosedLoopAgent(ctrl, spectroscopy_budget=budget)
    rep = agent.run()
    ctrl.finalize()
    return (f"events={[e['type'] for e in rep.events_handled]}, param_updates={rep.param_updates}, "
            f"unresolved={len(rep.unresolved_rows)}, spectro_early_stop={rep.spectroscopy_stopped_early}")


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def run_benchmark(seeds: int = 3, n_pixels: int = 128, budget: int = 25,
                  out_dir: str | Path = "outputs/benchmark", detector: ArtifactDetector | None = None,
                  scenarios: list[str] | None = None, verbose: bool = True) -> list[RunResult]:
    from agentic_afm.simulator_env import generate_synthetic_sample

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    detector = detector or pretrained_detector()
    scenarios = scenarios or list(SCENARIOS)
    results: list[RunResult] = []
    for seed in range(seeds):
        sample = generate_synthetic_sample(n_pixels=n_pixels, seed=1000 + seed)
        safety = TipProtectionLayer(scan_size_nm=n_pixels * sample.pixel_size_nm)
        ref = clean_reference(sample, seed)
        start = int(0.35 * n_pixels)
        for scenario in scenarios:
            per: dict[str, RunResult] = {}
            for method in METHODS:
                t0 = time.time()
                env = make_env(sample, seed, scenario, start)
                if method == "naive":
                    notes = run_naive(env, budget)
                elif method == "threshold":
                    notes = run_threshold(env, budget, safety)
                elif method == "operator_redo":
                    notes = run_operator_redo(env, budget, scenario)
                else:
                    notes = run_agentic(env, budget, detector, out / "notebooks" / f"{scenario}_seed{seed}")
                per[method] = score(method, scenario, seed, env, ref, notes)
                if verbose:
                    r = per[method]
                    print(f"seed {seed} {scenario:17s} {method:13s} t={r.time_s:7.1f}s "
                          f"recovered={r.corrupted_lines_recovered_pct!s:>5} ssim={r.ssim:.3f} "
                          f"hit={r.defect_hit_rate_pct:5.1f}% ({time.time() - t0:.1f}s wall)", flush=True)
            ref_time = per["operator_redo"].time_s
            damage = set(per["naive"].final_corrupted_set)
            for r in per.values():
                r.time_saved_pct = round(100.0 * (1.0 - r.time_s / ref_time), 1)
                if damage:
                    left = damage & set(r.final_corrupted_set)
                    r.corrupted_lines_recovered_pct = round(100.0 * (1 - len(left) / len(damage)), 1)
            results.extend(per.values())
    return results


def summarize(results: list[RunResult]) -> list[dict[str, Any]]:
    """Mean and std over seeds for each (scenario, method)."""
    keys = ("time_s", "time_saved_pct", "corrupted_lines_recovered_pct", "rescan_success_pct",
            "final_corrupted_rows", "ssim", "psnr_db",
            "defect_hit_rate_pct", "defect_coverage_pct", "spectroscopy_points", "lines_rescanned")
    rows = []
    groups: dict[tuple[str, str], list[RunResult]] = {}
    for r in results:
        groups.setdefault((r.scenario, r.method), []).append(r)
    for (scenario, method), rs in groups.items():
        row: dict[str, Any] = {"scenario": scenario, "method": method, "n": len(rs)}
        for k in keys:
            vals = [getattr(r, k) for r in rs if getattr(r, k) is not None]
            nd = 4 if k == "ssim" else 2
            row[k] = round(float(np.mean(vals)), nd) if vals else None
            row[k + "_std"] = round(float(np.std(vals)), nd) if len(vals) > 1 else None
        rows.append(row)
    return rows


def overall(summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Average over the four fault scenarios (excludes 'none')."""
    out = []
    for method in METHODS:
        rows = [r for r in summary if r["method"] == method and r["scenario"] != "none"]
        if not rows:
            continue
        agg = {"method": method}
        for k in ("time_saved_pct", "corrupted_lines_recovered_pct", "final_corrupted_rows", "ssim",
                  "psnr_db", "defect_hit_rate_pct", "defect_coverage_pct"):
            vals = [r[k] for r in rows if r[k] is not None]
            agg[k] = round(float(np.mean(vals)), 4 if k == "ssim" else 2) if vals else None
        out.append(agg)
    return out


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
def _sidpy_image(arr: np.ndarray, title: str, units: str, quantity: str, pixel_nm: float,
                 metadata: dict[str, Any]):
    import sidpy

    ds = sidpy.Dataset.from_array(np.nan_to_num(arr), title=title, units=units, quantity=quantity)
    ds.data_type = "IMAGE"
    ds.modality = "AFM (digital twin)"
    ds.source = "agentic_afm.benchmark"
    n_r, n_c = arr.shape
    ds.set_dimension(0, sidpy.Dimension(np.arange(n_r) * pixel_nm, "y", units="nm", quantity="y",
                                        dimension_type="spatial"))
    ds.set_dimension(1, sidpy.Dimension(np.arange(n_c) * pixel_nm, "x", units="nm", quantity="x",
                                        dimension_type="spatial"))
    ds.metadata = json.loads(json.dumps(metadata, default=str))
    return ds


def _sidpy_spectra(spectra: list[dict[str, Any]], title: str, metadata: dict[str, Any]):
    import sidpy

    z = spectra[0]["z"]
    curves = np.stack([np.stack([s["forward"], s["backward"]]) for s in spectra])  # (point, branch, z)
    ds = sidpy.Dataset.from_array(curves, title=title, units="nN", quantity="Force")
    ds.data_type = "SPECTRAL_IMAGE"
    ds.modality = "AFM force spectroscopy (digital twin)"
    ds.set_dimension(0, sidpy.Dimension(np.arange(len(spectra)), "point", units="index",
                                        quantity="point", dimension_type="spatial"))
    ds.set_dimension(1, sidpy.Dimension(np.arange(2), "branch", units="index", quantity="approach(0)/retract(1)",
                                        dimension_type="spatial"))
    ds.set_dimension(2, sidpy.Dimension(z, "z", units="nm", quantity="z", dimension_type="spectral"))
    ds.metadata = json.loads(json.dumps({**metadata,
                                         "points_xy_px": [[s["x"], s["y"]] for s in spectra],
                                         "sim_is_defect": [s["is_defect"] for s in spectra]}))
    return ds


def export_hdf5(results: list[RunResult], path: str | Path, pixel_nm: float = 10.0,
                seed: int = 0) -> Path:
    """Write images and spectra of one seed as sidpy/NSID datasets (pycroscopy standard).

    Layout: ``Measurement_<k>`` per scenario; ``Channel_<j>`` per (method, channel), plus the
    ground-truth topography and one spectroscopy dataset per method. Each dataset's metadata
    carries the run's metrics and final scan parameters; the root holds the full metrics table.
    """
    import h5py
    from pyNSID.io.hdf_io import write_nsid_dataset

    from agentic_afm.simulator_env import generate_synthetic_sample

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    runs = [r for r in results if r.seed == seed]
    scenarios = list(dict.fromkeys(r.scenario for r in runs))
    with h5py.File(path, "w") as f:
        f.attrs["description"] = "Agentic AFM ablation benchmark (digital twin)"
        f.attrs["metrics_json"] = json.dumps([r.row() for r in results])
        f.attrs["scenarios"] = json.dumps(scenarios)
        for k, scenario in enumerate(scenarios):
            mg = f.create_group(f"Measurement_{k:03d}")
            mg.attrs["scenario"] = scenario
            mg.attrs["seed"] = seed
            n_pixels = runs[0].images["height"].shape[0]
            gt = generate_synthetic_sample(n_pixels=n_pixels, seed=1000 + seed).height_nm
            ch = 0
            g = mg.create_group(f"Channel_{ch:03d}")
            write_nsid_dataset(_sidpy_image(gt, "ground_truth_height", "nm", "Height", pixel_nm,
                                            {"scenario": scenario, "role": "ground truth"}),
                               g, main_data_name="ground_truth_height")
            for r in (x for x in runs if x.scenario == scenario):
                meta = {"method": r.method, "scenario": scenario, **r.row()}
                for name, arr in r.images.items():
                    ch += 1
                    units = "deg" if name == "phase" else "nm"
                    g = mg.create_group(f"Channel_{ch:03d}")
                    write_nsid_dataset(_sidpy_image(arr, f"{r.method}_{name}", units, name.title(),
                                                    pixel_nm, meta), g, main_data_name=f"{r.method}_{name}")
                if r.spectra:
                    ch += 1
                    g = mg.create_group(f"Channel_{ch:03d}")
                    write_nsid_dataset(_sidpy_spectra(r.spectra, f"{r.method}_force_curves", meta), g,
                                       main_data_name=f"{r.method}_force_curves")
    return path


def plot_summary(summary: list[dict[str, Any]], path: str | Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"naive": "#9aa0a6", "threshold": "#f29900", "agentic": "#1a73e8", "operator_redo": "#188038"}
    labels = {"naive": "Naive raster", "threshold": "Threshold heuristic", "agentic": "Agentic closed loop",
              "operator_redo": "Operator full redo (reference)"}
    faults = [s for s in dict.fromkeys(r["scenario"] for r in summary) if s != "none"]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    for method in METHODS:
        rows = [r for r in summary if r["method"] == method and r["scenario"] in faults]
        ax[0].scatter([r["time_saved_pct"] for r in rows], [r["ssim"] for r in rows], s=70,
                      color=colors[method], label=labels[method], edgecolor="white", linewidth=0.8)
    ax[0].set_xlabel("time saved vs. full redo (%)")
    ax[0].set_ylabel("SSIM vs. ground truth")
    ax[0].set_title("Time vs. image quality (each point: one fault scenario)")
    ax[0].axvline(0, color="#ccc", lw=0.8)
    ax[0].legend(fontsize=8, loc="center", bbox_to_anchor=(0.42, 0.45))

    x = np.arange(len(faults))
    w = 0.2
    for i, method in enumerate(METHODS):
        rows = {r["scenario"]: r for r in summary if r["method"] == method}
        ax[1].bar(x + (i - 1.5) * w, [rows[f]["corrupted_lines_recovered_pct"] or 0 for f in faults], w,
                  color=colors[method], label=labels[method])
        ax[2].bar(x + (i - 1.5) * w, [rows[f]["defect_hit_rate_pct"] for f in faults], w,
                  color=colors[method], label=labels[method])
    for a, title in ((ax[1], "Corrupted lines recovered (%)"), (ax[2], "Spectroscopy defect-hit rate (%)")):
        a.set_xticks(x, [f.replace("_", "\n") for f in faults], fontsize=8)
        a.set_title(title)
        a.set_ylim(0, 105)
        a.spines[["top", "right"]].set_visible(False)
    ax[0].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def write_markdown(summary: list[dict[str, Any]], overall_rows: list[dict[str, Any]], path: Path) -> None:
    def pct(v, std=None):
        if v is None:
            return "n/a"
        return f"{v:.1f}" + (f" ± {std:.1f}" if std is not None else "")

    def num(v, nd):
        return "n/a" if v is None else f"{v:.{nd}f}"

    lines = ["# Benchmark summary", "",
             "Mean over seeds (± std where there is more than one). *Time saved* is relative to the "
             "operator full-redo reference on the same scenario and seed (negative = slower). *Lines "
             "recovered* = share of the rows a fault corrupts in an uncorrected raster that are clean "
             "in the method's final image. *Bad rows* = rows still corrupted at the end.", "",
             "## Average over the four fault scenarios", "",
             "| Method | Time saved % | Lines recovered % | Bad rows | SSIM | PSNR (dB) | Defect hit % | Defects covered % |",
             "|---|---|---|---|---|---|---|---|"]
    for r in overall_rows:
        lines.append(f"| {r['method']} | {pct(r['time_saved_pct'])} | {pct(r['corrupted_lines_recovered_pct'])} | "
                     f"{num(r['final_corrupted_rows'], 1)} | {num(r['ssim'], 3)} | {num(r['psnr_db'], 1)} | "
                     f"{pct(r['defect_hit_rate_pct'])} | {pct(r['defect_coverage_pct'])} |")
    lines += ["", "## Per scenario", "",
              "| Scenario | Method | Time (s) | Time saved % | Lines recovered % | Bad rows | Rescan success % | "
              "SSIM | PSNR (dB) | Defect hit % | Lines rescanned |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in summary:
        lines.append(f"| {r['scenario']} | {r['method']} | {num(r['time_s'], 1)} | "
                     f"{pct(r['time_saved_pct'], r['time_saved_pct_std'])} | "
                     f"{pct(r['corrupted_lines_recovered_pct'], r['corrupted_lines_recovered_pct_std'])} | "
                     f"{num(r['final_corrupted_rows'], 1)} | {pct(r['rescan_success_pct'])} | "
                     f"{num(r['ssim'], 3)} | {num(r['psnr_db'], 1)} | "
                     f"{pct(r['defect_hit_rate_pct'], r['defect_hit_rate_pct_std'])} | "
                     f"{num(r['lines_rescanned'], 1)} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Agentic AFM ablation benchmark")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--pixels", type=int, default=128)
    ap.add_argument("--budget", type=int, default=25, help="spectroscopy points per method")
    ap.add_argument("--out", default="outputs/benchmark")
    ap.add_argument("--quick", action="store_true", help="1 seed, 64 px")
    args = ap.parse_args(argv)
    if args.quick:
        args.seeds, args.pixels = 1, 64

    t0 = time.time()
    results = run_benchmark(seeds=args.seeds, n_pixels=args.pixels, budget=args.budget, out_dir=args.out)
    out = Path(args.out)
    summary = summarize(results)
    over = overall(summary)
    (out / "results.json").write_text(json.dumps({"runs": [r.row() for r in results], "summary": summary,
                                                  "overall": over}, indent=2))
    import csv

    with (out / "results.csv").open("w", newline="") as fh:
        rows = [r.row() for r in results]
        w = csv.DictWriter(fh, fieldnames=[k for k in rows[0] if k != "final_params"] + ["final_params"])
        w.writeheader()
        for row in rows:
            w.writerow({**row, "final_params": json.dumps(row["final_params"])})
    write_markdown(summary, over, out / "summary.md")
    plot_summary(summary, out / "benchmark_summary.png")
    h5 = export_hdf5(results, out / "afm_benchmark.h5")
    print("\n" + (out / "summary.md").read_text())
    print(f"wrote {out}/results.json, results.csv, summary.md, benchmark_summary.png, {h5.name} "
          f"and lab notebooks in {out}/notebooks ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
