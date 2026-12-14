"""Reproducible held-out evaluation of the artifact detector and the active learner.

Usage: python scripts/evaluate_components.py [--quick] [--out outputs/component_eval.json]

Detector: trained on simulator frames with seeds 0..N-1, tested on seeds 5000+
(never seen in training), against the threshold baseline.
Active learner: spectroscopy campaigns on fresh samples versus grid and random
sampling with the same point budget, plus the early-stopping variant.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentic_afm.active_learner import (  # noqa: E402
    SpectroscopyActiveLearner,
    defect_coverage,
    grid_points,
    hit_rate,
    random_points,
    run_active_campaign,
)
from agentic_afm.artifact_detector import (  # noqa: E402
    CLASSES,
    ThresholdDetector,
    evaluate_detector,
    frames_to_arrays,
    simulate_labeled_frame,
    train_detector,
)
from agentic_afm.simulator_env import AFMSimulatorEnv  # noqa: E402


def eval_detectors(n_train: int, n_test: int, backends: list[str]) -> dict:
    """Two held-out test sets: faults at nominal settings (the demo case) and faults with
    scan parameters drawn from the whole safety envelope (what an agent reaches after remedies)."""
    sets = {"nominal": [simulate_labeled_frame(5000 + i, randomize_params=False) for i in range(n_test)],
            "wide": [simulate_labeled_frame(8000 + i) for i in range(n_test)]}
    dets: dict[str, object] = {"threshold_baseline": ThresholdDetector()}
    train_time = {}
    for backend in backends:
        t = time.time()
        dets[backend] = train_detector(n_frames=n_train, backend=backend)
        train_time[backend] = round(time.time() - t, 1)
    out: dict[str, dict] = {}
    for set_name, frames in sets.items():
        x, s, y, _ = frames_to_arrays(frames)
        for name, det in dets.items():
            m = evaluate_detector(det, frames)
            if name in train_time:
                m["train_time_s"] = train_time[name]
                pred = det.predict(x, s)[0].argmax(1)
                m["per_class_recall"] = {c: float(np.mean(pred[y == k] == k))
                                         for k, c in enumerate(CLASSES) if np.any(y == k)}
            out[f"{name}@{set_name}"] = m
    return out


def eval_learner(n_samples: int, budget: int, n_pixels: int = 128) -> dict:
    rows: dict[str, list[tuple[float, float, int]]] = {k: [] for k in
                                                       ("active", "active_early_stop", "grid", "random")}
    for seed in range(100, 100 + n_samples):
        env = AFMSimulatorEnv(n_pixels=n_pixels, seed=seed)
        list(env.stream_lines())
        s = env.sample
        dmask = ndimage.binary_dilation(s.defect_mask, iterations=2)
        h, p = env.image("height"), env.image("phase")

        camp = run_active_campaign(env, SpectroscopyActiveLearner(h, p, stop_threshold=None), budget)
        early = run_active_campaign(env, SpectroscopyActiveLearner(h, p), budget * 2)
        for name, pts in (("active", camp.points), ("active_early_stop", early.points),
                          ("grid", grid_points(s.shape, budget)),
                          ("random", random_points(s.shape, budget, seed))):
            rows[name].append((hit_rate(pts, dmask), defect_coverage(pts, s.defect_sites), len(pts)))
    return {k: {"defect_hit_rate": float(np.mean([r[0] for r in v])),
                "defect_coverage": float(np.mean([r[1] for r in v])),
                "mean_points": float(np.mean([r[2] for r in v]))} for k, v in rows.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smaller run for a smoke test")
    ap.add_argument("--out", default="outputs/component_eval.json")
    args = ap.parse_args()
    n_train, n_test, n_samples = (30, 10, 3) if args.quick else (400, 30, 8)
    try:
        import torch  # noqa: F401
        backends = ["gbm", "cnn"]
    except ImportError:
        backends = ["gbm"]

    results = {"detector": eval_detectors(n_train, n_test, backends),
               "active_learner": eval_learner(n_samples, budget=30)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))

    print("Artifact detector (held-out frames)")
    print(f"{'model@test set':<28}{'precision':>10}{'recall':>8}{'F1':>7}{'FPR':>7}{'typing':>8}{'latency':>9}")
    for name, m in results["detector"].items():
        print(f"{name:<28}{m['precision']:>10.3f}{m['recall']:>8.3f}{m['f1']:>7.3f}"
              f"{m['false_positive_rate']:>7.3f}{m['event_type_accuracy']:>8.2f}"
              f"{m['mean_latency_lines']:>9.2f}")
    print("\nSpectroscopy targeting (budget 30 points; early-stop variant up to 60)")
    print(f"{'strategy':<20}{'hit rate':>10}{'coverage':>10}{'points':>8}")
    for name, m in results["active_learner"].items():
        print(f"{name:<20}{m['defect_hit_rate']:>10.3f}{m['defect_coverage']:>10.3f}"
              f"{m['mean_points']:>8.1f}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
