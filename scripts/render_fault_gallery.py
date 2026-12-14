"""Render docs/img/fault_gallery.png: one clean scan and each injected artifact.

Usage: python scripts/render_fault_gallery.py [--pixels 128] [--out docs/img/fault_gallery.png]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentic_afm.simulator_env import AFMSimulatorEnv  # noqa: E402

CASES = [
    ("clean", None, 1.0, None),
    ("tip contamination", "tip_contamination", 1.0, 15),
    ("thermal drift", "thermal_drift", 1.5, None),
    ("parachuting", "parachuting", 8.0, None),
    ("PID ringing", "pid_ringing", 6.0, None),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pixels", type=int, default=128)
    ap.add_argument("--out", default="docs/img/fault_gallery.png")
    args = ap.parse_args()
    n = args.pixels
    start = int(0.4 * n)
    probe_row = int(0.55 * n)

    fig, ax = plt.subplots(3, len(CASES), figsize=(3.6 * len(CASES), 10))
    for i, (title, kind, mag, duration) in enumerate(CASES):
        env = AFMSimulatorEnv(n_pixels=n, seed=0)
        if kind:
            env.inject_fault(kind, magnitude=mag, start_line=start, duration_lines=duration)
        lines = list(env.stream_lines())
        ax[0, i].imshow(env.image("height"), cmap="afmhot")
        ax[0, i].set_title(f"{title}: height")
        ax[1, i].imshow(env.image("error"), cmap="RdBu_r")
        ax[1, i].set_title("amplitude error")
        line = lines[probe_row]
        ax[2, i].plot(line.trace["height"], label="trace")
        ax[2, i].plot(line.retrace["height"], label="retrace")
        ax[2, i].plot(line.ground_truth["height"], "k:", label="ground truth")
        ax[2, i].set_title(f"row {probe_row}")
        ax[2, i].set_xlabel("pixel")
        if i == 0:
            ax[2, i].set_ylabel("height (nm)")
            ax[2, i].legend(fontsize=8)
        for a in ax[:2, i]:
            a.axhline(start, color="cyan", lw=0.6, ls="--") if kind else None
            a.set_xticks([]), a.set_yticks([])
    fig.suptitle(f"Fault-injection engine (fault starts at the dashed line, row {start})")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=80)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
