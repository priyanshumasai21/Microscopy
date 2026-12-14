# Autonomous Agentic AFM

**Real-time artifact catcher, safety-gated closed-loop control and cross-correlative spectroscopy**,
built for the Machine Learning for Microscopy Hackathon 3 (Dec 15–17, 2026). See
[docs/HACKATHON.md](docs/HACKATHON.md) for event links and the submission checklist.

An agent watches an AFM scan line by line. When an artifact appears it diagnoses it,
retunes the instrument through safety-gated MCP tools, rescans only the corrupted rows,
and spends spectroscopy time on defects and domain boundaries instead of a blind grid.

![Fault-injection engine](docs/img/fault_gallery.png)

## Repository layout

```
agentic_afm/
  simulator_env.py       # [done] AFM digital twin: line streaming, fault injection, point spectroscopy
  artifact_detector.py   # [done] online row-by-row artifact detector (type, confidence, rows, severity)
  active_learner.py      # [done] feature-informed GP sampler for spectroscopy points and zoom regions
  afm_mcp_server.py      # [done] MCP server: AFMController + 14 safety-gated tools
  safety.py              # [done] tip-protection layer (clamp / reject with physics explanations)
  literature.py          # [done] curated AFM troubleshooting knowledge + Valency MCP client
  lab_notebook.py        # [done] experiment_log.md + metrics.json, written live
  agent.py               # [done] deterministic closed-loop agent driving the MCP tool layer
  benchmark.py           # [done] 3-way ablation (naive / threshold / agentic) + sidpy/NSID HDF5 export
app.py                   # [next] Streamlit judge dashboard
tests/                   # pytest suite
scripts/
  setup_dtmicroscope.sh  # fetch pycroscopy/DTMicroscope + its reference AFM dataset
  render_fault_gallery.py
  evaluate_components.py # held-out metrics for the detector and the active learner
docs/
  HACKATHON.md           # event links, target prizes, submission checklist
  MCP_SETUP.md           # connecting Claude + Valency, tool list, safety envelope
.mcp.json                # registers the AFM server in Claude Code
```

## Quick start

```bash
pip install -r requirements.txt
python -m pytest                      # full suite, ~2 min
python scripts/render_fault_gallery.py
python scripts/evaluate_components.py # held-out metrics (~2 min)
python -m agentic_afm.benchmark       # ablation: 5 scenarios x 4 methods x 3 seeds (~30 s)
```

```python
from agentic_afm import AFMSimulatorEnv

env = AFMSimulatorEnv(n_pixels=128, seed=0)
env.inject_fault("pid_ringing", magnitude=6.0, start_line=40)   # fault starts mid-frame

for line in env.stream_lines():          # one ScanLine per row: trace + retrace,
    line.trace["error"]                  # channels height / phase / amplitude / error
    if line.active_faults:
        break

env.update_params(p_gain=0.4, i_gain=0.4)            # retune the feedback loop
env.rescan_line_window(40, line.row)                  # redo only the bad rows
fz = env.acquire_point_spectroscopy(x=64, y=64, mode="force_distance")
pfm = env.acquire_point_spectroscopy(x=64, y=64, mode="piezoresponse")
print(env.elapsed_s)                                  # instrument time, for the time-saved metric
```

## Simulator (`agentic_afm/simulator_env.py`)

**Samples.** `generate_synthetic_sample` builds a terraced, two-domain ferroelectric-like
surface with soft particles and point defects, with exact ground truth for defect sites and
domain boundaries (the benchmark scores against them). `load_dtmicroscope_sample` loads a real
AFM dataset through `pycroscopy/DTMicroscope`'s `AFM_Microscope` and derives the property maps
from its phase contrast.

**Feedback physics.** Each line is acquired by a second-order Z loop, discretised exactly
per pixel. Low gains or high scan rates blur edges. Excess gain rings at the loop's
crossover frequency. Falling edges are followed only as fast as the amplitude headroom
`A_free − A_setpoint` allows, so parachuting appears naturally, and lowering the setpoint
or the scan rate mitigates it.

**Fault-injection engine.** Faults are scheduled on the acquisition clock (lines acquired),
so a transient fault is gone when the agent rescans:

| Fault | What it does | What fixes it |
|---|---|---|
| `tip_contamination` (alias `tip_jump`) | Blunt tip plus height jumps, often mid-line. Transient, 12 lines by default | Rescan once the debris is shed |
| `thermal_drift` | Lateral and Z drift accumulating per line, which also moves spectroscopy targets | `drift_correction=True`, then rescan |
| `parachuting` | Tip recovery rate drops; tails after falling edges, error saturates at `A_free − A_sp` | Lower `setpoint_ratio` and/or `scan_rate_hz` |
| `pid_ringing` | Effective loop gain rises; damped oscillation after every edge | Lower `p_gain` / `i_gain` |

**Point spectroscopy** at any (x, y): DMT force–distance curves (modulus, adhesion and
pull-off from local maps), SS-PFM hysteresis loops (local d33 and coercive voltage), or the
DTMicroscope dataset's own spectrum (`mode="dt_native"`). Every action advances
`env.elapsed_s`, so acquisition time is measured rather than estimated.

## Artifact detector (`agentic_afm/artifact_detector.py`)

Each incoming line becomes 24 physics-informed features plus a 6×128 signal stack.
Examples: error saturation for parachuting, error autocorrelation for ringing, a
median-filtered step in the row-to-row difference for tip jumps, Z-offset slope for drift,
and trace/retrace mismatch. A classifier outputs one of `none` or the four fault types plus a
severity, and an event tracker with hysteresis turns that into `artifact_type`, `confidence`,
`corrupted_row_indices` and `severity_score`.

* **Backends:** `gbm` (scikit-learn gradient boosting, default, trains in ~1 min on CPU, cached) or
  `cnn` (PyTorch 1-D CNN over the signals, fused with the features).
* **Labels from a clean twin:** every training frame is re-simulated with identical
  parameters and noise but no fault. A line counts as corrupted only if the fault measurably
  degraded it (RMSE or peak error more than 0.06 nm over its twin), so harmless "active" faults
  are not labelled.
* **Baseline:** `ThresholdDetector` (self-calibrated error-RMS / mismatch / step thresholds,
  no typing) has the same API, for the ablation.

```python
from agentic_afm.artifact_detector import pretrained_detector
det = pretrained_detector()            # trains once, caches to models/
for line in env.stream_lines():
    r = det.update(line)
    if r.line_is_corrupted:
        print(r.artifact_type, r.confidence, r.corrupted_row_indices, r.severity_score)
```

## Active learner (`agentic_afm/active_learner.py`)

A Gaussian process chooses where to spend spectroscopy time. Its kernel is a Bayesian linear
model over image features from the scan already in hand, plus a spatial RBF and a noise term.
The features are Hessian blob strength (curved step edges excluded), the pit/bump split,
phase residual and phase gradient. The target is a score extracted from each measured curve:

* `soft_sticky`: DMT fit of F(z), high adhesion and low modulus
* `low_coercive`: SS-PFM loop width
* `anomaly`: any deviation from the sample's typical response

A zero-shot prior picks the first points from the image alone. The posterior then learns what
actually matters: on the synthetic sample it learns that bumps are stiff particles, not
defects (`learner.feature_weights`). Rows flagged by the detector are excluded, and an
early-stopping rule ends the campaign when nothing unexplored is plausibly interesting.
`propose_zoom_regions()` returns non-overlapping windows for high-resolution rescans.

```python
from agentic_afm.active_learner import SpectroscopyActiveLearner, run_active_campaign
learner = SpectroscopyActiveLearner(env.image("height"), env.image("phase"),
                                    corrupted_rows=r.corrupted_row_indices)
campaign = run_active_campaign(env, learner, budget_points=30)
```

## MCP server (`agentic_afm/afm_mcp_server.py`)

`AFMController` ties the instrument, detector, safety layer, active learner, literature service and
lab notebook together. The same code path serves an LLM agent over MCP and the benchmark and
dashboard in-process. `python -m agentic_afm.afm_mcp_server` starts it over stdio (or
`--transport streamable-http`). See [docs/MCP_SETUP.md](docs/MCP_SETUP.md) to connect Claude and
Valency, and for the full tool list and safety envelope.

* **Your six tools:** `get_latest_scan_lines`, `detect_scan_artifact`, `update_scan_params`,
  `rescan_line_window`, `acquire_point_spectroscopy`, `query_troubleshooting_literature`.
* **Added:** `scan_next_lines` (the agent drives the raster), `propose_spectroscopy_targets`,
  `record_literature_reference`, status, notebook and reset tools, and a simulation-only
  `inject_fault` for demos.
* **Tip-protection layer:** soft limits clamp, hard limits reject the whole command, and every
  decision explains the physics. Example: *"50 Hz over 1.28 µm is a tip speed of 128 µm/s, more
  than 2× what the feedback bandwidth can track…"*.
* **Fixes are judged on fresh data:** `detect_scan_artifact` only uses lines acquired after the
  last parameter change. Without this, stale pre-fix lines made the agent keep cutting gains until
  the loop was too sluggish and the image blurred.
* **Autonomous lab notebook:** `experiment_log.md` (timestamped, with instrument time) and
  `metrics.json` are updated on every action. They record diagnoses, safety decisions, parameter
  changes, rescans with before/after checks, spectroscopy and references.
* **Valency:** each troubleshooting lookup returns curated physics, remedies and references plus a
  `valency_query` for the agent's Valency tools. Papers the agent uses are filed with
  `record_literature_reference`. Optionally the server queries Valency itself (`VALENCY_MCP_URL`).

## Benchmark (`agentic_afm/benchmark.py`)

`python -m agentic_afm.benchmark` images the same 128×128 sample (1.28 µm) under five scenarios
(no fault, then tip contamination, thermal drift, parachuting and PID ringing, each starting at
row 44) with four methods, over three seeds. Each method then spends up to 25 force-curve points.

| Method | What it does |
|---|---|
| Naive raster | One pass at nominal settings, no checks; spectroscopy on a 5×5 grid. |
| Threshold heuristic | A self-calibrated threshold detector. On the first alarm it halves the scan rate (through the safety layer), then rescans flagged rows once at the end. Spectroscopy on the strongest image-residual bumps. |
| **Agentic closed loop** | `ClosedLoopAgent` (`agent.py`) calls the same `AFMController` tools an LLM gets over MCP. It diagnoses with the ML detector, looks up the literature, applies a safety-gated remedy and verifies it on fresh lines. It rescans flagged rows plus every row taken with superseded settings, then does GP active-learning spectroscopy with early stopping. |
| Operator full redo (reference) | Naive raster, then an expert who *knows* the fault applies the right fix and re-acquires the whole frame. This is the conventional workflow and the baseline for *time saved*. |

All metrics use simulation ground truth. A line counts as corrupted when it is measurably worse
than the same row scanned fault-free (the clean-twin criterion the detector is trained on). *Lines
recovered* is the share of rows the fault corrupts in the naive raster that are clean in the
method's final image, whether the damage was prevented or rescanned.

Average over the four fault scenarios (3 seeds each):

| Method | Time saved vs. full redo | Lines recovered | Rows still bad | SSIM | PSNR (dB) | Defect-hit rate | Defects probed |
|---|---|---|---|---|---|---|---|
| Naive raster | 51.7% | 0% | 66.5 | 0.727 | 23.8 | 1.3% | 2.8% |
| Threshold heuristic | −24.7% | 21.1% | 68.7 | 0.736 | 27.0 | 20.3% | 42.4% |
| **Agentic closed loop** | **34.7%** | **99.8%** | **0.2** | **0.957** | **37.7** | **60.8%** | **72.2%** |
| Operator full redo | 0% | 94.0% | 6.0 | 0.954 | 36.5 | 1.3% | 2.8% |

![benchmark summary](docs/img/benchmark_summary.png)

Per scenario (full table in `outputs/benchmark/summary.md`):

* **Tip contamination, drift and ringing:** the agent matches the redo's image quality in about
  half the time (43–49% saved). It rescans 3–15 lines; the redo rescans 128.
* **Parachuting:** no time saved (−0.3%). The remedy halves the scan rate for the rest of the frame,
  which costs as much as a redo. The image is better, though: 0 bad rows vs. 8, SSIM 0.979 vs. 0.955.
* **No fault:** the agent changes nothing and rescans nothing. The threshold heuristic raises false
  alarms, slows down and takes 2.15× as long.
* **SSIM ceiling:** a clean 128-px scan only reaches SSIM ≈ 0.956 against the true topography
  (sensor noise and finite loop bandwidth). The agentic runs reach that ceiling.

Outputs in `outputs/benchmark/`:

* `results.json` / `results.csv`: every run.
* `summary.md` and `benchmark_summary.png`: the tables and the time vs. SSIM chart.
* `notebooks/<scenario>_seed<k>/`: the agent's lab notebook for each run.
* `afm_benchmark.h5`: NSID/sidpy HDF5, the pycroscopy standard. Each `Measurement_<k>` is one
  scenario and holds the ground-truth height, each method's height, error and phase images (spatial
  dimensions in nm), and its force curves (point × approach/retract × z). Each dataset carries its
  method's metrics and final scan parameters as metadata. Read one with
  `pyNSID.io.hdf_utils.read_h5py_dataset(f["Measurement_001/Channel_009/agentic_height/agentic_height"])`.

`--quick` runs one seed at 64 px.

## Component results

From `python scripts/evaluate_components.py`, on frames and samples never used for training
or tuning:

Detector test sets: 30 frames with faults at nominal settings (the demo case), and 30 frames with
scan parameters drawn from the whole safety envelope (what the instrument looks like after an
agent's remedies).

| Artifact detector | Test set | Precision | Recall | F1 | False-positive rate | Event typing | Latency (lines) |
|---|---|---|---|---|---|---|---|
| Threshold baseline | nominal | 0.70 | 0.53 | 0.60 | 0.13 | n/a | 6.1 |
| **GBM (default)** | nominal | **0.95** | **0.91** | **0.93** | **0.03** | **96%** | **1.4** |
| 1-D CNN | nominal | 0.92 | 0.93 | 0.93 | 0.05 | 96% | 1.6 |
| Threshold baseline | wide | 0.56 | 0.56 | 0.56 | 0.19 | n/a | 5.1 |
| **GBM (default)** | wide | **0.98** | **0.86** | **0.91** | **0.009** | **95%** | 2.6 |
| 1-D CNN | wide | 0.85 | 0.92 | 0.88 | 0.07 | 95% | 0.8 |

The detector trains on 400 simulated frames spanning the whole safety envelope (~1 min, cached).
Training only near nominal settings made it flag *every* clean line after a ringing fix (low gains
look unfamiliar), so this coverage matters.

| Spectroscopy targeting | Defect hit rate | Defects covered | Points |
|---|---|---|---|
| Grid (5×5) | 1.0% | 2.1% | 25 |
| Random | 1.7% | 3.1% | 30 |
| **Active GP, fixed budget** | **36.7%** | **91.7%** | 30 |
| **Active GP, early stopping** | **66.5%** | 79.2% | **14.8** |

These numbers come from the simulator, whose physics is phenomenological. Treat them as a
demonstration of the closed loop, not as instrument-calibrated performance.

## Using the DTMicroscope backend

```bash
source scripts/setup_dtmicroscope.sh       # clones DTMicroscope, downloads dset_spm1.h5
python -m pytest -k dtmicroscope           # runs the integration test
```

```python
from agentic_afm import AFMSimulatorEnv, load_dtmicroscope_sample
env = AFMSimulatorEnv(sample=load_dtmicroscope_sample("third_party/dset_spm1.h5"))
```
