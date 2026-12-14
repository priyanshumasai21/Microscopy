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
  artifact_detector.py   # [next] online row-by-row artifact detector (type, confidence, rows, severity)
  active_learner.py      # [next] GP / Bayesian sampler for zoom and spectroscopy targets
  afm_mcp_server.py      # [next] MCP tools + tip-protection safety layer + autonomous lab notebook
  benchmark.py           # [next] 3-way ablation (naive raster / threshold / agentic) + sidpy HDF5 export
app.py                   # [next] Streamlit judge dashboard
tests/                   # pytest suite
scripts/
  setup_dtmicroscope.sh  # fetch pycroscopy/DTMicroscope + its reference AFM dataset
  render_fault_gallery.py
docs/
```

## Quick start

```bash
pip install -r requirements.txt
python -m pytest                      # 38 tests, under 2 s
python scripts/render_fault_gallery.py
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

## Using the DTMicroscope backend

```bash
source scripts/setup_dtmicroscope.sh       # clones DTMicroscope, downloads dset_spm1.h5
python -m pytest -k dtmicroscope           # runs the integration test
```

```python
from agentic_afm import AFMSimulatorEnv, load_dtmicroscope_sample
env = AFMSimulatorEnv(sample=load_dtmicroscope_sample("third_party/dset_spm1.h5"))
```
