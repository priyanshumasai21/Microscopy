"""Benchmark harness and closed-loop agent."""

from __future__ import annotations

import json

import h5py
import numpy as np
import pytest

from agentic_afm import benchmark as B
from agentic_afm.afm_mcp_server import AFMController
from agentic_afm.agent import ClosedLoopAgent, contiguous_windows
from agentic_afm.literature import LiteratureService
from agentic_afm.simulator_env import AFMSimulatorEnv, generate_synthetic_sample


def test_contiguous_windows():
    assert contiguous_windows([]) == []
    assert contiguous_windows([6, 1, 2, 3]) == [(1, 3), (6, 6)]
    assert contiguous_windows([1, 3]) == [(1, 3)]            # a 1-row gap is merged
    assert contiguous_windows(list(range(40)), max_len=32) == [(0, 31), (32, 39)]


def test_drift_correction_keeps_registration_bounded():
    sample = generate_synthetic_sample(n_pixels=48, seed=3)
    env = AFMSimulatorEnv(sample=sample, seed=0)
    env.inject_fault("thermal_drift", magnitude=2.0, start_line=0)
    env.update_params(drift_correction=True)
    list(env.stream_lines())
    assert np.all(np.abs(env._drift_offset) < 0.1)


@pytest.mark.parametrize("fault", ["thermal_drift", "tip_contamination"])
def test_agent_repairs_frame(shared_detector, tmp_path, fault):
    sample = generate_synthetic_sample(n_pixels=64, seed=1000)
    ref = B.clean_reference(sample, 0)
    env = B.make_env(sample, 0, fault, start_line=22)
    shared_detector.reset()
    ctrl = AFMController(env=env, detector=shared_detector, out_dir=tmp_path,
                         literature=LiteratureService(None))
    rep = ClosedLoopAgent(ctrl, spectroscopy_budget=10).run()
    assert rep.events_handled and rep.events_handled[0]["type"] == fault
    assert rep.rows_rescanned > 0
    assert len(B.corrupted_rows(B.latest_lines(env), ref)) <= 3
    assert 0 < rep.spectroscopy_points <= 10
    if fault == "thermal_drift":
        assert env.params.drift_correction


@pytest.fixture(scope="module")
def bench(shared_detector, tmp_path_factory):
    out = tmp_path_factory.mktemp("bench")
    results = B.run_benchmark(seeds=1, n_pixels=64, budget=12, out_dir=out, detector=shared_detector,
                              scenarios=["none", "thermal_drift", "tip_contamination"], verbose=False)
    return out, results


def test_benchmark_runs_every_method(bench):
    _, results = bench
    assert {(r.scenario, r.method) for r in results} == {
        (s, m) for s in ("none", "thermal_drift", "tip_contamination") for m in B.METHODS}
    for r in results:
        assert 0 < r.time_s and -1 <= r.ssim <= 1 and r.psnr_db > 0
        assert r.spectroscopy_points <= 12


def test_benchmark_metrics_order_methods(bench):
    _, results = bench
    get = {(r.scenario, r.method): r for r in results}
    for fault in ("thermal_drift", "tip_contamination"):
        naive, agent, redo = (get[(fault, m)] for m in ("naive", "agentic", "operator_redo"))
        assert naive.corrupted_lines_recovered_pct == 0.0
        assert agent.corrupted_lines_recovered_pct >= 80
        assert agent.ssim > naive.ssim + 0.1
        assert agent.time_saved_pct > 0 and redo.time_saved_pct == 0
        assert agent.defect_hit_rate_pct > naive.defect_hit_rate_pct
    # No fault: nothing to recover, and the agent must not waste time rescanning.
    assert get[("none", "agentic")].corrupted_lines_recovered_pct is None
    assert get[("none", "agentic")].lines_rescanned == 0


def test_summary_and_exports(bench):
    out, results = bench
    summary = B.summarize(results)
    assert len(summary) == 12 and all(r["n"] == 1 for r in summary)
    over = {r["method"]: r for r in B.overall(summary)}
    assert over["agentic"]["corrupted_lines_recovered_pct"] > over["threshold"]["corrupted_lines_recovered_pct"]

    B.write_markdown(summary, B.overall(summary), out / "summary.md")
    assert "| agentic |" in (out / "summary.md").read_text()
    assert B.plot_summary(summary, out / "plot.png").stat().st_size > 10_000

    h5 = B.export_hdf5(results, out / "bench.h5", pixel_nm=10.0)
    with h5py.File(h5, "r") as f:
        runs = json.loads(f.attrs["metrics_json"])
        assert len(runs) == len(results)
        g = f["Measurement_001"]
        assert g.attrs["scenario"] == "thermal_drift"
        names = {name for ch in g.values() for name in ch.keys()}
        assert {"ground_truth_height", "agentic_height", "naive_error", "agentic_force_curves"} <= names

    from pyNSID.io.hdf_utils import read_h5py_dataset

    with h5py.File(h5, "r") as f:
        ch = next(ch for ch in f["Measurement_001"].values() if "agentic_height" in ch)
        ds = read_h5py_dataset(ch["agentic_height"]["agentic_height"])
        assert ds.shape == (64, 64)
        assert ds.metadata["method"] == "agentic"
        assert ds.dim_0.units == "nm"


def test_blob_heuristic_points_are_distinct():
    sample = generate_synthetic_sample(n_pixels=64, seed=2)
    pts = B.blob_heuristic_points(sample.height_nm, 15)
    assert len(pts) == 15 and len(set(pts)) == 15
