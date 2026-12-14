"""Unit tests for the AFM digital-twin environment (agentic_afm.simulator_env)."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from agentic_afm.simulator_env import (
    CHANNELS,
    AFMSimulatorEnv,
    FaultType,
    ScanParams,
    generate_synthetic_sample,
    track_profile,
)

N = 64  # small frames keep the suite fast


@pytest.fixture
def env() -> AFMSimulatorEnv:
    return AFMSimulatorEnv(n_pixels=N, seed=1)


def scan_all(env: AFMSimulatorEnv):
    return list(env.stream_lines())


def mean_rmse(lines) -> float:
    return float(np.mean([line.height_rmse_nm for line in lines]))


# --------------------------------------------------------------------------- sample
class TestSyntheticSample:
    def test_shapes_and_property_maps(self):
        s = generate_synthetic_sample(n_pixels=N, seed=3)
        assert s.shape == (N, N)
        for arr in (s.phase_deg, s.modulus_gpa, s.adhesion_nn, s.d33_pm_per_v, s.coercive_v,
                    s.boundary_mask):
            assert arr.shape == (N, N)
        assert np.all(s.modulus_gpa > 0)
        assert np.all(s.adhesion_nn > 0)

    def test_defects_inside_frame_and_in_interest_mask(self):
        s = generate_synthetic_sample(n_pixels=N, seed=3, n_defects=8)
        assert len(s.defect_sites) == 8
        mask = s.interest_mask()
        for r, c in s.defect_sites:
            assert 0 <= r < N and 0 <= c < N
            assert mask[r, c]
        assert s.boundary_mask.any()

    def test_defects_are_soft_and_sticky(self):
        s = generate_synthetic_sample(n_pixels=N, seed=3)
        r, c = s.defect_sites[0]
        assert s.modulus_gpa[r, c] < np.median(s.modulus_gpa)
        assert s.adhesion_nn[r, c] > np.median(s.adhesion_nn)

    def test_deterministic_for_seed(self):
        a = generate_synthetic_sample(n_pixels=N, seed=5)
        b = generate_synthetic_sample(n_pixels=N, seed=5)
        c = generate_synthetic_sample(n_pixels=N, seed=6)
        np.testing.assert_array_equal(a.height_nm, b.height_nm)
        assert not np.array_equal(a.height_nm, c.height_nm)


# ------------------------------------------------------------------------ streaming
class TestLineStreaming:
    def test_streams_every_row_in_order_with_all_channels(self, env):
        lines = scan_all(env)
        assert [line.row for line in lines] == list(range(N))
        assert [line.line_number for line in lines] == list(range(N))
        for line in lines:
            for ch in CHANNELS:
                assert line.trace[ch].shape == (N,)
                assert line.retrace[ch].shape == (N,)
                assert np.all(np.isfinite(line.trace[ch]))
        assert env.frame_complete
        assert env.next_line() is None

    def test_stream_is_lazy_generator(self, env):
        gen = env.stream_lines()
        first = next(gen)
        assert first.row == 0
        assert env.n_lines_acquired == 1
        second = next(gen)
        assert second.row == 1

    def test_clock_advances_by_line_period(self, env):
        env.update_params(scan_rate_hz=2.0)
        lines = [env.next_line() for _ in range(10)]
        assert env.elapsed_s == pytest.approx(10 * 0.5)
        assert lines[-1].timestamp_s == pytest.approx(5.0)
        assert np.all(np.diff([line.timestamp_s for line in lines]) > 0)

    def test_images_assemble_from_lines(self, env):
        assert np.isnan(env.image("height")).all()
        lines = scan_all(env)
        img = env.image("height")
        assert not np.isnan(img).any()
        np.testing.assert_array_equal(img[7], lines[7].trace["height"])
        np.testing.assert_array_equal(env.image("phase", "retrace")[3], lines[3].retrace["phase"])
        with pytest.raises(KeyError):
            env.image("bogus")

    def test_clean_scan_tracks_ground_truth(self, env):
        lines = scan_all(env)
        assert mean_rmse(lines) < 0.4
        for line in lines:
            assert line.active_faults == []
            np.testing.assert_array_equal(line.ground_truth["height"], env.sample.height_nm[line.row])

    def test_faster_scans_track_worse(self):
        errs = []
        for rate in (0.5, 2.0, 8.0):
            e = AFMSimulatorEnv(n_pixels=N, seed=1, params=ScanParams(scan_rate_hz=rate))
            errs.append(mean_rmse(scan_all(e)))
        assert errs[0] < errs[1] < errs[2]

    def test_explicit_rows(self, env):
        lines = list(env.stream_lines(rows=[5, 2, 9]))
        assert [line.row for line in lines] == [5, 2, 9]
        with pytest.raises(IndexError):
            env.scan_line(N)

    def test_scan_line_serialises_to_json(self, env):
        payload = env.next_line().to_dict()
        text = json.dumps(payload)
        assert '"height"' in text and payload["row"] == 0

    def test_same_seed_reproduces_scan(self):
        a = scan_all(AFMSimulatorEnv(n_pixels=N, seed=2))
        b = scan_all(AFMSimulatorEnv(n_pixels=N, seed=2))
        np.testing.assert_array_equal(a[10].trace["height"], b[10].trace["height"])

    def test_reset_clears_state(self, env):
        env.inject_fault("drift")
        scan_all(env)
        env.reset()
        assert env.n_lines_acquired == 0 and env.elapsed_s == 0
        assert env.faults == [] and not env.frame_complete
        assert np.isnan(env.image("height")).all()


# ------------------------------------------------------------------------ parameters
class TestParams:
    def test_update_params_returns_copy(self, env):
        p = env.update_params(p_gain=0.5, setpoint_ratio=0.6)
        assert p.p_gain == 0.5 and env.params.setpoint_ratio == 0.6
        p.p_gain = 99
        assert env.params.p_gain == 0.5

    def test_rejects_unknown_and_non_positive(self, env):
        with pytest.raises(KeyError):
            env.update_params(warp_speed=9)
        with pytest.raises(ValueError):
            env.update_params(scan_rate_hz=0)

    def test_lines_record_params_used(self, env):
        env.update_params(i_gain=0.8)
        line = env.next_line()
        env.update_params(i_gain=0.6)
        assert line.params.i_gain == 0.8


# ------------------------------------------------------------------- fault injection
class TestFaultInjection:
    def test_parse_aliases(self):
        assert FaultType.parse("tip_jump") is FaultType.TIP_CONTAMINATION
        assert FaultType.parse("drift") is FaultType.THERMAL_DRIFT
        assert FaultType.parse("RINGING") is FaultType.PID_RINGING
        assert FaultType.parse(FaultType.PARACHUTING) is FaultType.PARACHUTING
        with pytest.raises(ValueError):
            FaultType.parse("gremlins")

    def test_fault_scheduled_mid_scan(self, env):
        spec = env.inject_fault("pid_ringing", magnitude=6, start_line=20)
        lines = scan_all(env)
        assert all(line.active_faults == [] for line in lines[:20])
        assert all(line.active_faults == ["pid_ringing"] for line in lines[20:])
        assert spec.to_dict()["kind"] == "pid_ringing"

    def test_tip_contamination_is_transient_streak(self, env):
        env.inject_fault("tip_contamination", magnitude=1.0, start_line=20, duration_lines=8)
        lines = scan_all(env)
        bad = lines[20:28]
        clean = lines[:20] + lines[28:]
        assert all(line.active_faults == ["tip_contamination"] for line in bad)
        assert all(line.active_faults == [] for line in clean)
        # Streaks: line-to-line offsets of the corrupted band dwarf the clean ones.
        img = env.image("height") - env.ground_truth("height")
        row_offsets = np.median(img, axis=1)
        assert np.abs(np.diff(row_offsets[20:28])).max() > 1.0
        assert np.abs(np.diff(row_offsets[:20])).max() < 0.3
        # Debris was shed: rescanning the band now recovers clean data.
        rescanned = env.rescan_line_window(20, 27)
        assert all(line.active_faults == [] for line in rescanned)
        assert mean_rmse(rescanned) < mean_rmse(bad)

    def test_thermal_drift_accumulates_and_correction_helps(self):
        drifting = AFMSimulatorEnv(n_pixels=N, seed=1)
        drifting.inject_fault("thermal_drift", magnitude=1.5, start_line=10)
        lines = scan_all(drifting)
        diff = drifting.image("height") - drifting.ground_truth("height")
        z_offset = np.median(diff, axis=1)
        assert z_offset[-1] - z_offset[10] > 1.0           # Z drift ramps up
        assert mean_rmse(lines[40:]) > 2 * mean_rmse(lines[:10])

        corrected = AFMSimulatorEnv(n_pixels=N, seed=1)
        corrected.inject_fault("thermal_drift", magnitude=1.5, start_line=10)
        corrected.update_params(drift_correction=True)
        assert mean_rmse(scan_all(corrected)[40:]) < mean_rmse(lines[40:])

    def test_parachuting_saturates_error_on_falling_edges(self, env):
        env.inject_fault("parachuting", magnitude=8.0, start_line=0)
        lines = scan_all(env)
        amp_sp = env.params.setpoint_ratio * env.A_FREE_NM
        saturation = env.A_FREE_NM - amp_sp
        peak_err = max(line.trace["error"].max() for line in lines)
        assert peak_err > 0.75 * saturation              # amplitude driven towards A_free
        assert peak_err <= saturation + 0.1
        # Terraces descend along +x: the forward trace parachutes, retrace much less.
        fwd = np.mean([np.abs(l.trace["height"] - l.ground_truth["height"]).mean() for l in lines])
        bwd = np.mean([np.abs(l.retrace["height"] - l.ground_truth["height"]).mean() for l in lines])
        assert fwd > 1.5 * bwd

    def test_parachuting_mitigated_by_setpoint_and_scan_rate(self):
        base = AFMSimulatorEnv(n_pixels=N, seed=1)
        base.inject_fault("parachuting", magnitude=8.0, start_line=0)
        fixed = AFMSimulatorEnv(n_pixels=N, seed=1)
        fixed.inject_fault("parachuting", magnitude=8.0, start_line=0)
        fixed.update_params(setpoint_ratio=0.4, scan_rate_hz=0.5)
        assert mean_rmse(scan_all(fixed)) < 0.6 * mean_rmse(scan_all(base))

    def test_pid_ringing_oscillates_and_lower_gains_fix_it(self):
        def err_energy(e: AFMSimulatorEnv) -> float:
            lines = scan_all(e)
            return float(np.mean([np.std(l.trace["error"]) for l in lines]))

        clean = AFMSimulatorEnv(n_pixels=N, seed=1)
        ringing = AFMSimulatorEnv(n_pixels=N, seed=1)
        ringing.inject_fault("pid_ringing", magnitude=8.0, start_line=0)
        retuned = AFMSimulatorEnv(n_pixels=N, seed=1)
        retuned.inject_fault("pid_ringing", magnitude=8.0, start_line=0)
        retuned.update_params(p_gain=0.35, i_gain=0.35)
        e_clean, e_ring, e_fix = err_energy(clean), err_energy(ringing), err_energy(retuned)
        assert e_ring > 2 * e_clean
        assert e_fix < 0.6 * e_ring

    def test_clear_faults(self, env):
        env.inject_fault("drift")
        env.inject_fault("ringing")
        assert env.clear_faults("drift") == 1
        assert [f.kind for f in env.faults] == [FaultType.PID_RINGING]
        assert env.clear_faults() == 1
        assert env.next_line().active_faults == []

    def test_contamination_default_duration(self, env):
        spec = env.inject_fault("tip_jump")
        assert spec.duration_lines == 12
        assert env.inject_fault("drift").duration_lines is None


# -------------------------------------------------------------------------- rescans
class TestRescan:
    def test_rescan_window(self, env):
        scan_all(env)
        t0 = env.elapsed_s
        lines = env.rescan_line_window(12, 10)            # order-insensitive, inclusive
        assert [line.row for line in lines] == [10, 11, 12]
        assert all(line.is_rescan for line in lines)
        assert env.elapsed_s == pytest.approx(t0 + 3 * env.line_time_s)
        np.testing.assert_array_equal(env.image("height")[11], lines[1].trace["height"])

    def test_rescan_clamped_to_frame(self, env):
        lines = env.rescan_line_window(N - 2, N + 10)
        assert [line.row for line in lines] == [N - 2, N - 1]

    def test_latest_lines(self, env):
        scan_all(env)
        last = env.get_latest_lines(3)
        assert [line.row for line in last] == [N - 3, N - 2, N - 1]
        assert env.get_latest_lines(0) == []


# --------------------------------------------------------------------- spectroscopy
class TestPointSpectroscopy:
    def test_force_distance_curve_shape_and_physics(self, env):
        r, c = env.sample.defect_sites[0]
        res = env.acquire_point_spectroscopy(c, r, mode="force_distance")
        assert res.mode == "force_distance"
        assert res.independent.shape == res.forward.shape == res.backward.shape
        z = res.independent
        # Force rises with indentation (DMT), ~0 far from the surface.
        assert res.forward[z < -2.5].mean() > res.forward[(z < 0) & (z > -0.5)].mean() + 1.0
        assert abs(res.forward[z > 5].mean()) < 0.3
        # Retract shows adhesion close to the local pull-off force.
        assert res.backward.min() == pytest.approx(-res.metadata["pull_off_force_nn"], abs=0.6)
        assert res.metadata["is_defect"]
        json.dumps(res.to_dict())

    def test_defect_is_softer_than_matrix(self, env):
        r, c = env.sample.defect_sites[0]
        defect = env.acquire_point_spectroscopy(c, r)
        mask = env.sample.interest_mask(4)
        rr, cc = np.argwhere(~mask)[0]
        matrix = env.acquire_point_spectroscopy(cc, rr)
        assert not matrix.metadata["is_defect"] and not matrix.metadata["near_boundary"]
        assert defect.forward.max() < matrix.forward.max()

    def test_piezoresponse_hysteresis(self, env):
        r, c = np.argwhere(~env.sample.interest_mask(4))[0]
        res = env.acquire_point_spectroscopy(c, r, mode="piezoresponse")
        v, up, down = res.independent, res.forward, res.backward
        vc = res.metadata["local_coercive_v"]
        # Open loop between the coercive voltages, closed at saturation.
        mid = np.abs(v) < 0.5 * vc
        assert np.mean(np.abs(up[mid] - down[mid])) > 0.5 * np.abs(up).max()
        assert np.abs(up[-1] - down[-1]) < 0.15 * np.abs(up).max()

    def test_spectroscopy_costs_time_and_is_logged(self, env):
        t0 = env.elapsed_s
        env.acquire_point_spectroscopy(10, 10, mode="force_distance")
        env.acquire_point_spectroscopy(10, 10, mode="piezoresponse")
        expected = 2 * env.MOVE_TIME_S + sum(env.SPECTRO_TIME_S.values())
        assert env.elapsed_s - t0 == pytest.approx(expected)
        assert len(env.spectroscopy_log) == 2

    def test_bad_requests(self, env):
        with pytest.raises(ValueError):
            env.acquire_point_spectroscopy(-1, 5)
        with pytest.raises(ValueError):
            env.acquire_point_spectroscopy(5, N)
        with pytest.raises(ValueError):
            env.acquire_point_spectroscopy(5, 5, mode="raman")
        with pytest.raises(ValueError):
            env.acquire_point_spectroscopy(5, 5, mode="dt_native")

    def test_drift_moves_spectroscopy_target(self, env):
        env.inject_fault("thermal_drift", magnitude=4.0, start_line=0)
        scan_all(env)
        res = env.acquire_point_spectroscopy(N // 2, N // 2)
        assert res.metadata["sampled_pixel"] != [N // 2, N // 2]


# ----------------------------------------------------------------- feedback physics
class TestTrackProfile:
    def test_step_response_settles(self):
        target = np.r_[np.zeros(20), np.ones(80)]
        z = track_profile(target, dt=1e-3, wn=2 * np.pi * 60, zeta=0.75, max_drop_per_px=10)
        assert z[-1] == pytest.approx(1.0, abs=1e-3)

    def test_stable_for_huge_time_steps(self):
        target = np.r_[np.zeros(10), np.ones(10)]
        z = track_profile(target, dt=10.0, wn=1e4, zeta=0.1, max_drop_per_px=1e9)
        assert np.all(np.isfinite(z)) and z[-1] == pytest.approx(1.0, abs=1e-6)

    def test_downward_slew_limit(self):
        target = np.r_[np.zeros(5), -np.ones(20) * 5]
        z = track_profile(target, dt=1e-3, wn=2 * np.pi * 60, zeta=0.75, max_drop_per_px=0.5)
        assert np.min(np.diff(z)) >= -0.5 - 1e-12


# ---------------------------------------------------------------- DTMicroscope link
DT_DATASET = os.environ.get("DTMICROSCOPE_DATASET")


@pytest.mark.skipif(not DT_DATASET, reason="set DTMICROSCOPE_DATASET (and DTMICROSCOPE_PATH) to run")
def test_dtmicroscope_backend_streams_and_spectroscopy():
    from agentic_afm.simulator_env import load_dtmicroscope_sample

    sample = load_dtmicroscope_sample(DT_DATASET)
    env = AFMSimulatorEnv(sample=sample, seed=0)
    env.inject_fault("pid_ringing", magnitude=6, start_line=5)
    lines = [env.next_line() for _ in range(10)]
    assert lines[0].trace["height"].shape == (sample.shape[1],)
    assert lines[6].active_faults == ["pid_ringing"]
    fd = env.acquire_point_spectroscopy(20, 20)
    assert fd.forward.size > 0
    native = env.acquire_point_spectroscopy(20, 20, mode="dt_native")
    assert native.forward.size > 0
