"""Tests for agentic_afm.active_learner."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy import ndimage

from agentic_afm.active_learner import (
    FEATURE_NAMES,
    SpectroscopyActiveLearner,
    defect_coverage,
    extract_fd_properties,
    extract_pfm_properties,
    grid_points,
    hit_rate,
    image_feature_maps,
    random_points,
    run_active_campaign,
    run_fixed_campaign,
    score_properties,
)
from agentic_afm.simulator_env import AFMSimulatorEnv

N = 96


@pytest.fixture
def scanned() -> AFMSimulatorEnv:
    env = AFMSimulatorEnv(n_pixels=N, seed=0)
    list(env.stream_lines())
    return env


def learner_for(env, **kw) -> SpectroscopyActiveLearner:
    return SpectroscopyActiveLearner(env.image("height"), env.image("phase"), **kw)


def matrix_pixel(env) -> tuple[int, int]:
    s = env.sample
    far = ~ndimage.binary_dilation(s.interest_mask(4) | s.extra["particle_mask"], iterations=4)
    r, c = np.argwhere(far)[len(np.argwhere(far)) // 2]
    return int(c), int(r)


# ------------------------------------------------------------------------ features
class TestImageFeatures:
    def test_maps_and_validity(self, scanned):
        h = scanned.image("height")
        h[10:12] = np.nan                                 # unscanned rows
        f = image_feature_maps(h, scanned.image("phase"))
        for k in FEATURE_NAMES:
            assert f[k].shape == (N, N) and np.all(np.isfinite(f[k]))
        assert not f["valid"][10:12].any() and f["valid"][20].all()

    def test_blob_feature_finds_defects_not_step_edges(self, scanned):
        f = image_feature_maps(scanned.image("height"), scanned.image("phase"))
        defects = ndimage.binary_dilation(scanned.sample.defect_mask, iterations=1)
        assert f["blob"][defects].mean() > 5 * np.median(f["blob"])

    def test_all_invalid_raises(self, scanned):
        with pytest.raises(ValueError):
            image_feature_maps(np.full((8, 8), np.nan), np.zeros((8, 8)))


# --------------------------------------------------------------- property extraction
class TestPropertyExtraction:
    def test_fd_recovers_local_properties(self, scanned):
        x, y = matrix_pixel(scanned)
        res = scanned.acquire_point_spectroscopy(x, y, mode="force_distance")
        props = extract_fd_properties(res)
        assert props["adhesion_nn"] == pytest.approx(res.metadata["local_adhesion_nn"], rel=0.2)
        assert props["modulus_gpa"] == pytest.approx(res.metadata["local_modulus_gpa"], rel=0.25)

    def test_pfm_recovers_coercive_voltage(self, scanned):
        x, y = matrix_pixel(scanned)
        res = scanned.acquire_point_spectroscopy(x, y, mode="piezoresponse")
        props = extract_pfm_properties(res)
        assert props["coercive_v"] == pytest.approx(res.metadata["local_coercive_v"], abs=0.4)

    def test_soft_sticky_scoring_orders_sites(self, scanned):
        s = scanned.sample
        r, c = s.defect_sites[0]
        pr, pc = np.argwhere(s.extra["particle_mask"])[0]
        mx, my = matrix_pixel(scanned)
        props = [extract_fd_properties(scanned.acquire_point_spectroscopy(x, y))
                 for x, y in [(c, r), (mx, my), (pc, pr)]]
        sc = score_properties(props, "soft_sticky")
        assert sc[0] > sc[1] > sc[2]                       # defect > matrix > stiff particle
        assert score_properties([], "soft_sticky").size == 0


# ------------------------------------------------------------------------ learner
class TestLearner:
    def test_rejects_unknown_objective(self, scanned):
        with pytest.raises(ValueError):
            learner_for(scanned, objective="shiny")

    def test_proposals_valid_and_spaced(self, scanned):
        bad_rows = list(range(40, 50))
        learner = learner_for(scanned, corrupted_rows=bad_rows, stop_threshold=None,
                              exclusion_radius_px=4)
        props = learner.propose(15)
        assert len(props) == 15
        pts = np.array([[p.y, p.x] for p in props])
        assert not np.isin(pts[:, 0], bad_rows).any()          # never trust corrupted rows
        d = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1)) + np.eye(len(pts)) * 99
        assert d.min() >= 4
        json.dumps(props[0].to_dict())

    def test_tell_updates_posterior(self, scanned):
        learner = learner_for(scanned, stop_threshold=None)
        p = learner.propose(1)[0]
        _, sd_before = learner.predict()
        i = int(np.nonzero((learner.cand_rc[:, 0] == p.y) & (learner.cand_rc[:, 1] == p.x))[0][0])
        learner.tell(p.x, p.y, scanned.acquire_point_spectroscopy(p.x, p.y))
        _, sd_after = learner.predict()
        assert sd_after[i] < sd_before[i]
        assert len(learner.observations) == 1
        nxt = learner.propose(1)[0]
        assert (nxt.x, nxt.y) != (p.x, p.y)

    def test_tell_accepts_property_dict(self, scanned):
        learner = learner_for(scanned)
        obs = learner.tell(5, 5, {"adhesion_nn": 3.0, "modulus_gpa": 2.0})
        assert obs.mode == "properties"

    def test_active_beats_grid_and_random(self):
        cov = {"active": [], "grid": [], "random": []}
        for seed in range(3):
            env = AFMSimulatorEnv(n_pixels=N, seed=seed)
            list(env.stream_lines())
            sites = env.sample.defect_sites
            camp = run_active_campaign(env, learner_for(env, stop_threshold=None), budget_points=25)
            cov["active"].append(defect_coverage(camp.points, sites))
            cov["grid"].append(defect_coverage(grid_points(env.shape, 25), sites))
            cov["random"].append(defect_coverage(random_points(env.shape, 25, seed), sites))
        assert np.mean(cov["active"]) > 0.6
        assert np.mean(cov["active"]) > 3 * max(np.mean(cov["grid"]), np.mean(cov["random"]))

    def test_learns_that_particles_are_not_targets(self, scanned):
        learner = learner_for(scanned, stop_threshold=None)
        run_active_campaign(scanned, learner, budget_points=20)
        w = learner.feature_weights
        assert w["bump"] < 0 < w["blob"]

    def test_early_stopping_saves_time(self, scanned):
        learner = learner_for(scanned)
        camp = run_active_campaign(scanned, learner, budget_points=60)
        assert camp.stopped_early and len(camp.points) < 60
        assert camp.time_s == pytest.approx(len(camp.points) * (scanned.MOVE_TIME_S + 0.5))
        dmask = ndimage.binary_dilation(scanned.sample.defect_mask, iterations=2)
        assert defect_coverage(camp.points, scanned.sample.defect_sites) > 0.5
        assert camp.hit_rate(dmask) > 0.2
        assert camp.history[0]["elapsed_s"] > 0

    def test_zoom_regions(self, scanned):
        learner = learner_for(scanned)
        for use in ("acquisition", "boundaries"):
            regions = learner.propose_zoom_regions(k=3, size=16, use=use)
            assert len(regions) == 3
            boxes = []
            for z in regions:
                assert 0 <= z["row0"] < z["row1"] <= N and 0 <= z["col0"] < z["col1"] <= N
                assert z["row1"] - z["row0"] == 16
                boxes.append(z)
            for a in range(3):
                for b in range(a + 1, 3):
                    A, B = boxes[a], boxes[b]
                    overlap = not (A["row1"] <= B["row0"] or B["row1"] <= A["row0"]
                                   or A["col1"] <= B["col0"] or B["col1"] <= A["col0"])
                    assert not overlap

    def test_piezoresponse_objective_runs(self, scanned):
        learner = learner_for(scanned, objective="low_coercive", stop_threshold=None)
        camp = run_active_campaign(scanned, learner, budget_points=5, mode="piezoresponse")
        assert len(camp.points) == 5 and all(r.mode == "piezoresponse" for r in camp.results)


# ------------------------------------------------------------------- baselines/metrics
def test_baselines_and_metrics(scanned):
    g = grid_points((N, N), 25)
    assert len(g) == 25 and all(0 <= x < N and 0 <= y < N for x, y in g)
    r = random_points((N, N), 10, seed=1)
    assert r == random_points((N, N), 10, seed=1)
    mask = np.zeros((N, N), bool)
    mask[5, 7] = True
    assert hit_rate([(7, 5), (0, 0)], mask) == 0.5
    assert hit_rate([], mask) == 0.0
    assert defect_coverage([(7, 5)], [(5, 7), (50, 50)]) == 0.5
    camp = run_fixed_campaign(scanned, g[:4])
    assert len(camp.results) == 4 and camp.strategy == "grid"
