"""Bayesian active learning for targeted spectroscopy and zoom regions.

The learner decides *where* to spend expensive point spectroscopy (and
high-resolution zooms) after, or during, a topography scan. It uses a
feature-informed Gaussian process:

* **Inputs.** Pixel position plus image features from the scan already in
  hand: Hessian blob strength (pits/particles, not straight step edges), LoG
  sign (pit vs. bump), phase residual and phase-gradient magnitude (domain
  boundaries). Rows the artifact detector flagged as corrupted are excluded,
  so artifact streaks cannot attract spectroscopy points.
* **Kernel.** ``k = phi(a)^T S0 phi(b) + s^2 RBF_xy(a, b) + noise``: a
  Bayesian linear model over the image features (which learns, say, that pits
  are soft but bumps are stiff) plus a spatial RBF for local structure the
  features miss. Hyperparameters are fixed and physically scaled, so the
  posterior is stable from the very first point; inference is closed-form.
* **Target.** A scalar *interest score* derived from each acquired curve, for
  example ``soft_sticky`` (high adhesion, low modulus from a DMT fit of F(z)),
  ``low_coercive`` (easy switching from an SS-PFM loop), or ``anomaly`` (any
  deviation from the sample's typical response).
* **Prior mean.** Zero-shot feature weights per objective (e.g. "blobs are
  interesting"), so the first points are chosen from the image alone and the
  measured spectra then correct the weights.
* **Acquisition.** Upper confidence bound with greedy batch selection and an
  exclusion radius, plus a stopping rule when no unexplored location is
  plausibly better than the threshold. Stopping early is what saves time.

Baselines for the benchmark (``grid_points``, ``random_points``) and the
``hit_rate`` metric live here too.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
from scipy import ndimage

from agentic_afm.simulator_env import AFMSimulatorEnv, SpectroscopyResult

FEATURE_NAMES = ("blob", "pit", "bump", "phase_residual", "phase_gradient", "height_gradient")
OBJECTIVES = ("soft_sticky", "low_coercive", "anomaly")


# --------------------------------------------------------------------------- #
# Image features
# --------------------------------------------------------------------------- #
def _scale(a: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Scale a non-negative feature so its 99th percentile on valid pixels is 1.

    (A median/MAD z-score fails here: blob strength is ~0 on most pixels, so
    the MAD collapses and noise is amplified.)
    """
    ref = np.percentile(a[valid], 99) + 1e-9
    return np.clip(a / ref, 0.0, 5.0)


def _fill_invalid(img: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Replace invalid pixels by their nearest valid neighbour (keeps filters well-behaved)."""
    if valid.all():
        return img.astype(float)
    idx = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return img[tuple(idx)].astype(float)


def image_feature_maps(height: np.ndarray, phase: np.ndarray, valid: np.ndarray | None = None,
                       blob_sigma: float = 1.5) -> dict[str, np.ndarray]:
    """Per-pixel features (scaled to ~0..1, 99th percentile = 1) used as GP inputs and for the prior."""
    valid = np.isfinite(height) & np.isfinite(phase) if valid is None else (
        valid & np.isfinite(height) & np.isfinite(phase))
    if not valid.any():
        raise ValueError("no valid pixels to compute features from")
    h = _fill_invalid(np.nan_to_num(height), valid)
    ph = _fill_invalid(np.nan_to_num(phase), valid)
    # Remove per-line offsets (standard AFM line flattening) before looking for blobs.
    h = h - np.median(h, axis=1, keepdims=True)

    hrr = ndimage.gaussian_filter(h, blob_sigma, order=(2, 0))
    hcc = ndimage.gaussian_filter(h, blob_sigma, order=(0, 2))
    hrc = ndimage.gaussian_filter(h, blob_sigma, order=(1, 1))
    # Hessian eigenvalues. A blob curves the same way in every direction (both
    # eigenvalues large, same sign); a step edge, even a curved one, has one
    # large and one small eigenvalue. Blobness = the smaller magnitude when the
    # signs agree, so curved terrace edges do not masquerade as defects.
    tr = hrr + hcc                              # >0 pit (concave up), <0 bump
    disc = np.sqrt((hrr - hcc) ** 2 + 4 * hrc ** 2)
    l1, l2 = (tr + disc) / 2, (tr - disc) / 2
    same_sign = l1 * l2 > 0
    blob = np.where(same_sign, np.minimum(np.abs(l1), np.abs(l2)), 0.0) * blob_sigma ** 2
    pit = blob * (tr > 0)
    bump = blob * (tr < 0)

    ph_s = ndimage.gaussian_filter(ph, 1.0)
    phase_res = np.abs(ph_s - ndimage.gaussian_filter(ph, 4.0))
    phase_grad = np.hypot(*np.gradient(ndimage.gaussian_filter(ph, 1.5)))
    height_grad = np.hypot(*np.gradient(ndimage.gaussian_filter(h, 1.0)))

    raw = dict(blob=blob, pit=pit, bump=bump, phase_residual=phase_res,
               phase_gradient=phase_grad, height_gradient=height_grad)
    feats = {k: _scale(v, valid) for k, v in raw.items()}
    feats["valid"] = valid
    return feats


PRIOR_WEIGHTS: dict[str, dict[str, float]] = {
    # Zero-shot guesses. The GP's learned calibration corrects them once data arrives.
    "soft_sticky": {"blob": 1.0, "phase_residual": 0.5},
    "low_coercive": {"phase_gradient": 1.0, "blob": 0.5},
    "anomaly": {"blob": 1.0, "phase_gradient": 0.7, "phase_residual": 0.5},
}


def prior_interest(feats: dict[str, np.ndarray], objective: str) -> np.ndarray:
    w = PRIOR_WEIGHTS[objective]
    prior = sum(wt * np.clip(feats[k], 0, None) for k, wt in w.items())
    prior = prior / (np.percentile(prior[feats["valid"]], 99.5) + 1e-9)
    return np.clip(prior, 0, 2.0)


# --------------------------------------------------------------------------- #
# Spectroscopy -> properties -> score
# --------------------------------------------------------------------------- #
def extract_fd_properties(result: SpectroscopyResult, tip_radius_nm: float = 10.0) -> dict[str, float]:
    """Adhesion (pull-off) and DMT modulus from a force-distance curve, without using metadata."""
    z, approach, retract = result.independent, result.forward, result.backward
    adhesion = float(max(-np.min(retract), 1e-3))
    contact = z < -0.5
    delta = -z[contact]
    g = (4.0 / 3.0) * np.sqrt(tip_radius_nm) * delta ** 1.5
    y = approach[contact] + adhesion              # DMT: F = Hertz - F_adh
    modulus = float(max(np.dot(g, y) / max(np.dot(g, g), 1e-9), 1e-3))
    return {"adhesion_nn": adhesion, "modulus_gpa": modulus}


def extract_pfm_properties(result: SpectroscopyResult) -> dict[str, float]:
    """Coercive voltage (half the loop width at zero response) and saturated response."""
    v, up, down = result.independent, result.forward, result.backward

    def zero_cross(branch: np.ndarray) -> float:
        s = np.sign(branch - 0.0)
        idx = np.nonzero(np.diff(s))[0]
        if idx.size == 0:
            return float("nan")
        i = idx[np.argmin(np.abs(v[idx]))] if idx.size > 1 else idx[0]
        return float(v[i] - branch[i] * (v[i + 1] - v[i]) / (branch[i + 1] - branch[i]))

    vu, vd = zero_cross(up), zero_cross(down)
    coercive = abs(vu - vd) / 2.0 if np.isfinite(vu) and np.isfinite(vd) else float(np.max(np.abs(v)))
    return {"coercive_v": float(max(coercive, 1e-3)),
            "saturation_pm": float((np.abs(up[-5:]).mean() + np.abs(down[:5]).mean()) / 2)}


def properties_from_result(result: SpectroscopyResult) -> dict[str, float]:
    if result.mode == "force_distance":
        return extract_fd_properties(result)
    if result.mode == "piezoresponse":
        return extract_pfm_properties(result)
    return {"response_mean": float(np.mean(result.forward)), "response_std": float(np.std(result.forward))}


def score_properties(props: Sequence[dict[str, float]], objective: str) -> np.ndarray:
    """Turn property dicts into interest scores relative to the sample's typical response."""
    if not props:
        return np.zeros(0)
    keys = sorted(props[0])
    arr = np.array([[max(p.get(k, np.nan), 1e-6) for k in keys] for p in props])
    if len(props) < 3:
        ref = np.array([{"adhesion_nn": 2.5, "modulus_gpa": 3.0, "coercive_v": 3.0}.get(k, np.nan)
                        for k in keys])
        ref = np.where(np.isfinite(ref), ref, np.nanmedian(arr, axis=0))
    else:
        ref = np.nanmedian(arr, axis=0)
    logr = np.log(arr / ref)
    col = {k: logr[:, i] for i, k in enumerate(keys)}
    if objective == "soft_sticky" and "adhesion_nn" in col:
        return col["adhesion_nn"] - col["modulus_gpa"]
    if objective == "low_coercive" and "coercive_v" in col:
        return -col["coercive_v"]
    return np.nansum(np.abs(logr), axis=1)


# --------------------------------------------------------------------------- #
# Active learner
# --------------------------------------------------------------------------- #
@dataclass
class Observation:
    x: float
    y: float
    properties: dict[str, float]
    mode: str
    result: SpectroscopyResult | None = None
    score: float = 0.0


@dataclass
class Proposal:
    x: int
    y: int
    acquisition: float
    predicted_score: float
    uncertainty: float
    prior: float

    def to_dict(self) -> dict[str, Any]:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


class SpectroscopyActiveLearner:
    """Feature-informed GP-UCB sampler for point spectroscopy.

    Parameters
    ----------
    height, phase : 2-D images from the scan (NaN for unscanned rows).
    corrupted_rows : rows flagged by the artifact detector and not yet repaired.
    objective : ``soft_sticky`` | ``low_coercive`` | ``anomaly``.
    beta : exploration weight of the UCB acquisition.
    exclusion_radius_px : no two points closer than this (spectroscopy blur / tip damage).
    stop_threshold : stop proposing when the best UCB falls below this score
        (``None`` disables early stopping).
    min_points : never stop before this many measurements (protects against
        giving up after a few unlucky first picks).
    """

    def __init__(self, height: np.ndarray, phase: np.ndarray,
                 corrupted_rows: Sequence[int] = (), objective: str = "soft_sticky",
                 beta: float = 2.0, exclusion_radius_px: float = 3.0,
                 stop_threshold: float | None = 0.5, min_points: int = 10,
                 spatial_length_px: float = 4.0,
                 spatial_amplitude: float = 0.4, weight_prior_sd: float = 1.0,
                 nuisance_weight_sd: float = 0.4, feature_clip: float = 2.0,
                 noise_sd: float = 0.25, prior_scale: float = 2.5,
                 candidate_stride: int | None = None):
        if objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}")
        self.objective = objective
        self.beta = beta
        self.exclusion_radius = exclusion_radius_px
        self.stop_threshold = stop_threshold
        self.min_points = min_points
        self.spatial_length = spatial_length_px
        self.spatial_amp = spatial_amplitude
        self.noise_sd = noise_sd
        self.feature_clip = feature_clip
        self.shape = height.shape
        valid = np.isfinite(height) & np.isfinite(phase)
        bad = [r for r in corrupted_rows if 0 <= r < self.shape[0]]
        valid[bad, :] = False
        self.valid = valid
        self.feats = image_feature_maps(height, phase, valid)
        self.prior = prior_interest(self.feats, objective)

        # Bayesian linear part: phi = [1, features]; prior mean w0 from PRIOR_WEIGHTS.
        w = PRIOR_WEIGHTS[objective]
        self.w0 = np.array([0.0] + [prior_scale * w.get(k, 0.0) for k in FEATURE_NAMES])
        # Features the objective's prior uses (plus the pit/bump split of blobs)
        # get a wide weight prior; the rest are nuisances with a narrow one, so
        # extreme nuisance values (e.g. step edges) do not buy exploration bonus.
        relevant = set(w) | ({"pit", "bump"} if "blob" in w else set())
        sds = [weight_prior_sd if k in relevant else nuisance_weight_sd for k in FEATURE_NAMES]
        self.S0 = np.diag([1.0] + [sd ** 2 for sd in sds])

        stride = candidate_stride or (1 if max(self.shape) <= 160 else 2)
        rr, cc = np.mgrid[0:self.shape[0]:stride, 0:self.shape[1]:stride]
        keep = valid[rr, cc]
        self.cand_rc = np.c_[rr[keep], cc[keep]]
        self._cand_phi = self._phi(self.cand_rc[:, 0], self.cand_rc[:, 1])
        self.observations: list[Observation] = []
        self._cache: tuple[np.ndarray, np.ndarray] | None = None

    # ----------------------------------------------------------------- model
    def _phi(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows, dtype=int)
        cols = np.asarray(cols, dtype=int)
        f = [np.minimum(self.feats[k][rows, cols], self.feature_clip) for k in FEATURE_NAMES]
        return np.c_[np.ones(rows.size), np.array(f).T]

    def _k_spatial(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
        return self.spatial_amp ** 2 * np.exp(-0.5 * d2 / self.spatial_length ** 2)

    def _scores(self) -> np.ndarray:
        return score_properties([o.properties for o in self.observations], self.objective)

    @property
    def feature_weights(self) -> dict[str, float]:
        """Posterior mean of the feature weights (what the learner has figured out)."""
        w = self._posterior_weights()
        return dict(zip(("intercept",) + FEATURE_NAMES, np.round(w, 3).tolist()))

    def _posterior_weights(self) -> np.ndarray:
        if not self.observations:
            return self.w0.copy()
        rc, phi, y, kinv = self._train_terms()
        return self.w0 + self.S0 @ phi.T @ kinv @ (y - phi @ self.w0)

    def _train_terms(self):
        rc = np.array([[int(round(o.y)), int(round(o.x))] for o in self.observations])
        phi = self._phi(rc[:, 0], rc[:, 1])
        y = self._scores()
        for o, sc in zip(self.observations, y):
            o.score = float(sc)
        k = phi @ self.S0 @ phi.T + self._k_spatial(rc, rc) + self.noise_sd ** 2 * np.eye(len(rc))
        return rc, phi, y, np.linalg.inv(k)

    def predict(self) -> tuple[np.ndarray, np.ndarray]:
        """Posterior mean score and standard deviation on every candidate pixel."""
        if self._cache is not None:
            return self._cache
        phi_c = self._cand_phi
        mean = phi_c @ self.w0
        var = np.einsum("ij,jk,ik->i", phi_c, self.S0, phi_c) + self.spatial_amp ** 2
        if self.observations:
            rc, phi, y, kinv = self._train_terms()
            k_star = phi_c @ self.S0 @ phi.T + self._k_spatial(self.cand_rc, rc)
            alpha = kinv @ (y - phi @ self.w0)
            mean = mean + k_star @ alpha
            var = var - np.einsum("ij,jk,ik->i", k_star, kinv, k_star)
        self._cache = (mean, np.sqrt(np.clip(var, 1e-9, None)))
        return self._cache

    def acquisition_map(self) -> np.ndarray:
        """UCB acquisition as an image (NaN outside the candidate set); for the dashboard."""
        mean, sd = self.predict()
        out = np.full(self.shape, np.nan)
        out[self.cand_rc[:, 0], self.cand_rc[:, 1]] = mean + self.beta * sd
        return out

    # ------------------------------------------------------------- proposing
    def propose(self, n: int = 1) -> list[Proposal]:
        """Greedy batch of up to ``n`` points (fewer, or none, once the stopping rule fires)."""
        mean, sd = self.predict()
        acq = mean + self.beta * sd
        taken = np.zeros(len(acq), dtype=bool)
        r2 = self.exclusion_radius ** 2
        for o in self.observations:
            taken |= (self.cand_rc[:, 0] - o.y) ** 2 + (self.cand_rc[:, 1] - o.x) ** 2 < r2
        out: list[Proposal] = []
        for _ in range(n):
            masked = np.where(taken, -np.inf, acq)
            i = int(np.argmax(masked))
            if not np.isfinite(masked[i]):
                break
            enough = len(self.observations) + len(out) >= self.min_points
            if self.stop_threshold is not None and enough and masked[i] < self.stop_threshold:
                break
            r, c = (int(v) for v in self.cand_rc[i])
            out.append(Proposal(x=c, y=r, acquisition=float(acq[i]), predicted_score=float(mean[i]),
                                uncertainty=float(sd[i]), prior=float(self.prior[r, c])))
            taken |= (self.cand_rc[:, 0] - r) ** 2 + (self.cand_rc[:, 1] - c) ** 2 < r2
        return out

    def should_stop(self) -> bool:
        return not self.propose(1)

    def tell(self, x: float, y: float, result: SpectroscopyResult | dict[str, float]) -> Observation:
        """Record a measurement (a ``SpectroscopyResult`` or a ready-made property dict)."""
        if isinstance(result, SpectroscopyResult):
            obs = Observation(float(x), float(y), properties_from_result(result), result.mode, result)
        else:
            obs = Observation(float(x), float(y), dict(result), "properties")
        self.observations.append(obs)
        self._cache = None
        self.predict()
        return obs

    # ----------------------------------------------------------------- zooms
    def propose_zoom_regions(self, k: int = 3, size: int = 16, use: str = "acquisition"
                             ) -> list[dict[str, int | float]]:
        """Up to ``k`` non-overlapping ``size`` x ``size`` windows around the highest-interest areas.

        ``use='acquisition'`` (default) follows the GP; ``use='boundaries'``
        follows the phase-gradient map (domain walls).
        """
        if use == "boundaries":
            m = np.where(self.valid, self.feats["phase_gradient"], -np.inf)
        else:
            m = self.acquisition_map()
            m = np.where(np.isfinite(m), m, -np.inf)
        smooth = ndimage.uniform_filter(np.where(np.isfinite(m), m, np.nanmin(m[np.isfinite(m)])),
                                        size=max(size // 2, 1))
        smooth = np.where(np.isfinite(m), smooth, -np.inf)
        half = size // 2
        regions: list[dict[str, int | float]] = []
        for _ in range(k):
            i = int(np.argmax(smooth))
            r, c = np.unravel_index(i, smooth.shape)
            if not np.isfinite(smooth[r, c]):
                break
            r0 = int(np.clip(r - half, 0, self.shape[0] - size))
            c0 = int(np.clip(c - half, 0, self.shape[1] - size))
            regions.append({"row0": r0, "row1": r0 + size, "col0": c0, "col1": c0 + size,
                            "score": float(smooth[r, c])})
            smooth[max(r0 - half, 0):r0 + size + half, max(c0 - half, 0):c0 + size + half] = -np.inf
        return regions


# --------------------------------------------------------------------------- #
# Campaigns, baselines and metrics
# --------------------------------------------------------------------------- #
@dataclass
class CampaignResult:
    points: list[tuple[int, int]]                  # (x, y) = (col, row)
    results: list[SpectroscopyResult]
    time_s: float
    stopped_early: bool
    strategy: str
    history: list[dict[str, Any]] = field(default_factory=list)

    def hit_rate(self, mask: np.ndarray) -> float:
        return hit_rate(self.points, mask)


def run_active_campaign(env: AFMSimulatorEnv, learner: SpectroscopyActiveLearner, budget_points: int = 30,
                        mode: str = "force_distance", batch_size: int = 1,
                        on_step: Callable[[dict[str, Any]], None] | None = None) -> CampaignResult:
    """Closed loop: propose -> acquire on the instrument -> tell, until budget or stop rule."""
    t0 = env.elapsed_s
    points: list[tuple[int, int]] = []
    results: list[SpectroscopyResult] = []
    history: list[dict[str, Any]] = []
    stopped = False
    while len(points) < budget_points:
        props = learner.propose(min(batch_size, budget_points - len(points)))
        if not props:
            stopped = True
            break
        for p in props:
            res = env.acquire_point_spectroscopy(p.x, p.y, mode=mode)
            obs = learner.tell(p.x, p.y, res)
            points.append((p.x, p.y))
            results.append(res)
            step = {"x": p.x, "y": p.y, "acquisition": p.acquisition, "predicted": p.predicted_score,
                    "uncertainty": p.uncertainty, "properties": obs.properties,
                    "is_defect": res.metadata.get("is_defect"), "elapsed_s": env.elapsed_s}
            history.append(step)
            if on_step:
                on_step(step)
    return CampaignResult(points, results, env.elapsed_s - t0, stopped, "active", history)


def run_fixed_campaign(env: AFMSimulatorEnv, points: Sequence[tuple[int, int]],
                       mode: str = "force_distance", strategy: str = "grid") -> CampaignResult:
    t0 = env.elapsed_s
    results = [env.acquire_point_spectroscopy(x, y, mode=mode) for x, y in points]
    return CampaignResult(list(points), results, env.elapsed_s - t0, False, strategy)


def grid_points(shape: tuple[int, int], n: int) -> list[tuple[int, int]]:
    """Approximately ``n`` points on a uniform grid, as (x, y)."""
    k = max(int(round(np.sqrt(n))), 1)
    rows = np.linspace(0, shape[0] - 1, k + 2)[1:-1]
    cols = np.linspace(0, shape[1] - 1, k + 2)[1:-1]
    return [(int(round(c)), int(round(r))) for r in rows for c in cols]


def random_points(shape: tuple[int, int], n: int, seed: int = 0) -> list[tuple[int, int]]:
    rng = np.random.default_rng(seed)
    return [(int(rng.integers(0, shape[1])), int(rng.integers(0, shape[0]))) for _ in range(n)]


def hit_rate(points: Sequence[tuple[int, int]], mask: np.ndarray) -> float:
    """Fraction of (x, y) points that land on the target mask."""
    if not points:
        return 0.0
    return float(np.mean([bool(mask[int(y), int(x)]) for x, y in points]))


def defect_coverage(points: Sequence[tuple[int, int]], defect_sites: Sequence[tuple[int, int]],
                    radius_px: float = 2.0) -> float:
    """Fraction of distinct defects probed at least once within ``radius_px``."""
    if not defect_sites:
        return 0.0
    hit = 0
    for r, c in defect_sites:
        if any((x - c) ** 2 + (y - r) ** 2 <= radius_px ** 2 for x, y in points):
            hit += 1
    return hit / len(defect_sites)
