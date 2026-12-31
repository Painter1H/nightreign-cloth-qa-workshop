# -*- coding: utf-8 -*-
"""
Zero-dependency high-dimensional batch samplers for cloth_qa v3.8.0 (M1).

Components:
  1. Generalized Golden-Ratio R-sequence (Quasi-Monte Carlo) for uniform cold-start exploration.
  2. Multi-channel Morris Elementary Effects screening (mu* & sigma across all 4 score channels)
     to safely freeze true dead dimensions without mis-pruning inverted-U or coupled knobs.
  3. Full-Covariance CMA-ES (Hansen 2016) in normalized [0, 1]^D space (< 0.1 ms/gen for D <= 40),
     capturing rotated oblique valleys between coupled physics & collider parameters.
  4. Tri-Style Parallel Full CMA-ES Orchestrator (50% Balanced / 25% Safe Anti-Clip / 25% Lively Flowing)
     preserving Pareto champion diversity & supporting TuRBO-style multi-trust-region Round 2+ refinement.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# =============================================================================
# 1. Quasi-Monte Carlo Low-Discrepancy R-Sequence (Zero External Dependencies)
# =============================================================================

def _plastic_root(dim: int) -> float:
    """Solve x^(d+1) = x + 1 via Newton iteration (Martin Roberts generalized golden ratio)."""
    x = 1.5
    p = float(dim + 1)
    for _ in range(30):
        fx = (x ** p) - x - 1.0
        dfx = p * (x ** dim) - 1.0
        x_next = x - fx / max(1e-12, dfx)
        if abs(x_next - x) < 1e-14:
            return x_next
        x = x_next
    return x


def generate_qmc_unit_samples(n: int, dim: int, seed: int = 42) -> np.ndarray:
    """Return (n, dim) quasi-random samples in [0.02, 0.98]^dim with randomized Cranley-Patterson shift."""
    if n <= 0 or dim <= 0:
        return np.zeros((max(0, n), max(0, dim)), dtype=np.float64)
    g = _plastic_root(dim)
    alpha = np.array([(1.0 / g) ** (k + 1) for k in range(dim)], dtype=np.float64)
    rng = np.random.default_rng(seed)
    shift = rng.uniform(0.0, 1.0, size=(1, dim))
    idx = np.arange(1, n + 1, dtype=np.float64).reshape(-1, 1)
    u = (shift + idx * alpha.reshape(1, -1)) % 1.0
    # Slight interior pull prevents wasting cold-start probes pinned directly on hard box corners
    return 0.02 + 0.96 * u


# =============================================================================
# 2. Multi-Channel Morris Elementary Effects Sensitivity Screening
# =============================================================================

def build_morris_trajectories(
    dim: int,
    center_u: np.ndarray,
    n_trajectories: int = 3,
    delta: float = 0.25,
    seed: int = 2026,
) -> Tuple[np.ndarray, List[Tuple[int, int, int, float]]]:
    """Generate Morris OAT trajectories in [0, 1]^dim.

    Returns:
      points_u: shape (M, dim) where M = n_trajectories * (dim + 1)
      steps: list of (idx_prev, idx_next, dim_changed, signed_delta)
    """
    rng = np.random.default_rng(seed)
    c0 = np.clip(np.asarray(center_u, dtype=np.float64), 0.0, 1.0)
    points: List[np.ndarray] = []
    steps: List[Tuple[int, int, int, float]] = []

    for r in range(max(1, int(n_trajectories))):
        if r == 0:
            cur = c0.copy()
        elif r == 1:
            # Anchored neighborhood around elite basin
            cur = np.clip(c0 + rng.uniform(-0.22, 0.22, size=dim), 0.05, 0.95)
        else:
            # Global interior random start to catch interactions away from center
            cur = rng.uniform(0.10, 0.90, size=dim)

        start_idx = len(points)
        points.append(cur.copy())
        perm = rng.permutation(dim)
        prev_idx = start_idx
        for d in perm:
            d_int = int(d)
            if cur[d_int] + delta <= 1.0:
                sgn = 1.0 if (cur[d_int] - delta < 0.0 or rng.random() >= 0.5) else -1.0
            else:
                sgn = -1.0
            step_d = sgn * delta
            nxt = cur.copy()
            nxt[d_int] = float(np.clip(cur[d_int] + step_d, 0.0, 1.0))
            actual_d = nxt[d_int] - cur[d_int]
            if abs(actual_d) < 1e-4:
                nxt[d_int] = float(np.clip(cur[d_int] - step_d, 0.0, 1.0))
                actual_d = nxt[d_int] - cur[d_int]
            nxt_idx = len(points)
            points.append(nxt)
            steps.append((prev_idx, nxt_idx, d_int, float(actual_d)))
            cur = nxt
            prev_idx = nxt_idx

    return np.vstack(points), steps


def analyze_morris_multichannel(
    keys: Sequence[str],
    steps: Sequence[Tuple[int, int, int, float]],
    scores_list: Sequence[Dict[str, Any]],
    protected_keys: Optional[Sequence[str]] = None,
    min_active: int = 10,
    max_active: int = 22,
    rel_thresh: float = 0.04,
    abs_thresh: float = 1.2,
) -> Dict[str, Any]:
    """Compute multi-channel Morris mu* and sigma across (total, anti_clip, liveliness, stability_shape)
    to prevent cancellation blind spots & inverted-U mis-pruning. [Antigravity]"""
    dim = len(keys)
    ee_per_dim: List[List[float]] = [[] for _ in range(dim)]
    prot_set = set(protected_keys or [])

    def _chan_vec(sc: Dict[str, Any]) -> Tuple[float, float, float, float, bool]:
        d = sc.get("dimensions") or {}
        po = sc.get("pareto_objectives") or {}
        tot = float(sc.get("raw_total_score", sc.get("total_score", 0.0)))
        ac = float(d.get("anti_clip", 0.0))
        lv = float(d.get("liveliness", 0.0))
        ss = float(po.get("stability_shape", 0.58 * float(d.get("stability", 0.0)) + 0.42 * float(d.get("silhouette", 0.0))))
        disq = bool(sc.get("disqualified", False))
        return tot, ac, lv, ss, disq

    for i_prev, i_next, d_idx, actual_d in steps:
        if abs(actual_d) < 1e-4 or i_prev >= len(scores_list) or i_next >= len(scores_list):
            continue
        t0, a0, l0, s0, q0 = _chan_vec(scores_list[i_prev])
        t1, a1, l1, s1, q1 = _chan_vec(scores_list[i_next])
        inv_d = 1.0 / abs(actual_d)
        ee_tot = abs(t1 - t0) * inv_d
        ee_ac = abs(a1 - a0) * inv_d
        ee_lv = abs(l1 - l0) * inv_d
        ee_ss = abs(s1 - s0) * inv_d
        ee = max(ee_tot, 0.85 * ee_ac, 0.85 * ee_lv, 0.85 * ee_ss)
        if q0 != q1:
            ee += 25.0  # Flipping a hard gate proves high physical sensitivity!
        ee_per_dim[d_idx].append(float(ee))

    stats: List[Dict[str, Any]] = []
    for i, k in enumerate(keys):
        arr = np.asarray(ee_per_dim[i], dtype=np.float64)
        mu_star = float(arr.mean()) if arr.size > 0 else 0.0
        sigma = float(arr.std(ddof=1)) if arr.size >= 2 else 0.0
        activity = mu_star + 0.5 * sigma
        stats.append({
            "key": k,
            "mu_star": round(mu_star, 3),
            "sigma": round(sigma, 3),
            "activity": round(activity, 3),
            "protected": k in prot_set,
        })

    max_act = max((s["activity"] for s in stats), default=0.0)
    eff_thresh = max(float(abs_thresh), float(rel_thresh) * max_act)
    ranked = sorted(stats, key=lambda x: (x["protected"], x["activity"]), reverse=True)

    active_set: set[str] = set()
    # Always keep protected anchors first
    for s in ranked:
        if s["protected"]:
            active_set.add(s["key"])
    # Keep dimensions passing the activity floor up to max_active
    by_act = sorted(stats, key=lambda x: x["activity"], reverse=True)
    for s in by_act:
        if len(active_set) >= max(max_active, len(prot_set)):
            break
        if s["key"] in active_set:
            continue
        if s["activity"] >= eff_thresh:
            active_set.add(s["key"])
    # Enforce min_active floor
    target_min = min(dim, max(1, int(min_active)))
    for s in by_act:
        if len(active_set) >= target_min:
            break
        active_set.add(s["key"])

    active_keys = [k for k in keys if k in active_set]
    frozen_keys = [k for k in keys if k not in active_set]
    return {
        "active_keys": active_keys,
        "frozen_keys": frozen_keys,
        "eff_threshold": round(eff_thresh, 3),
        "max_activity": round(max_act, 3),
        "dim_stats": by_act,
    }


# =============================================================================
# 3. Full-Covariance CMA-ES (Hansen 2016, Pure NumPy, Normalized [0, 1]^D)
# =============================================================================

def _reflect_to_unit_box(x: np.ndarray) -> np.ndarray:
    """Smoothly reflect out-of-box samples into [0, 1]^D instead of piling up on hard walls."""
    y = np.asarray(x, dtype=np.float64).copy()
    for _ in range(4):
        lo = y < 0.0
        hi = y > 1.0
        if not np.any(lo) and not np.any(hi):
            break
        y[lo] = -y[lo]
        y[hi] = 2.0 - y[hi]
    return np.clip(y, 0.0, 1.0)


class FullCmaEs:
    """Standard Full-Covariance CMA-ES (maximize scalar objective) in normalized [0, 1]^D space.

    For D = 10..35, full O(D^2) covariance eigendecomposition takes < 0.1 ms in NumPy while
    accurately rotating the search ellipsoid along oblique coupled physics-collider valleys.
    """

    def __init__(
        self,
        dim: int,
        mean: np.ndarray,
        sigma: float = 0.22,
        popsize: int = 16,
        seed: int = 42,
        lo_box: Optional[np.ndarray] = None,
        hi_box: Optional[np.ndarray] = None,
    ):
        self.dim = max(1, int(dim))
        self.rng = np.random.default_rng(seed)
        self.lo_box = np.zeros(self.dim, dtype=np.float64) if lo_box is None else np.clip(np.asarray(lo_box, dtype=np.float64), 0.0, 1.0)
        self.hi_box = np.ones(self.dim, dtype=np.float64) if hi_box is None else np.clip(np.asarray(hi_box, dtype=np.float64), 0.0, 1.0)
        self.box_span = np.maximum(1e-4, self.hi_box - self.lo_box)

        self.init_sigma = float(np.clip(sigma, 0.04, 0.40))
        self.popsize = max(6, int(popsize))
        self.mu = max(2, self.popsize // 2)

        raw_w = np.array([math.log(self.mu + 0.5) - math.log(i + 1) for i in range(self.mu)], dtype=np.float64)
        self.weights = raw_w / np.sum(raw_w)
        self.mu_eff = float(1.0 / np.sum(self.weights ** 2))

        n = float(self.dim)
        self.cc = (4.0 + self.mu_eff / n) / (n + 4.0 + 2.0 * self.mu_eff / n)
        self.cs = (self.mu_eff + 2.0) / (n + self.mu_eff + 5.0)
        self.c1 = 2.0 / (((n + 1.3) ** 2) + self.mu_eff)
        self.cmu = min(
            1.0 - self.c1,
            2.0 * (self.mu_eff - 2.0 + 1.0 / self.mu_eff) / (((n + 2.0) ** 2) + self.mu_eff),
        )
        self.damps = 1.0 + 2.0 * max(0.0, math.sqrt((self.mu_eff - 1.0) / (n + 1.0)) - 1.0) + self.cs
        self.chi_n = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

        self.best_u = np.clip(np.asarray(mean, dtype=np.float64), self.lo_box, self.hi_box).copy()
        self.best_fit = -1e18
        self.restarts = 0
        self._reset_state(self.best_u, self.init_sigma)

    def _reset_state(self, center_u: np.ndarray, sigma: float) -> None:
        self.mean = np.clip(np.asarray(center_u, dtype=np.float64), self.lo_box, self.hi_box).copy()
        self.sigma = float(np.clip(sigma, 0.03, 0.40))
        self.pc = np.zeros(self.dim, dtype=np.float64)
        self.ps = np.zeros(self.dim, dtype=np.float64)
        self.C = np.eye(self.dim, dtype=np.float64)
        self.B = np.eye(self.dim, dtype=np.float64)
        self.D = np.ones(self.dim, dtype=np.float64)
        self.invsqrtC = np.eye(self.dim, dtype=np.float64)
        self.gen = 0
        self.stagnant_gens = 0
        self._last_raw: List[np.ndarray] = []

    def _map_to_local(self, u: np.ndarray) -> np.ndarray:
        return (u - self.lo_box) / self.box_span

    def _map_from_local(self, z_unit: np.ndarray) -> np.ndarray:
        return self.lo_box + _reflect_to_unit_box(z_unit) * self.box_span

    def ask(self, n: Optional[int] = None) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Sample n points. Returns list of (clamped_u_in_global_unit, raw_local_unit_x)."""
        cnt = self.popsize if n is None else max(1, int(n))
        m_loc = self._map_to_local(self.mean)
        out: List[Tuple[np.ndarray, np.ndarray]] = []
        # Antithetic pairing (z, -z) lowers Monte-Carlo gradient variance on small populations
        half = (cnt + 1) // 2
        zs = self.rng.standard_normal((half, self.dim))
        for i in range(cnt):
            z = zs[i // 2] if (i % 2 == 0) else -zs[i // 2]
            step = self.B @ (self.D * z)
            x_raw_loc = m_loc + self.sigma * step
            u_global = self._map_from_local(x_raw_loc)
            out.append((u_global, x_raw_loc))
        return out

    def tell(self, samples: Sequence[Tuple[np.ndarray, np.ndarray]], fitnesses: Sequence[float]) -> None:
        if len(samples) < 2 or len(samples) != len(fitnesses):
            return
        self.gen += 1
        n = self.dim
        m_old = self._map_to_local(self.mean)

        # Mild out-of-box quadratic penalty prevents mean drift outside [0, 1]^D
        eff_fits: List[Tuple[float, int]] = []
        improved = False
        for idx, ((u_g, x_raw_loc), f_val) in enumerate(zip(samples, fitnesses)):
            fv = float(f_val) if math.isfinite(f_val) else -1e9
            if fv > self.best_fit + 1e-4:
                self.best_fit = fv
                self.best_u = u_g.copy()
                improved = True
            excess = np.maximum(0.0, -x_raw_loc) + np.maximum(0.0, x_raw_loc - 1.0)
            pen = float(np.sum(excess * excess)) * 12.0
            eff_fits.append((fv - pen, idx))

        if improved:
            self.stagnant_gens = 0
        else:
            self.stagnant_gens += 1

        eff_fits.sort(key=lambda t: t[0], reverse=True)
        k_mu = min(self.mu, len(eff_fits))
        w = self.weights[:k_mu]
        w = w / np.sum(w)

        # Use reflected-inside-box coordinates for stable covariance update
        sel_x = np.array([self._map_to_local(samples[idx][0]) for _, idx in eff_fits[:k_mu]], dtype=np.float64)
        m_new = np.clip(w @ sel_x, 0.0, 1.0)
        y_w = (m_new - m_old) / max(1e-9, self.sigma)

        self.ps = (1.0 - self.cs) * self.ps + math.sqrt(self.cs * (2.0 - self.cs) * self.mu_eff) * (self.invsqrtC @ y_w)
        ps_norm = float(np.linalg.norm(self.ps))
        hsig = 1.0 if (ps_norm / max(1e-12, math.sqrt(1.0 - (1.0 - self.cs) ** (2 * self.gen))) / self.chi_n) < (1.4 + 2.0 / (n + 1.0)) else 0.0
        self.pc = (1.0 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2.0 - self.cc) * self.mu_eff) * y_w

        y_sel = (sel_x - m_old.reshape(1, -1)) / max(1e-9, self.sigma)
        c_mu_mat = (y_sel.T * w.reshape(1, -1)) @ y_sel
        c1a = self.c1 * (1.0 - (1.0 - hsig * hsig) * self.cc * (2.0 - self.cc))
        self.C = (1.0 - c1a - self.cmu) * self.C + self.c1 * np.outer(self.pc, self.pc) + self.cmu * c_mu_mat
        self.C = 0.5 * (self.C + self.C.T)

        self.sigma *= math.exp((self.cs / self.damps) * (ps_norm / self.chi_n - 1.0))
        self.sigma = float(np.clip(self.sigma, 0.008, 0.45))
        self.mean = self.lo_box + m_new * self.box_span

        eigvals, B = np.linalg.eigh(self.C)
        eigvals = np.clip(eigvals, 1e-6, 1e6)
        self.B = B
        self.D = np.sqrt(eigvals)
        self.invsqrtC = (B * (1.0 / self.D).reshape(1, -1)) @ B.T

        # Auto-restart around best point if sigma collapses or covariance gets ill-conditioned
        cond = float(eigvals.max() / max(1e-12, eigvals.min()))
        if self.stagnant_gens >= 5 or self.sigma <= 0.012 or cond > 1e8:
            self.restarts += 1
            jitter = self.rng.normal(0.0, 0.04, size=self.dim) * self.box_span
            restart_c = np.clip(self.best_u + jitter, self.lo_box, self.hi_box)
            self._reset_state(restart_c, min(0.28, max(0.10, self.init_sigma * 0.80)))


# =============================================================================
# 4. Tri-Style Parallel Full CMA-ES Orchestrator (Preserves 3-Champion Diversity)
# =============================================================================

def scalarize_style_score(sc: Dict[str, Any], style: str) -> float:
    """Convert multi-objective cloth_scorer output into style-specific scalar fitness for Full CMA-ES."""
    d = sc.get("dimensions") or {}
    po = sc.get("pareto_objectives") or {}
    tot = float(sc.get("raw_total_score", sc.get("total_score", 0.0)))
    ac = float(d.get("anti_clip", 0.0))
    lv = float(d.get("liveliness", 0.0))
    st = float(d.get("stability", 0.0))
    ss = float(po.get("stability_shape", 0.58 * st + 0.42 * float(d.get("silhouette", 0.0))))
    disq_pen = -24.0 if sc.get("disqualified", False) else 0.0

    if style == "safe_anti_clip":
        live_pen = 0.0 if lv >= 65.0 else (lv - 65.0) * 1.4
        return 0.60 * ac + 0.25 * ss + 0.15 * lv + live_pen + disq_pen
    if style == "lively_flowing":
        clip_pen = 0.0 if ac >= 52.0 else (ac - 52.0) * 1.3
        stab_pen = 0.0 if st >= 60.0 else (st - 60.0) * 1.1
        return 0.55 * lv + 0.25 * ac + 0.20 * ss + clip_pen + stab_pen + disq_pen
    # Default: balanced_best
    return tot + disq_pen


class TriStyleCmaEsOrchestrator:
    """Runs 3 parallel FullCmaEs sub-populations (50% balanced / 25% safe / 25% lively) in one GPU batch.

    Supports both global coupled refinement (Round 1) and TuRBO-style multi-trust-region refinement
    (Round 2+, where each sub-population gets its own local trust box anchored on its respective champion).
    """

    STYLES = ("balanced", "safe_anti_clip", "lively_flowing")

    def __init__(
        self,
        dim: int,
        centers_by_style: Dict[str, np.ndarray],
        batch_size: int = 48,
        sigma: float = 0.22,
        seed: int = 42,
        boxes_by_style: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
    ):
        self.dim = max(1, int(dim))
        bs = max(18, int(batch_size))
        n_bal = max(8, int(round(bs * 0.50)))
        n_safe = max(5, int(round(bs * 0.25)))
        n_live = max(5, bs - n_bal - n_safe)
        self.quotas = {"balanced": n_bal, "safe_anti_clip": n_safe, "lively_flowing": n_live}

        default_c = centers_by_style.get("balanced", np.full(self.dim, 0.5, dtype=np.float64))
        self.engines: Dict[str, FullCmaEs] = {}
        for idx, st in enumerate(self.STYLES):
            c = centers_by_style.get(st, default_c)
            lo_b, hi_b = (boxes_by_style or {}).get(st, (None, None))
            self.engines[st] = FullCmaEs(
                dim=self.dim,
                mean=c,
                sigma=sigma,
                popsize=self.quotas[st],
                seed=seed + idx * 1009,
                lo_box=lo_b,
                hi_box=hi_b,
            )

    def ask_batch(self, total_n: int) -> List[Tuple[str, np.ndarray, np.ndarray]]:
        """Return list of (style, u_global, x_raw_local) summing to total_n."""
        n_req = max(1, int(total_n))
        # Scale quotas proportionally for the final partial batch
        q_sum = sum(self.quotas.values())
        alloc: Dict[str, int] = {}
        rem = n_req
        for i, st in enumerate(self.STYLES):
            if i == len(self.STYLES) - 1:
                alloc[st] = max(0, rem)
            else:
                k = max(1, int(round(n_req * self.quotas[st] / q_sum))) if rem > 0 else 0
                k = min(k, rem)
                alloc[st] = k
                rem -= k

        batch: List[Tuple[str, np.ndarray, np.ndarray]] = []
        for st in self.STYLES:
            k = alloc[st]
            if k <= 0:
                continue
            pts = self.engines[st].ask(k)
            for u_g, x_raw in pts:
                batch.append((st, u_g, x_raw))
        return batch

    def tell_batch(
        self,
        batch_meta: Sequence[Tuple[str, np.ndarray, np.ndarray]],
        scores_list: Sequence[Dict[str, Any]],
    ) -> None:
        by_style: Dict[str, Tuple[List[Tuple[np.ndarray, np.ndarray]], List[float]]] = {
            st: ([], []) for st in self.STYLES
        }
        for (st, u_g, x_raw), sc in zip(batch_meta, scores_list):
            if st not in by_style:
                continue
            fit = scalarize_style_score(sc, st)
            by_style[st][0].append((u_g, x_raw))
            by_style[st][1].append(fit)
        for st, (samps, fits) in by_style.items():
            if len(samps) >= 2:
                self.engines[st].tell(samps, fits)
# [Antigravity]
