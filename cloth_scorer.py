# -*- coding: utf-8 -*-
"""
Pluggable cloth physics scoring engine (v3.3.0 M2).

Loads calibrated JSON score profiles from:
  1. Built-in `<cloth_qa>/score_profiles/*.json`
  2. Optional user persistent override directory (env `CLOTH_QA_PROFILES_DIR`,
     explicit `user_profiles_dir`, or Blender Extension `.user` data folder)
     where same-id JSON overrides built-in templates and new JSON files register
     automatically without modifying code.
  3. Optional `custom_hook_py` escape hatch per profile for advanced post-adjustments.

Scores raw telemetry produced by `ClothQaRunner.exe --batch-eval` and seamlessly
upgrades the anti-clipping dimension when GPU 14-camera `gpu_visibility`
results are attached during Stage-2 finals.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


SCRIPT_DIR = Path(__file__).resolve().parent
BUILTIN_PROFILES_DIR = SCRIPT_DIR / "score_profiles"
_HOOK_CACHE: Dict[str, Callable[..., Any]] = {}


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def _score_lower_is_better(val: float, ok: float, bad: float) -> float:
    """100 when val <= ok, 0 when val >= bad, linear in between."""
    if bad <= ok:
        return 100.0 if val <= ok else 0.0
    if val <= ok:
        return 100.0
    if val >= bad:
        return 0.0
    return 100.0 * (bad - val) / (bad - ok)


def _score_band_trapezoid(
    val: float,
    sweet_min: float,
    sweet_max: float,
    low_zero: float,
    high_zero: float,
) -> float:
    """100 inside [sweet_min, sweet_max]; drops steeply below sweet_min (anti-iron)
    and smoothly above sweet_max (anti-wild)."""
    if sweet_min <= val <= sweet_max:
        return 100.0
    if val < sweet_min:
        if sweet_min <= low_zero:
            return 0.0
        if val <= low_zero:
            return 0.0
        t = (val - low_zero) / (sweet_min - low_zero)
        # Slightly convex drop so mild iron-board is noticeably penalized
        return 100.0 * (t ** 1.15)
    if high_zero <= sweet_max:
        return 0.0
    if val >= high_zero:
        return 0.0
    return 100.0 * (high_zero - val) / (high_zero - sweet_max)


def get_default_user_profiles_dir() -> Optional[Path]:
    """Locate persistent user score_profiles directory (env override or Blender extension user dir)."""
    env_dir = os.environ.get("CLOTH_QA_PROFILES_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    appdata = os.environ.get("APPDATA", "").strip()
    if not appdata:
        return None
    base = Path(appdata) / "Blender Foundation" / "Blender"
    if not base.exists():
        return None
    # Pick highest installed Blender version directory that has our extension user folder
    cand_versions = sorted(
        [p for p in base.iterdir() if p.is_dir()],
        key=lambda p: p.name,
        reverse=True,
    )
    for ver_dir in cand_versions:
        ext_user = ver_dir / "extensions" / ".user" / "user_default" / "nightreign_cloth_qa" / "score_profiles"
        if ext_user.exists():
            return ext_user
    if cand_versions:
        return cand_versions[0] / "extensions" / ".user" / "user_default" / "nightreign_cloth_qa" / "score_profiles"
    return None


def _is_valid_profile_json(data: Any) -> bool:
    return (
        isinstance(data, dict)
        and "id" in data
        and "dimension_weights" in data
        and "anti_clip" in data
        and "liveliness" in data
    )


def discover_profiles(
    builtin_dir: Optional[Path] = None,
    user_dir: Optional[Path] = None,
) -> Dict[str, Dict[str, Any]]:
    """Load all built-in profiles and overlay any user persistent JSON profiles."""
    b_dir = Path(builtin_dir) if builtin_dir else BUILTIN_PROFILES_DIR
    u_dir = Path(user_dir) if user_dir is not None else get_default_user_profiles_dir()

    profiles: Dict[str, Dict[str, Any]] = {}
    search_order: List[Tuple[str, Optional[Path]]] = [("builtin", b_dir), ("user", u_dir)]

    for source_tag, folder in search_order:
        if folder is None or not folder.exists():
            continue
        for jf in sorted(folder.glob("*.json")):
            try:
                with open(jf, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                continue
            if not _is_valid_profile_json(data):
                continue
            pid = str(data["id"]).strip()
            if not pid:
                continue
            data["_source"] = source_tag
            data["_path"] = str(jf.resolve())
            profiles[pid] = data
    return profiles


def load_profile(
    profile_ref: str,
    builtin_dir: Optional[Path] = None,
    user_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load a profile by id (e.g. 'regular_skirt') or direct path to a .json file."""
    ref_path = Path(profile_ref)
    if ref_path.suffix.lower() == ".json" and ref_path.exists():
        with open(ref_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not _is_valid_profile_json(data):
            raise ValueError(f"Invalid score profile JSON: {ref_path}")
        data["_source"] = "file"
        data["_path"] = str(ref_path.resolve())
        return data

    profiles = discover_profiles(builtin_dir=builtin_dir, user_dir=user_dir)
    if profile_ref in profiles:
        return profiles[profile_ref]
    raise KeyError(
        f"Score profile '{profile_ref}' not found. Available: {sorted(profiles.keys())}"
    )


def recommend_profile_id(cloth_name: str) -> str:
    """Heuristic default profile recommendation by cloth domain name."""
    s = (cloth_name or "").lower()
    if any(k in s for k in ("shoulder", "shawl", "capelet", "poncho", "肩披", "披肩", "短披风")):
        return "short_shawl"
    if any(k in s for k in ("veil", "ribbon", "scarf", "rear", "gauze", "纱", "飘带")):
        return "light_veil"
    if any(k in s for k in ("cape", "mantle", "cloak", "披风", "斗篷")):
        return "heavy_cape"
    return "regular_skirt"


def _load_custom_hook(hook_path_str: str, profile_path: Optional[str]) -> Optional[Callable[..., Any]]:
    if not hook_path_str:
        return None
    hp = Path(hook_path_str)
    if not hp.is_absolute() and profile_path:
        hp = Path(profile_path).resolve().parent / hp
    hp = hp.resolve()
    key = str(hp)
    if key in _HOOK_CACHE:
        return _HOOK_CACHE[key]
    if not hp.exists():
        raise FileNotFoundError(f"custom_hook_py not found: {hp}")
    spec = importlib.util.spec_from_file_location(f"cloth_qa_hook_{abs(hash(key))}", str(hp))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import custom_hook_py: {hp}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, "adjust_score", None)
    if not callable(fn):
        raise AttributeError(f"custom_hook_py '{hp}' must define callable adjust_score(scored, report, profile)")
    _HOOK_CACHE[key] = fn
    return fn


def _weighted_avg(pairs: List[Tuple[float, float]]) -> float:
    w_sum = sum(w for _, w in pairs if w > 0.0)
    if w_sum <= 1e-9:
        return 0.0
    return sum(v * w for v, w in pairs if w > 0.0) / w_sum


def _extract_idle_body_stats(cand_report: Optional[Dict[str, Any]]) -> Tuple[float, float]:
    """Return (idle_body_vis_per_frame, idle_body_hit_ratio) from per_clip if an idle clip exists."""
    if not isinstance(cand_report, dict):
        return 0.0, 0.0
    clips = cand_report.get("per_clip") or []
    idle_frames = 0
    idle_vis_sum = 0.0
    idle_hit_f = 0
    for c in clips:
        if not isinstance(c, dict):
            continue
        if bool(c.get("is_idle", False)) or str(c.get("name", "")) == "a000_000000":
            nf = max(0, int(c.get("frames", 0)))
            idle_frames += nf
            idle_vis_sum += float(c.get("body_coarse_vis_sum", 0.0))
            idle_hit_f += int(c.get("body_hit_frames", 0))
    if idle_frames <= 0:
        return 0.0, 0.0
    return idle_vis_sum / idle_frames, idle_hit_f / idle_frames


DEFAULT_CORE_CLIPS = ("a000_000000", "a000_020000", "a000_020300")


def _extract_top_clip_limb_stats(
    cand_report: Dict[str, Any],
    top_k: int = 3,
) -> Optional[Tuple[float, float]]:
    """Return (top_k_mean_limb_ratio, top_k_mean_limb_max_mm) across non-idle clips so long calm exam suites never dilute limb exposure P95 to 0. [Antigravity]"""
    clips = cand_report.get("per_clip") or []
    ratios: List[float] = []
    maxes: List[float] = []
    for c in clips:
        if not isinstance(c, dict):
            continue
        if bool(c.get("is_idle", False)) or str(c.get("name", "")) == "a000_000000":
            continue
        if "limb_exposure_ratio" not in c and "limb_exposure_max_mm" not in c:
            continue
        ratios.append(float(c.get("limb_exposure_ratio", 0.0)))
        maxes.append(float(c.get("limb_exposure_max_mm", 0.0)))
    if not ratios:
        return None
    k = max(1, min(int(top_k), len(ratios)))
    ratios.sort(reverse=True)
    maxes.sort(reverse=True)
    return sum(ratios[:k]) / k, sum(maxes[:k]) / k


def compute_crease_mesh_scale(
    static_measure: Optional[Dict[str, Any]] = None,
    cand_report: Optional[Dict[str, Any]] = None,
    authored_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[float, float]:
    """Compute gentle (disp_scale, sim_scale) normalizing localized sharp-crease edge thresholds by mesh density.
    Falls back to (1.0, 1.0) when vertex/particle metadata is absent. [Antigravity]
    """
    n_disp = 0
    n_sim = 0
    sources: List[Dict[str, Any]] = []
    for src in (static_measure, authored_meta, cand_report):
        if isinstance(src, dict):
            sources.append(src)
            ov_sub = src.get("overall")
            if isinstance(ov_sub, dict):
                sources.append(ov_sub)
            sm_sub = src.get("staticMeasure")
            if isinstance(sm_sub, dict):
                sources.append(sm_sub)
    for d in sources:
        if n_disp <= 0:
            v = d.get("num_disp_verts") or d.get("numDispVerts") or d.get("NumDispVerts") or 0
            try:
                n_disp = int(v)
            except (TypeError, ValueError):
                n_disp = 0
        if n_sim <= 0:
            v = d.get("num_particles") or d.get("numParticles") or d.get("NumParticles") or 0
            try:
                n_sim = int(v)
            except (TypeError, ValueError):
                n_sim = 0
        if n_disp > 0 and n_sim > 0:
            break

    disp_scale = _clamp(math.sqrt(n_disp / 1500.0), 0.35, 2.2) if n_disp > 0 else 1.0
    if n_sim > 0:
        sim_scale = _clamp(math.sqrt(n_sim / 400.0), 0.35, 2.2)
    elif n_disp > 0:
        sim_scale = disp_scale
    else:
        sim_scale = 1.0
    if n_disp <= 0 and n_sim > 0:
        disp_scale = sim_scale
    return float(disp_scale), float(sim_scale)


def _extract_top_clip_crease_stats(
    cand_report: Optional[Dict[str, Any]],
    top_k: int = 3,
) -> Optional[Dict[str, Any]]:
    """Return worst-K per-clip peak dihedral crease & hem-inversion stats so long calm exams never dilute local sharp folds. [Antigravity]"""
    if not isinstance(cand_report, dict):
        return None
    clips = cand_report.get("per_clip") or []
    rows: List[Dict[str, Any]] = []
    global_off = 0
    for c in clips:
        if not isinstance(c, dict):
            continue
        nf = max(0, int(c.get("frames", 0)))
        is_idle = bool(c.get("is_idle", False)) or str(c.get("name", "")) == "a000_000000"
        if not is_idle and ("disp_crease_peak_edges" in c or "sim_crease_peak_edges" in c):
            dp = int(c.get("disp_crease_peak_edges", 0) or 0)
            sp = int(c.get("sim_crease_peak_edges", 0) or 0)
            hi = float(c.get("hem_invert_max_mm", 0.0) or 0.0)
            rows.append({
                "clip": str(c.get("name", "")),
                "global_start": global_off,
                "global_end": global_off + max(0, nf - 1),
                "frames": nf,
                "disp_peak_edges": dp,
                "sim_peak_edges": sp,
                "hem_inv_max_mm": round(hi, 1),
                "_rank_key": dp + sp * 2.5 + hi * 0.15,
            })
        global_off += nf
    if not rows:
        return None
    rows.sort(key=lambda r: r["_rank_key"], reverse=True)
    k = max(1, min(int(top_k), len(rows)))
    top_rows = rows[:k]
    worst_clips = [
        {
            "clip": r["clip"],
            "global_start": r["global_start"],
            "global_end": r["global_end"],
            "disp_peak_edges": r["disp_peak_edges"],
            "sim_peak_edges": r["sim_peak_edges"],
            "hem_inv_max_mm": r["hem_inv_max_mm"],
        }
        for r in top_rows
    ]
    return {
        "hot_disp_crease_edges": round(sum(r["disp_peak_edges"] for r in top_rows) / k, 1),
        "hot_sim_crease_edges": round(sum(r["sim_peak_edges"] for r in top_rows) / k, 1),
        "max_disp_crease_edges": max(r["disp_peak_edges"] for r in rows),
        "max_sim_crease_edges": max(r["sim_peak_edges"] for r in rows),
        "max_hem_invert_mm": round(max(r["hem_inv_max_mm"] for r in rows), 1),
        "worst_clips": worst_clips,
    }


def _extract_weighted_clip_agg(
    cand_report: Dict[str, Any],
    clip_weights: Optional[Dict[str, float]],
) -> Optional[Tuple[float, float, float]]:
    """Compute (body_vis_pf, body_streak_ratio, cloth_vis_pf) weighted by per-clip weights."""
    if not clip_weights:
        return None
    clips = cand_report.get("per_clip") or []
    if not clips:
        return None
    w_frames = 0.0
    w_bvis = 0.0
    w_bstk = 0.0
    w_cvis = 0.0
    for c in clips:
        if not isinstance(c, dict):
            continue
        nf = max(0, int(c.get("frames", 0)))
        if nf <= 0:
            continue
        cname = str(c.get("name", ""))
        cw = max(0.0, float(clip_weights.get(cname, 1.0)))
        if cw <= 0.0:
            continue
        w_frames += nf * cw
        w_bvis += float(c.get("body_coarse_vis_sum", 0.0)) * cw
        w_bstk += float(c.get("body_streak_ge4_frames", 0.0)) * cw
        w_cvis += float(c.get("cloth_coarse_vis_sum", 0.0)) * cw
    if w_frames <= 1e-6:
        return None
    return w_bvis / w_frames, w_bstk / w_frames, w_cvis / w_frames


def _eval_core_clip_regression(
    cand_report: Dict[str, Any],
    auth_cand_report: Optional[Dict[str, Any]],
    gpu_visibility: Optional[Dict[str, Any]],
    authored_gpu: Optional[Dict[str, Any]],
    guard_cfg: Dict[str, Any],
    core_clips: Optional[List[str]],
    cloth_gpu_w: float,
) -> Tuple[float, List[str], List[str]]:
    """3A Core-Clip Regression Guard: mild regression -> linear penalty, severe regression -> hard gate failure."""
    if not guard_cfg or not bool(guard_cfg.get("enabled", True)):
        return 0.0, [], []
    if str(cand_report.get("id", "")) == "authored" or not isinstance(auth_cand_report, dict):
        return 0.0, [], []

    core_set = set(core_clips) if core_clips else set(DEFAULT_CORE_CLIPS)
    warn_ratio = float(guard_cfg.get("warn_ratio", 1.35))
    fail_ratio = float(guard_cfg.get("fail_ratio", 1.85))
    min_abs_b = float(guard_cfg.get("min_abs_body_cm2", 10.0))
    min_abs_c = float(guard_cfg.get("min_abs_cloth_cm2", 10.0))
    min_abs_g = float(guard_cfg.get("min_abs_gpu_score", 12.0))

    c_map = {str(c.get("name", "")): c for c in (cand_report.get("per_clip") or []) if isinstance(c, dict)}
    a_map = {str(c.get("name", "")): c for c in (auth_cand_report.get("per_clip") or []) if isinstance(c, dict)}
    g_map = (gpu_visibility.get("per_clip") or {}) if isinstance(gpu_visibility, dict) else {}
    ag_map = (authored_gpu.get("per_clip") or {}) if isinstance(authored_gpu, dict) else {}

    penalty = 0.0
    hard_fails: List[str] = []
    notes: List[str] = []

    for cname in sorted(core_set):
        cc = c_map.get(cname)
        ac = a_map.get(cname)
        if cc is None or ac is None:
            continue
        nf_c = max(1, int(cc.get("frames", 1)))
        nf_a = max(1, int(ac.get("frames", 1)))
        cb = float(cc.get("body_coarse_vis_sum", 0.0)) / nf_c
        ab = float(ac.get("body_coarse_vis_sum", 0.0)) / nf_a
        cc_v = float(cc.get("cloth_coarse_vis_sum", 0.0)) / nf_c
        ac_v = float(ac.get("cloth_coarse_vis_sum", 0.0)) / nf_a

        # Check Track A body regression
        db = cb - ab
        if db >= min_abs_b and cb >= max(min_abs_b, ab * fail_ratio):
            hard_fails.append(f"基础动作回退（{cname} 穿身 {ab:.1f}→{cb:.1f} cm²/f）")
        elif db >= min_abs_b * 0.55 and cb >= max(min_abs_b * 0.55, ab * warn_ratio):
            frac = min(1.0, (db - min_abs_b * 0.55) / max(1.0, min_abs_b * 0.7))
            penalty += 4.0 + 6.0 * frac
            notes.append(f"{cname} 穿身略退({ab:.1f}→{cb:.1f})")

        # Check Track B cloth-cloth regression
        dc = cc_v - ac_v
        if dc >= min_abs_c and cc_v >= max(min_abs_c, ac_v * fail_ratio):
            hard_fails.append(f"基础动作回退（{cname} 互穿 {ac_v:.1f}→{cc_v:.1f} cm²/f）")
        elif dc >= min_abs_c * 0.55 and cc_v >= max(min_abs_c * 0.55, ac_v * warn_ratio):
            frac = min(1.0, (dc - min_abs_c * 0.55) / max(1.0, min_abs_c * 0.7))
            penalty += 3.5 + 5.5 * frac
            notes.append(f"{cname} 互穿略退({ac_v:.1f}→{cc_v:.1f})")

        # Check GPU 14-cam per-clip regression (Stage 2 finals truth)
        gc = g_map.get(cname)
        ga = ag_map.get(cname)
        if isinstance(gc, dict) and isinstance(ga, dict):
            gc_val = float(gc.get("mean_body_score", gc.get("mean_vis_score", 0.0))) + cloth_gpu_w * float(gc.get("mean_cloth_raw_score", 0.0))
            ga_val = float(ga.get("mean_body_score", ga.get("mean_vis_score", 0.0))) + cloth_gpu_w * float(ga.get("mean_cloth_raw_score", 0.0))
            dg = gc_val - ga_val
            if dg >= min_abs_g and gc_val >= max(min_abs_g, ga_val * fail_ratio):
                hard_fails.append(f"基础动作GPU回退（{cname} 14机位显眼度 {ga_val:.1f}→{gc_val:.1f}）")
            elif dg >= min_abs_g * 0.55 and gc_val >= max(min_abs_g * 0.55, ga_val * warn_ratio):
                frac = min(1.0, (dg - min_abs_g * 0.55) / max(1.0, min_abs_g * 0.7))
                penalty += 4.5 + 6.5 * frac
                notes.append(f"{cname} GPU略退({ga_val:.1f}→{gc_val:.1f})")

    return min(22.0, penalty), hard_fails, notes


def resolve_profile_with_baseline(
    profile: Dict[str, Any],
    authored_report: Optional[Dict[str, Any]] = None,
    static_measure: Optional[Dict[str, Any]] = None,
    stiff_probe: Optional[Dict[str, Any]] = None,
    loose_probe: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Instantiate a v3 skeleton profile by filling null model-sensitive thresholds from authored baseline
    (and optional staticMeasure / stiff / loose calibration probes). Explicit non-null values are ALWAYS preserved. [Antigravity]"""
    prof = copy.deepcopy(profile)
    schema_v = int(prof.get("schema_version", 2))
    if schema_v < 3:
        return prof

    auth_ov: Dict[str, Any] = {}
    if isinstance(authored_report, dict):
        auth_ov = authored_report["overall"] if isinstance(authored_report.get("overall"), dict) else authored_report

    rules = prof.get("auto_rules") or {}
    gates = prof.setdefault("hard_gates", {})
    ac = prof.setdefault("anti_clip", {})
    le = ac.setdefault("limb_exposure", {})
    lv = prof.setdefault("liveliness", {})
    st = prof.setdefault("stability", {})
    sh = prof.setdefault("silhouette", {})

    def _f(ov_d: Dict[str, Any], key: str, default: float) -> float:
        v = ov_d.get(key)
        return float(v) if v is not None else default

    # 1. Limb exposure scales (only when enabled)
    auth_limb_r = _f(auth_ov, "limb_exposure_ratio", 0.06)
    auth_limb_p95 = _f(auth_ov, "limb_exposure_p95_mm", 90.0)
    if le.get("ratio_ok") is None:
        le["ratio_ok"] = round(max(0.010, min(0.035, auth_limb_r * float(rules.get("limb_ratio_ok_scale", 0.45)))), 4)
    if le.get("ratio_bad") is None:
        le["ratio_bad"] = round(max(0.140, auth_limb_r * float(rules.get("limb_ratio_bad_scale", 1.65)) + 0.02), 4)
    if le.get("p95_mm_ok") is None:
        le["p95_mm_ok"] = round(max(15.0, min(45.0, auth_limb_p95 * float(rules.get("limb_p95_ok_scale", 0.40)))), 1)
    if le.get("p95_mm_bad") is None:
        bad_floor = float(rules.get("limb_p95_bad_floor_mm", 165.0))
        le["p95_mm_bad"] = round(max(bad_floor, auth_limb_p95 * 1.35 + 15.0), 1)
    if gates.get("max_limb_exposure_ratio") is None:
        gates["max_limb_exposure_ratio"] = round(max(0.16, auth_limb_r * 1.85 + 0.03), 4)
    if gates.get("max_limb_exposure_p95_mm") is None:
        gates["max_limb_exposure_p95_mm"] = round(max(165.0, auth_limb_p95 + 28.0), 1)

    # 2. Liveliness relative velocity (anti-slow-motion plastic)
    auth_rv = _f(auth_ov, "rel_vel_mean_mps", 0.90)
    if lv.get("rel_vel_ok_mps") is None:
        lv["rel_vel_ok_mps"] = round(max(0.22, auth_rv * float(rules.get("rel_vel_ok_scale", 0.75))), 3)
    if lv.get("rel_vel_bad_mps") is None:
        lv["rel_vel_bad_mps"] = round(max(0.10, auth_rv * float(rules.get("rel_vel_bad_scale", 0.35))), 3)

    # 3. Stability pop frames (transient teleport capture)
    auth_pop_r = _f(auth_ov, "pop_frame_ratio", 0.18)
    auth_pop_max = _f(auth_ov, "pop_max_mm", 280.0)
    if st.get("pop_ratio_ok") is None:
        st["pop_ratio_ok"] = round(max(0.03, auth_pop_r * float(rules.get("pop_ratio_ok_scale", 0.72))), 4)
    if st.get("pop_ratio_bad") is None:
        st["pop_ratio_bad"] = round(max(0.28, auth_pop_r * float(rules.get("pop_ratio_bad_scale", 1.55)) + 0.05), 4)
    if st.get("pop_max_ok_mm") is None:
        st["pop_max_ok_mm"] = round(max(120.0, min(280.0, auth_pop_max * float(rules.get("pop_max_ok_scale", 0.85)))), 1)
    if st.get("pop_max_bad_mm") is None:
        st["pop_max_bad_mm"] = round(max(360.0, auth_pop_max * float(rules.get("pop_max_bad_scale", 1.38)) + 30.0), 1)

    # 4. Silhouette dynamic area bulge & ring stretch/tear
    auth_da95 = _f(auth_ov, "dyn_area_p95_ratio", 1.25)
    auth_dz95 = _f(auth_ov, "dyn_zone_max_p95_ratio", 1.45)
    if sh.get("dyn_area_p95_ok") is None:
        ok_floor = float(rules.get("dyn_area_p95_abs_ok_floor", 1.20))
        sh["dyn_area_p95_ok"] = round(max(ok_floor, auth_da95 + float(rules.get("dyn_area_p95_ok_margin", 0.02))), 3)
    if sh.get("dyn_area_p95_bad") is None:
        bad_cap = float(rules.get("dyn_area_p95_abs_bad_cap", 2.10))
        est_bad = auth_da95 + float(rules.get("dyn_area_p95_bad_margin", 0.30))
        sh["dyn_area_p95_bad"] = round(max(sh["dyn_area_p95_ok"] + 0.16, min(bad_cap, est_bad)), 3)
    if sh.get("dyn_zone_max_p95_ok") is None:
        sh["dyn_zone_max_p95_ok"] = round(max(1.25, auth_dz95 + float(rules.get("dyn_zone_max_ok_margin", 0.04))), 3)
    if sh.get("dyn_zone_max_p95_bad") is None:
        sh["dyn_zone_max_p95_bad"] = round(max(sh["dyn_zone_max_p95_ok"] + 0.25, auth_dz95 + float(rules.get("dyn_zone_max_bad_margin", 0.45))), 3)

    auth_ring99 = _f(auth_ov, "ring_stretch_p99", 2.0)
    auth_ring_max = _f(auth_ov, "ring_stretch_max", 4.0)
    auth_tear = _f(auth_ov, "ring_tear_ratio", 0.02)
    if sh.get("ring_stretch_p99_ok") is None:
        sh["ring_stretch_p99_ok"] = round(max(1.30, auth_ring99 * float(rules.get("ring_stretch_ok_scale", 0.90))), 3)
    if sh.get("ring_stretch_p99_bad") is None:
        sh["ring_stretch_p99_bad"] = round(max(sh["ring_stretch_p99_ok"] + 0.45, auth_ring99 * float(rules.get("ring_stretch_bad_scale", 1.25)) + 0.20), 3)
    if sh.get("ring_tear_ok") is None:
        sh["ring_tear_ok"] = round(max(0.005, auth_tear * float(rules.get("ring_tear_ok_scale", 0.75))), 4)
    if sh.get("ring_tear_bad") is None:
        sh["ring_tear_bad"] = round(max(sh["ring_tear_ok"] + 0.04, auth_tear + float(rules.get("ring_tear_bad_add", 0.08))), 4)
    if gates.get("max_ring_tear_ratio") is None:
        gates["max_ring_tear_ratio"] = round(max(0.08, auth_tear + 0.075), 4)
    if gates.get("max_ring_stretch_max") is None:
        gates["max_ring_stretch_max"] = round(max(12.0, auth_ring_max * 1.45), 2)

    # 5. Optional staticMeasure geometry refinements (only tighten/adjust when obvious)
    if isinstance(static_measure, dict):
        gnd_clr = static_measure.get("hemGroundClearanceMm")
        if gnd_clr is not None and float(gnd_clr) > 180.0:
            sh["ground_excess_ok_mm"] = min(float(sh.get("ground_excess_ok_mm", 250.0)), 60.0)
            sh["ground_excess_bad_mm"] = min(float(sh.get("ground_excess_bad_mm", 800.0)), 220.0)
        # If stiff/loose probes were supplied during calibration, record diagnostic range metadata
        if isinstance(stiff_probe, dict) or isinstance(loose_probe, dict):
            prof["_calibration_probes"] = {
                "authored_swing_mm": round(_f(auth_ov, "lag_swing_mean_mm", 0.0), 1),
                "stiff_swing_mm": round(_f((stiff_probe or {}).get("overall") or {}, "lag_swing_mean_mm", 0.0), 1) if stiff_probe else None,
                "loose_swing_mm": round(_f((loose_probe or {}).get("overall") or {}, "lag_swing_mean_mm", 0.0), 1) if loose_probe else None,
                "loose_dyn_area_p95": round(_f((loose_probe or {}).get("overall") or {}, "dyn_area_p95_ratio", 1.0), 3) if loose_probe else None,
            }

    prof["_resolved_v3"] = True
    return prof


def score_candidate(
    cand_report: Dict[str, Any],
    profile: Dict[str, Any],
    gpu_visibility: Optional[Dict[str, Any]] = None,
    authored_overall: Optional[Dict[str, Any]] = None,
    authored_gpu: Optional[Dict[str, Any]] = None,
    clip_weights: Optional[Dict[str, float]] = None,
    core_clips: Optional[List[str]] = None,
    static_measure: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate a single candidate telemetry dict against a score profile.

    Parameters
    ----------
    cand_report:
        One item from `ClothQaRunner.exe --batch-eval` `results[]`, containing
        `id`, `ok`, `exploded`, `overall`, etc.
    profile:
        Loaded JSON profile dict.
    gpu_visibility:
        Optional GPU 14-camera visibility summary dict for Stage-2 finals.
    authored_overall:
        Optional authored baseline cand_report (or its `overall` dict). When supplied,
        anti-iron thresholds automatically adapt to short cloth domains or calm exam suites
        (e.g., Recluse casting) so valid pieces are never falsely disqualified while still
        blocking candidates that turn stiff relative to authored.
    authored_gpu:
        Optional authored baseline GPU visibility summary for static-collar noise separation.
    """
    ov = cand_report.get("overall") or {}
    total_frames = max(1, int(ov.get("total_frames", 1)))
    ok = bool(cand_report.get("ok", True))
    exploded = bool(cand_report.get("exploded", False)) or int(ov.get("nan_or_explode_frames", 0)) > 0

    auth_ov: Optional[Dict[str, Any]] = None
    auth_cand_report: Optional[Dict[str, Any]] = None
    if isinstance(authored_overall, dict):
        if "overall" in authored_overall and isinstance(authored_overall["overall"], dict):
            auth_cand_report = authored_overall
            auth_ov = authored_overall["overall"]
        else:
            auth_ov = authored_overall

    # Resolve v3 skeleton null fields dynamically against authored baseline (zero-cost no-op for v2 or pre-resolved profiles) [Antigravity]
    if int(profile.get("schema_version", 2)) >= 3 and not profile.get("_resolved_v3"):
        profile = resolve_profile_with_baseline(profile, auth_cand_report or auth_ov or cand_report, static_measure=static_measure)

    # --- Derived frame-normalized metrics (with optional weighted joint-exam clip aggregation) ---
    w_agg = _extract_weighted_clip_agg(cand_report, clip_weights)
    if w_agg is not None:
        body_vis_pf, body_streak_ratio, cloth_vis_pf = w_agg
    else:
        body_vis_pf = float(ov.get("body_coarse_vis_sum", 0.0)) / total_frames
        body_streak_ratio = float(ov.get("body_streak_ge4_frames", 0.0)) / total_frames
        cloth_vis_pf = float(ov.get("cloth_coarse_vis_sum", 0.0)) / total_frames
    body_vis_peak = float(ov.get("body_coarse_vis_peak", 0.0))
    has_cloth_hit_data = float(ov.get("cloth_coarse_vis_sum", 0.0)) > 0.0 or float(ov.get("cloth_hit_frames", 0.0)) > 0.0

    # Separate static resting collar/seam contact baseline (e.g. ShoulderCape 4-tri idle collar)
    # from real combat clipping so optimizer gradients focus on motion clipping without rewarding worse idle contact.
    eff_body_vis_pf = body_vis_pf
    eff_body_streak_ratio = body_streak_ratio
    auth_idle_b_pf, auth_idle_b_ratio = _extract_idle_body_stats(auth_cand_report)
    cand_idle_b_pf, _ = _extract_idle_body_stats(cand_report)
    if auth_idle_b_pf >= 1.5 and auth_idle_b_ratio >= 0.80:
        static_floor = min(cand_idle_b_pf, auth_idle_b_pf)
        eff_body_vis_pf = 0.35 * body_vis_pf + 0.65 * max(0.0, body_vis_pf - 0.85 * static_floor)
        # Re-estimate motion-only body streak ratio from non-idle clips whose per-frame vis exceeds 2.2x idle floor
        c_clips = cand_report.get("per_clip") or []
        mot_f = 0.0
        mot_sev_f = 0.0
        for cc in c_clips:
            if not isinstance(cc, dict) or bool(cc.get("is_idle", False)) or str(cc.get("name", "")) == "a000_000000":
                continue
            nf = max(1, int(cc.get("frames", 0)))
            cw = max(0.0, float(clip_weights.get(str(cc.get("name", "")), 1.0))) if clip_weights else 1.0
            if cw <= 0.0:
                continue
            mot_f += nf * cw
            c_pf = float(cc.get("body_coarse_vis_sum", 0.0)) / nf
            if c_pf > max(2.2 * auth_idle_b_pf, auth_idle_b_pf + 6.0):
                mot_sev_f += int(cc.get("body_streak_ge4_frames", 0)) * cw
        if mot_f > 0.0:
            eff_body_streak_ratio = 0.25 * body_streak_ratio + 0.75 * (mot_sev_f / mot_f)

    lag_mean = float(ov.get("lag_swing_mean_mm", 0.0))
    lr_lock = float(ov.get("lr_lock_ratio", 0.0))

    has_idle = bool(ov.get("has_idle_clip", False)) and (ov.get("idle_jitter_mean_mm") is not None)
    idle_jit = float(ov["idle_jitter_mean_mm"]) if has_idle else None
    jit_p95 = float(ov.get("jitter_spike_p95_mm", 0.0))
    turn_cross = float(ov.get("turn_cross_midline_ratio", 0.0))
    turn_rec = float(ov.get("turn_recovery_err_mm", 0.0))

    vis_stretch = float(ov.get("visual_stretch_p95_ratio", 1.0))
    fold_crease = float(ov.get("fold_crease_ratio", 0.0))
    hem_lift = float(ov.get("hem_lift_p95_mm", 0.0))
    ground_ex = float(ov.get("ground_pen_excess_max_mm", 0.0))
    rest_bulge_mean = float(ov.get("rest_bulge_mean_mm", 0.0))
    rest_bulge_p95 = float(ov.get("rest_bulge_p95_mm", 0.0))
    rest_indent_mean = float(ov.get("rest_indent_mean_mm", 0.0))
    rest_indent_max = float(ov.get("rest_indent_max_mm", 0.0))
    cloth_span_mm = float(ov.get("cloth_height_span_mm", 0.0))

    # v3.6 geometry/crease/inversion/local-bunching telemetry (graceful defaults for legacy v3.5 JSONs) [Antigravity]
    has_v36_geom = ("hem_invert_ratio" in ov) or ("sim_min_zone_area_p05" in ov) or ("sim_crease_ratio" in ov)
    hem_inv_ratio = float(ov.get("hem_invert_ratio", 0.0))
    hem_inv_max_mm = float(ov.get("hem_invert_max_mm", 0.0))
    sim_crease = float(ov.get("sim_crease_ratio", 0.0))
    has_disp_crease = ("disp_crease_ratio" in ov) and (ov.get("disp_crease_ratio") is not None)
    disp_crease = float(ov.get("disp_crease_ratio", 0.0)) if has_disp_crease else sim_crease
    eff_dihedral_crease = (0.68 * disp_crease + 0.32 * sim_crease) if has_disp_crease else sim_crease
    sim_zone_p05 = float(ov.get("sim_min_zone_area_p05", 1.0))
    disp_zone_p05 = float(ov.get("disp_min_zone_area_p05", sim_zone_p05))
    eff_zone_p05 = min(sim_zone_p05, disp_zone_p05) if ("disp_min_zone_area_p05" in ov) else sim_zone_p05
    bunch_frame_ratio = float(ov.get("sim_local_bunch_frame_ratio", 0.0))
    sim_ext_stretch = float(ov.get("sim_extreme_stretch_ratio", 0.0))
    disp_ext_stretch = float(ov.get("disp_extreme_stretch_ratio", 0.0))

    # v3.7 universal telemetry fields (graceful defaults for legacy v3.5/v3.6 JSONs) [Antigravity]
    has_v37_tel = ("dyn_area_p95_ratio" in ov) or ("ring_stretch_p99" in ov) or ("pop_frame_ratio" in ov) or ("limb_exposure_ratio" in ov)
    rel_vel_mps = float(ov.get("rel_vel_mean_mps", 0.0))
    pop_ratio = float(ov.get("pop_frame_ratio", 0.0))
    pop_max_mm = float(ov.get("pop_max_mm", 0.0))
    ring_stretch_p99 = float(ov.get("ring_stretch_p99", 1.0))
    ring_stretch_max = float(ov.get("ring_stretch_max", 1.0))
    ring_tear_ratio = float(ov.get("ring_tear_ratio", 0.0))
    dyn_area_p95 = float(ov.get("dyn_area_p95_ratio", 1.0))
    dyn_area_max = float(ov.get("dyn_area_max_ratio", 1.0))
    dyn_zone_max_p95 = float(ov.get("dyn_zone_max_p95_ratio", 1.0))
    limb_tel_enabled = bool(ov.get("limb_exposure_enabled", False))
    limb_ratio = float(ov.get("limb_exposure_ratio", 0.0))
    limb_p95_mm = float(ov.get("limb_exposure_p95_mm", 0.0))
    limb_max_mm = float(ov.get("limb_exposure_max_mm", 0.0))
    # v3.8 Track C same-domain self-intersection telemetry [Antigravity]
    has_self_hit = ("self_hit_area_cm2" in ov) or ("self_hit_frames" in ov)
    self_hit_ratio = float(ov.get("self_hit_ratio", 0.0))
    self_hit_area = float(ov.get("self_hit_area_cm2", 0.0))
    self_hit_peak = float(ov.get("self_hit_area_peak_cm2", 0.0))

    le_cfg = (profile.get("anti_clip") or {}).get("limb_exposure") or {}
    is_closed_hem = bool(static_measure.get("isClosedHem", True)) if isinstance(static_measure, dict) else True
    limb_active = (
        bool(le_cfg.get("enabled", False))
        and limb_tel_enabled
        and (not bool(le_cfg.get("require_closed_hem", False)) or is_closed_hem)
    )

    # --- Adaptive anti-iron & liveliness bounds anchored to authored baseline ---
    gates = profile.get("hard_gates") or {}
    lv = profile["liveliness"]
    eff_min_swing = float(gates["min_swing_mm"]) if gates.get("min_swing_mm") is not None else None
    eff_sweet_min = float(lv["swing_sweet_min_mm"])
    eff_sweet_max = float(lv["swing_sweet_max_mm"])
    eff_iron_zero = float(lv["swing_iron_zero_mm"])
    eff_wild_zero = float(lv["swing_wild_zero_mm"])
    adaptive_liveliness = False
    if auth_ov is not None:
        auth_sw = float(auth_ov.get("lag_swing_mean_mm", 0.0))
        if auth_sw > 1.0 and auth_sw < eff_sweet_min:
            adaptive_liveliness = True
            if eff_min_swing is not None:
                eff_min_swing = min(eff_min_swing, max(12.0, auth_sw * 0.62))
            eff_sweet_min = min(eff_sweet_min, max(16.0, auth_sw * 0.88))
            eff_iron_zero = min(eff_iron_zero, max(8.0, auth_sw * 0.45))
            eff_sweet_max = max(eff_sweet_min + max(25.0, auth_sw * 0.45), min(eff_sweet_max, max(eff_sweet_min + 35.0, auth_sw * 1.65)))
            eff_wild_zero = max(eff_sweet_max + 80.0, eff_wild_zero)
        elif auth_sw >= eff_sweet_min and eff_min_swing is not None:
            # Also guard high-swing veils/capes against losing >52% of authored swing to cheat anti-clip
            eff_min_swing = max(eff_min_swing, auth_sw * 0.48)

    # --- 1. Hard Gates ---
    gate_failures: List[str] = []
    if (not ok or exploded) and not gates.get("allow_exploded", False):
        gate_failures.append("物理爆炸或出现 NaN")

    if eff_min_swing is not None and lag_mean < eff_min_swing:
        gate_failures.append(f"疑似铁板（平均摆动 {lag_mean:.1f} mm < 下限 {eff_min_swing:.1f} mm）")

    max_idle_j = gates.get("max_idle_jitter_mm")
    if has_idle and max_idle_j is not None and idle_jit is not None and idle_jit > float(max_idle_j):
        gate_failures.append(f"站立狂抖（站立微抖 {idle_jit:.2f} mm > 上限 {float(max_idle_j):.2f} mm）")

    max_jit95 = gates.get("max_jitter_spike_p95_mm")
    if max_jit95 is not None and jit_p95 > float(max_jit95):
        gate_failures.append(f"高频抽搐（P95 抖动尖峰 {jit_p95:.1f} mm > 上限 {float(max_jit95):.1f} mm）")

    max_lr = gates.get("max_lr_lock_ratio")
    if max_lr is not None and lr_lock > float(max_lr):
        gate_failures.append(f"限位死锁（锁死率 {lr_lock * 100:.1f}% > 上限 {float(max_lr) * 100:.1f}%）")

    max_mid = gates.get("max_turn_cross_midline_ratio")
    if max_mid is not None and turn_cross > float(max_mid):
        gate_failures.append(f"急转卡中线（越线率 {turn_cross * 100:.1f}% > 上限 {float(max_mid) * 100:.1f}%）")

    max_bulge_mean = float(gates.get("max_rest_bulge_mean_mm", 11.0))
    max_bulge_p95 = float(gates.get("max_rest_bulge_p95_mm", 26.0))
    if rest_bulge_mean > max_bulge_mean or rest_bulge_p95 > max_bulge_p95:
        gate_failures.append(
            f"站立鼓包像气球（静息外凸均值 {rest_bulge_mean:.1f}mm/上限{max_bulge_mean:.0f}mm, P95 {rest_bulge_p95:.1f}mm/上限{max_bulge_p95:.0f}mm）"
        )

    max_indent_mean = float(gates.get("max_rest_indent_mean_mm", 9.5))
    if rest_indent_mean > max_indent_mean:
        gate_failures.append(f"站立轮廓内塌（静息内陷均值 {rest_indent_mean:.1f}mm > 上限 {max_indent_mean:.0f}mm）")

    if has_v36_geom:
        max_hinv = gates.get("max_hem_invert_ratio")
        if max_hinv is not None:
            eff_max_hinv = float(max_hinv)
            if auth_ov is not None and "hem_invert_ratio" in auth_ov:
                auth_hinv = float(auth_ov.get("hem_invert_ratio", 0.0))
                eff_max_hinv = max(eff_max_hinv, auth_hinv * 1.65 + 0.02)
            if hem_inv_ratio > eff_max_hinv:
                gate_failures.append(f"下摆严重反卷（反卷率 {hem_inv_ratio * 100:.1f}% > 上限 {eff_max_hinv * 100:.1f}%）")

        min_zp05 = gates.get("min_zone_area_p05")
        if min_zp05 is not None:
            eff_min_z = float(min_zp05)
            if auth_ov is not None and "sim_min_zone_area_p05" in auth_ov:
                auth_z = min(
                    float(auth_ov.get("sim_min_zone_area_p05", 1.0)),
                    float(auth_ov.get("disp_min_zone_area_p05", 1.0)),
                )
                eff_min_z = min(eff_min_z, max(0.38, auth_z - 0.12))
                max_drop = gates.get("max_zone_area_drop_vs_authored")
                if max_drop is not None and str(cand_report.get("id", "")) != "authored":
                    if (auth_z - eff_zone_p05) > float(max_drop):
                        gate_failures.append(
                            f"单侧局部揉团严重（最差区面积比 {eff_zone_p05 * 100:.1f}%，相对原档 {auth_z * 100:.1f}% 暴跌 {(auth_z - eff_zone_p05) * 100:.1f}%）"
                        )
            if eff_zone_p05 < eff_min_z:
                gate_failures.append(f"局部揉成一团（最差区面积保留率 P05={eff_zone_p05 * 100:.1f}% < 下限 {eff_min_z * 100:.1f}%）")

    # v3.7 hard gates: dynamic balloon, horizontal ring tear, extreme pop, limb exposure [Antigravity]
    if has_v37_tel:
        max_pop_m = gates.get("max_pop_max_mm")
        if max_pop_m is not None and pop_max_mm > float(max_pop_m):
            gate_failures.append(f"极端偶发瞬跳（单帧峰值 {pop_max_mm:.1f} mm > 上限 {float(max_pop_m):.0f} mm）")

        max_da95 = gates.get("max_dyn_area_p95_ratio")
        max_damax = gates.get("max_dyn_area_max_ratio")
        max_dz95 = gates.get("max_dyn_zone_max_p95_ratio")
        if max_da95 is not None and dyn_area_p95 > float(max_da95):
            gate_failures.append(f"动态气球鼓包（总面积 P95={dyn_area_p95:.2f}× > 上限 {float(max_da95):.2f}×）")
        elif max_damax is not None and dyn_area_max > float(max_damax):
            gate_failures.append(f"动态气球峰值爆吹（最大面积比 {dyn_area_max:.2f}× > 上限 {float(max_damax):.2f}×）")
        if max_dz95 is not None and dyn_zone_max_p95 > float(max_dz95):
            gate_failures.append(f"单区动态吹爆（单区面积 P95={dyn_zone_max_p95:.2f}× > 上限 {float(max_dz95):.2f}×）")

        max_rstr = gates.get("max_ring_stretch_max")
        if max_rstr is not None and ring_stretch_max > float(max_rstr):
            gate_failures.append(f"下摆横向琴弦撕裂（峰值拉长 {ring_stretch_max:.2f}× > 上限 {float(max_rstr):.1f}×）")
        max_rtear = gates.get("max_ring_tear_ratio")
        if max_rtear is not None and ring_tear_ratio > float(max_rtear):
            gate_failures.append(f"横向撕裂边过多（撕裂率 {ring_tear_ratio * 100:.1f}% > 上限 {float(max_rtear) * 100:.1f}%）")

        if limb_active:
            max_lr_exp = gates.get("max_limb_exposure_ratio")
            max_lp95 = gates.get("max_limb_exposure_p95_mm")
            if max_lr_exp is not None and limb_ratio > float(max_lr_exp):
                gate_failures.append(f"肢体大面积外露（外露率 {limb_ratio * 100:.1f}% > 上限 {float(max_lr_exp) * 100:.1f}%）")
            if max_lp95 is not None and limb_p95_mm > float(max_lp95):
                gate_failures.append(f"肢体外露深度超限（P95 外露 {limb_p95_mm:.1f} mm > 上限 {float(max_lp95):.0f} mm）")
            max_lworse = gates.get("max_limb_p95_worse_vs_authored_mm")
            if (
                max_lworse is not None
                and auth_ov is not None
                and str(cand_report.get("id", "")) != "authored"
                and auth_ov.get("limb_exposure_p95_mm") is not None
            ):
                auth_lp = float(auth_ov["limb_exposure_p95_mm"])
                if (limb_p95_mm - auth_lp) > float(max_lworse):
                    gate_failures.append(
                        f"相对原档露肢恶化严重（P95 外露 {auth_lp:.1f}→{limb_p95_mm:.1f} mm，恶化 +{limb_p95_mm - auth_lp:.1f} mm）"
                    )

    if has_self_hit:
        max_self_r = gates.get("max_self_hit_ratio")
        if max_self_r is not None and self_hit_ratio > float(max_self_r):
            gate_failures.append(f"同域布料严重自穿模（自穿帧率 {self_hit_ratio * 100:.1f}% > 上限 {float(max_self_r) * 100:.1f}%）")

    # 3A Core-Clip Regression Guard (prevents sacrificing Walk/Run/Sprint for flashy skills) [Antigravity]
    ac = profile["anti_clip"]
    gov_cfg = ac.get("gpu_override") or {}
    cloth_gpu_w = float(gov_cfg.get("cloth_gpu_weight", 0.35))
    core_reg_pen, core_reg_fails, core_reg_notes = _eval_core_clip_regression(
        cand_report=cand_report,
        auth_cand_report=auth_cand_report,
        gpu_visibility=gpu_visibility,
        authored_gpu=authored_gpu,
        guard_cfg=gates.get("core_clip_regression_guard") or {},
        core_clips=core_clips,
        cloth_gpu_w=cloth_gpu_w,
    )
    gate_failures.extend(core_reg_fails)

    # --- 2. Dimension 1: Anti-Clipping ---
    ac_w = ac.get("sub_weights") or {}
    s_b_pf = _score_lower_is_better(eff_body_vis_pf, float(ac["body_vis_per_frame_ok"]), float(ac["body_vis_per_frame_bad"]))
    s_b_pk = _score_lower_is_better(body_vis_peak, float(ac["body_vis_peak_ok"]), float(ac["body_vis_peak_bad"]))
    s_b_stk = _score_lower_is_better(eff_body_streak_ratio, float(ac["body_streak_ratio_ok"]), float(ac["body_streak_ratio_bad"]))
    s_c_pf = _score_lower_is_better(cloth_vis_pf, float(ac["cloth_vis_per_frame_ok"]), float(ac["cloth_vis_per_frame_bad"]))

    ac_parts: List[Tuple[float, float]] = [
        (s_b_pf, float(ac_w.get("body_vis_per_frame", 0.45))),
        (s_b_pk, float(ac_w.get("body_vis_peak", 0.18))),
        (s_b_stk, float(ac_w.get("body_streak_ratio", 0.17))),
    ]
    if has_cloth_hit_data:
        ac_parts.append((s_c_pf, float(ac_w.get("cloth_vis_per_frame", 0.20))))
    anti_clip_coarse = _weighted_avg(ac_parts)

    gpu_vis_dim: Optional[float] = None
    s_gcvar: Optional[float] = None
    s_gstreak: Optional[float] = None
    used_gpu_vis = False
    if gpu_visibility is not None and ac.get("gpu_override"):
        gov = ac["gpu_override"]
        g_per_clip = gpu_visibility.get("per_clip") if isinstance(gpu_visibility.get("per_clip"), dict) else None
        has_split = ("mean_body_score" in gpu_visibility) and ("mean_cloth_raw_score" in gpu_visibility)
        g_cvar: Optional[float] = None
        g_streak: Optional[float] = None
        if g_per_clip and clip_weights:
            wf_g = 0.0
            ws_g = 0.0
            wcvar_g = 0.0
            wstrk_g = 0.0
            has_pc_cvar = False
            has_pc_strk = False
            g_peak_eff = 0.0
            for cname, cg in g_per_clip.items():
                if not isinstance(cg, dict):
                    continue
                cw = max(0.0, float(clip_weights.get(cname, 1.0)))
                nf_c = max(1, int(cg.get("frames", 60)))
                if cw <= 0.0:
                    continue
                c_m = (
                    float(cg.get("mean_body_score", cg.get("mean_vis_score", 0.0)))
                    + cloth_gpu_w * float(cg.get("mean_cloth_raw_score", 0.0))
                ) if has_split else float(cg.get("mean_vis_score", 0.0))
                c_pk = (
                    float(cg.get("peak_body_score", cg.get("peak_vis_score", 0.0)))
                    + cloth_gpu_w * float(cg.get("peak_cloth_raw_score", 0.0))
                ) if has_split else float(cg.get("peak_vis_score", 0.0))
                wf_g += nf_c * cw
                ws_g += c_m * nf_c * cw
                if "cvar05_vis_score" in cg or "cvar05_body_score" in cg:
                    has_pc_cvar = True
                    c_cv = (
                        float(cg.get("cvar05_body_score", cg.get("cvar05_vis_score", 0.0)))
                        + cloth_gpu_w * float(cg.get("cvar05_cloth_raw_score", 0.0))
                    ) if has_split else float(cg.get("cvar05_vis_score", 0.0))
                    wcvar_g += c_cv * nf_c * cw
                if "streak_event_score" in cg or "streak_body_event_score" in cg:
                    has_pc_strk = True
                    c_st = (
                        float(cg.get("streak_body_event_score", cg.get("streak_event_score", 0.0)))
                        + cloth_gpu_w * float(cg.get("streak_cloth_raw_event_score", 0.0))
                    ) if has_split else float(cg.get("streak_event_score", 0.0))
                    wstrk_g += c_st * nf_c * cw
                if c_pk > g_peak_eff:
                    g_peak_eff = c_pk
            g_mean = (ws_g / wf_g) if wf_g > 0 else gpu_visibility.get("mean_vis_score")
            g_peak = g_peak_eff if wf_g > 0 else gpu_visibility.get("peak_vis_score")
            if wf_g > 0 and has_pc_cvar:
                g_cvar = wcvar_g / wf_g
            if wf_g > 0 and has_pc_strk:
                g_streak = wstrk_g / wf_g
        elif has_split:
            g_mean = float(gpu_visibility["mean_body_score"]) + cloth_gpu_w * float(gpu_visibility["mean_cloth_raw_score"])
            g_peak = max(
                float(gpu_visibility.get("peak_vis_score", 0.0)),
                float(gpu_visibility.get("peak_body_score", 0.0)) + cloth_gpu_w * float(gpu_visibility.get("peak_cloth_raw_score", 0.0)),
            )
            if "cvar05_body_score" in gpu_visibility:
                g_cvar = float(gpu_visibility["cvar05_body_score"]) + cloth_gpu_w * float(gpu_visibility.get("cvar05_cloth_raw_score", 0.0))
            if "streak_body_event_score" in gpu_visibility:
                g_streak = float(gpu_visibility["streak_body_event_score"]) + cloth_gpu_w * float(gpu_visibility.get("streak_cloth_raw_event_score", 0.0))
        else:
            g_mean = gpu_visibility.get("mean_vis_score", gpu_visibility.get("avg_frame_score"))
            g_peak = gpu_visibility.get("peak_vis_score", gpu_visibility.get("max_frame_score"))
            if "cvar05_vis_score" in gpu_visibility:
                g_cvar = float(gpu_visibility["cvar05_vis_score"])
            if "streak_event_score" in gpu_visibility:
                g_streak = float(gpu_visibility["streak_event_score"])

        # Backward-compatible fallback for legacy GPU JSONs missing cvar05 / streak_event_score [Antigravity]
        if g_cvar is None and gpu_visibility.get("p95_vis_score") is not None:
            g_cvar = float(gpu_visibility["p95_vis_score"])
        if g_streak is None and isinstance(gpu_visibility.get("top5_events"), list):
            tf_g = max(1, int(gpu_visibility.get("total_frames", total_frames)))
            ev_sum = 0.0
            for ev in gpu_visibility["top5_events"]:
                if isinstance(ev, dict) and int(ev.get("frames", ev.get("duration", 0))) >= 4:
                    ev_sum += float(ev.get("total_score", float(ev.get("peak_score", 0.0)) * int(ev.get("frames", 4)) * 0.5))
            g_streak = ev_sum / tf_g

        if g_mean is not None:
            eff_g_mean = float(g_mean)
            g_idle = gpu_visibility.get("idle_vis_score")
            g_mot = gpu_visibility.get("motion_mean_vis_score")
            a_idle = authored_gpu.get("idle_vis_score") if isinstance(authored_gpu, dict) else None
            if (not clip_weights) and (not has_split) and g_idle is not None and g_mot is not None:
                idle_ref_base = float(a_idle) if a_idle is not None else float(g_idle)
                if idle_ref_base >= 4.0:
                    static_g_floor = min(float(g_idle), idle_ref_base)
                    eff_g_mean = 0.35 * float(g_mean) + 0.65 * max(0.0, float(g_mot) - 0.85 * static_g_floor)
            elif g_idle is not None:
                idle_ref_base = float(a_idle) if a_idle is not None else float(g_idle)
                if idle_ref_base >= 4.0:
                    static_g_floor = min(float(g_idle), idle_ref_base)
                    eff_g_mean = 0.35 * float(g_mean) + 0.65 * max(0.0, float(g_mean) - 0.85 * static_g_floor)
            g_ok = float(gov["gpu_score_ok"])
            g_bad = float(gov["gpu_score_bad"])
            s_gm = _score_lower_is_better(eff_g_mean, g_ok, g_bad)
            gv_parts: List[Tuple[float, float]] = [(s_gm, 0.46)]
            if g_cvar is not None:
                cv_ok = float(gov.get("gpu_cvar_ok", g_ok * 2.5))
                cv_bad = float(gov.get("gpu_cvar_bad", min(float(gov.get("gpu_peak_bad", g_bad * 2.3)), g_bad * 2.0)))
                s_gcvar = _score_lower_is_better(float(g_cvar), cv_ok, cv_bad)
                gv_parts.append((s_gcvar, 0.22))
            if g_streak is not None:
                st_ok = float(gov.get("gpu_streak_ok", min(0.8, g_ok * 0.15)))
                st_bad = float(gov.get("gpu_streak_bad", max(18.0, g_bad * 0.40)))
                s_gstreak = _score_lower_is_better(float(g_streak), st_ok, st_bad)
                gv_parts.append((s_gstreak, 0.22))
            if g_peak is not None:
                s_gp = _score_lower_is_better(float(g_peak), float(gov["gpu_peak_ok"]), float(gov["gpu_peak_bad"]))
                gv_parts.append((s_gp, 0.10))
            gpu_vis_dim = _weighted_avg(gv_parts)
            bw = _clamp(float(gov.get("blend_weight", 0.75)), 0.0, 1.0)
            clip_hit_score = bw * gpu_vis_dim + (1.0 - bw) * anti_clip_coarse
            used_gpu_vis = True
        else:
            clip_hit_score = anti_clip_coarse
    else:
        clip_hit_score = anti_clip_coarse

    # v3.7 Ironclad Anti-Dilution Rule: limb_exposure sits OUTSIDE gpu_override so 14-cam 75% weight NEVER dilutes exposed feet!
    # v3.8.1 Anti-Long-Suite P95 Dilution Fix: blend per-clip worst-K limb ratio & depth when joint exams dilute global P95 near 0 mm. [Antigravity]
    s_limb_exp: Optional[float] = None
    if limb_active:
        s_le_r = _score_lower_is_better(limb_ratio, float(le_cfg.get("ratio_ok", 0.03)), float(le_cfg.get("ratio_bad", 0.16)))
        s_le_p = _score_lower_is_better(limb_p95_mm, float(le_cfg.get("p95_mm_ok", 35.0)), float(le_cfg.get("p95_mm_bad", 165.0)))
        hot_limb = _extract_top_clip_limb_stats(cand_report, top_k=3)
        if hot_limb is not None:
            hot_r, hot_m = hot_limb
            s_le_hr = _score_lower_is_better(hot_r, float(le_cfg.get("hot_ratio_ok", 0.04)), float(le_cfg.get("hot_ratio_bad", 0.30)))
            s_le_hm = _score_lower_is_better(hot_m, float(le_cfg.get("hot_max_mm_ok", 140.0)), float(le_cfg.get("hot_max_mm_bad", 650.0)))
            if limb_p95_mm < 5.0 and hot_r >= 0.05:
                # Global P95 was diluted into the 0-exposure tail by calm clips: route depth weight to worst-K active clips
                s_limb_exp = _weighted_avg([
                    (s_le_r, 0.25),
                    (s_le_hr, 0.45),
                    (s_le_hm, 0.30),
                ])
            else:
                s_limb_exp = _weighted_avg([
                    (s_le_r, 0.30),
                    (s_le_p, 0.30),
                    (s_le_hr, 0.24),
                    (s_le_hm, 0.16),
                ])
        else:
            s_limb_exp = _weighted_avg([
                (s_le_r, float(le_cfg.get("ratio_weight", 0.45))),
                (s_le_p, float(le_cfg.get("p95_weight", 0.55))),
            ])
        # Extra smooth penalty when limb_p95 worsens vs authored (catches mild +10mm exposed foot regression cleanly)
        if auth_ov is not None and auth_ov.get("limb_exposure_p95_mm") is not None and str(cand_report.get("id", "")) != "authored":
            d_lp = limb_p95_mm - float(auth_ov["limb_exposure_p95_mm"])
            if d_lp > 3.0:
                s_limb_exp = _clamp(s_limb_exp - (d_lp - 3.0) * 1.8)
        w_le = _clamp(float(le_cfg.get("weight_in_anti_clip", 0.28)), 0.0, 0.55)
        anti_clip_score = (1.0 - w_le) * clip_hit_score + w_le * s_limb_exp
    else:
        anti_clip_score = clip_hit_score

    anti_clip_score = _clamp(anti_clip_score - core_reg_pen)

    # --- 3. Dimension 2: Liveliness (Anti-Iron + v3.7 rel_vel anti-slow-motion-plastic) ---
    s_swing = _score_band_trapezoid(
        lag_mean,
        eff_sweet_min,
        eff_sweet_max,
        eff_iron_zero,
        eff_wild_zero,
    )
    s_lr = _score_lower_is_better(lr_lock, float(lv["lr_lock_ok"]), float(lv["lr_lock_bad"]))
    s_rel_vel: Optional[float] = None
    lv_parts: List[Tuple[float, float]] = [
        (s_swing, float(lv.get("swing_weight", 0.80))),
        (s_lr, float(lv.get("lr_lock_weight", 0.20))),
    ]
    rv_w = float(lv.get("rel_vel_weight", 0.0))
    if rv_w > 0.0 and ("rel_vel_mean_mps" in ov) and lv.get("rel_vel_ok_mps") is not None:
        rv_ok = float(lv["rel_vel_ok_mps"])
        rv_bad = float(lv.get("rel_vel_bad_mps", rv_ok * 0.45))
        # Higher rel_vel up to rv_ok is better (prevents overdamped underwater slow-mo plastic cheat)
        if rel_vel_mps >= rv_ok:
            s_rel_vel = 100.0
        elif rel_vel_mps <= rv_bad or rv_ok <= rv_bad:
            s_rel_vel = 0.0
        else:
            s_rel_vel = 100.0 * (rel_vel_mps - rv_bad) / (rv_ok - rv_bad)
        # Additional check: large swing with abnormally sluggish speed-to-swing ratio
        if lag_mean > 60.0 and (rel_vel_mps / max(0.05, lag_mean / 1000.0)) < 4.0:
            s_rel_vel = min(s_rel_vel, 55.0)
        lv_parts.append((s_rel_vel, rv_w))
    liveliness_score = _weighted_avg(lv_parts)

    # --- 4. Dimension 3: Stability (Anti-Jitter / Turn Reset + v3.7 Pop capture) ---
    st = profile["stability"]
    st_w = st.get("sub_weights") or {}
    st_parts: List[Tuple[float, float]] = []
    s_idle: Optional[float] = None
    if has_idle and idle_jit is not None:
        s_idle = _score_lower_is_better(idle_jit, float(st["idle_jitter_ok_mm"]), float(st["idle_jitter_bad_mm"]))
        st_parts.append((s_idle, float(st_w.get("idle_jitter", 0.35))))
    s_jit95 = _score_lower_is_better(jit_p95, float(st["jitter_p95_ok_mm"]), float(st["jitter_p95_bad_mm"]))
    s_tcross = _score_lower_is_better(turn_cross, float(st["turn_cross_ok_ratio"]), float(st["turn_cross_bad_ratio"]))
    s_trec = _score_lower_is_better(turn_rec, float(st["turn_recovery_ok_mm"]), float(st["turn_recovery_bad_mm"]))
    s_pop: Optional[float] = None
    if has_v37_tel and float(st_w.get("pop", 0.0)) > 0.0:
        s_pop_r = _score_lower_is_better(pop_ratio, float(st.get("pop_ratio_ok", 0.12)), float(st.get("pop_ratio_bad", 0.55)))
        s_pop_m = _score_lower_is_better(pop_max_mm, float(st.get("pop_max_ok_mm", 220.0)), float(st.get("pop_max_bad_mm", 460.0)))
        s_pop = 0.55 * s_pop_r + 0.45 * s_pop_m
        st_parts.append((s_pop, float(st_w["pop"])))
    st_parts.extend([
        (s_jit95, float(st_w.get("jitter_p95", 0.28))),
        (s_tcross, float(st_w.get("turn_cross", 0.24))),
        (s_trec, float(st_w.get("turn_recovery", 0.13))),
    ])
    stability_score = _weighted_avg(st_parts)

    # --- 5. Dimension 4: Silhouette Fidelity (v3.7 4-group orthogonal consolidation; v2 backward compatible) ---
    sh = profile["silhouette"]
    sh_w = sh.get("sub_weights") or {}
    sh_gw = sh.get("group_weights") if int(profile.get("schema_version", 2)) >= 3 else None

    s_vstr = _score_lower_is_better(vis_stretch, float(sh["vis_stretch_p95_ok"]), float(sh["vis_stretch_p95_bad"]))
    if sim_ext_stretch > 0.005 or disp_ext_stretch > 0.005:
        ext_r = max(sim_ext_stretch, disp_ext_stretch)
        s_vstr = 0.75 * s_vstr + 0.25 * _score_lower_is_better(ext_r, 0.005, 0.060)
    s_fold = _score_lower_is_better(fold_crease, float(sh.get("fold_crease_ok", 0.010)), float(sh.get("fold_crease_bad", 0.070)))

    hem_ok = float(sh["hem_lift_p95_ok_mm"])
    hem_bad = float(sh["hem_lift_p95_bad_mm"])
    if cloth_span_mm >= 120.0 and sh.get("hem_lift_span_ok_ratio") is not None:
        span_ok = cloth_span_mm * float(sh["hem_lift_span_ok_ratio"])
        span_bad = cloth_span_mm * float(sh.get("hem_lift_span_bad_ratio", float(sh["hem_lift_span_ok_ratio"]) * 2.1))
        hem_ok = max(80.0, min(hem_ok, span_ok))
        hem_bad = max(hem_ok + 120.0, min(hem_bad, span_bad))
    s_hem = _score_lower_is_better(hem_lift, hem_ok, hem_bad)
    s_gnd = _score_lower_is_better(ground_ex, float(sh["ground_excess_ok_mm"]), float(sh["ground_excess_bad_mm"]))

    s_hinv: Optional[float] = None
    s_zbunch: Optional[float] = None
    s_dih: Optional[float] = None
    s_dih_peak: Optional[float] = None
    crease_peak_diag: Optional[Dict[str, Any]] = None
    if has_v36_geom:
        s_hinv = _score_lower_is_better(hem_inv_ratio, float(sh.get("hem_invert_ok", 0.015)), float(sh.get("hem_invert_bad", 0.120)))
        z_ok = float(sh.get("zone_area_p05_ok", 0.75))
        z_bad = float(sh.get("zone_area_p05_bad", 0.48))
        s_z_area = _score_lower_is_better(1.0 - eff_zone_p05, 1.0 - z_ok, 1.0 - z_bad)
        s_z_fr = _score_lower_is_better(bunch_frame_ratio, float(sh.get("bunch_frame_ok", 0.06)), float(sh.get("bunch_frame_bad", 0.28)))
        s_zbunch = 0.65 * s_z_area + 0.35 * s_z_fr
        if auth_ov is not None and "sim_min_zone_area_p05" in auth_ov and str(cand_report.get("id", "")) != "authored":
            auth_z = min(
                float(auth_ov.get("sim_min_zone_area_p05", 1.0)),
                float(auth_ov.get("disp_min_zone_area_p05", 1.0)),
            )
            drop_z = auth_z - eff_zone_p05
            if drop_z > 0.025:
                s_zbunch = _clamp(s_zbunch - (drop_z - 0.025) * 650.0)
        s_dih_global = _score_lower_is_better(eff_dihedral_crease, float(sh.get("crease_dihedral_ok", 0.010)), float(sh.get("crease_dihedral_bad", 0.055)))
        # v3.8.1 Anti-Long-Suite Crease Dilution Fix: mesh-density-normalized worst-K per-clip peak sharp creases [Antigravity]
        crease_stats = _extract_top_clip_crease_stats(cand_report, top_k=3)
        if crease_stats is not None:
            disp_scale, sim_scale = compute_crease_mesh_scale(
                static_measure=static_measure,
                cand_report=cand_report,
                authored_meta=auth_cand_report,
            )
            hot_dp = float(crease_stats["hot_disp_crease_edges"])
            hot_sp = float(crease_stats["hot_sim_crease_edges"])
            max_dp = float(crease_stats["max_disp_crease_edges"])
            max_sp = float(crease_stats["max_sim_crease_edges"])
            disp_ok = float(sh.get("crease_peak_disp_ok", 25.0)) * disp_scale
            disp_bad = float(sh.get("crease_peak_disp_bad", 220.0)) * disp_scale
            sim_ok = float(sh.get("crease_peak_sim_ok", 10.0)) * sim_scale
            sim_bad = float(sh.get("crease_peak_sim_bad", 75.0)) * sim_scale
            s_cp_disp = _score_lower_is_better(hot_dp, disp_ok, disp_bad)
            s_cp_sim = _score_lower_is_better(hot_sp, sim_ok, sim_bad)
            s_cp_max = _score_lower_is_better(max_dp, disp_ok * 1.4, disp_bad * 1.35)
            s_dih_peak = 0.45 * s_cp_disp + 0.30 * s_cp_sim + 0.25 * s_cp_max
            # Smooth regression penalty if local peak creases worsen clearly vs authored baseline (no cliff jump at thr)
            auth_crease = _extract_top_clip_crease_stats(auth_cand_report, top_k=3) if str(cand_report.get("id", "")) != "authored" else None
            if auth_crease is not None:
                auth_hot = float(auth_crease["hot_disp_crease_edges"])
                d_hot = hot_dp - auth_hot
                thr = max(12.0 * disp_scale, auth_hot * 0.18)
                if d_hot > thr:
                    s_dih_peak = _clamp(s_dih_peak - (d_hot - thr) * 0.35)
            diluted_guarded = (eff_dihedral_crease < 0.015) and (
                hot_dp >= 35.0 * disp_scale
                or hot_sp >= 15.0 * sim_scale
                or max_dp >= 60.0 * disp_scale
                or max_sp >= 25.0 * sim_scale
            )
            if diluted_guarded:
                s_dih = 0.40 * s_dih_global + 0.60 * s_dih_peak
            else:
                s_dih = 0.70 * s_dih_global + 0.30 * s_dih_peak
            crease_peak_diag = {
                **crease_stats,
                "diluted_guarded": diluted_guarded,
                "mesh_disp_scale": round(disp_scale, 3),
                "mesh_sim_scale": round(sim_scale, 3),
                "global_dihedral_score": round(s_dih_global, 1),
                "crease_peak_score": round(s_dih_peak, 1),
            }
        else:
            s_dih = s_dih_global

    s_dyn_bulge: Optional[float] = None
    s_ring: Optional[float] = None
    if has_v37_tel:
        s_da = _score_lower_is_better(dyn_area_p95, float(sh.get("dyn_area_p95_ok", 1.35)), float(sh.get("dyn_area_p95_bad", 2.00)))
        s_dz = _score_lower_is_better(dyn_zone_max_p95, float(sh.get("dyn_zone_max_p95_ok", 1.55)), float(sh.get("dyn_zone_max_p95_bad", 2.55)))
        s_dyn_bulge = 0.62 * s_da + 0.38 * s_dz
        s_r99 = _score_lower_is_better(ring_stretch_p99, float(sh.get("ring_stretch_p99_ok", 2.0)), float(sh.get("ring_stretch_p99_bad", 4.5)))
        s_rt = _score_lower_is_better(ring_tear_ratio, float(sh.get("ring_tear_ok", 0.02)), float(sh.get("ring_tear_bad", 0.16)))
        s_ring = 0.55 * s_r99 + 0.45 * s_rt

    # v3.8 Track C same-domain self-intersection score [Antigravity]
    s_self_hit: Optional[float] = None
    if has_self_hit:
        s_sh_area = _score_lower_is_better(
            self_hit_area,
            float(sh.get("self_hit_area_ok_cm2", 0.5)),
            float(sh.get("self_hit_area_bad_cm2", 25.0)),
        )
        s_sh_ratio = _score_lower_is_better(
            self_hit_ratio,
            float(sh.get("self_hit_ratio_ok", 0.005)),
            float(sh.get("self_hit_ratio_bad", 0.15)),
        )
        s_self_hit = 0.60 * s_sh_area + 0.40 * s_sh_ratio

    if isinstance(sh_gw, dict):
        # v3.7/v3.8 4-group orthogonal consolidation (retires legacy fold_crease main weight) [Antigravity]
        area_sub: List[Tuple[float, float]] = []
        if s_zbunch is not None:
            area_sub.append((s_zbunch, 0.45))
        if s_dyn_bulge is not None:
            area_sub.append((s_dyn_bulge, 0.55))
        if rest_bulge_p95 > 0.5 or rest_bulge_mean > 0.2:
            s_bm = _score_lower_is_better(rest_bulge_mean, 2.0, max_bulge_mean + 2.0)
            s_bp = _score_lower_is_better(rest_bulge_p95, 5.0, max_bulge_p95 + 2.0)
            area_sub.append((0.45 * s_bm + 0.55 * s_bp, 0.35))
        if rest_indent_mean > 0.5 or rest_indent_max > 2.0:
            s_im = _score_lower_is_better(rest_indent_mean, 1.5, max_indent_mean + 2.0)
            area_sub.append((s_im, 0.25))
        g_area = _weighted_avg(area_sub) if area_sub else 100.0
        g_stretch = (0.45 * s_vstr + 0.55 * s_ring) if s_ring is not None else s_vstr
        if s_dih is not None and s_hinv is not None:
            g_crease = (
                _weighted_avg([(s_dih, 0.42), (s_hinv, 0.33), (s_self_hit, 0.25)])
                if s_self_hit is not None
                else _weighted_avg([(s_dih, 0.55), (s_hinv, 0.45)])
            )
        elif s_self_hit is not None:
            g_crease = 0.65 * s_fold + 0.35 * s_self_hit
        else:
            g_crease = s_fold
        g_hem_gnd = 0.72 * s_hem + 0.28 * s_gnd
        silhouette_score = _weighted_avg([
            (g_area, float(sh_gw.get("area_fidelity", 0.34))),
            (g_stretch, float(sh_gw.get("stretch_tear", 0.26))),
            (g_crease, float(sh_gw.get("crease_invert", 0.22))),
            (g_hem_gnd, float(sh_gw.get("hem_ground", 0.18))),
        ])
    else:
        # Legacy v2 profile path (100% backward compatible)
        sh_parts: List[Tuple[float, float]] = [
            (s_vstr, float(sh_w.get("vis_stretch", 0.30))),
            (s_fold, float(sh_w.get("fold_crease", 0.12))),
            (s_hem, float(sh_w.get("hem_lift", 0.30))),
            (s_gnd, float(sh_w.get("ground_excess", 0.10))),
        ]
        if has_v36_geom:
            sh_parts.append((s_hinv if s_hinv is not None else 100.0, float(sh_w.get("hem_invert", 0.12))))
            sh_parts.append((s_zbunch if s_zbunch is not None else 100.0, float(sh_w.get("zone_bunch", 0.16))))
            sh_parts.append((s_dih if s_dih is not None else 100.0, float(sh_w.get("crease_dihedral", 0.12))))
        if s_self_hit is not None:
            sh_parts.append((s_self_hit, float(sh_w.get("self_hit", 0.10))))
        if rest_bulge_p95 > 0.5 or rest_bulge_mean > 0.2:
            s_bm = _score_lower_is_better(rest_bulge_mean, 2.0, max_bulge_mean + 2.0)
            s_bp = _score_lower_is_better(rest_bulge_p95, 5.0, max_bulge_p95 + 2.0)
            sh_parts.append((0.45 * s_bm + 0.55 * s_bp, 0.32))
        if rest_indent_mean > 0.5 or rest_indent_max > 2.0:
            s_im = _score_lower_is_better(rest_indent_mean, 1.5, max_indent_mean + 2.0)
            sh_parts.append((s_im, 0.20))
        silhouette_score = _weighted_avg(sh_parts)

    # --- 6. Weighted Total & Disqualification Cap ---
    dw = profile["dimension_weights"]
    raw_total = _weighted_avg([
        (anti_clip_score, float(dw.get("anti_clip", 0.40))),
        (liveliness_score, float(dw.get("liveliness", 0.25))),
        (stability_score, float(dw.get("stability", 0.20))),
        (silhouette_score, float(dw.get("silhouette", 0.15))),
    ])

    disqualified = len(gate_failures) > 0
    cap = float(gates.get("disqualified_cap_score", 32.0))
    if exploded or not ok:
        total_score = 0.0
    elif disqualified:
        total_score = min(raw_total * 0.55, cap)
    else:
        total_score = raw_total

    # Grade label for human readability
    if disqualified:
        grade = "淘汰(红线)"
    elif total_score >= 80.0:
        grade = "优秀(S)"
    elif total_score >= 70.0:
        grade = "良好(A)"
    elif total_score >= 58.0:
        grade = "可用(B)"
    else:
        grade = "偏弱(C)"

    result: Dict[str, Any] = {
        "id": cand_report.get("id", ""),
        "profile_id": profile.get("id", ""),
        "profile_name": profile.get("name", ""),
        "total_score": round(_clamp(total_score), 2),
        "raw_total_score": round(_clamp(raw_total), 2),
        "grade": grade,
        "disqualified": disqualified,
        "gate_failures": gate_failures,
        "used_gpu_visibility": used_gpu_vis,
        "dimensions": {
            "anti_clip": round(_clamp(anti_clip_score), 2),
            "liveliness": round(_clamp(liveliness_score), 2),
            "stability": round(_clamp(stability_score), 2),
            "silhouette": round(_clamp(silhouette_score), 2),
        },
        "pareto_objectives": {
            "anti_clip": round(_clamp(anti_clip_score), 2),
            "liveliness": round(_clamp(liveliness_score), 2),
            "stability_shape": round(_clamp(0.58 * stability_score + 0.42 * silhouette_score), 2),
        },
        "breakdown": {
            "body_vis_per_frame_cm2": round(body_vis_pf, 2),
            "body_vis_per_frame_score": round(s_b_pf, 1),
            "body_vis_peak_score": round(s_b_pk, 1),
            "body_streak_ratio_score": round(s_b_stk, 1),
            "cloth_vis_per_frame_cm2": round(cloth_vis_pf, 2),
            "cloth_vis_per_frame_score": round(s_c_pf, 1) if has_cloth_hit_data else None,
            "gpu_vis_score": round(gpu_vis_dim, 1) if gpu_vis_dim is not None else None,
            "gpu_cvar_score": round(s_gcvar, 1) if s_gcvar is not None else None,
            "gpu_streak_event_score": round(s_gstreak, 1) if s_gstreak is not None else None,
            "limb_exposure_active": limb_active,
            "limb_exposure_score": round(s_limb_exp, 1) if s_limb_exp is not None else None,
            "swing_score": round(s_swing, 1),
            "lr_lock_score": round(s_lr, 1),
            "rel_vel_score": round(s_rel_vel, 1) if s_rel_vel is not None else None,
            "idle_jitter_score": round(s_idle, 1) if s_idle is not None else None,
            "jitter_p95_score": round(s_jit95, 1),
            "pop_score": round(s_pop, 1) if s_pop is not None else None,
            "turn_cross_score": round(s_tcross, 1),
            "turn_recovery_score": round(s_trec, 1),
            "vis_stretch_score": round(s_vstr, 1),
            "ring_stretch_score": round(s_ring, 1) if s_ring is not None else None,
            "dyn_bulge_score": round(s_dyn_bulge, 1) if s_dyn_bulge is not None else None,
            "fold_crease_score": round(s_fold, 1),
            "hem_lift_score": round(s_hem, 1),
            "hem_invert_score": round(s_hinv, 1) if s_hinv is not None else None,
            "zone_bunch_score": round(s_zbunch, 1) if s_zbunch is not None else None,
            "crease_dihedral_score": round(s_dih, 1) if s_dih is not None else None,
            "crease_peak_score": round(s_dih_peak, 1) if s_dih_peak is not None else None,
            "crease_peak_diagnostics": crease_peak_diag,
            "self_hit_score": round(s_self_hit, 1) if s_self_hit is not None else None,
            "self_hit_ratio": round(self_hit_ratio, 4) if has_self_hit else None,
            "self_hit_area_cm2": round(self_hit_area, 2) if has_self_hit else None,
            "ground_excess_score": round(s_gnd, 1),
            "core_regression_penalty": round(core_reg_pen, 2),
        },
        "notes": list(core_reg_notes),
    }

    # --- 7. Optional custom_hook_py escape hatch ---
    hook_path = profile.get("custom_hook_py")
    if hook_path:
        hook_fn = _load_custom_hook(str(hook_path), profile.get("_path"))
        if hook_fn is not None:
            patched = hook_fn(result, cand_report, profile)
            if isinstance(patched, dict):
                result = patched
                result["custom_hook_applied"] = str(hook_path)

    return result


def score_batch(
    results_list: List[Dict[str, Any]],
    profile: Dict[str, Any],
    gpu_vis_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Score a list of candidate reports and return them sorted best-first."""
    scored: List[Dict[str, Any]] = []
    for item in results_list:
        cid = str(item.get("id", ""))
        gvis = gpu_vis_by_id.get(cid) if gpu_vis_by_id else None
        scored.append(score_candidate(item, profile, gpu_visibility=gvis))
    scored.sort(key=lambda x: (not x["disqualified"], x["total_score"]), reverse=True)
    return scored


def _cli() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Score ClothQaRunner --batch-eval JSON using pluggable score profiles.")
    ap.add_argument("--input", required=True, help="Batch eval JSON (or calib_baseline_v330.json)")
    ap.add_argument("--profile", default="", help="Profile id or JSON path (empty = auto recommend per cloth)")
    ap.add_argument("--user-profiles-dir", default="", help="Optional user override profiles directory")
    ap.add_argument("--out", default="", help="Optional output scored JSON path")
    args = ap.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        raw = json.load(f)

    u_dir = Path(args.user_profiles_dir) if args.user_profiles_dir else None

    # Support either a single batch_eval report or multi-part calibration dict
    if isinstance(raw, dict) and "results" in raw:
        blocks = {str(raw.get("cloth", "cloth")): raw}
    elif isinstance(raw, dict):
        blocks = {k: v for k, v in raw.items() if isinstance(v, dict) and "results" in v}
    else:
        raise ValueError("Unsupported JSON format")

    summary_out: Dict[str, Any] = {}
    for label, blk in blocks.items():
        pid = args.profile.strip() or recommend_profile_id(str(blk.get("cloth", label)))
        prof = load_profile(pid, user_dir=u_dir)
        scored = score_batch(blk["results"], prof)
        summary_out[label] = {"profile_id": prof["id"], "profile_name": prof["name"], "scored": scored}
        print(f"\n=== {label} | 评分卡: {prof['name']} ({prof['id']}, source={prof.get('_source')}) ===")
        print(f"{'rank':<4} {'id':<12} {'total':>6} {'grade':<10} {'clip':>5} {'live':>5} {'stab':>5} {'shape':>5} {'红线/备注'}")
        for idx, s in enumerate(scored, 1):
            d = s["dimensions"]
            reason = "；".join(s["gate_failures"]) if s["gate_failures"] else "通过"
            if s.get("notes"):
                reason += " | " + "；".join(s["notes"])
            print(
                f"#{idx:<3} {s['id']:<12} {s['total_score']:6.2f} {s['grade']:<10} "
                f"{d['anti_clip']:5.1f} {d['liveliness']:5.1f} {d['stability']:5.1f} {d['silhouette']:5.1f} {reason}"
            )

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary_out, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
# [Antigravity]
