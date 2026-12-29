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

import importlib.util
import json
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
    if any(k in s for k in ("veil", "ribbon", "scarf", "rear", "gauze", "纱", "飘带")):
        return "light_veil"
    if any(k in s for k in ("cape", "mantle", "cloak", "披风", "斗篷")):
        if "shoulder" in s or "肩" in s:
            return "regular_skirt"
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


def score_candidate(
    cand_report: Dict[str, Any],
    profile: Dict[str, Any],
    gpu_visibility: Optional[Dict[str, Any]] = None,
    authored_overall: Optional[Dict[str, Any]] = None,
    authored_gpu: Optional[Dict[str, Any]] = None,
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

    # --- Derived frame-normalized metrics ---
    body_vis_pf = float(ov.get("body_coarse_vis_sum", 0.0)) / total_frames
    body_vis_peak = float(ov.get("body_coarse_vis_peak", 0.0))
    body_streak_ratio = float(ov.get("body_streak_ge4_frames", 0.0)) / total_frames
    cloth_vis_pf = float(ov.get("cloth_coarse_vis_sum", 0.0)) / total_frames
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
        mot_f = 0
        mot_sev_f = 0
        for cc in c_clips:
            if not isinstance(cc, dict) or bool(cc.get("is_idle", False)) or str(cc.get("name", "")) == "a000_000000":
                continue
            nf = max(1, int(cc.get("frames", 0)))
            mot_f += nf
            c_pf = float(cc.get("body_coarse_vis_sum", 0.0)) / nf
            if c_pf > max(2.2 * auth_idle_b_pf, auth_idle_b_pf + 6.0):
                mot_sev_f += int(cc.get("body_streak_ge4_frames", 0))
        if mot_f > 0:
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

    # --- 2. Dimension 1: Anti-Clipping ---
    ac = profile["anti_clip"]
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
    used_gpu_vis = False
    if gpu_visibility is not None and ac.get("gpu_override"):
        gov = ac["gpu_override"]
        g_mean = gpu_visibility.get("mean_vis_score", gpu_visibility.get("avg_frame_score"))
        g_peak = gpu_visibility.get("peak_vis_score", gpu_visibility.get("max_frame_score"))
        if g_mean is not None:
            eff_g_mean = float(g_mean)
            g_idle = gpu_visibility.get("idle_vis_score")
            g_mot = gpu_visibility.get("motion_mean_vis_score")
            a_idle = authored_gpu.get("idle_vis_score") if isinstance(authored_gpu, dict) else None
            if g_idle is not None and g_mot is not None:
                idle_ref_base = float(a_idle) if a_idle is not None else float(g_idle)
                if idle_ref_base >= 4.0:
                    static_g_floor = min(float(g_idle), idle_ref_base)
                    eff_g_mean = 0.35 * float(g_mean) + 0.65 * max(0.0, float(g_mot) - 0.85 * static_g_floor)
            s_gm = _score_lower_is_better(eff_g_mean, float(gov["gpu_score_ok"]), float(gov["gpu_score_bad"]))
            if g_peak is not None:
                s_gp = _score_lower_is_better(float(g_peak), float(gov["gpu_peak_ok"]), float(gov["gpu_peak_bad"]))
                gpu_vis_dim = 0.72 * s_gm + 0.28 * s_gp
            else:
                gpu_vis_dim = s_gm
            bw = _clamp(float(gov.get("blend_weight", 0.75)), 0.0, 1.0)
            anti_clip_score = bw * gpu_vis_dim + (1.0 - bw) * anti_clip_coarse
            used_gpu_vis = True
        else:
            anti_clip_score = anti_clip_coarse
    else:
        anti_clip_score = anti_clip_coarse

    # --- 3. Dimension 2: Liveliness (Anti-Iron) ---
    s_swing = _score_band_trapezoid(
        lag_mean,
        eff_sweet_min,
        eff_sweet_max,
        eff_iron_zero,
        eff_wild_zero,
    )
    s_lr = _score_lower_is_better(lr_lock, float(lv["lr_lock_ok"]), float(lv["lr_lock_bad"]))
    liveliness_score = _weighted_avg([
        (s_swing, float(lv.get("swing_weight", 0.80))),
        (s_lr, float(lv.get("lr_lock_weight", 0.20))),
    ])

    # --- 4. Dimension 3: Stability (Anti-Jitter / Turn Reset) ---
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
    st_parts.extend([
        (s_jit95, float(st_w.get("jitter_p95", 0.28))),
        (s_tcross, float(st_w.get("turn_cross", 0.24))),
        (s_trec, float(st_w.get("turn_recovery", 0.13))),
    ])
    stability_score = _weighted_avg(st_parts)

    # --- 5. Dimension 4: Silhouette Fidelity ---
    sh = profile["silhouette"]
    sh_w = sh.get("sub_weights") or {}
    s_vstr = _score_lower_is_better(vis_stretch, float(sh["vis_stretch_p95_ok"]), float(sh["vis_stretch_p95_bad"]))
    s_fold = _score_lower_is_better(fold_crease, float(sh["fold_crease_ok"]), float(sh["fold_crease_bad"]))
    s_hem = _score_lower_is_better(hem_lift, float(sh["hem_lift_p95_ok_mm"]), float(sh["hem_lift_p95_bad_mm"]))
    s_gnd = _score_lower_is_better(ground_ex, float(sh["ground_excess_ok_mm"]), float(sh["ground_excess_bad_mm"]))
    sh_parts: List[Tuple[float, float]] = [
        (s_vstr, float(sh_w.get("vis_stretch", 0.32))),
        (s_fold, float(sh_w.get("fold_crease", 0.16))),
        (s_hem, float(sh_w.get("hem_lift", 0.36))),
        (s_gnd, float(sh_w.get("ground_excess", 0.16))),
    ]
    if rest_bulge_p95 > 0.5 or rest_bulge_mean > 0.2:
        s_bm = _score_lower_is_better(rest_bulge_mean, 2.0, max_bulge_mean + 2.0)
        s_bp = _score_lower_is_better(rest_bulge_p95, 5.0, max_bulge_p95 + 2.0)
        sh_parts.append((0.45 * s_bm + 0.55 * s_bp, 0.32))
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
            "swing_score": round(s_swing, 1),
            "lr_lock_score": round(s_lr, 1),
            "idle_jitter_score": round(s_idle, 1) if s_idle is not None else None,
            "jitter_p95_score": round(s_jit95, 1),
            "turn_cross_score": round(s_tcross, 1),
            "turn_recovery_score": round(s_trec, 1),
            "vis_stretch_score": round(s_vstr, 1),
            "fold_crease_score": round(s_fold, 1),
            "hem_lift_score": round(s_hem, 1),
            "ground_excess_score": round(s_gnd, 1),
        },
        "notes": [],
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
