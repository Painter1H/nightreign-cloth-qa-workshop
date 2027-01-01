# -*- coding: utf-8 -*-
"""
Cloth Physics Auto-Evolution Engine (v3.3.0 M3 - AI CLI-First).

Pipeline:
  Stage 1 (Short Exam Screening):
    - Spawns persistent `ClothQaRunner.exe --batch-eval - --radar-stride 2` (16-core in-memory).
    - Evaluates `authored` anchor + 6D golden-knob space (default 150 trials) via
      Optuna 5.1.0 multi-objective TPE (`anti_clip`, `liveliness`, `stability_shape`)
      with automatic pure-NumPy evolutionary fallback if Optuna is unavailable.
    - Automatically enables speed-graded TransferMotion (gentle walk / strong sprint)
      + rapid-turn rotation escort while allowing free search back to 0.0.
    - STRICTLY forbids non-runtime/debug knobs (`AirDrag`, `CollidersEnable`, `LocalRangeEnable`).

  Stage 2 (Full Exam Finals + GPU 14-Camera Visibility):
    - Selects diverse top 12~16 finalists + `authored` anchor.
    - Runs exact 60Hz full-exam batch telemetry (`--radar-stride 1`).
    - Runs 1x base cache + parallel single-domain `--skip-static --radar` + 1x headless
      Blender GPU `gpu_visibility_scan.py` batch scan.
    - Re-scores every finalist with 75% true 14-camera GPU visibility + 25% geometry.

  Stage 3 (Pareto Top 3 Selection & Review Pack):
    - Picks 3 distinct non-iron champions:
        #1 稳健防穿 (safe_anti_clip)
        #2 均衡推荐 (balanced_best)
        #3 飘逸灵动 (lively_flowing)
    - Saves `<out_dir>/candidates.json` and `<out_dir>/review_summary.md`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as _dt
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import cloth_scorer as scorer
import cloth_opt_workflows as wf
import cloth_opt_samplers as opt_samplers

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except Exception:
    optuna = None  # type: ignore
    HAS_OPTUNA = False


def format_optimizer_backend(sampler_mode: str, has_optuna: bool, optuna_version: str = "") -> str:
    """Accurate backend tag so CMA-ES runs without Optuna are never mislabeled as pure numpy-evo-fallback. [Gemini-Web]"""
    sm = str(sampler_mode or "cmaes").strip().lower()
    if sm == "cmaes":
        if has_optuna:
            ver = optuna_version or (getattr(optuna, "__version__", "") if optuna is not None else "")
            return f"tri-cmaes+optuna-{ver}" if ver else "tri-cmaes+optuna"
        return "tri-cmaes(p1-numpy-fallback)"
    if has_optuna:
        ver = optuna_version or (getattr(optuna, "__version__", "") if optuna is not None else "")
        return f"optuna-{ver}" if ver else "optuna"
    return "numpy-evo-fallback"


# Strict runtime-writable whitelist (NEVER includes AirDrag / CollidersEnable / LocalRangeEnable)
FORBIDDEN_KEYS = {"air_drag", "airdrag", "colliders_enable", "collidersenable", "lr_enable", "local_range_enable", "localrangeenable"}

def _probe_blender_candidates() -> List[str]:
    cands: List[str] = []
    for drv in ("C", "D", "E", "F", "G", "H"):
        cands.append(rf"{drv}:\Program Files\Blender Foundation\Blender 5.2\blender.exe")
        cands.append(rf"{drv}:\Program Files\Blender Foundation\Blender 5.0\blender.exe")
        cands.append(rf"{drv}:\Program Files\Blender Foundation\Blender 4.5\blender.exe")
        cands.append(rf"{drv}:\Program Files\Blender Foundation\Blender 4.3\blender.exe")
        cands.append(rf"{drv}:\Program Files\Blender Foundation\Blender 4.2\blender.exe")
        cands.append(rf"{drv}:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe")
        cands.append(rf"{drv}:\Program Files\Steam\steamapps\common\Blender\blender.exe")
        cands.append(rf"{drv}:\SteamLibrary\steamapps\common\Blender\blender.exe")
    return cands

# 8D Macro Knob Search Bounds (Phase 1) + v3.7 Orthogonal Fine-Tuning Bounds (Phase 2 & 3) [Antigravity]
SEARCH_BOUNDS = {
    "one_minus_damp_log10": (math.log10(0.003), math.log10(0.060)),  # damping in [0.940, 0.997]
    "stretch_scale": (0.50, 2.20),
    "bend_scale": (0.35, 2.50),
    "lr_scale": (0.65, 1.65),
    "gravity_scale": (0.65, 1.45),
    "tm_max_blend": (0.00, 0.85),
    "tm_min_ratio": (0.08, 1.00),
    "tm_rot_max_blend": (0.00, 0.70),
}

FINE_SEARCH_BOUNDS = {
    # Group B: Anisotropic stiffness & creases (Phase 2)
    "vert_stiff_scale": (0.55, 2.20),
    "ring_stiff_scale": (0.45, 2.20),
    "tether_stiff_scale": (0.50, 2.40),
    "comp_len_scale": (0.65, 1.15),
    "bend_vert_scale": (0.40, 2.20),
    "bend_horiz_scale": (0.50, 2.40),
    "rest_curv_scale": (0.00, 1.35),
    # Group C: Depth & sector-adaptive LocalRange (Phase 2)
    "lr_depth_slope": (-0.35, 0.45),
    "lr_maxd_front_scale": (0.65, 1.55),
    "lr_maxd_side_scale": (0.65, 1.45),
    "lr_maxd_back_scale": (0.60, 1.40),
    "lr_minn_delta_mm": (-40.0, 30.0),
    "lr_maxn_delta_mm": (-35.0, 45.0),
    "lr_stiff_scale": (0.35, 1.00),
    # Group D: Domain-level cushion & friction (Phase 3)
    "particle_radius_delta_mm": (-4.0, 6.0),
    "friction_scale": (0.40, 1.80),
}

FINE_NEUTRAL_DEFAULTS = {
    "vert_stiff_scale": 1.0,
    "ring_stiff_scale": 1.0,
    "tether_stiff_scale": 1.0,
    "comp_len_scale": 1.0,
    "bend_vert_scale": 1.0,
    "bend_horiz_scale": 1.0,
    "rest_curv_scale": 1.0,
    "lr_depth_slope": 0.0,
    "lr_maxd_front_scale": 1.0,
    "lr_maxd_side_scale": 1.0,
    "lr_maxd_back_scale": 1.0,
    "lr_minn_delta_mm": 0.0,
    "lr_maxn_delta_mm": 0.0,
    "lr_stiff_scale": 1.0,
    "particle_radius_delta_mm": 0.0,
    "friction_scale": 1.0,
}


def resolve_effective_bounds(profile: Optional[Dict[str, Any]] = None) -> Dict[str, Tuple[float, float]]:
    """Merge default macro + fine bounds with optional profile.search_bounds_override. [Antigravity]"""
    merged: Dict[str, Tuple[float, float]] = {}
    merged.update(SEARCH_BOUNDS)
    merged.update(FINE_SEARCH_BOUNDS)
    ov = (profile or {}).get("search_bounds_override")
    if isinstance(ov, dict):
        for k, v in ov.items():
            if isinstance(v, (list, tuple)) and len(v) == 2:
                lo, hi = float(v[0]), float(v[1])
                if lo < hi:
                    if k == "damping":
                        merged["one_minus_damp_log10"] = (
                            math.log10(max(1e-4, 1.0 - hi)),
                            math.log10(max(1e-4, 1.0 - lo)),
                        )
                    else:
                        merged[k] = (lo, hi)
    return merged


def resolve_active_fine_knobs(capabilities: Optional[Dict[str, Any]]) -> List[str]:
    """Capability-Aware filter for Phase 2 fine knobs: skip physically absent/inactive dimensions. [Antigravity]"""
    caps = capabilities or {}
    active: List[str] = []
    if int(caps.get("numCmpLinks", 1)) + int(caps.get("numStdLinks", 0)) > 0:
        active.extend(["vert_stiff_scale", "ring_stiff_scale"])
    if int(caps.get("numStrLinks", 0)) > 0:
        active.append("tether_stiff_scale")
    if int(caps.get("numCmpLinks", 0)) > 0:
        active.append("comp_len_scale")
    if int(caps.get("numBendLinks", 1)) > 0:
        if int(caps.get("bendVertCount", 1)) > 0:
            active.append("bend_vert_scale")
        if int(caps.get("bendHorizCount", 1)) > 0:
            active.append("bend_horiz_scale")
        if int(caps.get("bendNonZeroRestCurvCount", 0)) > 0:
            active.append("rest_curv_scale")
    if int(caps.get("lrSetCount", 1)) > 0:
        shape_mode = str(caps.get("shapeMode", "tube")).lower()
        if int(caps.get("lrFiniteMaxDCount", 1)) > 0:
            active.append("lr_depth_slope")
            if shape_mode in ("wrap", "tube"):
                active.extend(["lr_maxd_front_scale", "lr_maxd_side_scale", "lr_maxd_back_scale"])
            elif shape_mode in ("open_sheet", "sheet"):
                active.extend(["lr_maxd_side_scale", "lr_maxd_back_scale"])
        if int(caps.get("lrApplyNormalCount", 0)) > 0:
            if int(caps.get("lrFiniteMinNCount", 0)) > 0:
                active.append("lr_minn_delta_mm")
            if int(caps.get("lrFiniteMaxNCount", 0)) > 0:
                active.append("lr_maxn_delta_mm")
        active.append("lr_stiff_scale")
    return active


def resolve_active_p3_domain_knobs(capabilities: Optional[Dict[str, Any]]) -> List[str]:
    """Capability-Aware filter for Phase 3 domain-level cushion & friction knobs (Invariant #1 & #4). [Antigravity]"""
    caps = capabilities or {}
    out: List[str] = []
    if bool(caps.get("hasNonZeroParticleRadius", True)):
        out.append("particle_radius_delta_mm")
    if bool(caps.get("hasNonZeroFriction", True)):
        out.append("friction_scale")
    return out

# Fixed physically-calibrated TransferMotion velocity thresholds (walk-free / sprint-guarded / spin-escort)
TM_TRANS_MIN_SPEED = 1.5
TM_TRANS_MAX_SPEED = 5.5
TM_TRANS_MIN_RATIO = 0.15
TM_ROT_MIN_SPEED = 240.0
TM_ROT_MAX_SPEED = 720.0
TM_ZERO_EPS = 0.02

# Default symmetric collider group bounds + anatomical per-group asymmetric safety guardrails (v3.7 + len_prox/len_dist) [Antigravity]
COL_BOUNDS = {
    "dr": (-0.006, 0.012),        # Fallback uniform radius delta
    "dr_taper": (-0.006, 0.006),  # Tapered small-vs-big radius differential
    "dx_out": (-0.008, 0.008),    # Symmetric outward/inward X shift
    "dz": (-0.010, 0.010),        # Forward(-Z) / Backward(+Z) shift
    "len_prox": (-0.015, 0.035),  # Proximal (higher-Y) bone-axis endpoint extension
    "len_dist": (-0.015, 0.035),  # Distal (lower-Y) bone-axis endpoint extension
}
COL_BOUNDS_BY_GROUP = {
    # Prevent thigh/knee collapse & contour loss (#7)
    "thigh_knee": {
        "dr": (-0.004, 0.010),
        "dr_taper": (-0.005, 0.005),
        "dx_out": (-0.004, 0.008),
        "dz": (-0.010, 0.004),
    },
    # Prevent foot/toe retreating backward and exposing toes (#8)
    "foot_toe": {
        "dr": (-0.004, 0.012),
        "dr_taper": (-0.004, 0.004),
        "dx_out": (-0.005, 0.006),
        "dz": (-0.010, 0.003),
    },
    "calf": {
        "dr": (-0.005, 0.014),
        "dr_taper": (-0.006, 0.006),
        "dx_out": (-0.006, 0.008),
        "dz": (-0.008, 0.010),
    },
    # Prevent over-inflated shoulder pads pushing short shawls up (#3)
    "shoulders": {
        "dr": (-0.006, 0.008),
        "dr_taper": (-0.004, 0.004),
        "dx_out": (-0.006, 0.006),
        "dz": (-0.008, 0.008),
    },
    # Prevent thinning elbows/arms and worsening chord-cut arm clip (#2)
    "arms": {
        "dr": (-0.003, 0.012),
        "dr_taper": (-0.004, 0.006),
        "dx_out": (-0.006, 0.008),
        "dz": (-0.008, 0.008),
    },
}
COL_ZERO_EPS = 0.0005  # 0.5 mm deadzone


def _classify_collider_side(name: str, ref_x: float) -> int:
    """Return -1 (left), +1 (right), or 0 (centerline) for strict L/R mirror pairing."""
    low = name.lower()
    for tok in ("_l_", "_left", "left_", "_l", "lua", "lfa", "lsh", "lunderarm", "l_thigh", "l_calf", "l_knee", "l_foot", "l_toe"):
        if tok in low and not any(rt in low for rt in ("_r_", "_right", "right_", "rua", "rfa", "rsh", "runderarm")):
            if tok == "_l" and not low.endswith("_l"):
                continue
            return -1
    for tok in ("_r_", "_right", "right_", "_r", "rua", "rfa", "rsh", "runderarm", "r_thigh", "r_calf", "r_knee", "r_foot", "r_toe"):
        if tok in low:
            if tok == "_r" and not low.endswith("_r"):
                continue
            return 1
    if ref_x > 0.03:
        return 1
    if ref_x < -0.03:
        return -1
    return 0


def _semantic_collider_bucket(name: str, bone: str, cloth_name: str) -> Tuple[int, str, str]:
    """Map collider to (priority, group_id, cn_label) based on anatomy & target cloth domain."""
    nl = name.lower()
    bl = bone.lower()
    s = f"{nl} {bl}"
    cl = cloth_name.lower()
    is_upper_cloth = any(k in cl for k in ("shoulder", "shawl", "sleeve", "mantle", "cape")) and "rear" not in cl
    # Check shoulder/underarm BEFORE generic "arm" so "underarm" & "LSh/RSh" stay cleanly separated from arms!
    if any(k in nl for k in ("underarm", "lsh", "rsh", "shoulder", "clavicle")) or "clavicle" in bl:
        return (2 if is_upper_cloth else 7, "shoulders", "肩顶/腋下组")
    if any(k in nl for k in ("lua", "rua", "lfa", "rfa", "upperarm", "forearm", "elbow", "hand")) or any(k in bl for k in ("upperarm", "forearm")):
        return (1 if is_upper_cloth else 6, "arms", "大臂/前臂组")
    if any(k in s for k in ("thigh", "knee")):
        return (1 if not is_upper_cloth else 6, "thigh_knee", "大腿/膝盖组")
    if any(k in s for k in ("calf", "shin", "leg")):
        return (2 if not is_upper_cloth else 7, "calf", "小腿组")
    if any(k in s for k in ("foot", "toe", "ankle")):
        return (3 if not is_upper_cloth else 8, "foot_toe", "脚部/脚趾组")
    if any(k in s for k in ("chest", "ribs", "spine", "back", "pelvis", "torso", "skirtcore")):
        return (3 if is_upper_cloth else 4, "torso", "躯干/核心组")
    return (5, "other", "其他碰撞组")


def _resolve_group_col_bounds(
    gid: str,
    bounds_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Tuple[float, float]]:
    base = dict(COL_BOUNDS)
    if gid in COL_BOUNDS_BY_GROUP:
        base.update(COL_BOUNDS_BY_GROUP[gid])
    if isinstance(bounds_override, dict):
        for ov_src in (bounds_override.get("default"), bounds_override.get(gid)):
            if isinstance(ov_src, dict):
                for bk in ("dr", "dr_taper", "dx_out", "dz", "len_prox", "len_dist"):
                    bv = ov_src.get(bk)
                    if isinstance(bv, (list, tuple)) and len(bv) == 2:
                        lo, hi = float(bv[0]), float(bv[1])
                        if lo < hi:
                            base[bk] = (lo, hi)
    return base


def _extract_gap_collider_ends(
    structure_audit: Optional[Dict[str, Any]],
    colliders_meta: List[Dict[str, Any]],
    cloth_name: str,
) -> Dict[str, set[str]]:
    """Map dynamic Check-5 WARN/CRITICAL joint gaps to {group_id: {'prox' | 'dist'}} for targeted len extension. [Antigravity]"""
    out: Dict[str, set[str]] = {}
    if not isinstance(structure_audit, dict):
        return out
    gaps = structure_audit.get("ColliderJointGaps") or []
    col_by_idx = {int(c.get("index", -1)): c for c in (colliders_meta or [])}
    for g in gaps:
        if not isinstance(g, dict):
            continue
        if str(g.get("Severity", "PASS")).upper() not in ("WARN", "CRITICAL"):
            continue
        for idx_k, name_k, bone_k, end_k in (
            ("ParentColIndex", "ParentColName", "ParentBone", "ParentEnd"),
            ("ChildColIndex", "ChildColName", "ChildBone", "ChildEnd"),
        ):
            ci = int(g.get(idx_k, -1))
            cname = str(g.get(name_k, ""))
            cbone = str(g.get(bone_k, ""))
            if ci in col_by_idx:
                cname = str(col_by_idx[ci].get("name", cname))
                cbone = str(col_by_idx[ci].get("bone", cbone))
            if not cname and not cbone:
                continue
            _, gid, _ = _semantic_collider_bucket(cname, cbone, cloth_name)
            end_tag = str(g.get(end_k, "")).strip().lower()
            if end_tag in ("prox", "dist"):
                out.setdefault(gid, set()).add(end_tag)
    return out


def build_symmetric_collider_groups(
    colliders_meta: List[Dict[str, Any]],
    cloth_name: str,
    max_groups: int = 3,
    bounds_override: Optional[Dict[str, Any]] = None,
    blame_group_order: Optional[List[str]] = None,
    enable_len_ext: bool = True,
    fine_level: str = "standard",
    structure_audit: Optional[Dict[str, Any]] = None,
    blame_group_shares: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """Group enabled colliders into symmetric semantic groups with anatomical guardrails.

    v3.8 geometry-pruned standard mode (`fine_level='standard'`):
      - Keeps top 2 blamed groups (expands to 3rd only if its blame share >= 15% or it carries a Check-5 gap);
      - Core 3D per group (dr, dz, dx_out), dropping generic dr_taper;
      - Activates len_prox / len_dist ONLY on exact joint ends flagged WARN/CRITICAL by Check-5!
    Pass `fine_level='full'` to unlock all 6D/group knobs. [Antigravity]"""
    enabled_cols = [c for c in (colliders_meta or []) if c.get("enabled", True) and c.get("type") in ("tapered", "capsule", "sphere")]
    if not enabled_cols:
        return []

    is_standard = str(fine_level or "standard").strip().lower() != "full"
    gap_ends_by_gid = _extract_gap_collider_ends(structure_audit, colliders_meta, cloth_name)
    blame_rank = {gid: i for i, gid in enumerate(blame_group_order or [])}
    buckets: Dict[str, Dict[str, Any]] = {}
    for c in enabled_cols:
        cname = str(c.get("name", ""))
        cbone = str(c.get("bone", ""))
        rc = c.get("refCenter") or [0.0, 0.0, 0.0]
        rx = float(rc[0]) if len(rc) >= 1 else 0.0
        side = _classify_collider_side(cname, rx)
        prio, gid, glabel = _semantic_collider_bucket(cname, cbone, cloth_name)
        if gid not in buckets:
            buckets[gid] = {
                "group_id": gid,
                "label": glabel,
                "priority": prio,
                "blame_rank": blame_rank.get(gid, 999),
                "has_tapered": False,
                "has_capsule": False,
                "has_lr_pair": False,
                "gap_ends": sorted(gap_ends_by_gid.get(gid, set())),
                "members": [],
            }
        b = buckets[gid]
        ctype = str(c.get("type", ""))
        if ctype == "tapered":
            b["has_tapered"] = True
        if ctype in ("tapered", "capsule"):
            b["has_capsule"] = True
        ref_a = c.get("refPosA") or rc
        ref_b = c.get("refPosB") or rc
        a_is_prox = float(ref_a[1]) >= float(ref_b[1]) if (len(ref_a) >= 2 and len(ref_b) >= 2) else True
        b["members"].append({
            "index": int(c["index"]),
            "name": cname,
            "type": ctype,
            "side": side,  # -1=L, +1=R, 0=center
            "radiusA": float(c.get("radiusA", 0.0)),
            "radiusB": float(c.get("radiusB", 0.0)),
            "refPosA": [float(v) for v in ref_a[:3]],
            "refPosB": [float(v) for v in ref_b[:3]],
            "a_is_proximal": a_is_prox,
        })

    if blame_rank:
        ordered = sorted(buckets.values(), key=lambda g: (g["blame_rank"], g["priority"], g["group_id"]))
    else:
        ordered = sorted(buckets.values(), key=lambda g: (g["priority"], g["group_id"]))

    cap_groups = max(1, int(max_groups))
    if is_standard and cap_groups > 2 and len(ordered) > 2:
        # Keep top 2; include 3rd only if its blame share >= 15% or it has an active Check-5 joint gap
        kept = list(ordered[:2])
        for cand_g in ordered[2:cap_groups]:
            gid = cand_g["group_id"]
            sh = float((blame_group_shares or {}).get(gid, 0.0))
            if sh >= 0.15 or bool(cand_g.get("gap_ends")):
                kept.append(cand_g)
        groups = kept
    else:
        groups = ordered[:cap_groups]

    for g in groups:
        sides = {m["side"] for m in g["members"]}
        g["has_lr_pair"] = (-1 in sides and 1 in sides) or any(m["side"] != 0 for m in g["members"])
        gb = _resolve_group_col_bounds(g["group_id"], bounds_override=bounds_override)
        g["bounds"] = gb
        klist: List[Tuple[str, Tuple[float, float]]] = [
            (f"col_{g['group_id']}_dr", gb["dr"]),
            (f"col_{g['group_id']}_dz", gb["dz"]),
        ]
        if g["has_lr_pair"]:
            klist.append((f"col_{g['group_id']}_dx", gb["dx_out"]))
        if (not is_standard) and g["has_tapered"]:
            klist.append((f"col_{g['group_id']}_taper", gb["dr_taper"]))
        if enable_len_ext and g["has_capsule"]:
            if not is_standard:
                klist.append((f"col_{g['group_id']}_len_prox", gb["len_prox"]))
                klist.append((f"col_{g['group_id']}_len_dist", gb["len_dist"]))
            else:
                g_ends = set(g.get("gap_ends") or [])
                if "prox" in g_ends:
                    klist.append((f"col_{g['group_id']}_len_prox", gb["len_prox"]))
                if "dist" in g_ends:
                    klist.append((f"col_{g['group_id']}_len_dist", gb["len_dist"]))
        g["knob_specs"] = klist
    return groups


def expand_collider_patches(
    knobs: Dict[str, float],
    col_groups: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Expand symmetric group knobs into concrete per-collider patches for C# & _c.hkx writeback,
    mirroring len_prox/len_dist to len_a/len_b via bind-pose refPosA/refPosB Y (Invariant #5). [Antigravity]"""
    if not col_groups:
        return []
    patches: List[Dict[str, Any]] = []
    for g in col_groups:
        gid = g["group_id"]
        dr = float(knobs.get(f"col_{gid}_dr", 0.0))
        dz = float(knobs.get(f"col_{gid}_dz", 0.0))
        dx_out = float(knobs.get(f"col_{gid}_dx", 0.0)) if g.get("has_lr_pair") else 0.0
        taper = float(knobs.get(f"col_{gid}_taper", 0.0)) if g.get("has_tapered") else 0.0
        len_prox = float(knobs.get(f"col_{gid}_len_prox", 0.0)) if g.get("has_capsule") else 0.0
        len_dist = float(knobs.get(f"col_{gid}_len_dist", 0.0)) if g.get("has_capsule") else 0.0
        if abs(dr) < COL_ZERO_EPS:
            dr = 0.0
        if abs(dz) < COL_ZERO_EPS:
            dz = 0.0
        if abs(dx_out) < COL_ZERO_EPS:
            dx_out = 0.0
        if abs(taper) < COL_ZERO_EPS:
            taper = 0.0
        if abs(len_prox) < COL_ZERO_EPS:
            len_prox = 0.0
        if abs(len_dist) < COL_ZERO_EPS:
            len_dist = 0.0
        if dr == 0.0 and dz == 0.0 and dx_out == 0.0 and taper == 0.0 and len_prox == 0.0 and len_dist == 0.0:
            continue
        for m in g["members"]:
            side = int(m["side"])
            eff_dx = dx_out * side if side != 0 else 0.0
            is_tap = (m.get("type") == "tapered")
            is_cap = m.get("type") in ("tapered", "capsule")
            dr_s = -taper if is_tap else 0.0
            dr_b = +taper if is_tap else 0.0
            a_is_prox = bool(m.get("a_is_proximal", True))
            len_a = (len_prox if a_is_prox else len_dist) if is_cap else 0.0
            len_b = (len_dist if a_is_prox else len_prox) if is_cap else 0.0
            patch: Dict[str, Any] = {
                "index": int(m["index"]),
                "name": str(m["name"]),
                "radius_delta_m": round(dr, 5),
                "radius_small_delta_m": round(dr_s, 5),
                "radius_big_delta_m": round(dr_b, 5),
                "offset_x": round(eff_dx, 5),
                "offset_y": 0.0,
                "offset_z": round(dz, 5),
            }
            if is_cap and (len_a != 0.0 or len_b != 0.0):
                patch["len_a_delta_m"] = round(len_a, 5)
                patch["len_b_delta_m"] = round(len_b, 5)
            patches.append(patch)
    return patches


def find_runner_exe() -> Path:
    cand = SCRIPT_DIR / "bin" / "ClothQaRunner.exe"
    if cand.is_file():
        return cand
    raise FileNotFoundError(f"ClothQaRunner.exe not found at {cand}")


def find_blender_exe(explicit: str = "") -> Optional[Path]:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
    env_b = os.environ.get("CLOTH_QA_BLENDER_EXE", "").strip()
    if env_b and Path(env_b).is_file():
        return Path(env_b)
    # If running inside Blender's embedded python, resolve sibling blender.exe
    exe_p = Path(sys.executable).resolve()
    for anc in exe_p.parents:
        b = anc / "blender.exe"
        if b.is_file():
            return b
    for c in _probe_blender_candidates():
        p = Path(c)
        if p.is_file():
            return p
    return None


def find_anim_dir(exam_data: Optional[Dict[str, Any]], exam_path: Optional[Path], explicit: str = "") -> Path:
    if explicit:
        return Path(explicit).resolve()
    if exam_data and exam_path and exam_data.get("anim_dir"):
        p = (exam_path.parent / str(exam_data["anim_dir"])).resolve()
        if p.is_dir():
            return p
    fallback = (SCRIPT_DIR.parent / "nr_c0000_anims").resolve()
    if fallback.is_dir():
        return fallback
    raise FileNotFoundError("Cannot locate nr_c0000_anims directory; pass --anim-dir explicitly.")


def load_exam_suite(exam_ref: str, allow_unverified: bool = False) -> Tuple[Dict[str, Any], Path]:
    p = Path(exam_ref)
    if not p.is_file():
        cand = SCRIPT_DIR / "exam_suites" / (exam_ref if exam_ref.endswith(".json") else f"{exam_ref}.json")
        if cand.is_file():
            p = cand
        else:
            avail = sorted(x.stem for x in (SCRIPT_DIR / "exam_suites").glob("*.json"))
            raise FileNotFoundError(f"Exam suite '{exam_ref}' not found. Available: {avail}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not data.get("verified", False) and not allow_unverified:
        raise PermissionError(
            f"考卷 '{p.name}' 尚未人工签字转正 (verified=false)，禁止自动炼丹！\n"
            f"请先在 Blender 核对考卷动作并签字，或显式传 --allow-unverified-exam 进行离线调试。"
        )
    return data, p.resolve()


def _clip_base_id(clip_tok: str) -> str:
    s = str(clip_tok or "").strip()
    if "|" in s:
        s = s.split("|", 1)[1]
    if ":" in s:
        s = s.split(":", 1)[0]
    if "@" in s:
        s = s.split("@", 1)[0]
    return s.strip()


def _parse_exam_ref_with_weight(token: str) -> Tuple[str, float]:
    """Parse 'recluse_exam:0.7' -> ('recluse_exam', 0.7); safely preserves Windows paths like 'C:\\foo.json'."""
    t = token.strip()
    if ":" in t:
        head, tail = t.rsplit(":", 1)
        if head and (len(head) > 1):  # avoid splitting drive letter 'C:'
            try:
                w = float(tail)
                if w > 0.0:
                    return head.strip(), w
            except ValueError:
                pass
    return t, 1.0


def _get_default_opt_runs_root() -> Path:
    """Align CLI default output dir with Blender Extension persistent user opt_runs (zero hardcoded personal paths)."""
    env_runs = os.environ.get("CLOTH_QA_OPT_RUNS_DIR", "").strip().strip('"')
    if env_runs:
        return Path(env_runs)
    prof_dir = scorer.get_default_user_profiles_dir()
    if prof_dir is not None and prof_dir.parent.exists():
        return prof_dir.parent / "opt_runs"
    return SCRIPT_DIR / "_qa_opt_runs"


def load_exam_suites(exam_refs_csv: str, allow_unverified: bool = False) -> Tuple[Dict[str, Any], Path]:
    """Load one or comma-separated multiple verified exam suites with optional primary/secondary weights
    (e.g. 'recluse_exam:0.7,duchess_exam:0.3'), deduplicating shared common clips while preserving per-clip weights."""
    raw_parts = [x.strip() for x in exam_refs_csv.split(",") if x.strip()]
    if not raw_parts:
        raise ValueError("Empty --exam specification.")

    parsed = [_parse_exam_ref_with_weight(tok) for tok in raw_parts]
    w_sum = sum(w for _, w in parsed) or 1.0
    norm_items = [(ref, w / w_sum) for ref, w in parsed]

    if len(norm_items) == 1:
        ed, ep = load_exam_suite(norm_items[0][0], allow_unverified=allow_unverified)
        sid = str(ed.get("suite_id", ""))
        ed = dict(ed)
        ed["clip_weights"] = {}
        ed["core_clips"] = list(scorer.DEFAULT_CORE_CLIPS)
        if sid == "recluse_exam":
            ed["core_clips"].extend(["a000_027190", "a401_045010"])
        elif sid == "duchess_exam":
            ed["core_clips"].extend(["a000_020140"])
        ed["exam_weights"] = {sid: 1.0}
        return ed, ep

    loaded = [(load_exam_suite(ref, allow_unverified=allow_unverified), w) for ref, w in norm_items]
    short_merged: List[str] = []
    full_merged: List[str] = []
    seen_s: set[str] = set()
    seen_f: set[str] = set()
    ids: List[str] = []
    names: List[str] = []
    clip_weights: Dict[str, float] = {}
    exam_weights: Dict[str, float] = {}

    for (ed, _ep), w in loaded:
        sid = str(ed.get("suite_id", ""))
        ids.append(sid)
        pct = int(round(w * 100))
        names.append(f"{ed.get('target_role', ed.get('name', sid))}({pct}%)")
        exam_weights[sid] = round(w, 4)
        suite_clip_ids: set[str] = set()
        for c in ed.get("short_exam", {}).get("clips", []):
            suite_clip_ids.add(_clip_base_id(c))
            if c not in seen_s:
                seen_s.add(c)
                short_merged.append(c)
        for c in ed.get("full_exam", {}).get("clips", []):
            suite_clip_ids.add(_clip_base_id(c))
            if c not in seen_f:
                seen_f.add(c)
                full_merged.append(c)
        for cid in suite_clip_ids:
            clip_weights[cid] = round(clip_weights.get(cid, 0.0) + w, 4)

    # Identify primary (highest-weight) role to include its signature basic motion in core_clips
    primary_sid = max(exam_weights.items(), key=lambda kv: kv[1])[0] if exam_weights else ""
    core_clips = list(scorer.DEFAULT_CORE_CLIPS)
    if primary_sid == "recluse_exam" and exam_weights.get(primary_sid, 0.0) >= 0.55:
        core_clips.extend(["a000_027190", "a401_045010"])
    elif primary_sid == "duchess_exam" and exam_weights.get(primary_sid, 0.0) >= 0.55:
        core_clips.extend(["a000_020140"])

    (first_ed, first_ep), _ = loaded[0]
    merged: Dict[str, Any] = {
        "schema_version": 2,
        "suite_id": "+".join(ids),
        "name": "联合考卷：" + " + ".join(names),
        "verified": True,
        "anim_dir": first_ed.get("anim_dir"),
        "skeleton_archive": first_ed.get("skeleton_archive"),
        "short_exam": {"clips": short_merged},
        "full_exam": {"clips": full_merged},
        "clip_weights": clip_weights,
        "core_clips": core_clips,
        "exam_weights": exam_weights,
    }
    return merged, first_ep


def expand_p1_to_p2_knobs(p1_knobs: Dict[str, float], active_fine: List[str], bounds: Dict[str, Tuple[float, float]]) -> Dict[str, float]:
    """Losslessly expand Phase 1 overall stretch/bend/lr scales into Phase 2 orthogonal fine knobs
    while resetting overall scales to 1.0 to completely eliminate collinearity. [Antigravity]"""
    out = dict(p1_knobs)
    s_all = float(p1_knobs.get("stretch_scale", 1.0))
    b_all = float(p1_knobs.get("bend_scale", 1.0))
    l_all = float(p1_knobs.get("lr_scale", 1.0))
    out["stretch_scale"] = 1.0
    out["bend_scale"] = 1.0
    out["lr_scale"] = 1.0
    for k, dv in FINE_NEUTRAL_DEFAULTS.items():
        out.setdefault(k, dv)
    map_val = {
        "vert_stiff_scale": s_all,
        "ring_stiff_scale": s_all,
        "tether_stiff_scale": s_all,
        "bend_vert_scale": b_all,
        "bend_horiz_scale": b_all,
        "lr_maxd_front_scale": l_all,
        "lr_maxd_side_scale": l_all,
        "lr_maxd_back_scale": l_all,
    }
    for fk in active_fine:
        if fk in map_val:
            lo, hi = bounds[fk]
            out[fk] = float(np.clip(map_val[fk], lo, hi))
    return out


def overrides_to_knobs(ov: Dict[str, Any], authored_meta: Dict[str, Any]) -> Dict[str, float]:
    """Convert an overrides dict (e.g. from --seed-params) into standardized knob dict. [Antigravity]"""
    a_damp = float(authored_meta.get("authoredDamping", 0.990))
    tm_max = float(ov.get("tm_max_blend", 0.0)) if ov.get("tm_enable", True) else 0.0
    tm_min = float(ov.get("tm_min_blend", tm_max * 0.25)) if tm_max > 1e-4 else 0.0
    tm_ratio = float(np.clip(tm_min / tm_max, 0.08, 1.0)) if tm_max > 0.02 else 0.25
    tm_rot = float(ov.get("tm_rot_max_blend", 0.0)) if ov.get("tm_rot_enable", True) else 0.0
    kn: Dict[str, float] = {
        "damping": float(ov.get("damping", a_damp)),
        "stretch_scale": float(ov.get("stretch_scale", 1.0)),
        "bend_scale": float(ov.get("bend_scale", 1.0)),
        "lr_scale": float(ov.get("lr_scale", 1.0)),
        "gravity_scale": float(ov.get("gravity_scale", 1.0)),
        "tm_max_blend": tm_max,
        "tm_min_ratio": tm_ratio,
        "tm_rot_max_blend": tm_rot,
    }
    for fk, dv in FINE_NEUTRAL_DEFAULTS.items():
        if fk in ov and ov[fk] is not None:
            kn[fk] = float(ov[fk])
        else:
            kn[fk] = dv
    return kn


def knobs_to_overrides(
    knobs: Dict[str, float],
    col_groups: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Convert macro + v3.7 orthogonal fine (+ optional symmetric collider group) knobs
    to a 100% _c.hkx-writable override dict. [Antigravity]"""
    damp = round(float(np.clip(knobs["damping"], 0.90, 0.999)), 5)
    s_scale = round(float(np.clip(knobs.get("stretch_scale", 1.0), 0.25, 3.0)), 4)
    b_scale = round(float(np.clip(knobs.get("bend_scale", 1.0), 0.20, 3.5)), 4)
    lr_scale = round(float(np.clip(knobs.get("lr_scale", 1.0), 0.40, 2.5)), 4)
    g_scale = round(float(np.clip(knobs.get("gravity_scale", 1.0), 0.40, 2.0)), 4)
    tm_max = float(np.clip(knobs.get("tm_max_blend", 0.0), 0.0, 0.95))
    tm_min_ratio = float(np.clip(knobs.get("tm_min_ratio", TM_TRANS_MIN_RATIO), 0.05, 1.0))
    tm_rot = float(np.clip(knobs.get("tm_rot_max_blend", 0.0), 0.0, 0.85))

    trans_on = tm_max >= TM_ZERO_EPS
    rot_on = tm_rot >= TM_ZERO_EPS
    tm_on = trans_on or rot_on

    ov: Dict[str, Any] = {
        "damping": damp,
        "stretch_scale": s_scale,
        "bend_scale": b_scale,
        "lr_scale": lr_scale,
        "gravity_scale": g_scale,
        "tm_enable": tm_on,
        "tm_min_speed": TM_TRANS_MIN_SPEED,
        "tm_max_speed": TM_TRANS_MAX_SPEED,
        "tm_min_blend": round(tm_max * tm_min_ratio, 4) if trans_on else 0.0,
        "tm_max_blend": round(tm_max, 4) if trans_on else 0.0,
        "tm_rot_enable": rot_on,
        "tm_rot_min_speed": TM_ROT_MIN_SPEED,
        "tm_rot_max_speed": TM_ROT_MAX_SPEED,
        "tm_rot_min_blend": 0.0,
        "tm_rot_max_blend": round(tm_rot, 4) if rot_on else 0.0,
    }
    # Emit non-neutral v3.7 orthogonal fine knobs (keeps JSON clean & 100% compatible with v3.6 when neutral)
    v37_clip_ranges = {
        "vert_stiff_scale": (0.25, 3.0, 4),
        "ring_stiff_scale": (0.25, 3.0, 4),
        "tether_stiff_scale": (0.25, 3.5, 4),
        "comp_len_scale": (0.40, 1.25, 4),
        "bend_vert_scale": (0.20, 3.5, 4),
        "bend_horiz_scale": (0.20, 3.5, 4),
        "rest_curv_scale": (0.00, 1.50, 4),
        "lr_depth_slope": (-0.60, 0.60, 4),
        "lr_maxd_front_scale": (0.40, 2.5, 4),
        "lr_maxd_side_scale": (0.40, 2.5, 4),
        "lr_maxd_back_scale": (0.40, 2.5, 4),
        "lr_minn_delta_mm": (-80.0, 80.0, 2),
        "lr_maxn_delta_mm": (-80.0, 80.0, 2),
        "lr_stiff_scale": (0.05, 1.00, 4),
        "particle_radius_delta_mm": (-10.0, 12.0, 2),
        "friction_scale": (0.10, 3.00, 4),
    }
    for fk, (lo, hi, prec) in v37_clip_ranges.items():
        if fk in knobs:
            val = float(np.clip(knobs[fk], lo, hi))
            neutral = FINE_NEUTRAL_DEFAULTS[fk]
            if abs(val - neutral) > (0.05 if fk.endswith("_mm") else 1e-3):
                ov[fk] = round(val, prec)

    c_patches = expand_collider_patches(knobs, col_groups)
    if c_patches:
        ov["collider_patches"] = c_patches
    for k in ov:
        if k.lower() in FORBIDDEN_KEYS:
            raise AssertionError(f"Forbidden key leaked into optimizer overrides: {k}")
    return ov


def overrides_to_cli_flags(ov: Optional[Dict[str, Any]]) -> List[str]:
    if not ov:
        return []
    flags: List[str] = []
    mapping = [
        ("damping", "--damping"),
        ("stretch_scale", "--stretch-scale"),
        ("bend_scale", "--bend-scale"),
        ("lr_scale", "--lr-scale"),
        ("tm_enable", "--tm-enable"),
        ("tm_min_speed", "--tm-min-speed"),
        ("tm_max_speed", "--tm-max-speed"),
        ("tm_min_blend", "--tm-min-blend"),
        ("tm_max_blend", "--tm-max-blend"),
        ("tm_rot_enable", "--tm-rot-enable"),
        ("tm_rot_min_speed", "--tm-rot-min-speed"),
        ("tm_rot_max_speed", "--tm-rot-max-speed"),
        ("tm_rot_min_blend", "--tm-rot-min-blend"),
        ("tm_rot_max_blend", "--tm-rot-max-blend"),
        ("gravity_scale", "--gravity-scale"),
        ("substeps", "--substeps"),
        # v3.7 CLI flags [Antigravity]
        ("vert_stiff_scale", "--vert-stiff-scale"),
        ("ring_stiff_scale", "--ring-stiff-scale"),
        ("tether_stiff_scale", "--tether-stiff-scale"),
        ("comp_len_scale", "--comp-len-scale"),
        ("bend_vert_scale", "--bend-vert-scale"),
        ("bend_horiz_scale", "--bend-horiz-scale"),
        ("rest_curv_scale", "--rest-curv-scale"),
        ("lr_depth_slope", "--lr-depth-slope"),
        ("lr_maxd_front_scale", "--lr-maxd-front-scale"),
        ("lr_maxd_side_scale", "--lr-maxd-side-scale"),
        ("lr_maxd_back_scale", "--lr-maxd-back-scale"),
        ("lr_minn_delta_mm", "--lr-minn-delta-mm"),
        ("lr_maxn_delta_mm", "--lr-maxn-delta-mm"),
        ("lr_stiff_scale", "--lr-stiff-scale"),
        ("particle_radius_delta_mm", "--particle-radius-delta-mm"),
        ("friction_scale", "--friction-scale"),
    ]
    for key, cli_flag in mapping:
        if key not in ov or ov[key] is None:
            continue
        if key.lower() in FORBIDDEN_KEYS:
            continue
        val = ov[key]
        if isinstance(val, bool):
            flags.extend([cli_flag, "1" if val else "0"])
        else:
            flags.extend([cli_flag, str(val)])
    return flags


def build_warm_start_knobs(authored_meta: Dict[str, Any]) -> List[Dict[str, float]]:
    """Generate physics-informed warm-start seeds anchored around the authored cloth."""
    a_damp = float(authored_meta.get("authoredDamping", 0.990))
    a_damp = float(np.clip(a_damp, 0.945, 0.996))
    a_tm_on = bool(authored_meta.get("authoredTmEnabled", False))
    a_tm_max = float(authored_meta.get("authoredTmMaxBlend", 0.0)) if a_tm_on else 0.0
    a_tm_max = float(np.clip(a_tm_max, 0.0, 0.80))
    a_rot_on = bool(authored_meta.get("authoredTmRotEnabled", False))
    a_rot_max = float(authored_meta.get("authoredTmRotMaxBlend", 0.0)) if (a_tm_on and a_rot_on) else 0.0
    a_rot_max = float(np.clip(a_rot_max, 0.0, 0.65))

    a_tm_min = float(authored_meta.get("authoredTmMinBlend", 0.0)) if a_tm_on else 0.0
    a_tm_ratio = float(np.clip(a_tm_min / a_tm_max, 0.08, 1.0)) if a_tm_max > 0.02 else 0.25

    return [
        # 1. Near-authored preserving walk TM ratio + mild turn escort
        {"damping": a_damp, "stretch_scale": 1.0, "bend_scale": 1.0, "lr_scale": 1.0, "gravity_scale": 1.0, "tm_max_blend": max(0.35, a_tm_max), "tm_min_ratio": a_tm_ratio, "tm_rot_max_blend": max(0.25, a_rot_max)},
        # 2. Pure TM-off baseline (allows free search back to 0.0)
        {"damping": a_damp, "stretch_scale": 1.0, "bend_scale": 1.0, "lr_scale": 1.0, "gravity_scale": 1.0, "tm_max_blend": 0.0, "tm_min_ratio": 0.20, "tm_rot_max_blend": 0.0},
        # 3. Anti-clip focused: slightly tighter LR + heavier gravity + strong sprint TM + turn escort
        {"damping": min(0.995, a_damp + 0.003), "stretch_scale": 1.25, "bend_scale": 1.25, "lr_scale": 0.85, "gravity_scale": 1.15, "tm_max_blend": 0.65, "tm_min_ratio": 0.65, "tm_rot_max_blend": 0.42},
        # 4. Balanced lively: walk-free sprint-guarded TM + gentle rot escort
        {"damping": max(0.960, a_damp - 0.005), "stretch_scale": 1.05, "bend_scale": 0.85, "lr_scale": 1.15, "gravity_scale": 1.0, "tm_max_blend": 0.45, "tm_min_ratio": 0.18, "tm_rot_max_blend": 0.28},
        # 5. Flowing & airy: lower damping + lighter gravity + wider LR + light TM
        {"damping": max(0.955, a_damp - 0.012), "stretch_scale": 0.90, "bend_scale": 0.65, "lr_scale": 1.30, "gravity_scale": 0.82, "tm_max_blend": 0.25, "tm_min_ratio": 0.15, "tm_rot_max_blend": 0.18},
        # 6. Heavy & calm: higher damping + heavier gravity + steady TM
        {"damping": min(0.996, a_damp + 0.005), "stretch_scale": 1.40, "bend_scale": 1.50, "lr_scale": 1.05, "gravity_scale": 1.22, "tm_max_blend": 0.55, "tm_min_ratio": 0.75, "tm_rot_max_blend": 0.35},
        # 7. Rot-only escort (zero translation TM, medium rotation TM)
        {"damping": a_damp, "stretch_scale": 1.10, "bend_scale": 1.0, "lr_scale": 1.05, "gravity_scale": 1.0, "tm_max_blend": 0.0, "tm_min_ratio": 0.15, "tm_rot_max_blend": 0.45},
    ]


class BatchEvalServer:
    """Context-managed wrapper around persistent `ClothQaRunner.exe --batch-eval -` or `--gpu-batch-eval -`."""

    def __init__(
        self,
        runner_exe: Path,
        parts_path: Path,
        cloth_name: str,
        clips_spec: str,
        anim_dir: Path,
        skel_path: Optional[Path] = None,
        radar_stride: int = 2,
        threads: int = 0,
        export_base_dir: Optional[Path] = None,
        use_gpu: bool = False,
        gpu_chunk: int = 32,
        gpu_max_particles: int = 1300,
        full_clips_spec: str = "",
        full_radar_stride: int = 1,
        vis_enable: bool = False,
        vis_preset: str = "RELEASE_FULL",
        vis_frame_stride: int = 2,
        stage1_vis_cams: int = 0,
        extra_runner_args: Optional[List[str]] = None,
    ):
        self.use_gpu = bool(use_gpu)
        self.cmd = [
            str(runner_exe),
            "--gpu-batch-eval" if self.use_gpu else "--batch-eval", "-",
            "--parts", str(parts_path),
            "--cloth", cloth_name,
            "--clips", clips_spec,
            "--anim-dir", str(anim_dir),
            "--radar-stride", str(radar_stride),
        ]
        if extra_runner_args:
            self.cmd.extend(extra_runner_args)
        if self.use_gpu:
            self.cmd.extend(["--gpu-chunk", str(max(1, int(gpu_chunk)))])
            self.cmd.extend(["--gpu-max-particles", str(max(64, int(gpu_max_particles)))])
            if full_clips_spec:
                self.cmd.extend(["--full-clips", str(full_clips_spec)])
                self.cmd.extend(["--full-radar-stride", str(max(1, min(4, int(full_radar_stride))))])
            if vis_enable or stage1_vis_cams > 0:
                self.cmd.append("--vis-enable")
                self.cmd.extend(["--vis-preset", str(vis_preset or "RELEASE_FULL")])
                self.cmd.extend(["--vis-frame-stride", str(max(1, min(4, int(vis_frame_stride))))])
                if stage1_vis_cams > 0:
                    self.cmd.extend(["--stage1-vis-cams", str(int(stage1_vis_cams))])
        if skel_path and skel_path.is_file():
            self.cmd.extend(["--skel", str(skel_path)])
        if threads > 0:
            self.cmd.extend(["--threads", str(threads)])
        if export_base_dir is not None:
            self.cmd.extend(["--export-base-dir", str(export_base_dir)])
        self.proc: Optional[subprocess.Popen[str]] = None
        self.ready_info: Dict[str, Any] = {}
        self.last_resp: Dict[str, Any] = {}

    def __enter__(self) -> "BatchEvalServer":
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"ClothQaRunner --batch-eval failed to start:\n{err}")
        self.ready_info = json.loads(line)
        if self.ready_info.get("status") != "READY":
            raise RuntimeError(f"Unexpected --batch-eval handshake: {self.ready_info}")
        return self

    def eval_batch(
        self,
        candidates: List[Dict[str, Any]],
        mode: Optional[str] = None,
        strict_order: Optional[bool] = None,
        emit_hits: Optional[bool] = None,
        vis_cams: Optional[int] = None,
        vis_preset: Optional[str] = None,
        vis_frame_stride: Optional[int] = None,
        vis_return_frame_scores: bool = False,
    ) -> Tuple[List[Dict[str, Any]], int]:
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        payload: Dict[str, Any] = {"candidates": candidates}
        if mode is not None:
            payload["mode"] = str(mode)
        if strict_order is not None:
            payload["strict_order"] = bool(strict_order)
        if emit_hits is not None:
            payload["emit_hits"] = bool(emit_hits)
        if vis_cams is not None:
            payload["vis_cams"] = int(vis_cams)
        if vis_preset is not None:
            payload["vis_preset"] = str(vis_preset)
        if vis_frame_stride is not None:
            payload["vis_frame_stride"] = int(vis_frame_stride)
        if vis_return_frame_scores:
            payload["vis_return_frame_scores"] = True
        req = json.dumps(payload, ensure_ascii=False)
        self.proc.stdin.write(req + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"ClothQaRunner --batch-eval terminated unexpectedly:\n{err}")
        resp = json.loads(line)
        self.last_resp = resp
        if resp.get("status") != "OK":
            raise RuntimeError(f"ClothQaRunner --batch-eval error: {resp.get('error')}")
        return resp["results"], int(resp.get("batch_ms", 0))

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None and self.proc.stdin:
                self.proc.stdin.write('{"cmd":"quit"}\n')
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        self.proc = None


class _NumpyFallbackOptimizer:
    """Zero-dependency pure-NumPy evolutionary fallback when Optuna is unavailable."""

    def __init__(self, seed: int = 42, col_groups: Optional[List[Dict[str, Any]]] = None):
        self.rng = np.random.default_rng(seed)
        self.col_groups = col_groups or []
        self.history: List[Tuple[Dict[str, float], float]] = []

    def _random_knobs(self) -> Dict[str, float]:
        lo_d, hi_d = SEARCH_BOUNDS["one_minus_damp_log10"]
        damp = 1.0 - (10.0 ** float(self.rng.uniform(lo_d, hi_d)))
        d = {
            "damping": damp,
            "stretch_scale": float(self.rng.uniform(*SEARCH_BOUNDS["stretch_scale"])),
            "bend_scale": float(self.rng.uniform(*SEARCH_BOUNDS["bend_scale"])),
            "lr_scale": float(self.rng.uniform(*SEARCH_BOUNDS["lr_scale"])),
            "gravity_scale": float(self.rng.uniform(*SEARCH_BOUNDS["gravity_scale"])),
            "tm_max_blend": float(self.rng.uniform(*SEARCH_BOUNDS["tm_max_blend"])),
            "tm_min_ratio": float(self.rng.uniform(*SEARCH_BOUNDS["tm_min_ratio"])),
            "tm_rot_max_blend": float(self.rng.uniform(*SEARCH_BOUNDS["tm_rot_max_blend"])),
        }
        for g in self.col_groups:
            for kname, (lo, hi) in g.get("knob_specs", []):
                d[kname] = float(self.rng.uniform(lo, hi))
        return d

    def ask_batch(self, n: int) -> List[Dict[str, float]]:
        out: List[Dict[str, float]] = []
        elites = [k for k, _ in sorted(self.history, key=lambda x: x[1], reverse=True)[:12]]
        for i in range(n):
            if not elites or i % 3 == 0:
                out.append(self._random_knobs())
            else:
                base = elites[int(self.rng.integers(0, len(elites)))]
                lo_d, hi_d = SEARCH_BOUNDS["one_minus_damp_log10"]
                ld = float(np.clip(math.log10(max(1e-4, 1.0 - base["damping"])) + self.rng.normal(0.0, 0.16), lo_d, hi_d))
                d = {
                    "damping": 1.0 - (10.0 ** ld),
                    "stretch_scale": float(np.clip(base["stretch_scale"] + self.rng.normal(0.0, 0.22), *SEARCH_BOUNDS["stretch_scale"])),
                    "bend_scale": float(np.clip(base["bend_scale"] + self.rng.normal(0.0, 0.28), *SEARCH_BOUNDS["bend_scale"])),
                    "lr_scale": float(np.clip(base["lr_scale"] + self.rng.normal(0.0, 0.14), *SEARCH_BOUNDS["lr_scale"])),
                    "gravity_scale": float(np.clip(base.get("gravity_scale", 1.0) + self.rng.normal(0.0, 0.12), *SEARCH_BOUNDS["gravity_scale"])),
                    "tm_max_blend": float(np.clip(base["tm_max_blend"] + self.rng.normal(0.0, 0.12), *SEARCH_BOUNDS["tm_max_blend"])),
                    "tm_min_ratio": float(np.clip(base.get("tm_min_ratio", 0.25) + self.rng.normal(0.0, 0.14), *SEARCH_BOUNDS["tm_min_ratio"])),
                    "tm_rot_max_blend": float(np.clip(base["tm_rot_max_blend"] + self.rng.normal(0.0, 0.10), *SEARCH_BOUNDS["tm_rot_max_blend"])),
                }
                for g in self.col_groups:
                    for kname, (lo, hi) in g.get("knob_specs", []):
                        span = max(1e-4, hi - lo)
                        d[kname] = float(np.clip(base.get(kname, 0.0) + self.rng.normal(0.0, span * 0.15), lo, hi))
                out.append(d)
        return out

    def tell_batch(self, knobs_list: List[Dict[str, float]], scores: List[float]) -> None:
        for k, s in zip(knobs_list, scores):
            self.history.append((k, float(s)))


def _knobs_distance(a: Dict[str, float], b: Dict[str, float]) -> float:
    """Normalized L2 distance across macro + v3.7 fine + collider knob space for diversity filtering. [Antigravity]"""
    if not a or not b:
        return 1.0
    da = math.log10(max(1e-4, 1.0 - float(a.get("damping", 0.99))))
    db = math.log10(max(1e-4, 1.0 - float(b.get("damping", 0.99))))
    lo_d, hi_d = SEARCH_BOUNDS["one_minus_damp_log10"]
    diffs = [
        (da - db) / max(1e-6, hi_d - lo_d),
        (float(a.get("stretch_scale", 1.0)) - float(b.get("stretch_scale", 1.0))) / (SEARCH_BOUNDS["stretch_scale"][1] - SEARCH_BOUNDS["stretch_scale"][0]),
        (float(a.get("bend_scale", 1.0)) - float(b.get("bend_scale", 1.0))) / (SEARCH_BOUNDS["bend_scale"][1] - SEARCH_BOUNDS["bend_scale"][0]),
        (float(a.get("lr_scale", 1.0)) - float(b.get("lr_scale", 1.0))) / (SEARCH_BOUNDS["lr_scale"][1] - SEARCH_BOUNDS["lr_scale"][0]),
        (float(a.get("gravity_scale", 1.0)) - float(b.get("gravity_scale", 1.0))) / (SEARCH_BOUNDS["gravity_scale"][1] - SEARCH_BOUNDS["gravity_scale"][0]),
        (float(a.get("tm_max_blend", 0.0)) - float(b.get("tm_max_blend", 0.0))) / (SEARCH_BOUNDS["tm_max_blend"][1] - SEARCH_BOUNDS["tm_max_blend"][0]),
        (float(a.get("tm_min_ratio", 0.25)) - float(b.get("tm_min_ratio", 0.25))) / (SEARCH_BOUNDS["tm_min_ratio"][1] - SEARCH_BOUNDS["tm_min_ratio"][0]),
        (float(a.get("tm_rot_max_blend", 0.0)) - float(b.get("tm_rot_max_blend", 0.0))) / (SEARCH_BOUNDS["tm_rot_max_blend"][1] - SEARCH_BOUNDS["tm_rot_max_blend"][0]),
    ]
    for fk, (lo, hi) in FINE_SEARCH_BOUNDS.items():
        if fk in a or fk in b:
            dv = FINE_NEUTRAL_DEFAULTS[fk]
            diffs.append((float(a.get(fk, dv)) - float(b.get(fk, dv))) / max(1e-6, hi - lo) * 0.55)
    col_keys = {k for k in a.keys() if k.startswith("col_")} | {k for k in b.keys() if k.startswith("col_")}
    for ck in col_keys:
        diffs.append((float(a.get(ck, 0.0)) - float(b.get(ck, 0.0))) / 0.025 * 0.50)
    return math.sqrt(sum(x * x for x in diffs))


def select_diverse_finalists(trials: List[Dict[str, Any]], max_finals: int = 14) -> List[Dict[str, Any]]:
    """Select diverse non-disqualified finalists spanning total / anti_clip / liveliness / stability."""
    pool = [t for t in trials if t["id"] != "authored" and not t["short_score"]["disqualified"]]
    if len(pool) < max_finals:
        # Fallback to raw_total_score if very few passed hard gates
        extra = [t for t in trials if t["id"] != "authored" and t["short_score"]["disqualified"]]
        extra.sort(key=lambda t: t["short_score"]["raw_total_score"], reverse=True)
        pool.extend(extra)

    chosen: List[Dict[str, Any]] = []
    chosen_ids: set[str] = set()

    def _pick_from(sorted_list: List[Dict[str, Any]], quota: int, min_dist: float) -> None:
        added = 0
        for cand in sorted_list:
            if len(chosen) >= max_finals or added >= quota:
                break
            if cand["id"] in chosen_ids:
                continue
            if min_dist > 0.0 and any(_knobs_distance(cand["knobs"], c["knobs"]) < min_dist for c in chosen):
                continue
            chosen.append(cand)
            chosen_ids.add(cand["id"])
            added += 1

    by_total = sorted(pool, key=lambda t: (not t["short_score"]["disqualified"], t["short_score"]["total_score"]), reverse=True)
    by_clip = sorted(
        [t for t in pool if t["short_score"]["dimensions"]["liveliness"] >= 60.0] or pool,
        key=lambda t: (t["short_score"]["dimensions"]["anti_clip"], t["short_score"]["total_score"]),
        reverse=True,
    )
    by_live = sorted(
        [t for t in pool if t["short_score"]["dimensions"]["anti_clip"] >= 45.0] or pool,
        key=lambda t: (t["short_score"]["dimensions"]["liveliness"], t["short_score"]["total_score"]),
        reverse=True,
    )
    by_stab = sorted(
        pool,
        key=lambda t: (t["short_score"]["dimensions"]["stability"], t["short_score"]["total_score"]),
        reverse=True,
    )

    _pick_from(by_total, max(4, max_finals // 2 - 1), min_dist=0.14)
    _pick_from(by_clip, max(3, max_finals // 4), min_dist=0.14)
    _pick_from(by_live, max(3, max_finals // 4), min_dist=0.14)
    _pick_from(by_stab, 2, min_dist=0.14)
    # Fill remaining slots relaxing distance threshold
    _pick_from(by_total, max_finals - len(chosen), min_dist=0.06)
    _pick_from(by_total, max_finals - len(chosen), min_dist=0.0)
    return chosen


def _pareto_front_indices(items: List[Dict[str, Any]]) -> List[int]:
    objs = []
    for it in items:
        po = it["full_score"]["pareto_objectives"]
        objs.append((float(po["anti_clip"]), float(po["liveliness"]), float(po["stability_shape"])))
    front: List[int] = []
    for i, oi in enumerate(objs):
        dominated = False
        for j, oj in enumerate(objs):
            if i == j:
                continue
            if (oj[0] >= oi[0] and oj[1] >= oi[1] and oj[2] >= oi[2]) and (oj[0] > oi[0] or oj[1] > oi[1] or oj[2] > oi[2]):
                dominated = True
                break
        if not dominated:
            front.append(i)
    return front


def select_pareto_top3(
    finalists: List[Dict[str, Any]],
    authored_final: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Select 3 distinct Pareto champions: #1 Safe Anti-Clip, #2 Balanced Best, #3 Lively Flowing."""
    eligible = [f for f in finalists if f["id"] != "authored" and not f["full_score"]["disqualified"]]
    warning_fallback = False
    if not eligible:
        eligible = [f for f in finalists if f["id"] != "authored"]
        warning_fallback = True
    if not eligible:
        return []

    pf_idx = set(_pareto_front_indices(eligible))
    pf_pool = [eligible[i] for i in sorted(pf_idx)]
    auth_clip = float(authored_final["full_score"]["dimensions"]["anti_clip"])

    def _safe_key(it: Dict[str, Any]) -> Tuple[float, float]:
        d = it["full_score"]["dimensions"]
        po = it["full_score"]["pareto_objectives"]
        live_bonus = 0.0 if d["liveliness"] >= 65.0 else (d["liveliness"] - 65.0) * 1.5
        val = 0.60 * d["anti_clip"] + 0.25 * po["stability_shape"] + 0.15 * d["liveliness"] + live_bonus
        return (val, it["full_score"]["total_score"])

    def _balanced_key(it: Dict[str, Any]) -> Tuple[float, float]:
        d = it["full_score"]["dimensions"]
        return (it["full_score"]["total_score"], min(d["anti_clip"], d["liveliness"], d["stability"]))

    def _lively_key(it: Dict[str, Any]) -> Tuple[float, float]:
        d = it["full_score"]["dimensions"]
        po = it["full_score"]["pareto_objectives"]
        clip_floor = max(50.0, auth_clip - 12.0)
        clip_pen = 0.0 if d["anti_clip"] >= clip_floor else (d["anti_clip"] - clip_floor) * 1.4
        stab_pen = 0.0 if d["stability"] >= 62.0 else (d["stability"] - 62.0) * 1.2
        swing_tie = float(it["full_telemetry"]["overall"].get("lag_swing_mean_mm", 0.0)) * 0.08
        val = 0.56 * d["liveliness"] + 0.24 * d["anti_clip"] + 0.20 * po["stability_shape"] + clip_pen + stab_pen + swing_tie
        return (val, it["full_score"]["total_score"])

    picked: List[Dict[str, Any]] = []
    used_ids: set[str] = set()

    def _choose(key_fn, role_id: str, role_title: str, role_desc: str, prefer_distinct: bool = True) -> None:
        # Prefer Pareto front first, then full eligible pool
        for search_pool, min_d in ((pf_pool, 0.10 if prefer_distinct else 0.0), (eligible, 0.08 if prefer_distinct else 0.0), (eligible, 0.0)):
            ranked = sorted(search_pool, key=key_fn, reverse=True)
            for cand in ranked:
                if cand["id"] in used_ids:
                    continue
                if min_d > 0.0 and any(_knobs_distance(cand["knobs"], p["knobs"]) < min_d for p in picked):
                    continue
                entry = dict(cand)
                entry["champion_rank"] = len(picked) + 1
                entry["role_id"] = role_id
                entry["role_title"] = role_title
                entry["role_desc"] = role_desc
                entry["on_pareto_front"] = cand["id"] in {x["id"] for x in pf_pool}
                entry["fallback_warning"] = warning_fallback
                picked.append(entry)
                used_ids.add(cand["id"])
                return

    # Pick Balanced first as anchor, then Safe Anti-Clip, then Lively Flowing, then display in (#1 Safe, #2 Balanced, #3 Lively)
    _choose(_balanced_key, "balanced_best", "均衡推荐", "综合得分最高，防穿模、飘逸感与稳定性最平衡（日常首选）", prefer_distinct=False)
    _choose(_safe_key, "safe_anti_clip", "稳健防穿", "优先压低 14 机位显眼穿模与急转失控，同时拒绝变铁板", prefer_distinct=True)
    _choose(_lively_key, "lively_flowing", "飘逸灵动", "在守住防穿与稳定底线的前提下，保留更舒展轻灵的摆动幅度", prefer_distinct=True)

    # Order cleanly as: #1 稳健防穿, #2 均衡推荐, #3 飘逸灵动
    order_map = {"safe_anti_clip": 1, "balanced_best": 2, "lively_flowing": 3}
    picked.sort(key=lambda x: order_map.get(x["role_id"], 99))
    for i, item in enumerate(picked, 1):
        item["champion_rank"] = i
    return picked


def _run_gpu_worker_on_exported(
    blender_exe: Path,
    base_dir: Path,
    target_cloth: str,
    manifest_cands: List[Dict[str, Any]],
    gpu_preset: str,
    gpu_frame_stride: int,
    tmp_root: Path,
) -> Tuple[Dict[str, Any], float]:
    """Run 1x headless Blender GPU 14-camera batch visibility scan over already-exported candidate dirs."""
    t0 = time.perf_counter()
    tmp_root.mkdir(parents=True, exist_ok=True)
    manifest_path = tmp_root / "gpu_manifest.json"
    gpu_out_path = tmp_root / "gpu_results.json"
    manifest_obj = {
        "base_dir": str(base_dir),
        "target_cloth": target_cloth,
        "preset": gpu_preset,
        "frame_stride": max(1, int(gpu_frame_stride)),
        "out_json": str(gpu_out_path),
        "candidates": manifest_cands,
    }
    manifest_path.write_text(json.dumps(manifest_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    worker_py = SCRIPT_DIR / "cloth_opt_gpu_worker.py"
    b_cmd = [
        str(blender_exe),
        "--background",
        "--factory-startup",
        "--python", str(worker_py),
        "--", str(manifest_path),
    ]
    r_gpu = subprocess.run(b_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r_gpu.returncode != 0 or not gpu_out_path.is_file():
        raise RuntimeError(f"Headless GPU visibility worker failed (rc={r_gpu.returncode}):\n{r_gpu.stderr}\n{r_gpu.stdout}")
    gpu_data = json.loads(gpu_out_path.read_text(encoding="utf-8"))
    return gpu_data, round(time.perf_counter() - t0, 2)


def _write_progress(path: Optional[Path], stage: str, done: int, total: int, message: str) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "stage": stage,
                    "done": done,
                    "total": total,
                    "pct": round(100.0 * done / max(1, total), 1),
                    "message": message,
                    "updated_at": _dt.datetime.now().isoformat(timespec="seconds"),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    except Exception:
        pass


def render_review_markdown(payload: Dict[str, Any]) -> str:
    meta = payload["meta"]
    auth = payload["authored_baseline"]
    champs = payload["champions"]
    a_sc = auth["full_score"]
    a_ov = auth["full_telemetry"]["overall"]
    a_gpu = auth.get("gpu_visibility")

    lines: List[str] = []
    lines.append(f"# 布料自动进化炼丹复查报告 · `{meta['cloth']}` (v3.8)")
    lines.append("")
    lines.append(f"- **生成时间**：{meta['created_at']}")
    lines.append(f"- **目标资产**：`{meta['parts']}`（绝未改动原档）")
    lines.append(f"- **目标布料域**：`{meta['cloth']}`（背景互穿墙：{', '.join(meta['bg_cloths']) if meta['bg_cloths'] else '无'}）")
    r_hist = meta.get("rounds_history") or []
    r_str = f" | 闭环多轮精炼：`{len(r_hist)}/{meta.get('rounds_requested', 1)}` 轮" if r_hist else ""
    lines.append(f"- **考卷**：{meta['exam_name']}（初试 {meta['short_frames']} 帧 × {meta['short_trials']} 组 → 复试 {meta['full_frames']} 帧 × {meta['finals_count']} 名{r_str}）")
    lines.append(f"- **评分卡**：{meta['profile_name']}（`{meta['profile_id']}`）")
    if meta.get("seed_info"):
        lines.append(f"- **圆心精修种子**：`{meta['seed_info']['label']}`（局部半径 `±{meta['seed_info']['local_radius']}`）")
    sa = (meta.get("authored_meta") or {}).get("structureAudit")
    if isinstance(sa, dict) and sa.get("Status"):
        lines.append(f"- **结构预检**：**`{sa['Status']}`** — {sa.get('SummaryCn', '')}")
    active_f = meta.get("active_fine_knobs") or []
    if active_f:
        lines.append(f"- **能力感知激活旋钮（{len(active_f)} 维）**：`{', '.join(active_f)}`")
    lines.append(
        f"- **优化器与显卡**：`{meta['optimizer_backend']}` | 初试引擎：`{meta.get('stage1_backend', 'cpu')}` "
        f"（初试真视觉：`{meta.get('stage1_vis_cams', 0)}机位`）| "
        f"复试 14 机位：`{meta.get('vis_backend', 'off')} ({meta.get('gpu_renderer', '')})` "
        if meta['used_gpu_finals'] else
        f"- **优化器与显卡**：`{meta['optimizer_backend']}` | 初试引擎：`{meta.get('stage1_backend', 'cpu')}` | GPU 14机位复试：未启用"
    )
    lines.append(f"- **总耗时**：**`{meta['timings']['total_s']:.1f} s`**（初试 `{meta['timings']['short_stage_s']:.1f} s` / 复试 C# `{meta['timings']['full_batch_s']:.1f} s` / GPU 复试 `{meta['timings'].get('gpu_total_s', 0.0):.1f} s`）")
    if not meta.get("optuna_available", True):
        lines.append(
            "- **⚠️ 环境提示**：当前 Python 未安装 `optuna`，Phase 1 宏观搜盆已退化为纯 NumPy 采样（`cmaes` 模式的 Morris + Tri-CMA-ES 仍正常运行）；建议改用已装 Optuna 的 Blender 内置 `python.exe` 启动以获完整 Phase 1 TPE 搜索能力。"
        )
    lines.append("")

    dl_rep = payload.get("deadlock_report") or {}
    if payload.get("feasibility_alert") == "STOP_PURE_SIM_DEADLOCK":
        lines.append("> **🛑 纯物理可行性止损告警 (`STOP_PURE_SIM_DEADLOCK`) — 已取消默认推荐 `#2` 自动写回**")
        lines.append(f"> - **判定摘要**：{dl_rep.get('summary_cn', '')}")
        if dl_rep.get("top_gate_failures"):
            lines.append(f"> - **高频红线冲突**：`{'` / `'.join(dl_rep['top_gate_failures'][:4])}`")
        if dl_rep.get("structural_suspects"):
            lines.append(f"> - **关联结构疑点**：{'；'.join(dl_rep['structural_suspects'])}")
        for step_s in (dl_rep.get("next_steps_cn") or []):
            lines.append(f"> - **建议动作**：{step_s}")
        lines.append("")

    if len(r_hist) > 1:
        lines.append("## 0. 闭环多轮精炼演进轨迹")
        lines.append("")
        lines.append("| 轮次 | 模式 | 本轮初试组数 | 局部半径 | 复试最高分 | 相对上轮涨分 | 状态 |")
        lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :--- |")
        for rh in r_hist:
            lines.append(
                f"| **第 {rh['round']} 轮** | {rh['mode']} | `{rh['trials']}` | `{rh['radius']}` | "
                f"**`{rh['best_full_score']:.2f}`** | `{rh['delta']:+.2f}` | {rh['note']} |"
            )
        lines.append("")

    lines.append("## 1. 原文件 vs 帕累托 Top 3 成绩对照（复试全卷 60Hz + 14机位显眼度 + v3.7 新裁判）")
    lines.append("")
    lines.append("| 方案 | 定位 | 总分 | 评级 | 防穿 | 飘逸 | 稳定 | 廓形 | 摆动/速度 | 露肢率/P95 | 动态面积P95/Max | 横向P99/撕裂 | 瞬跳Max | GPU均/峰 |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    def _row(tag: str, role: str, sc_d: Dict[str, Any], ov_d: Dict[str, Any], gpu_d: Optional[Dict[str, Any]]) -> str:
        d = sc_d["dimensions"]
        g_s = f"{gpu_d['mean_vis_score']:.1f}/{gpu_d['peak_vis_score']:.0f}" if (gpu_d and gpu_d.get("ok")) else "-"
        le_s = (
            f"{ov_d.get('limb_exposure_ratio', 0.0)*100:.1f}%/{ov_d.get('limb_exposure_p95_mm', 0.0):.0f}mm"
            if sc_d.get("breakdown", {}).get("limb_exposure_active") else "关"
        )
        return (
            f"| **{tag}** | {role} | **{sc_d['total_score']:.2f}** | {sc_d['grade']} | "
            f"{d['anti_clip']:.1f} | {d['liveliness']:.1f} | {d['stability']:.1f} | {d['silhouette']:.1f} | "
            f"`{ov_d.get('lag_swing_mean_mm', 0.0):.0f}/{ov_d.get('rel_vel_mean_mps', 0.0):.2f}` | `{le_s}` | "
            f"`{ov_d.get('dyn_area_p95_ratio', 1.0):.2f}/{ov_d.get('dyn_area_max_ratio', 1.0):.2f}` | "
            f"`{ov_d.get('ring_stretch_p99', 1.0):.2f}/{ov_d.get('ring_tear_ratio', 0.0)*100:.1f}%` | "
            f"`{ov_d.get('pop_max_mm', 0.0):.0f}mm` | `{g_s}` |"
        )

    lines.append(_row("原文件 (authored)", "当前基线", a_sc, a_ov, a_gpu))
    for ch in champs:
        lines.append(_row(f"#{ch['champion_rank']} {ch['role_title']}", f"`{ch['id']}`", ch["full_score"], ch["full_telemetry"]["overall"], ch.get("gpu_visibility")))
    lines.append("")

    lines.append("## 2. 三冠军物理与 v3.7 正交精雕旋钮清单（100% 真机 `_c.hkx` 可写回）")
    lines.append("")
    au_m = meta["authored_meta"]
    lines.append(
        f"> 原档基线：阻尼 `{au_m.get('authoredDamping', 0):.4f}` | 重力Y `{au_m.get('authoredGravityY', 0):.1f}` | "
        f"TM=`{'开' if au_m.get('authoredTmEnabled') else '关'}` "
        f"(平移 `{au_m.get('authoredTmMinBlend', 0):.2f}→{au_m.get('authoredTmMaxBlend', 0):.2f}`, 旋转上限 `{au_m.get('authoredTmRotMaxBlend', 0):.2f}`)"
    )
    lines.append("")
    lines.append("| 冠军方案 | 阻尼 | 重力 | 平移TM(走→跑) | 旋转TM | 精细旋钮摘要（非中性项） |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :--- |")
    fine_labels = [
        ("stretch_scale", "str", "×"), ("bend_scale", "bnd", "×"), ("lr_scale", "lr", "×"),
        ("vert_stiff_scale", "vert", "×"), ("ring_stiff_scale", "ring", "×"), ("tether_stiff_scale", "teth", "×"),
        ("comp_len_scale", "cmpL", "×"), ("bend_vert_scale", "bV", "×"), ("bend_horiz_scale", "bH", "×"),
        ("rest_curv_scale", "rCurv", "×"), ("lr_depth_slope", "lrDep", ""), ("lr_maxd_front_scale", "lrF", "×"),
        ("lr_maxd_side_scale", "lrS", "×"), ("lr_maxd_back_scale", "lrB", "×"), ("lr_minn_delta_mm", "minN", "mm"),
        ("lr_maxn_delta_mm", "maxN", "mm"), ("lr_stiff_scale", "lrSt", "×"),
        ("particle_radius_delta_mm", "pR", "mm"), ("friction_scale", "fric", "×"),
    ]
    for ch in champs:
        ov = ch["overrides"]
        tm_s = f"{ov['tm_min_blend']:.2f}→{ov['tm_max_blend']:.2f}" if ov.get("tm_max_blend", 0) > 0 else "关"
        rot_s = f"0→{ov['tm_rot_max_blend']:.2f}" if ov.get("tm_rot_enable") else "关"
        f_toks: List[str] = []
        for k, short_n, unit in fine_labels:
            if k not in ov or ov[k] is None:
                continue
            v = float(ov[k])
            neutral = FINE_NEUTRAL_DEFAULTS.get(k, 1.0)
            if abs(v - neutral) <= (0.05 if unit == "mm" else 0.01):
                continue
            if unit == "mm" or k == "lr_depth_slope":
                f_toks.append(f"{short_n}{v:+.2f}{unit}" if k == "lr_depth_slope" else f"{short_n}{v:+.1f}{unit}")
            else:
                f_toks.append(f"{short_n}={v:.2f}{unit}")
        f_summary = ", ".join(f_toks) if f_toks else "（同原档中性）"
        lines.append(
            f"| **#{ch['champion_rank']} {ch['role_title']}** (`{ch['id']}`) | `{ov['damping']:.4f}` | "
            f"`{ov.get('gravity_scale', 1.0):.2f}×` | `{tm_s}` | `{rot_s}` | `{f_summary}` |"
        )
    lines.append("")

    col_groups = meta.get("collider_groups") or []
    if col_groups:
        lines.append("## 2.5 热点对称碰撞体联合微调清单（严格左右镜像 + 近/远端骨轴延伸 · 100% 真机 `_c.hkx` 可写回）")
        lines.append("")
        lines.append("| 冠军方案 | 碰撞体组（成员） | 半径 `dr` | 锥差 `±taper` | 外推 `dx` | 前后 `dz` | 近端延伸 `len_prox` | 远端延伸 `len_dist` |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for ch in champs:
            kn = ch.get("knobs") or {}
            for g in col_groups:
                gid = g["group_id"]
                dr_mm = float(kn.get(f"col_{gid}_dr", 0.0)) * 1000.0
                tp_mm = float(kn.get(f"col_{gid}_taper", 0.0)) * 1000.0 if g.get("has_tapered") else 0.0
                dx_mm = float(kn.get(f"col_{gid}_dx", 0.0)) * 1000.0 if g.get("has_lr_pair") else 0.0
                dz_mm = float(kn.get(f"col_{gid}_dz", 0.0)) * 1000.0
                lp_mm = float(kn.get(f"col_{gid}_len_prox", 0.0)) * 1000.0 if g.get("has_capsule") else 0.0
                ld_mm = float(kn.get(f"col_{gid}_len_dist", 0.0)) * 1000.0 if g.get("has_capsule") else 0.0
                mnames = ", ".join(m["name"] for m in g.get("members", []))
                lines.append(
                    f"| **#{ch['champion_rank']}** (`{ch['id']}`) | **{g['label']}** (`{mnames}`) | "
                    f"`{dr_mm:+.1f}mm` | `{tp_mm:+.1f}mm` | `{dx_mm:+.1f}mm` | `{dz_mm:+.1f}mm` | `{lp_mm:+.1f}mm` | `{ld_mm:+.1f}mm` |"
                )
        lines.append("")

    lines.append("## 3. Top 5 病灶归因卡（精准定位动作、帧号、病因与关联热点碰撞体）")
    lines.append("")
    for ch in champs:
        lines.append(f"### #{ch['champion_rank']} {ch['role_title']} (`{ch['id']}`) — {ch['role_desc']}")
        cp_diag = ((ch.get("full_score") or {}).get("breakdown") or {}).get("crease_peak_diagnostics")
        if isinstance(cp_diag, dict) and cp_diag.get("worst_clips"):
            wc0 = cp_diag["worst_clips"][0]
            guard_tag = "防稀释已触发" if cp_diag.get("diluted_guarded") else "常规监控"
            lines.append(
                f"> 尖峰折痕诊断（{guard_tag}）：Top-3均 `{cp_diag.get('hot_disp_crease_edges', 0)}/{cp_diag.get('hot_sim_crease_edges', 0)}` 条"
                f" · 最差 `{wc0.get('clip', '')}` (`f{wc0.get('global_start', 0)}~f{wc0.get('global_end', 0)}`: "
                f"渲染 `{wc0.get('disp_peak_edges', 0)}` / 模拟 `{wc0.get('sim_peak_edges', 0)}` 条, 反卷 `{wc0.get('hem_inv_max_mm', 0)}mm`)"
            )
        cards = ch.get("diagnosis_top5") or []
        if not cards:
            lines.append("- 未检出显著高危病灶（全卷表现干净！）。")
        else:
            for idx_c, card in enumerate(cards, 1):
                if card.get("frame_end") is not None:
                    frame_lbl = f"**f{card['frame']}~f{card['frame_end']} 区间**"
                else:
                    frame_lbl = f"第 **{card['frame']}** 帧"
                lines.append(
                    f"- **{idx_c}. [{card['cause']}]** `{card['clip']}` {frame_lbl} — {card['summary']}"
                    f"｜热点：`{card['hotspot_colliders']}`｜建议：{card['hint']}"
                )
        lines.append("")

    lines.append("## 4. 真机 ME3 补位检查提醒（离线无法 100% 替代的实机细节）")
    lines.append("")
    lines.append("1. **游戏真实光照与法线折痕**：进圆桌/赐福点实机旋转相机，重点看褶皱高光和布面阴影是否自然。")
    lines.append("2. **极端人工狂转鼠标回中**：实机猛甩鼠标 360° 急停，确认后摆/下摆回弹不过分生硬、不卡中线。")
    lines.append("3. **台阶与高落差落地**：实机在楼梯斜坡、高台跳落测试贴地自然度与碰撞体摩擦力手感。")
    lines.append("4. **快捷试穿命令**：用 `ClothQaRunner.exe --apply-params --sync-lo` 克隆独立 ME3 测试副本 `.partsbnd.dcx`（原文件零改动）。")
    lines.append("")
    lines.append("*—— by Antigravity*")
    return "\n".join(lines) + "\n"


def _narrow_bound(val: float, lo: float, hi: float, radius: float) -> Tuple[float, float]:
    span = max(1e-6, hi - lo)
    half = span * max(0.03, min(0.50, radius))
    nlo = max(lo, val - half)
    nhi = min(hi, val + half)
    if nhi <= nlo + 1e-6:
        return lo, hi
    return nlo, nhi


def _fetch_cpu_collider_blame(
    runner_exe: Path,
    parts_path: Path,
    cloth_name: str,
    clips_spec: str,
    anim_dir: Path,
    skel_path: Optional[Path],
    threads: int,
    extra_runner_args: List[str],
    probe_overrides: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Run 1 fast CPU batch pass (~1-2s) to extract exact per-collider clip & limb blame for Phase 3 hotspot targeting. [Antigravity]"""
    with BatchEvalServer(
        runner_exe=runner_exe,
        parts_path=parts_path,
        cloth_name=cloth_name,
        clips_spec=clips_spec,
        anim_dir=anim_dir,
        skel_path=skel_path,
        radar_stride=2,
        threads=threads,
        use_gpu=False,
        extra_runner_args=extra_runner_args,
    ) as srv_cpu:
        res_list, _ = srv_cpu.eval_batch([{"id": "p1_hotspot_probe", "overrides": probe_overrides}])
    return (res_list[0].get("overall") or {}).get("collider_blame") or []


def _knobs_to_unit_vec(
    knobs: Dict[str, float],
    keys: List[str],
    bmap: Dict[str, Tuple[float, float]],
) -> np.ndarray:
    """Encode knob dict into normalized [0, 1]^D vector (log10 transform for damping). [Antigravity]"""
    out = np.zeros(len(keys), dtype=np.float64)
    for i, k in enumerate(keys):
        if k == "damping":
            lo, hi = bmap["one_minus_damp_log10"]
            val = math.log10(max(1e-4, 1.0 - float(knobs.get("damping", 0.99))))
        else:
            lo, hi = bmap[k]
            dv = FINE_NEUTRAL_DEFAULTS.get(k, 0.0 if k.startswith("col_") else 1.0)
            val = float(knobs.get(k, dv))
        out[i] = float(np.clip((val - lo) / max(1e-9, hi - lo), 0.0, 1.0))
    return out


def _unit_vec_to_knobs(
    u: np.ndarray,
    keys: List[str],
    bmap: Dict[str, Tuple[float, float]],
    fixed_base: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Decode normalized [0, 1]^D vector back to knob dict, preserving frozen/fixed base keys. [Antigravity]"""
    wk: Dict[str, float] = dict(fixed_base) if fixed_base else {}
    for i, k in enumerate(keys):
        ui = float(np.clip(u[i], 0.0, 1.0))
        if k == "damping":
            lo, hi = bmap["one_minus_damp_log10"]
            wk["damping"] = 1.0 - (10.0 ** (lo + ui * (hi - lo)))
        else:
            lo, hi = bmap[k]
            wk[k] = lo + ui * (hi - lo)
    return wk


def _pick_style_elite_knobs(
    trials: List[Dict[str, Any]],
    fallback_knobs: Dict[str, float],
) -> Dict[str, Dict[str, float]]:
    """Select distinct starting elites for (balanced, safe_anti_clip, lively_flowing) CMA-ES sub-populations. [Antigravity]"""
    pool = [t for t in trials if t.get("id") != "authored" and not t["short_score"].get("disqualified")]
    if not pool:
        pool = [t for t in trials if t.get("id") != "authored"]
    if not pool:
        return {"balanced": dict(fallback_knobs), "safe_anti_clip": dict(fallback_knobs), "lively_flowing": dict(fallback_knobs)}
    out: Dict[str, Dict[str, float]] = {}
    for st in ("balanced", "safe_anti_clip", "lively_flowing"):
        best_t = max(pool, key=lambda t: opt_samplers.scalarize_style_score(t["short_score"], st))
        out[st] = dict(best_t.get("knobs") or fallback_knobs)
    return out


def _blame_group_shares(blame_grps: List[Dict[str, Any]]) -> Dict[str, float]:
    tot = sum(max(0.0, float(g.get("blame_score", 0.0))) for g in (blame_grps or []))
    if tot <= 1e-9:
        return {}
    return {str(g["group_id"]): max(0.0, float(g.get("blame_score", 0.0))) / tot for g in blame_grps}


def run_optimization(args: argparse.Namespace) -> Dict[str, Any]:
    t_all = time.perf_counter()
    timings: Dict[str, float] = {"short_stage_s": 0.0, "full_batch_s": 0.0, "gpu_scan_s": 0.0, "gpu_total_s": 0.0}

    runner_exe = find_runner_exe()
    exam_data: Optional[Dict[str, Any]] = None
    exam_path: Optional[Path] = None
    clip_weights: Optional[Dict[str, float]] = None
    core_clips: Optional[List[str]] = None
    if args.exam:
        exam_data, exam_path = load_exam_suites(args.exam, allow_unverified=args.allow_unverified_exam)
        short_clips = args.short_clips or ",".join(exam_data["short_exam"]["clips"])
        full_clips = args.full_clips or ",".join(exam_data["full_exam"]["clips"])
        exam_name = str(exam_data.get("name", exam_data.get("suite_id", args.exam)))
        clip_weights = exam_data.get("clip_weights") or None
        core_clips = exam_data.get("core_clips") or None
    else:
        if not args.short_clips:
            raise ValueError("Either --exam or --short-clips must be specified.")
        short_clips = args.short_clips
        full_clips = args.full_clips or args.short_clips
        exam_name = "自定义动作集"

    anim_dir = find_anim_dir(exam_data, exam_path, explicit=args.anim_dir)
    skel_path: Optional[Path] = None
    if args.skel:
        skel_path = Path(args.skel).resolve()
    elif exam_data and exam_path and exam_data.get("skeleton_archive"):
        cand_s = (exam_path.parent / str(exam_data["skeleton_archive"])).resolve()
        if cand_s.is_file():
            skel_path = cand_s

    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    prog_path = Path(args.progress_json).resolve() if args.progress_json else None

    vis_backend_req = str(getattr(args, "vis_backend", "auto") or "auto").strip().lower()
    stage1_vis_cams_req = int(getattr(args, "stage1_vis_cams", 6))
    want_opencl_vis = (not args.no_gpu) and (vis_backend_req in ("auto", "opencl"))
    need_blender_probe = (not args.no_gpu) and (vis_backend_req in ("auto", "blender"))
    blender_exe = find_blender_exe(args.blender_exe) if need_blender_probe else None
    use_gpu = (not args.no_gpu) and (want_opencl_vis or (blender_exe is not None))

    extra_runner_args: List[str] = []
    if getattr(args, "smithbox", ""):
        extra_runner_args.extend(["--smithbox", str(args.smithbox)])
    if getattr(args, "libs_dir", ""):
        extra_runner_args.extend(["--libs-dir", str(args.libs_dir)])
    if getattr(args, "res", ""):
        extra_runner_args.extend(["--res", str(args.res)])
    if getattr(args, "oodle", ""):
        extra_runner_args.extend(["--oodle", str(args.oodle)])

    # --- Workflow C (v3.8 M4): --chain-domains multi-domain auto-chained optimization ---
    chain_spec = str(getattr(args, "chain_domains", "") or "").strip()
    if chain_spec:
        if not args.parts:
            raise ValueError("--parts is required when using --chain-domains.")
        chain_out = Path(args.out_dir).resolve() if args.out_dir else (_get_default_opt_runs_root() / f"{stamp}_CHAIN")
        return wf.run_chain_domains(
            args=args,
            runner_exe=runner_exe,
            anim_dir=anim_dir,
            skel_path=skel_path,
            exam_name=exam_name,
            short_clips=short_clips,
            full_clips=full_clips,
            clip_weights=clip_weights,
            core_clips=core_clips,
            blender_exe=blender_exe,
            use_gpu=use_gpu,
            extra_runner_args=extra_runner_args,
            out_dir=chain_out,
            prog_path=prog_path,
            run_opt_fn=run_optimization,
            batch_server_cls=BatchEvalServer,
            gpu_worker_fn=_run_gpu_worker_on_exported,
            semantic_bucket_fn=_semantic_collider_bucket,
            resolve_active_knobs_fn=resolve_active_fine_knobs,
        )

    if not str(getattr(args, "cloth", "") or "").strip():
        raise ValueError("--cloth is required unless --chain-domains is specified.")

    profile_id = args.profile.strip() or scorer.recommend_profile_id(args.cloth)
    user_pdir = Path(args.user_profiles_dir) if args.user_profiles_dir else None
    profile = scorer.load_profile(profile_id, user_dir=user_pdir)

    safe_cloth = "".join(c if (c.isalnum() or c in "_-") else "_" for c in args.cloth)
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (_get_default_opt_runs_root() / f"{stamp}_{safe_cloth}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Workflow A: --compare-parts blind multi-version scoring ---
    if getattr(args, "compare_parts", ""):
        p_tokens = [Path(x.strip()).resolve() for x in str(args.compare_parts).split(",") if x.strip()]
        if len(p_tokens) < 2:
            raise ValueError("--compare-parts requires at least 2 comma-separated .partsbnd.dcx paths.")
        return wf.run_compare_parts(
            parts_list=p_tokens,
            cloth_name=args.cloth,
            clips_spec=full_clips,
            exam_name=exam_name,
            anim_dir=anim_dir,
            skel_path=skel_path,
            profile=profile,
            clip_weights=clip_weights,
            core_clips=core_clips,
            runner_exe=runner_exe,
            blender_exe=blender_exe,
            use_gpu=use_gpu,
            gpu_preset=args.gpu_preset,
            gpu_frame_stride=args.gpu_frame_stride,
            threads=args.threads,
            extra_runner_args=extra_runner_args,
            out_dir=out_dir,
            batch_server_cls=BatchEvalServer,
            gpu_worker_fn=_run_gpu_worker_on_exported,
            semantic_bucket_fn=_semantic_collider_bucket,
            anchor_idx=int(getattr(args, "anchor_idx", 0)),
            vis_backend_req=vis_backend_req,
            gpu_max_particles=int(getattr(args, "gpu_max_particles", 1300)),
        )

    if not args.parts:
        raise ValueError("--parts is required unless --compare-parts is used.")
    parts_path = Path(args.parts).resolve()
    if not parts_path.is_file():
        raise FileNotFoundError(f"Parts archive not found: {parts_path}")

    # --- Workflow B: --calibrate-profile one-click model measurement & custom profile generator ---
    if getattr(args, "calibrate_profile", False):
        return wf.run_calibrate_profile(
            runner_exe=runner_exe,
            parts_path=parts_path,
            cloth_name=args.cloth,
            clips_spec=short_clips,
            exam_name=exam_name,
            anim_dir=anim_dir,
            skel_path=skel_path,
            base_profile=profile,
            out_dir=out_dir,
            threads=args.threads,
            extra_runner_args=extra_runner_args,
            batch_server_cls=BatchEvalServer,
            semantic_bucket_fn=_semantic_collider_bucket,
            resolve_active_knobs_fn=resolve_active_fine_knobs,
        )

    if (not args.no_gpu) and (not want_opencl_vis) and (blender_exe is None):
        print("[WARN] Blender executable not found; falling back to C# full-exam scoring without GPU 14-cam scan.", file=sys.stderr)

    seed_bundle: Optional[Dict[str, Any]] = None
    seed_local_radius = float(np.clip(getattr(args, "local_radius", 0.25), 0.05, 0.50))
    if getattr(args, "seed_params", ""):
        seed_bundle = wf.load_seed_params(Path(args.seed_params).resolve(), champion_rank=int(getattr(args, "seed_champion", 2)))
        seed_bundle["local_radius"] = seed_local_radius

    eff_bounds = resolve_effective_bounds(profile)
    stage1_mode = str(getattr(args, "stage1_backend", "auto") or "auto").strip().lower()
    use_gpu_stage1 = stage1_mode in ("auto", "gpu")
    finals_backend_req = str(getattr(args, "finals_backend", "auto") or "auto").strip().lower()
    want_dual_gpu_session = use_gpu_stage1 and finals_backend_req in ("auto", "gpu")
    want_standalone_gpu_finals_plan = (not want_dual_gpu_session) and (
        finals_backend_req == "gpu"
        or (finals_backend_req == "auto" and want_opencl_vis)
    )
    want_opencl_vis_dual = want_opencl_vis and want_dual_gpu_session
    want_opencl_vis_any_finals = want_opencl_vis and (want_dual_gpu_session or want_standalone_gpu_finals_plan)
    if (not args.no_gpu) and vis_backend_req == "opencl" and (not want_opencl_vis_any_finals):
        print(
            "[WARN] --vis-backend opencl requires GPU finals, but --finals-backend cpu disabled GPU finals; "
            "14-cam visibility scan is disabled (remove --finals-backend cpu or use --vis-backend blender).",
            file=sys.stderr,
        )
    stage1_vis_cams_init = stage1_vis_cams_req if (want_opencl_vis and use_gpu_stage1) else 0
    n_rounds = max(1, int(getattr(args, "rounds", 1)))
    opt_col_mode = str(getattr(args, "opt_colliders", "auto") or "auto").strip().lower()
    early_stop_delta = float(getattr(args, "early_stop_delta", 0.30))
    sampler_mode = str(getattr(args, "sampler", "cmaes") or "cmaes").strip().lower()
    fine_level = str(getattr(args, "fine_level", "standard") or "standard").strip().lower()
    use_morris = not bool(getattr(args, "no_morris", False))

    if not HAS_OPTUNA:
        print(
            "[WARN] Current Python lacks 'optuna': Phase 1 macro TPE falls back to pure-NumPy "
            f"(active backend='{format_optimizer_backend(sampler_mode, False)}'). "
            "Tip: run via Blender's bundled python.exe (where optuna is installed) for full TPE+CMA-ES.",
            file=sys.stderr,
        )

    print(
        f"[v3.8 OPT] target={args.cloth} | exam={exam_name} | profile={profile['name']}({profile['id']}) | "
        f"sampler={sampler_mode.upper()}({'Morris+TriCMA' if sampler_mode == 'cmaes' else 'TPE-CL'}) | "
        f"backend={format_optimizer_backend(sampler_mode, HAS_OPTUNA)} | fine={fine_level} | "
        f"stage1={'GPU-OpenCL' if use_gpu_stage1 else 'CPU-MT'}(vis={stage1_vis_cams_init}cam) | "
        f"finals={finals_backend_req.upper()} | vis={vis_backend_req.upper() if use_gpu else 'OFF'} | rounds={n_rounds}"
    )
    _write_progress(prog_path, "init", 0, args.trials, "正在初始化 v3.8 单进程双卷常驻求解器与能力体检...")

    all_short_trials: List[Dict[str, Any]] = []
    authored_short_rec: Dict[str, Any] = {}
    stage1_backend_actual = "cpu"
    finals_backend_actual = "cpu_16t"
    vis_backend_actual = "off"
    stage1_vis_cams_actual = 0
    vis_base_depth_mb = 0.0
    vis_bake_ms = 0
    dual_exam_single_process = False
    col_groups: List[Dict[str, Any]] = []
    active_fine_knobs: List[str] = []
    active_p3_domain: List[str] = []
    morris_report: Optional[Dict[str, Any]] = None
    active_joint_keys: Optional[List[str]] = None
    frozen_joint_base: Dict[str, float] = {}
    rounds_history: List[Dict[str, Any]] = []
    final_records_by_id: Dict[str, Dict[str, Any]] = {}
    authored_final: Optional[Dict[str, Any]] = None
    champions: List[Dict[str, Any]] = []
    gpu_renderer = ""
    short_total_frames = 0
    full_total_frames = 0
    authored_meta: Dict[str, Any] = {}
    bg_cloths: List[str] = []
    batch_sz = 32
    next_tid = 1

    # Single-process dual-exam fusion: unpack .partsbnd / decode union clips / skin static body ONCE!
    # In OpenCL vis mode, ZERO base_cache / verts.f32 / qa_hits_v2.bin files are written to disk! [Antigravity]
    with tempfile.TemporaryDirectory(prefix="cloth_opt_finals_") as tmp_root_s:
      tmp_root = Path(tmp_root_s)
      base_dir = (tmp_root / "base_cache") if (use_gpu and (blender_exe is not None) and not want_opencl_vis_any_finals) else None
      with BatchEvalServer(
        runner_exe=runner_exe,
        parts_path=parts_path,
        cloth_name=args.cloth,
        clips_spec=short_clips,
        anim_dir=anim_dir,
        skel_path=skel_path,
        radar_stride=args.radar_stride,
        threads=args.threads,
        export_base_dir=base_dir if (want_dual_gpu_session and not want_opencl_vis_dual) else None,
        use_gpu=use_gpu_stage1,
        gpu_chunk=int(getattr(args, "gpu_chunk", 32)),
        gpu_max_particles=int(getattr(args, "gpu_max_particles", 1300)),
        full_clips_spec=full_clips if want_dual_gpu_session else "",
        full_radar_stride=1,
        vis_enable=want_opencl_vis_dual or (stage1_vis_cams_init > 0),
        vis_preset=args.gpu_preset,
        vis_frame_stride=args.gpu_frame_stride,
        stage1_vis_cams=stage1_vis_cams_init,
        extra_runner_args=extra_runner_args,
      ) as srv:
        ready = srv.ready_info
        authored_meta = ready.get("authored", {})
        bg_cloths = ready.get("bg_cloths", [])
        short_total_frames = int(ready.get("total_frames", 0))
        static_measure_raw = authored_meta.get("staticMeasure") if isinstance(authored_meta, dict) else None
        static_measure = dict(static_measure_raw) if isinstance(static_measure_raw, dict) else {}
        if isinstance(authored_meta, dict):
            if "numDispVerts" in authored_meta and "num_disp_verts" not in static_measure:
                static_measure["num_disp_verts"] = int(authored_meta.get("numDispVerts") or 0)
            if "numParticles" in authored_meta and "num_particles" not in static_measure:
                static_measure["num_particles"] = int(authored_meta.get("numParticles") or 0)
        if not static_measure:
            static_measure = None
        caps = authored_meta.get("capabilities") if isinstance(authored_meta, dict) else {}
        active_fine_knobs = resolve_active_fine_knobs(caps)
        active_p3_domain = resolve_active_p3_domain_knobs(caps)

        actual_be = str(ready.get("backend", "cpu"))
        actual_dev = str(ready.get("device", ""))
        stage1_gpu_active = (actual_be == "gpu_opencl")
        vis_opencl_ready = stage1_gpu_active and bool(ready.get("vis_opencl", False))
        stage1_vis_cams_actual = stage1_vis_cams_init if vis_opencl_ready else 0
        vis_base_depth_mb = float(ready.get("vis_base_depth_mb", 0.0)) if vis_opencl_ready else 0.0
        vis_bake_ms = int(ready.get("vis_bake_ms", 0)) if vis_opencl_ready else 0

        # If OpenCL vis is unavailable (GPU fallback OR VRAM pre-bake declined) while we skipped base_cache,
        # route finals via srv_full so Blender 14-cam fallback still works cleanly! [Antigravity]
        if (not vis_opencl_ready) and want_opencl_vis_dual and use_gpu and (blender_exe is not None):
            dual_exam_single_process = False
            base_dir = tmp_root / "base_cache"
        else:
            dual_exam_single_process = bool(ready.get("dual_exam", False)) and finals_backend_req in ("auto", "gpu")

        opencl_vis_finals = (not args.no_gpu) and want_opencl_vis and dual_exam_single_process and vis_opencl_ready
        if opencl_vis_finals:
            vis_backend_actual = "opencl_in_vram"
            gpu_renderer = f"OpenCL ({actual_dev})" if actual_dev else "OpenCL"
        elif not args.no_gpu and want_opencl_vis and (not dual_exam_single_process) and want_standalone_gpu_finals_plan:
            vis_backend_actual = "opencl_standalone"
        elif use_gpu and (blender_exe is not None):
            vis_backend_actual = "blender_atlas"
        else:
            vis_backend_actual = "off"

        if dual_exam_single_process:
            full_total_frames = int(ready.get("full_total_frames", 0))
            finals_backend_actual = "gpu_strict_dual" if stage1_gpu_active else "cpu_fallback_dual"
        else:
            finals_backend_actual = "cpu_16t"
        if stage1_gpu_active:
            stage1_backend_actual = f"gpu_opencl ({actual_dev})" if actual_dev else "gpu_opencl"
        elif ready.get("gpu_fallback"):
            stage1_backend_actual = f"cpu_fallback ({ready.get('fallback_reason', '')})"
        else:
            stage1_backend_actual = "cpu_16t"

        req_bs = int(args.batch_size)
        if req_bs <= 0:
            batch_sz = (48 if args.trials >= 240 else 32) if stage1_gpu_active else 16
        else:
            batch_sz = max(4, min(64, req_bs))

        sa_meta = authored_meta.get("structureAudit") if isinstance(authored_meta, dict) else None
        if isinstance(sa_meta, dict) and sa_meta.get("Status") in ("WARN", "CRITICAL"):
            print(f"  [PRE-FLIGHT {sa_meta['Status']}] {args.cloth}: {sa_meta.get('SummaryCn', '')}")
        lo_meta = authored_meta.get("loTextureAudit") if isinstance(authored_meta, dict) else None
        if isinstance(lo_meta, dict) and lo_meta.get("Status") not in (None, "", "PASS"):
            print(f"  [PRE-FLIGHT LO-{lo_meta.get('Status')}] {lo_meta.get('SummaryCn', '')}")
        vis_info_str = (
            f", vis=OpenCL({ready.get('vis_cached_frames', 0)}f, {vis_base_depth_mb:.0f}MB, bake={vis_bake_ms}ms, s1={stage1_vis_cams_actual}cam)"
            if vis_opencl_ready else ""
        )
        print(
            f"  [Stage 1] Server READY [{stage1_backend_actual}] in {ready.get('init_ms', 0)} ms "
            f"(frames={short_total_frames}, shape={caps.get('shapeMode', '?')}, fine={len(active_fine_knobs)}D, p3_dom={len(active_p3_domain)}D{vis_info_str})"
        )

        # Evaluate authored anchor first & resolve v3 skeleton profile against authored baseline
        res_auth, ms_auth = srv.eval_batch(
            [{"id": "authored", "overrides": None}],
            vis_cams=stage1_vis_cams_actual if stage1_vis_cams_actual > 0 else None,
            vis_preset=args.gpu_preset if stage1_vis_cams_actual > 0 else None,
        )
        auth_tel = res_auth[0]
        auth_short_gvis_raw = auth_tel.get("gpu_visibility")
        auth_short_gvis = auth_short_gvis_raw if (isinstance(auth_short_gvis_raw, dict) and auth_short_gvis_raw.get("ok")) else None
        resolved_short_profile = scorer.resolve_profile_with_baseline(profile, authored_report=auth_tel, static_measure=static_measure)
        # In Stage 1 short exam, cap visual blend weight at 0.35 (65% 3D body-clip guard + 35% OpenCL camera visibility)
        # so the optimizer never cheats by hiding inner-skirt leg clipping from short-exam cameras and tripping full-exam core clips! [Antigravity]
        if stage1_vis_cams_actual > 0:
            s_gov = (resolved_short_profile.get("anti_clip") or {}).get("gpu_override")
            if isinstance(s_gov, dict):
                s_gov["blend_weight"] = min(float(s_gov.get("blend_weight", 0.75)), 0.35)
        auth_sc = scorer.score_candidate(
            auth_tel, resolved_short_profile,
            gpu_visibility=auth_short_gvis,
            authored_overall=auth_tel,
            authored_gpu=auth_short_gvis,
            clip_weights=clip_weights, core_clips=core_clips, static_measure=static_measure,
        )
        authored_short_rec = {"id": "authored", "knobs": {}, "overrides": None, "short_telemetry": auth_tel, "short_score": auth_sc}
        all_short_trials.append(authored_short_rec)
        s1_vis_tag = f" | {stage1_vis_cams_actual}cam={auth_short_gvis['mean_vis_score']:.1f}/{auth_short_gvis['peak_vis_score']:.0f}" if auth_short_gvis else ""
        print(f"    authored short={auth_sc['total_score']:.2f} ({auth_sc['grade']}{s1_vis_tag}) in {ms_auth} ms")

        def _score_short_tel(tel: Dict[str, Any]) -> Dict[str, Any]:
            gv = tel.get("gpu_visibility")
            gv_arg = gv if (isinstance(gv, dict) and gv.get("ok")) else None
            return scorer.score_candidate(
                tel, resolved_short_profile,
                gpu_visibility=gv_arg,
                authored_overall=auth_tel,
                authored_gpu=auth_short_gvis,
                clip_weights=clip_weights, core_clips=core_clips, static_measure=static_measure,
            )

        def _eval_and_record(
            specs: List[Dict[str, Any]],
            meta_list: List[Tuple[str, Dict[str, float], Dict[str, Any], Any, str]],
            target_study: Any = None,
            round_trials_sink: Optional[List[Dict[str, Any]]] = None,
        ) -> Tuple[int, float]:
            res_b, ms_b = srv.eval_batch(
                specs,
                vis_cams=stage1_vis_cams_actual if stage1_vis_cams_actual > 0 else None,
                vis_preset=args.gpu_preset if stage1_vis_cams_actual > 0 else None,
            )
            best_b = 0.0
            for (cid, wk, ov, t_obj, ph_tag), tel in zip(meta_list, res_b):
                sc = _score_short_tel(tel)
                if sc["total_score"] > best_b:
                    best_b = sc["total_score"]
                rec = {"id": cid, "phase": ph_tag, "knobs": wk, "overrides": ov, "short_telemetry": tel, "short_score": sc}
                all_short_trials.append(rec)
                if round_trials_sink is not None:
                    round_trials_sink.append(rec)
                po = sc["pareto_objectives"]
                pen = 0.35 if sc["disqualified"] else 1.0
                if target_study is not None and t_obj is not None:
                    target_study.tell(t_obj, [po["anti_clip"] * pen, po["liveliness"] * pen, po["stability_shape"] * pen])
            return ms_b, best_b

        def _suggest_from_bounds(t_obj, keys: List[str], bmap: Dict[str, Tuple[float, float]]) -> Dict[str, float]:
            out_k: Dict[str, float] = {}
            for k in keys:
                if k == "damping":
                    ld = t_obj.suggest_float("one_minus_damp_log10", *bmap["one_minus_damp_log10"])
                    out_k["damping"] = 1.0 - (10.0 ** ld)
                else:
                    lo, hi = bmap[k]
                    out_k[k] = t_obj.suggest_float(k, lo, hi)
            return out_k

        def _knobs_to_enq_map(wk: Dict[str, float], keys: List[str], bmap: Dict[str, Tuple[float, float]]) -> Dict[str, float]:
            enq: Dict[str, float] = {}
            for k in keys:
                if k == "damping":
                    lo, hi = bmap["one_minus_damp_log10"]
                    enq["one_minus_damp_log10"] = float(np.clip(math.log10(max(1e-4, 1.0 - wk.get("damping", 0.99))), lo, hi))
                else:
                    lo, hi = bmap[k]
                    dv = FINE_NEUTRAL_DEFAULTS.get(k, 0.0 if k.startswith("col_") else 1.0)
                    enq[k] = float(np.clip(wk.get(k, dv), lo, hi))
            return enq

        # Lazy Stage 2 persistent server (only created if dual-exam GPU single-process is disabled)
        srv_full: Optional[BatchEvalServer] = None
        srv_full_is_gpu = False
        authored_full_tel: Optional[Dict[str, Any]] = None
        authored_full_gpu_arg: Optional[Dict[str, Any]] = None
        resolved_full_profile: Optional[Dict[str, Any]] = None

        def _run_round_finals(round_idx: int, cand_pool: List[Dict[str, Any]], carry_champions: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], float]:
            nonlocal srv_full, srv_full_is_gpu, finals_backend_actual, vis_backend_actual, full_total_frames, authored_full_tel, authored_full_gpu_arg, resolved_full_profile, authored_final, gpu_renderer, base_dir
            n_finals = max(6, min(32, int(args.finals)))
            picked = select_diverse_finalists(cand_pool, max_finals=n_finals)
            # Ensure previous round true champions stay in the comparison pool (monotonic non-decreasing guarantee)
            eval_queue: List[Dict[str, Any]] = []
            seen_ids: set[str] = set()
            if authored_full_tel is None:
                eval_queue.append(authored_short_rec)
                seen_ids.add("authored")
            for p in picked:
                cid = str(p["id"])
                if cid not in seen_ids and cid not in final_records_by_id:
                    eval_queue.append(p)
                    seen_ids.add(cid)

            if not eval_queue:
                cur_all = list(final_records_by_id.values())
                assert authored_final is not None
                return select_pareto_top3(cur_all, authored_final), max(c["full_score"]["total_score"] for c in carry_champions) if carry_champions else 0.0

            want_standalone_gpu_finals = (not dual_exam_single_process) and (
                finals_backend_req == "gpu"
                or (finals_backend_req == "auto" and want_opencl_vis)
            )
            want_standalone_opencl_vis = want_standalone_gpu_finals and want_opencl_vis
            if not dual_exam_single_process and srv_full is None:
                if (not want_standalone_opencl_vis) and use_gpu and (blender_exe is not None) and base_dir is None:
                    base_dir = tmp_root / "base_cache"
                srv_full = BatchEvalServer(
                    runner_exe=runner_exe,
                    parts_path=parts_path,
                    cloth_name=args.cloth,
                    clips_spec=full_clips,
                    anim_dir=anim_dir,
                    skel_path=skel_path,
                    radar_stride=1,
                    threads=args.threads,
                    export_base_dir=None if want_standalone_opencl_vis else base_dir,
                    use_gpu=want_standalone_gpu_finals,
                    gpu_chunk=int(getattr(args, "gpu_chunk", 32)),
                    gpu_max_particles=int(getattr(args, "gpu_max_particles", 1300)),
                    vis_enable=want_standalone_opencl_vis,
                    vis_preset=args.gpu_preset,
                    vis_frame_stride=args.gpu_frame_stride,
                    extra_runner_args=extra_runner_args,
                )
                srv_full.__enter__()
                full_total_frames = int(srv_full.ready_info.get("total_frames", 0))
                if want_standalone_gpu_finals:
                    srv_full_is_gpu = str(srv_full.ready_info.get("backend", "")) == "gpu_opencl"
                    finals_backend_actual = "gpu_strict_standalone" if srv_full_is_gpu else "cpu_fallback_standalone"
                    if srv_full_is_gpu and bool(srv_full.ready_info.get("vis_opencl", False)):
                        vis_backend_actual = "opencl_in_vram"
                        dev_s = str(srv_full.ready_info.get("device", ""))
                        gpu_renderer = f"OpenCL ({dev_s})" if dev_s else "OpenCL"
                    elif use_gpu and (blender_exe is not None):
                        # Standalone GPU fell back to CPU or OpenCL vis declined -> fall back cleanly to Blender atlas
                        srv_full.__exit__(None, None, None)
                        srv_full = None
                        srv_full_is_gpu = False
                        want_standalone_gpu_finals = False
                        base_dir = tmp_root / "base_cache"
                        srv_full = BatchEvalServer(
                            runner_exe=runner_exe,
                            parts_path=parts_path,
                            cloth_name=args.cloth,
                            clips_spec=full_clips,
                            anim_dir=anim_dir,
                            skel_path=skel_path,
                            radar_stride=1,
                            threads=args.threads,
                            export_base_dir=base_dir,
                            use_gpu=False,
                            extra_runner_args=extra_runner_args,
                        )
                        srv_full.__enter__()
                        full_total_frames = int(srv_full.ready_info.get("total_frames", 0))
                        finals_backend_actual = "cpu_16t"
                        vis_backend_actual = "blender_atlas"
                        print("    [Stage 2 WARN] OpenCL standalone finals unavailable -> switched cleanly to CPU-16T + Blender 14-cam.")
                    else:
                        vis_backend_actual = "off"
                        print(f"    [Stage 2 WARN] Standalone GPU finals/OpenCL-vis unavailable ({srv_full.ready_info.get('fallback_reason', 'vis_opencl=false')}).")

            use_opencl_vis_now = opencl_vis_finals or (srv_full_is_gpu and srv_full is not None and bool(srv_full.ready_info.get("vis_opencl", False)))
            use_blender_vis_now = (not use_opencl_vis_now) and use_gpu and (blender_exe is not None) and (base_dir is not None)
            be_tag = "GPU-Strict" if ((dual_exam_single_process and stage1_gpu_active) or srv_full_is_gpu) else "CPU-16T"
            vis_tag = " + 14-cam OpenCL(0-disk)" if use_opencl_vis_now else (" + 14-cam Blender" if use_blender_vis_now else "")
            print(f"  [Round {round_idx} Stage 2] Evaluating {len(eval_queue)} candidates in full 60Hz exam ({be_tag}{vis_tag})...")
            _write_progress(prog_path, "full_exam_sim", round_idx, n_rounds, f"第 {round_idx} 轮复试：{len(eval_queue)} 名 60Hz 全卷精算中 ({be_tag}{vis_tag})...")
            t_fb = time.perf_counter()

            full_specs: List[Dict[str, Any]] = []
            manifest_cands: List[Dict[str, Any]] = []
            for item in eval_queue:
                cid = str(item["id"])
                spec: Dict[str, Any] = {"id": cid, "overrides": item["overrides"]}
                if use_blender_vis_now:
                    cdir = tmp_root / f"r{round_idx}_cand_{cid}"
                    spec["export_dir"] = str(cdir)
                    manifest_cands.append({"id": cid, "dir": str(cdir)})
                full_specs.append(spec)

            vis_kern_s = 0.0
            if dual_exam_single_process:
                full_res_list, _ = srv.eval_batch(
                    full_specs,
                    mode="full",
                    strict_order=True,
                    emit_hits=(use_opencl_vis_now or use_blender_vis_now),
                    vis_cams=14 if use_opencl_vis_now else None,
                    vis_preset=args.gpu_preset if use_opencl_vis_now else None,
                    vis_frame_stride=args.gpu_frame_stride if use_opencl_vis_now else None,
                )
                vis_kern_s = float(srv.last_resp.get("vis_kern_ms", 0.0)) / 1000.0
                if full_total_frames <= 0 and full_res_list:
                    full_total_frames = int((full_res_list[0].get("overall") or {}).get("total_frames", 0))
            else:
                assert srv_full is not None
                if want_standalone_gpu_finals:
                    full_res_list, _ = srv_full.eval_batch(
                        full_specs,
                        mode="short",
                        strict_order=True,
                        emit_hits=(use_opencl_vis_now or use_blender_vis_now),
                        vis_cams=14 if use_opencl_vis_now else None,
                        vis_preset=args.gpu_preset if use_opencl_vis_now else None,
                        vis_frame_stride=args.gpu_frame_stride if use_opencl_vis_now else None,
                    )
                    vis_kern_s = float(srv_full.last_resp.get("vis_kern_ms", 0.0)) / 1000.0
                else:
                    full_res_list, _ = srv_full.eval_batch(full_specs)

            dt_fb = round(time.perf_counter() - t_fb, 2)
            timings["full_batch_s"] = round(timings["full_batch_s"] + dt_fb, 2)

            round_gpu_by_id: Dict[str, Any] = {}
            if use_opencl_vis_now:
                for item, ftel in zip(eval_queue, full_res_list):
                    cid = str(item["id"])
                    gv = ftel.get("gpu_visibility")
                    if isinstance(gv, dict) and gv.get("ok"):
                        round_gpu_by_id[cid] = gv
                timings["gpu_scan_s"] = round(timings["gpu_scan_s"] + vis_kern_s, 3)
                timings["gpu_total_s"] = timings["gpu_scan_s"]
                print(f"    Round {round_idx} {be_tag} + OpenCL 14-cam ({len(eval_queue)} × {full_total_frames}f): {dt_fb:.2f} s (visKern={vis_kern_s * 1000.0:.1f} ms, 0 B disk)")
            else:
                print(f"    Round {round_idx} {be_tag} 60Hz batch ({len(eval_queue)} × {full_total_frames}f): {dt_fb:.2f} s")
                if use_blender_vis_now and manifest_cands:
                    _write_progress(prog_path, "gpu_scan", round_idx, n_rounds, f"第 {round_idx} 轮 GPU 14 机位显眼度扫描中...")
                    g_payload, gpu_s = _run_gpu_worker_on_exported(
                        blender_exe=blender_exe,
                        base_dir=base_dir,
                        target_cloth=args.cloth,
                        manifest_cands=manifest_cands,
                        gpu_preset=args.gpu_preset,
                        gpu_frame_stride=args.gpu_frame_stride,
                        tmp_root=tmp_root / f"gpu_r{round_idx}",
                    )
                    timings["gpu_scan_s"] = round(timings["gpu_scan_s"] + gpu_s, 2)
                    timings["gpu_total_s"] = timings["gpu_scan_s"]
                    gpu_renderer = str(g_payload.get("renderer", "")) or gpu_renderer
                    round_gpu_by_id = g_payload.get("results", {})
                    print(f"    Round {round_idx} GPU 14-cam done: {gpu_s:.2f} s ({gpu_renderer})")

            # Anchor authored full telemetry on Round 1
            if authored_full_tel is None:
                authored_full_tel = full_res_list[0]
                ag = round_gpu_by_id.get("authored")
                authored_full_gpu_arg = ag if (isinstance(ag, dict) and ag.get("ok")) else None
                resolved_full_profile = scorer.resolve_profile_with_baseline(profile, authored_report=authored_full_tel, static_measure=static_measure)

            assert resolved_full_profile is not None
            for cand_base, full_tel in zip(eval_queue, full_res_list):
                cid = str(cand_base["id"])
                gvis = round_gpu_by_id.get(cid)
                gvis_arg = gvis if (isinstance(gvis, dict) and gvis.get("ok")) else None
                f_sc = scorer.score_candidate(
                    full_tel,
                    resolved_full_profile,
                    gpu_visibility=gvis_arg,
                    authored_overall=authored_full_tel,
                    authored_gpu=authored_full_gpu_arg,
                    clip_weights=clip_weights,
                    core_clips=core_clips,
                    static_measure=static_measure,
                )
                rec = {
                    "id": cid,
                    "round": round_idx,
                    "phase": cand_base.get("phase", ""),
                    "knobs": cand_base["knobs"],
                    "overrides": cand_base["overrides"],
                    "short_score": cand_base["short_score"],
                    "full_score": f_sc,
                    "full_telemetry": {
                        "ok": full_tel.get("ok"),
                        "exploded": full_tel.get("exploded"),
                        "eval_ms": full_tel.get("eval_ms"),
                        "overall": full_tel.get("overall"),
                        "per_clip": full_tel.get("per_clip"),
                    },
                    "gpu_visibility": gvis_arg,
                }
                rec["diagnosis_top5"] = wf.build_top5_diagnosis_cards(rec, authored_meta, _semantic_collider_bucket, args.cloth)
                final_records_by_id[cid] = rec
                if cid == "authored":
                    authored_final = rec

            assert authored_final is not None
            all_finals_list = list(final_records_by_id.values())
            new_champs = select_pareto_top3(all_finals_list, authored_final)
            best_sc = max((c["full_score"]["total_score"] for c in new_champs), default=authored_final["full_score"]["total_score"])
            return new_champs, best_sc

        try:
            # =========================================================================
            # ROUND 1: Capability-Aware 3-Phase Global Search (or Seed Local Refinement)
            # =========================================================================
            t_r1 = time.perf_counter()
            n_total = max(24, int(args.trials))
            r1_trials: List[Dict[str, Any]] = []
            rng = np.random.default_rng(args.seed + 2026)

            if seed_bundle is not None:
                # --- Seeded Local Refinement Mode (--seed-params + --local-radius) ---
                seed_knobs = seed_bundle["knobs"] or overrides_to_knobs(seed_bundle["overrides"], authored_meta)
                seed_knobs = expand_p1_to_p2_knobs(seed_knobs, active_fine_knobs, eff_bounds)
                if opt_col_mode == "auto":
                    blame_raw = (auth_tel.get("overall") or {}).get("collider_blame") or []
                    if (not blame_raw) and stage1_gpu_active:
                        blame_raw = _fetch_cpu_collider_blame(runner_exe, parts_path, args.cloth, short_clips, anim_dir, skel_path, args.threads, extra_runner_args, seed_bundle["overrides"])
                    blame_grps = wf._map_collider_blame_to_groups(blame_raw, authored_meta.get("colliders") or [], _semantic_collider_bucket, args.cloth)
                    col_groups = build_symmetric_collider_groups(
                        authored_meta.get("colliders") or [], args.cloth,
                        max_groups=int(getattr(args, "max_col_groups", 3)),
                        bounds_override=profile.get("collider_bounds_override"),
                        blame_group_order=[g["group_id"] for g in blame_grps if g["blame_score"] > 0],
                        fine_level=fine_level,
                        structure_audit=sa_meta,
                        blame_group_shares=_blame_group_shares(blame_grps),
                    )
                local_keys = ["damping", "gravity_scale", "tm_max_blend", "tm_min_ratio", "tm_rot_max_blend"] + list(active_fine_knobs) + list(active_p3_domain)
                local_bmap: Dict[str, Tuple[float, float]] = {}
                for k in local_keys:
                    if k == "damping":
                        lo, hi = eff_bounds["one_minus_damp_log10"]
                        lv = math.log10(max(1e-4, 1.0 - seed_knobs.get("damping", 0.99)))
                        local_bmap["one_minus_damp_log10"] = _narrow_bound(lv, lo, hi, seed_local_radius)
                    else:
                        lo, hi = eff_bounds[k]
                        dv = FINE_NEUTRAL_DEFAULTS.get(k, 1.0)
                        local_bmap[k] = _narrow_bound(float(seed_knobs.get(k, dv)), lo, hi, seed_local_radius)
                for g in col_groups:
                    for ck, (lo, hi) in g.get("knob_specs", []):
                        local_keys.append(ck)
                        local_bmap[ck] = _narrow_bound(float(seed_knobs.get(ck, 0.0)), lo, hi, seed_local_radius)

                # Evaluate exact seed_anchor first
                seed_ov = knobs_to_overrides(seed_knobs, col_groups or None)
                study_loc = optuna.create_study(
                    directions=["maximize", "maximize", "maximize"],
                    sampler=optuna.samplers.TPESampler(seed=args.seed, multivariate=True, constant_liar=True, n_startup_trials=min(24, max(12, n_total // 6))),
                ) if (HAS_OPTUNA and sampler_mode == "tpe") else None
                if study_loc is not None:
                    study_loc.enqueue_trial(_knobs_to_enq_map(seed_knobs, local_keys, local_bmap))
                    t0_s = study_loc.ask()
                    _ = _suggest_from_bounds(t0_s, local_keys, local_bmap)
                else:
                    t0_s = None
                ms_s0, _ = _eval_and_record(
                    [{"id": "seed_anchor", "overrides": seed_ov}],
                    [("seed_anchor", seed_knobs, seed_ov, t0_s, "seed_local")],
                    target_study=study_loc, round_trials_sink=r1_trials,
                )
                print(f"  [Seed Local] anchor='{seed_bundle['label']}' short={r1_trials[-1]['short_score']['total_score']:.2f} (r=±{seed_local_radius}, {len(local_keys)}D, sampler={sampler_mode}, {ms_s0}ms)")

                done_loc = 1
                if sampler_mode == "cmaes":
                    c0_u = _knobs_to_unit_vec(seed_knobs, local_keys, local_bmap)
                    orch_loc = opt_samplers.TriStyleCmaEsOrchestrator(
                        dim=len(local_keys),
                        centers_by_style={"balanced": c0_u, "safe_anti_clip": c0_u, "lively_flowing": c0_u},
                        batch_size=batch_sz,
                        sigma=0.26,
                        seed=args.seed + 31,
                    )
                    while done_loc < n_total:
                        cur_n = min(batch_sz, n_total - done_loc)
                        pts = orch_loc.ask_batch(cur_n)
                        specs, metas = [], []
                        for st_tag, u_g, _ in pts:
                            wk = _unit_vec_to_knobs(u_g, local_keys, local_bmap)
                            wk["stretch_scale"] = 1.0
                            wk["bend_scale"] = 1.0
                            wk["lr_scale"] = 1.0
                            cid = f"t{next_tid:03d}"
                            next_tid += 1
                            ov = knobs_to_overrides(wk, col_groups or None)
                            specs.append({"id": cid, "overrides": ov})
                            metas.append((cid, wk, ov, None, f"seed_cma_{st_tag[:3]}"))
                        ms_b, best_b = _eval_and_record(specs, metas, target_study=None, round_trials_sink=r1_trials)
                        orch_loc.tell_batch(pts, [t["short_score"] for t in r1_trials[-len(specs):]])
                        done_loc += cur_n
                        best_all = max(t["short_score"]["total_score"] for t in r1_trials)
                        print(f"    [Seed Tri-CMA] {done_loc:>3d}/{n_total}: {ms_b:>4d} ms | batch={best_b:.2f} | best={best_all:.2f}")
                else:
                    while done_loc < n_total:
                        cur_n = min(batch_sz, n_total - done_loc)
                        specs, metas = [], []
                        for _ in range(cur_n):
                            if study_loc is not None:
                                t_obj = study_loc.ask()
                                wk = _suggest_from_bounds(t_obj, local_keys, local_bmap)
                            else:
                                t_obj = None
                                wk = {k: (1.0 - 10.0 ** float(rng.uniform(*local_bmap["one_minus_damp_log10"])) if k == "damping" else float(rng.uniform(*local_bmap[k]))) for k in local_keys}
                            wk["stretch_scale"] = 1.0
                            wk["bend_scale"] = 1.0
                            wk["lr_scale"] = 1.0
                            cid = f"t{next_tid:03d}"
                            next_tid += 1
                            ov = knobs_to_overrides(wk, col_groups or None)
                            specs.append({"id": cid, "overrides": ov})
                            metas.append((cid, wk, ov, t_obj, "seed_local"))
                        ms_b, best_b = _eval_and_record(specs, metas, target_study=study_loc, round_trials_sink=r1_trials)
                        done_loc += cur_n
                        best_all = max(t["short_score"]["total_score"] for t in r1_trials)
                        print(f"    [Seed Local] {done_loc:>3d}/{n_total}: {ms_b:>4d} ms | batch={best_b:.2f} | best={best_all:.2f}")
            else:
                # --- Step 1: Macro 8D Basin Exploration (QMC cold-start + Constant-Liar TPE) ---
                has_p3 = (opt_col_mode == "auto" and bool(authored_meta.get("colliders"))) or bool(active_p3_domain)
                if sampler_mode == "cmaes":
                    n_p1 = max(24, min(192, int(round(n_total * 0.20))))
                elif has_p3:
                    n_p1 = max(16, int(round(n_total * 0.25)))
                    n_p2 = max(16, int(round(n_total * 0.39)))
                    n_p3 = max(16, n_total - n_p1 - n_p2)
                else:
                    n_p1 = max(16, int(round(n_total * 0.35)))
                    n_p2 = max(16, n_total - n_p1)
                    n_p3 = 0

                p1_keys = ["damping", "stretch_scale", "bend_scale", "lr_scale", "gravity_scale", "tm_max_blend", "tm_min_ratio", "tm_rot_max_blend"]
                study_p1 = optuna.create_study(
                    directions=["maximize", "maximize", "maximize"],
                    sampler=optuna.samplers.TPESampler(seed=args.seed, multivariate=True, constant_liar=True, n_startup_trials=min(24, max(12, n_p1 // 5))),
                ) if HAS_OPTUNA else None

                warm_knobs = build_warm_start_knobs(authored_meta)
                w_specs, w_metas = [], []
                for wk in warm_knobs:
                    cid = f"t{next_tid:03d}"
                    next_tid += 1
                    ov = knobs_to_overrides(wk, None)
                    t_obj = None
                    if study_p1 is not None:
                        study_p1.enqueue_trial(_knobs_to_enq_map(wk, p1_keys, eff_bounds))
                        t_obj = study_p1.ask()
                        _ = _suggest_from_bounds(t_obj, p1_keys, eff_bounds)
                    w_specs.append({"id": cid, "overrides": ov})
                    w_metas.append((cid, wk, ov, t_obj, "P1_macro"))
                ms_w, best_w = _eval_and_record(w_specs, w_metas, target_study=study_p1, round_trials_sink=r1_trials)
                done_p1 = len(w_metas)
                print(f"    [P1 宏观] warm {done_p1}/{n_p1}: {ms_w} ms | warm_best={best_w:.2f}")

                # Uniform Quasi-Monte Carlo cold-start batch (eliminates pseudo-random clumping) [Antigravity]
                n_qmc = min(max(0, n_p1 - done_p1), max(16, min(batch_sz, int(round(n_p1 * 0.35)))))
                if n_qmc > 0:
                    qmc_u = opt_samplers.generate_qmc_unit_samples(n_qmc, len(p1_keys), seed=args.seed + 17)
                    q_specs, q_metas = [], []
                    for row_u in qmc_u:
                        wk = _unit_vec_to_knobs(row_u, p1_keys, eff_bounds)
                        cid = f"t{next_tid:03d}"
                        next_tid += 1
                        ov = knobs_to_overrides(wk, None)
                        t_obj = None
                        if study_p1 is not None:
                            study_p1.enqueue_trial(_knobs_to_enq_map(wk, p1_keys, eff_bounds))
                            t_obj = study_p1.ask()
                            _ = _suggest_from_bounds(t_obj, p1_keys, eff_bounds)
                        q_specs.append({"id": cid, "overrides": ov})
                        q_metas.append((cid, wk, ov, t_obj, "P1_qmc"))
                    ms_q, best_q = _eval_and_record(q_specs, q_metas, target_study=study_p1, round_trials_sink=r1_trials)
                    done_p1 += len(q_metas)
                    best_all = max(t["short_score"]["total_score"] for t in r1_trials)
                    print(f"    [P1 QMC]  {done_p1:>3d}/{n_p1}: {ms_q:>4d} ms | batch={best_q:.2f} | best={best_all:.2f}")

                while done_p1 < n_p1:
                    cur_n = min(batch_sz, n_p1 - done_p1)
                    specs, metas = [], []
                    for _ in range(cur_n):
                        if study_p1 is not None:
                            t_obj = study_p1.ask()
                            wk = _suggest_from_bounds(t_obj, p1_keys, eff_bounds)
                        else:
                            t_obj = None
                            wk = {k: (1.0 - 10.0 ** float(rng.uniform(*eff_bounds["one_minus_damp_log10"])) if k == "damping" else float(rng.uniform(*eff_bounds[k]))) for k in p1_keys}
                        cid = f"t{next_tid:03d}"
                        next_tid += 1
                        ov = knobs_to_overrides(wk, None)
                        specs.append({"id": cid, "overrides": ov})
                        metas.append((cid, wk, ov, t_obj, "P1_macro"))
                    ms_b, best_b = _eval_and_record(specs, metas, target_study=study_p1, round_trials_sink=r1_trials)
                    done_p1 += cur_n
                    best_all = max(t["short_score"]["total_score"] for t in r1_trials)
                    _write_progress(prog_path, "short_exam", done_p1, n_total, f"Phase 1 宏观探盆地 {done_p1}/{n_p1} (最高 {best_all:.1f})")
                    print(f"    [P1 宏观] {done_p1:>3d}/{n_p1}: {ms_b:>4d} ms | batch={best_b:.2f} | best={best_all:.2f}")

                p1_elites = sorted(
                    [t for t in r1_trials if not t["short_score"]["disqualified"]] or r1_trials,
                    key=lambda t: t["short_score"]["total_score"],
                    reverse=True,
                )[:6]
                best_p1_sc = p1_elites[0]["short_score"]["total_score"] if p1_elites else 0.0

                # ---- GPU-Native (or CPU Fallback) Hotspot Blame Scan + Check-5 Geometry-Pruned Collider Groups ----
                if opt_col_mode == "auto" and authored_meta.get("colliders"):
                    p1_top_ov = p1_elites[0]["overrides"] if p1_elites else None
                    blame_raw = ((p1_elites[0]["short_telemetry"].get("overall") or {}).get("collider_blame") or []) if p1_elites else []
                    if blame_raw:
                        print("  [P1->Hotspot] Reused GPU-native collider_blame (0 extra process spawn)")
                    elif stage1_gpu_active:
                        t_bl = time.perf_counter()
                        blame_raw = _fetch_cpu_collider_blame(
                            runner_exe, parts_path, args.cloth, short_clips, anim_dir, skel_path, args.threads, extra_runner_args, p1_top_ov
                        )
                        print(f"  [P1->Hotspot] CPU collider_blame fallback scan in {time.perf_counter() - t_bl:.2f}s")
                    blame_grps = wf._map_collider_blame_to_groups(blame_raw, authored_meta.get("colliders") or [], _semantic_collider_bucket, args.cloth)
                    col_groups = build_symmetric_collider_groups(
                        authored_meta.get("colliders") or [], args.cloth,
                        max_groups=int(getattr(args, "max_col_groups", 3)),
                        bounds_override=profile.get("collider_bounds_override"),
                        blame_group_order=[g["group_id"] for g in blame_grps if g["blame_score"] > 0],
                        fine_level=fine_level,
                        structure_audit=sa_meta,
                        blame_group_shares=_blame_group_shares(blame_grps),
                    )
                    gdesc = ", ".join(
                        f"{g['label']}({len(g['members'])}个/{len(g['knob_specs'])}D"
                        + (f"/裂口:{'+'.join(g['gap_ends'])}" if g.get("gap_ends") else "")
                        + ")"
                        for g in col_groups
                    )
                    print(f"  [P1->Hotspot] Targeted {len(col_groups)} symmetric collider groups ({fine_level}) -> {gdesc}")

                if sampler_mode == "cmaes":
                    # =====================================================================
                    # v3.8 Authoritative Joint Flow:
                    #   Step 2: Multi-channel Morris screening (~0.2s on 5080)
                    #   Step 3: Tri-Style Parallel Full CMA-ES (coupled physics + colliders)
                    # =====================================================================
                    cand_joint_keys = ["damping", "gravity_scale", "tm_max_blend", "tm_min_ratio", "tm_rot_max_blend"] + list(active_fine_knobs) + list(active_p3_domain)
                    joint_bmap: Dict[str, Tuple[float, float]] = dict(eff_bounds)
                    gap_protected: List[str] = ["damping", "tm_max_blend"]
                    for g in col_groups:
                        for ck, bnd in g.get("knob_specs", []):
                            cand_joint_keys.append(ck)
                            joint_bmap[ck] = bnd
                            if ck.endswith("_len_prox") or ck.endswith("_len_dist"):
                                gap_protected.append(ck)

                    style_elites = _pick_style_elite_knobs(r1_trials, p1_elites[0]["knobs"] if p1_elites else {})
                    center_exp = expand_p1_to_p2_knobs(style_elites["balanced"], active_fine_knobs, eff_bounds)
                    for dk in active_p3_domain:
                        center_exp.setdefault(dk, FINE_NEUTRAL_DEFAULTS.get(dk, 0.0))
                    for g in col_groups:
                        for ck, _ in g.get("knob_specs", []):
                            center_exp.setdefault(ck, 0.0)
                    frozen_joint_base = dict(center_exp)
                    frozen_joint_base["stretch_scale"] = 1.0
                    frozen_joint_base["bend_scale"] = 1.0
                    frozen_joint_base["lr_scale"] = 1.0

                    done_so_far = done_p1
                    # ---- Step 2: Multi-channel Morris Screening ----
                    if use_morris and len(cand_joint_keys) > 10 and (n_total - done_so_far) >= (len(cand_joint_keys) * 2 + batch_sz):
                        t_mor = time.perf_counter()
                        n_traj = 3 if len(cand_joint_keys) <= 22 else 2
                        c0_all_u = _knobs_to_unit_vec(center_exp, cand_joint_keys, joint_bmap)
                        m_pts, m_steps = opt_samplers.build_morris_trajectories(
                            dim=len(cand_joint_keys), center_u=c0_all_u, n_trajectories=n_traj, delta=0.25, seed=args.seed + 77
                        )
                        m_scores: List[Dict[str, Any]] = []
                        for off in range(0, len(m_pts), batch_sz):
                            chunk_u = m_pts[off : off + batch_sz]
                            specs, metas = [], []
                            for row_u in chunk_u:
                                wk = _unit_vec_to_knobs(row_u, cand_joint_keys, joint_bmap, fixed_base=frozen_joint_base)
                                wk["stretch_scale"] = 1.0
                                wk["bend_scale"] = 1.0
                                wk["lr_scale"] = 1.0
                                cid = f"t{next_tid:03d}"
                                next_tid += 1
                                ov = knobs_to_overrides(wk, col_groups or None)
                                specs.append({"id": cid, "overrides": ov})
                                metas.append((cid, wk, ov, None, "P2_morris"))
                            _eval_and_record(specs, metas, target_study=None, round_trials_sink=r1_trials)
                            m_scores.extend(t["short_score"] for t in r1_trials[-len(specs):])
                        done_so_far += len(m_pts)
                        morris_report = opt_samplers.analyze_morris_multichannel(
                            keys=cand_joint_keys,
                            steps=m_steps,
                            scores_list=m_scores,
                            protected_keys=gap_protected,
                            min_active=min(10, len(cand_joint_keys)),
                            max_active=22,
                        )
                        active_joint_keys = morris_report["active_keys"]
                        mor_ms = (time.perf_counter() - t_mor) * 1000.0
                        top5_str = ", ".join(f"{s['key']}({s['activity']:.1f})" for s in morris_report["dim_stats"][:5])
                        frz_str = ", ".join(morris_report["frozen_keys"]) if morris_report["frozen_keys"] else "无"
                        print(
                            f"  [Morris 快筛] {len(m_pts)} 组 ({n_traj} 轨迹, {mor_ms:.0f} ms): "
                            f"{len(cand_joint_keys)}D -> 保留 {len(active_joint_keys)}D / 冻结 {len(morris_report['frozen_keys'])}D ({frz_str})"
                        )
                        print(f"    Top-5 敏感旋钮: {top5_str}")
                    else:
                        active_joint_keys = list(cand_joint_keys)

                    # ---- Step 3: Tri-Style Parallel Full CMA-ES Joint Optimization ----
                    centers_u: Dict[str, np.ndarray] = {}
                    for st_tag in ("balanced", "safe_anti_clip", "lively_flowing"):
                        st_exp = expand_p1_to_p2_knobs(style_elites[st_tag], active_fine_knobs, eff_bounds)
                        for dk in active_p3_domain:
                            st_exp.setdefault(dk, FINE_NEUTRAL_DEFAULTS.get(dk, 0.0))
                        for g in col_groups:
                            for ck, _ in g.get("knob_specs", []):
                                st_exp.setdefault(ck, 0.0)
                        centers_u[st_tag] = _knobs_to_unit_vec(st_exp, active_joint_keys, joint_bmap)

                    orch = opt_samplers.TriStyleCmaEsOrchestrator(
                        dim=len(active_joint_keys),
                        centers_by_style=centers_u,
                        batch_size=batch_sz,
                        sigma=0.22,
                        seed=args.seed + 303,
                    )
                    n_cma_rem = max(batch_sz, n_total - done_so_far)
                    print(
                        f"  [Tri-Style Full CMA-ES] {len(active_joint_keys)}D 物理+碰撞体全耦合联调 "
                        f"({n_cma_rem} 组 | 均衡:{orch.quotas['balanced']} 防穿:{orch.quotas['safe_anti_clip']} 飘逸:{orch.quotas['lively_flowing']})"
                    )
                    done_cma = 0
                    while done_cma < n_cma_rem:
                        cur_n = min(batch_sz, n_cma_rem - done_cma)
                        t_ask0 = time.perf_counter()
                        pts = orch.ask_batch(cur_n)
                        ask_ms = (time.perf_counter() - t_ask0) * 1000.0
                        specs, metas = [], []
                        for st_tag, u_g, _ in pts:
                            wk = _unit_vec_to_knobs(u_g, active_joint_keys, joint_bmap, fixed_base=frozen_joint_base)
                            wk["stretch_scale"] = 1.0
                            wk["bend_scale"] = 1.0
                            wk["lr_scale"] = 1.0
                            cid = f"t{next_tid:03d}"
                            next_tid += 1
                            ov = knobs_to_overrides(wk, col_groups or None)
                            specs.append({"id": cid, "overrides": ov})
                            metas.append((cid, wk, ov, None, f"P3_cma_{st_tag[:3]}"))
                        ms_b, best_b = _eval_and_record(specs, metas, target_study=None, round_trials_sink=r1_trials)
                        orch.tell_batch(pts, [t["short_score"] for t in r1_trials[-len(specs):]])
                        done_cma += cur_n
                        best_all = max(t["short_score"]["total_score"] for t in r1_trials)
                        _write_progress(prog_path, "short_exam", done_so_far + done_cma, done_so_far + n_cma_rem, f"三风格 Full CMA-ES 联合精雕 {done_cma}/{n_cma_rem} (最高 {best_all:.1f})")
                        print(f"    [Tri-CMA] {done_cma:>3d}/{n_cma_rem}: {ms_b:>4d} ms (ask={ask_ms:.1f}ms) | batch={best_b:.2f} | best={best_all:.2f}")
                else:
                    # ---- Legacy TPE 3-Phase Flow (--sampler tpe, upgraded with constant_liar=True) ----
                    p2_keys = ["damping", "gravity_scale", "tm_max_blend", "tm_min_ratio", "tm_rot_max_blend"] + list(active_fine_knobs)
                    study_p2 = optuna.create_study(
                        directions=["maximize", "maximize", "maximize"],
                        sampler=optuna.samplers.TPESampler(seed=args.seed + 101, multivariate=True, constant_liar=True, n_startup_trials=min(24, max(12, n_p2 // 6))),
                    ) if HAS_OPTUNA else None
                    if study_p2 is not None:
                        for ei, el in enumerate(p1_elites):
                            exp_k = expand_p1_to_p2_knobs(el["knobs"], active_fine_knobs, eff_bounds)
                            study_p2.enqueue_trial(_knobs_to_enq_map(exp_k, p2_keys, eff_bounds))
                            if ei < 3:
                                for _ in range(2):
                                    pert = dict(exp_k)
                                    for fk in active_fine_knobs:
                                        lo, hi = eff_bounds[fk]
                                        pert[fk] = float(np.clip(pert[fk] + rng.normal(0.0, (hi - lo) * 0.14), lo, hi))
                                    study_p2.enqueue_trial(_knobs_to_enq_map(pert, p2_keys, eff_bounds))
                    print(f"  [P1->P2] Macro peak={best_p1_sc:.2f} -> expanding {len(p1_elites)} elites (zero-collinearity, {len(p2_keys)}D)")

                    done_p2 = 0
                    while done_p2 < n_p2:
                        cur_n = min(batch_sz, n_p2 - done_p2)
                        specs, metas = [], []
                        for _ in range(cur_n):
                            if study_p2 is not None:
                                t_obj = study_p2.ask()
                                wk = _suggest_from_bounds(t_obj, p2_keys, eff_bounds)
                            else:
                                t_obj = None
                                base_el = expand_p1_to_p2_knobs(p1_elites[int(rng.integers(0, len(p1_elites)))]["knobs"], active_fine_knobs, eff_bounds)
                                wk = dict(base_el)
                                for fk in active_fine_knobs:
                                    lo, hi = eff_bounds[fk]
                                    wk[fk] = float(np.clip(wk[fk] + rng.normal(0.0, (hi - lo) * 0.20), lo, hi))
                            wk["stretch_scale"] = 1.0
                            wk["bend_scale"] = 1.0
                            wk["lr_scale"] = 1.0
                            cid = f"t{next_tid:03d}"
                            next_tid += 1
                            ov = knobs_to_overrides(wk, None)
                            specs.append({"id": cid, "overrides": ov})
                            metas.append((cid, wk, ov, t_obj, "P2_fine"))
                        ms_b, best_b = _eval_and_record(specs, metas, target_study=study_p2, round_trials_sink=r1_trials)
                        done_p2 += cur_n
                        best_all = max(t["short_score"]["total_score"] for t in r1_trials)
                        _write_progress(prog_path, "short_exam", done_p1 + done_p2, n_total, f"Phase 2 正交精雕 {done_p2}/{n_p2} (最高 {best_all:.1f})")
                        print(f"    [P2 精雕] {done_p2:>3d}/{n_p2}: {ms_b:>4d} ms | batch={best_b:.2f} | best={best_all:.2f}")

                    if n_p3 > 0 and (col_groups or active_p3_domain):
                        p2_pool = [t for t in r1_trials if t["phase"] == "P2_fine" and not t["short_score"]["disqualified"]]
                        if len(p2_pool) < 4:
                            p2_pool = [t for t in r1_trials if not t["short_score"]["disqualified"]] or r1_trials
                        p2_bases = sorted(p2_pool, key=lambda t: t["short_score"]["total_score"], reverse=True)[:4]
                        best_p2_sc = p2_bases[0]["short_score"]["total_score"]

                        p3_col_keys: List[str] = []
                        p3_bmap: Dict[str, Tuple[float, float]] = {}
                        for g in col_groups:
                            for ck, (lo, hi) in g.get("knob_specs", []):
                                p3_col_keys.append(ck)
                                p3_bmap[ck] = (lo, hi)
                        for dk in active_p3_domain:
                            p3_col_keys.append(dk)
                            p3_bmap[dk] = eff_bounds[dk]

                        study_p3 = optuna.create_study(
                            directions=["maximize", "maximize", "maximize"],
                            sampler=optuna.samplers.TPESampler(seed=args.seed + 202, multivariate=True, constant_liar=True, n_startup_trials=min(24, max(12, n_p3 // 6))),
                        ) if HAS_OPTUNA else None

                        if study_p3 is not None:
                            for bi in range(len(p2_bases)):
                                enq_z: Dict[str, Any] = {"p2_base_idx": bi, "damp_delta": 0.0, "tm_delta": 0.0}
                                for ck in p3_col_keys:
                                    enq_z[ck] = FINE_NEUTRAL_DEFAULTS.get(ck, 0.0)
                                study_p3.enqueue_trial(enq_z)
                                if bi < 2:
                                    for _ in range(3):
                                        enq_p: Dict[str, Any] = {"p2_base_idx": bi, "damp_delta": float(rng.normal(0.0, 0.001)), "tm_delta": float(rng.normal(0.0, 0.04))}
                                        for ck in p3_col_keys:
                                            lo, hi = p3_bmap[ck]
                                            ctr = FINE_NEUTRAL_DEFAULTS.get(ck, 0.0)
                                            enq_p[ck] = float(np.clip(ctr + rng.normal(0.0, (hi - lo) * 0.22), lo, hi))
                                        study_p3.enqueue_trial(enq_p)
                        print(f"  [P2->P3] Fine peak={best_p2_sc:.2f} -> locking Top {len(p2_bases)} physics bases, tuning {len(p3_col_keys)}D colliders+cushion")

                        done_p3 = 0
                        while done_p3 < n_p3:
                            cur_n = min(batch_sz, n_p3 - done_p3)
                            specs, metas = [], []
                            for _ in range(cur_n):
                                if study_p3 is not None:
                                    t_obj = study_p3.ask()
                                    b_idx = int(t_obj.suggest_int("p2_base_idx", 0, len(p2_bases) - 1))
                                    damp_d = float(t_obj.suggest_float("damp_delta", -0.004, 0.004))
                                    tm_d = float(t_obj.suggest_float("tm_delta", -0.10, 0.10))
                                    wk = dict(p2_bases[b_idx]["knobs"])
                                    wk["damping"] = float(np.clip(wk.get("damping", 0.99) + damp_d, 0.940, 0.997))
                                    wk["tm_max_blend"] = float(np.clip(wk.get("tm_max_blend", 0.0) + tm_d, 0.0, 0.85))
                                    for ck in p3_col_keys:
                                        wk[ck] = float(t_obj.suggest_float(ck, *p3_bmap[ck]))
                                else:
                                    t_obj = None
                                    wk = dict(p2_bases[int(rng.integers(0, len(p2_bases)))]["knobs"])
                                    for ck in p3_col_keys:
                                        wk[ck] = float(rng.uniform(*p3_bmap[ck]))
                                cid = f"t{next_tid:03d}"
                                next_tid += 1
                                ov = knobs_to_overrides(wk, col_groups or None)
                                specs.append({"id": cid, "overrides": ov})
                                metas.append((cid, wk, ov, t_obj, "P3_col"))
                            ms_b, best_b = _eval_and_record(specs, metas, target_study=study_p3, round_trials_sink=r1_trials)
                            done_p3 += cur_n
                            best_all = max(t["short_score"]["total_score"] for t in r1_trials)
                            _write_progress(prog_path, "short_exam", done_p1 + done_p2 + done_p3, n_total, f"Phase 3 碰撞体精雕 {done_p3}/{n_p3} (最高 {best_all:.1f})")
                            print(f"    [P3 碰撞] {done_p3:>3d}/{n_p3}: {ms_b:>4d} ms | batch={best_b:.2f} | best={best_all:.2f}")

            timings["short_stage_s"] = round(timings["short_stage_s"] + (time.perf_counter() - t_r1), 2)

            # --- Round 1 Full Exam Finals ---
            champions, prev_best_full = _run_round_finals(1, r1_trials, [])
            rounds_history.append({
                "round": 1,
                "mode": "圆心精修" if seed_bundle else "全局三阶段",
                "trials": len(r1_trials),
                "radius": f"±{seed_local_radius:.2f}" if seed_bundle else "全局",
                "best_full_score": round(prev_best_full, 2),
                "delta": round(prev_best_full - (authored_final["full_score"]["total_score"] if authored_final else 0.0), 2),
                "note": "完成首轮全卷复试",
            })

            # =========================================================================
            # ROUND 2..N: Closed-Loop Joint Refinement Around True Full-Exam Champions
            # (Reuses persistent GPU Stage 1 server + persistent Stage 2 base_cache!)
            # =========================================================================
            r1_deadlock_stop = False
            if n_rounds >= 2 and authored_final is not None:
                r1_finals_ranked = sorted(
                    [r for r in final_records_by_id.values() if r["id"] != "authored"],
                    key=lambda r: (not r["full_score"]["disqualified"], r["full_score"]["total_score"]),
                    reverse=True,
                )
                r1_dl = wf.diagnose_optimization_deadlock(
                    authored_final=authored_final,
                    finalists_ranked=r1_finals_ranked,
                    structure_audit=(authored_meta or {}).get("structureAudit"),
                )
                if r1_dl.get("alert") == "STOP_PURE_SIM_DEADLOCK":
                    r1_deadlock_stop = True
                    rounds_history[-1]["note"] = "首轮触发纯物理死锁止损，跳过后续精磨轮次"
                    print(
                        f"  [DEADLOCK EARLY STOP] Round 1 hit STOP_PURE_SIM_DEADLOCK "
                        f"({r1_dl['summary_cn']}) -> skipping rounds 2..{n_rounds}."
                    )

            base_ref_trials = max(48, int(getattr(args, "refine_trials", 480)))
            for r_idx in range(2, n_rounds + 1):
                if r1_deadlock_stop or not champions:
                    break
                t_rr = time.perf_counter()
                r_radius = max(0.08, 0.25 / (2.0 ** (r_idx - 2)))
                n_ref = base_ref_trials if r_idx == 2 else max(48, int(round(base_ref_trials * 0.75)))
                centers = [dict(ch["knobs"]) for ch in champions[:3] if ch.get("knobs")]
                if not centers:
                    break

                # Jointly optimize Morris-screened active dimensions inside per-champion local trust regions! [Antigravity]
                full_joint_keys = ["damping", "gravity_scale", "tm_max_blend", "tm_min_ratio", "tm_rot_max_blend"] + list(active_fine_knobs) + list(active_p3_domain)
                for g in col_groups:
                    for ck, _ in g.get("knob_specs", []):
                        full_joint_keys.append(ck)
                joint_keys = list(active_joint_keys) if (active_joint_keys and sampler_mode == "cmaes") else full_joint_keys

                col_global_b = {ck: b for g in col_groups for ck, b in g.get("knob_specs", [])}
                global_j_bmap: Dict[str, Tuple[float, float]] = dict(eff_bounds)
                global_j_bmap.update(col_global_b)

                # Build union box covering ±r_radius around the true Top 3 champions (clamped to valid global bounds)
                r_bmap: Dict[str, Tuple[float, float]] = {}
                for k in joint_keys:
                    if k == "damping":
                        glo, ghi = eff_bounds["one_minus_damp_log10"]
                        vals = [math.log10(max(1e-4, 1.0 - float(c.get("damping", 0.99)))) for c in centers]
                        lo_u = min(_narrow_bound(v, glo, ghi, r_radius)[0] for v in vals)
                        hi_u = max(_narrow_bound(v, glo, ghi, r_radius)[1] for v in vals)
                        r_bmap["one_minus_damp_log10"] = (lo_u, hi_u)
                    else:
                        glo, ghi = global_j_bmap[k]
                        dv = FINE_NEUTRAL_DEFAULTS.get(k, 0.0 if k.startswith("col_") else 1.0)
                        vals = [float(c.get(k, dv)) for c in centers]
                        lo_u = min(_narrow_bound(v, glo, ghi, r_radius)[0] for v in vals)
                        hi_u = max(_narrow_bound(v, glo, ghi, r_radius)[1] for v in vals)
                        r_bmap[k] = (lo_u, hi_u)

                rr_trials: List[Dict[str, Any]] = []
                done_rr = 0
                if sampler_mode == "cmaes":
                    # TuRBO-style multi-trust-region: each style sub-population gets its own local box centered on its true champion!
                    role_to_style = {"balanced_best": "balanced", "safe_anti_clip": "safe_anti_clip", "lively_flowing": "lively_flowing"}
                    champ_knobs_by_style: Dict[str, Dict[str, float]] = {}
                    for ch in champions[:3]:
                        st_k = role_to_style.get(str(ch.get("role_id", "")), "")
                        if st_k and ch.get("knobs"):
                            ckn = dict(ch["knobs"])
                            if abs(ckn.get("stretch_scale", 1.0) - 1.0) > 1e-3:
                                ckn = expand_p1_to_p2_knobs(ckn, active_fine_knobs, eff_bounds)
                            champ_knobs_by_style[st_k] = ckn
                    default_ck = champ_knobs_by_style.get("balanced") or centers[0]
                    centers_u_r: Dict[str, np.ndarray] = {}
                    boxes_u_r: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
                    fixed_base_by_style: Dict[str, Dict[str, float]] = {}
                    for st_k in ("balanced", "safe_anti_clip", "lively_flowing"):
                        ckn = champ_knobs_by_style.get(st_k, default_ck)
                        fixed_base_by_style[st_k] = dict(frozen_joint_base)
                        fixed_base_by_style[st_k].update(ckn)
                        cu = _knobs_to_unit_vec(ckn, joint_keys, global_j_bmap)
                        centers_u_r[st_k] = cu
                        boxes_u_r[st_k] = (np.clip(cu - r_radius, 0.0, 1.0), np.clip(cu + r_radius, 0.0, 1.0))

                    orch_ref = opt_samplers.TriStyleCmaEsOrchestrator(
                        dim=len(joint_keys),
                        centers_by_style=centers_u_r,
                        batch_size=batch_sz,
                        sigma=0.25,
                        seed=args.seed + r_idx * 503,
                        boxes_by_style=boxes_u_r,
                    )
                    print(f"\n  [Round {r_idx}/{n_rounds} 多信任域精磨] Top {len(centers)} 真冠军各自缩圈 ±{r_radius:.2f} | {len(joint_keys)}D Tri-CMA ({n_ref} 组)")
                    while done_rr < n_ref:
                        cur_n = min(batch_sz, n_ref - done_rr)
                        t_ask0 = time.perf_counter()
                        pts = orch_ref.ask_batch(cur_n)
                        ask_ms = (time.perf_counter() - t_ask0) * 1000.0
                        specs, metas = [], []
                        for st_tag, u_g, _ in pts:
                            wk = _unit_vec_to_knobs(u_g, joint_keys, global_j_bmap, fixed_base=fixed_base_by_style.get(st_tag, frozen_joint_base))
                            wk["stretch_scale"] = 1.0
                            wk["bend_scale"] = 1.0
                            wk["lr_scale"] = 1.0
                            cid = f"r{r_idx}_t{next_tid:03d}"
                            next_tid += 1
                            ov = knobs_to_overrides(wk, col_groups or None)
                            specs.append({"id": cid, "overrides": ov})
                            metas.append((cid, wk, ov, None, f"R{r_idx}_cma_{st_tag[:3]}"))
                        ms_b, best_b = _eval_and_record(specs, metas, target_study=None, round_trials_sink=rr_trials)
                        orch_ref.tell_batch(pts, [t["short_score"] for t in rr_trials[-len(specs):]])
                        done_rr += cur_n
                        best_rr = max(t["short_score"]["total_score"] for t in rr_trials)
                        print(f"    [R{r_idx} Tri-CMA] {done_rr:>3d}/{n_ref}: {ms_b:>4d} ms (ask={ask_ms:.1f}ms) | batch={best_b:.2f} | round_best={best_rr:.2f}")
                else:
                    study_ref = optuna.create_study(
                        directions=["maximize", "maximize", "maximize"],
                        sampler=optuna.samplers.TPESampler(seed=args.seed + r_idx * 503, multivariate=True, constant_liar=True, n_startup_trials=min(28, max(14, n_ref // 6))),
                    ) if HAS_OPTUNA else None
                    if study_ref is not None:
                        for c_kn in centers:
                            c_exp = expand_p1_to_p2_knobs(c_kn, active_fine_knobs, eff_bounds) if (abs(c_kn.get("stretch_scale", 1.0) - 1.0) > 1e-3) else c_kn
                            study_ref.enqueue_trial(_knobs_to_enq_map(c_exp, joint_keys, r_bmap))
                            for _ in range(3):
                                pert = dict(c_exp)
                                for k in joint_keys:
                                    if k == "damping":
                                        lo, hi = r_bmap["one_minus_damp_log10"]
                                        lv = math.log10(max(1e-4, 1.0 - float(pert.get("damping", 0.99))))
                                        pert["damping"] = 1.0 - (10.0 ** float(np.clip(lv + rng.normal(0.0, (hi - lo) * 0.18), lo, hi)))
                                    else:
                                        lo, hi = r_bmap[k]
                                        dv = FINE_NEUTRAL_DEFAULTS.get(k, 0.0 if k.startswith("col_") else 1.0)
                                        pert[k] = float(np.clip(float(pert.get(k, dv)) + rng.normal(0.0, (hi - lo) * 0.18), lo, hi))
                                study_ref.enqueue_trial(_knobs_to_enq_map(pert, joint_keys, r_bmap))

                    print(f"\n  [Round {r_idx}/{n_rounds} 联合精磨] Top {len(centers)} 真冠军圆心缩圈 ±{r_radius:.2f} | {len(joint_keys)}D TPE-CL ({n_ref} 组)")
                    while done_rr < n_ref:
                        cur_n = min(batch_sz, n_ref - done_rr)
                        specs, metas = [], []
                        for _ in range(cur_n):
                            if study_ref is not None:
                                t_obj = study_ref.ask()
                                wk = _suggest_from_bounds(t_obj, joint_keys, r_bmap)
                            else:
                                t_obj = None
                                wk = {k: (1.0 - 10.0 ** float(rng.uniform(*r_bmap["one_minus_damp_log10"])) if k == "damping" else float(rng.uniform(*r_bmap[k]))) for k in joint_keys}
                            wk["stretch_scale"] = 1.0
                            wk["bend_scale"] = 1.0
                            wk["lr_scale"] = 1.0
                            cid = f"r{r_idx}_t{next_tid:03d}"
                            next_tid += 1
                            ov = knobs_to_overrides(wk, col_groups or None)
                            specs.append({"id": cid, "overrides": ov})
                            metas.append((cid, wk, ov, t_obj, f"R{r_idx}_joint"))
                        ms_b, best_b = _eval_and_record(specs, metas, target_study=study_ref, round_trials_sink=rr_trials)
                        done_rr += cur_n
                        best_rr = max(t["short_score"]["total_score"] for t in rr_trials)
                        print(f"    [R{r_idx} 精磨] {done_rr:>3d}/{n_ref}: {ms_b:>4d} ms | batch={best_b:.2f} | round_best={best_rr:.2f}")

                timings["short_stage_s"] = round(timings["short_stage_s"] + (time.perf_counter() - t_rr), 2)
                new_champs, new_best_full = _run_round_finals(r_idx, rr_trials, champions)
                delta = round(new_best_full - prev_best_full, 2)
                stopped = (r_idx < n_rounds) and (delta < early_stop_delta)
                note = f"涨分 +{delta:.2f}，继续下一轮" if (not stopped and r_idx < n_rounds) else ("涨分收敛，自动早停" if stopped else "达到设定轮次收官")
                rounds_history.append({
                    "round": r_idx,
                    "mode": "真冠军圆心联合精磨",
                    "trials": len(rr_trials),
                    "radius": f"±{r_radius:.2f}",
                    "best_full_score": round(new_best_full, 2),
                    "delta": delta,
                    "note": note,
                })
                champions = new_champs
                prev_best_full = new_best_full
                if stopped:
                    print(f"  [Early Stop] Round {r_idx} delta={delta:+.2f} < {early_stop_delta:.2f} -> converged, stopping early.")
                    break
        finally:
            if srv_full is not None:
                srv_full.__exit__(None, None, None)

    assert authored_final is not None
    timings["total_s"] = round(time.perf_counter() - t_all, 2)

    payload: Dict[str, Any] = {
        "schema_version": 2,
        "meta": {
            "created_at": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "parts": str(parts_path),
            "cloth": args.cloth,
            "bg_cloths": bg_cloths,
            "exam_id": exam_data.get("suite_id", "") if exam_data else "custom",
            "exam_name": exam_name,
            "exam_weights": exam_data.get("exam_weights", {}) if exam_data else {},
            "core_clips": core_clips or [],
            "short_clips": short_clips,
            "full_clips": full_clips,
            "short_frames": short_total_frames,
            "full_frames": full_total_frames,
            "short_trials": len(all_short_trials) - 1,
            "finals_count": len(final_records_by_id) - 1,
            "rounds_requested": n_rounds,
            "rounds_history": rounds_history,
            "radar_stride_short": args.radar_stride,
            "profile_id": profile["id"],
            "profile_name": profile["name"],
            "profile_source": profile.get("_source", "builtin"),
            "seed_info": {"source": seed_bundle["source"], "label": seed_bundle["label"], "local_radius": seed_local_radius} if seed_bundle else None,
            "active_fine_knobs": active_fine_knobs,
            "active_p3_domain_knobs": active_p3_domain,
            "sampler_mode": sampler_mode,
            "fine_level": fine_level,
            "morris_screening": morris_report,
            "optuna_available": HAS_OPTUNA,
            "optimizer_backend": format_optimizer_backend(sampler_mode, HAS_OPTUNA),
            "stage1_backend": stage1_backend_actual,
            "finals_backend": finals_backend_actual,
            "vis_backend": vis_backend_actual,
            "stage1_vis_cams": stage1_vis_cams_actual,
            "vis_base_depth_mb": round(vis_base_depth_mb, 1),
            "vis_bake_ms": vis_bake_ms,
            "dual_exam_single_process": dual_exam_single_process,
            "stage1_batch_size": batch_sz,
            "used_gpu_finals": bool(gpu_renderer),
            "gpu_preset": args.gpu_preset,
            "gpu_renderer": gpu_renderer,
            "authored_meta": authored_meta,
            "opt_colliders": opt_col_mode,
            "collider_groups": [
                {
                    "group_id": g["group_id"],
                    "label": g["label"],
                    "has_tapered": g["has_tapered"],
                    "has_capsule": g.get("has_capsule", False),
                    "has_lr_pair": g["has_lr_pair"],
                    "members": g["members"],
                }
                for g in col_groups
            ],
            "timings": timings,
            "out_dir": str(out_dir),
        },
        "authored_baseline": authored_final,
        "champions": champions,
        "finalists_ranked": sorted(
            [r for r in final_records_by_id.values() if r["id"] != "authored"],
            key=lambda r: (not r["full_score"]["disqualified"], r["full_score"]["total_score"]),
            reverse=True,
        ),
        "short_exam_stats": {
            "total_evaluated": len(all_short_trials) - 1,
            "passed_hard_gates": sum(1 for t in all_short_trials if t["id"] != "authored" and not t["short_score"]["disqualified"]),
            "best_short_score": round(max((t["short_score"]["total_score"] for t in all_short_trials if t["id"] != "authored"), default=0.0), 2),
        },
    }
    deadlock_report = wf.diagnose_optimization_deadlock(
        authored_final=authored_final,
        finalists_ranked=payload["finalists_ranked"],
        structure_audit=(authored_meta or {}).get("structureAudit"),
    )
    payload["feasibility_alert"] = deadlock_report["alert"]
    payload["deadlock_report"] = deadlock_report

    cand_json_path = out_dir / "candidates.json"
    summary_md_path = out_dir / "review_summary.md"
    cand_json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_md_path.write_text(render_review_markdown(payload), encoding="utf-8")
    _write_progress(prog_path, "done", n_rounds, n_rounds, f"炼丹完成！总耗时 {timings['total_s']:.1f} s -> {out_dir.name}")

    print(f"\n[v3.8 OPT DONE] total={timings['total_s']:.1f}s (rounds={len(rounds_history)}) -> {out_dir}")
    if payload["feasibility_alert"] == "STOP_PURE_SIM_DEADLOCK":
        print(f"  [DEADLOCK STOP-LOSS] {deadlock_report['summary_cn']}")
    print(f"  authored : {authored_final['full_score']['total_score']:.2f} ({authored_final['full_score']['grade']})")
    for ch in champions:
        d = ch["full_score"]["dimensions"]
        g = ch.get("gpu_visibility")
        gs = f" | GPU={g['mean_vis_score']:.1f}/{g['peak_vis_score']:.0f}" if g else ""
        print(
            f"  #{ch['champion_rank']} {ch['role_title']:<4} ({ch['id']}): {ch['full_score']['total_score']:6.2f} "
            f"[clip={d['anti_clip']:.1f} live={d['liveliness']:.1f} stab={d['stability']:.1f} shape={d['silhouette']:.1f}{gs}]"
        )
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Cloth QA v3.8.0 In-VRAM OpenCL 14-Cam + Multi-Domain Auto-Chained Optimizer")
    ap.add_argument("--parts", default="", help="Input .partsbnd.dcx path (NEVER modified; optional if --compare-parts is set)")
    ap.add_argument("--cloth", default="", help="Target MeshSim cloth domain name (e.g. Skirt; optional when --chain-domains is used)")
    ap.add_argument("--exam", default="duchess_exam", help="Exam suite id or path (default: duchess_exam)")
    ap.add_argument("--short-clips", default="", help="Override short exam clips spec")
    ap.add_argument("--full-clips", default="", help="Override full exam clips spec")
    ap.add_argument("--anim-dir", default="", help="Override animation archive directory")
    ap.add_argument("--skel", default="", help="Override skeleton archive path")
    ap.add_argument("--smithbox", default="", help="Smithbox root directory (provides Havok/SoulsFormats DLLs & Res)")
    ap.add_argument("--libs-dir", default="", help="Optional explicit DLL directory override")
    ap.add_argument("--res", default="", help="Optional Havok Res directory override")
    ap.add_argument("--oodle", default="", help="Optional oo2core_9_win64.dll path override")
    ap.add_argument("--profile", default="", help="Score profile id or JSON path (empty=auto recommend)")
    ap.add_argument("--user-profiles-dir", default="", help="Optional user override score profiles dir")
    ap.add_argument("--trials", type=int, default=720, help="Round 1 short exam trial count (default: 720 = 180+280+260)")
    ap.add_argument("--finals", type=int, default=16, help="Finalists advancing to full exam + GPU 14-cam (default: 16)")
    ap.add_argument("--rounds", type=int, default=1, help="Closed-loop refinement rounds (1=standard, 2-3=multi-round joint refinement with early stop)")
    ap.add_argument("--refine-trials", type=int, default=480, help="Short exam trial count per refinement round >= 2 (default: 480)")
    ap.add_argument("--early-stop-delta", type=float, default=0.30, help="Auto early-stop threshold in full-exam score gain for rounds >= 2 (default: 0.30)")
    ap.add_argument("--batch-size", type=int, default=0, help="Batch size per JSONL wave (0=auto: 32~48 on GPU, 16 on CPU)")
    ap.add_argument("--stage1-backend", default="auto", choices=["auto", "gpu", "cpu"], help="Stage 1 screening backend (default: auto=OpenCL GPU with CPU fallback)")
    ap.add_argument("--finals-backend", default="auto", choices=["auto", "gpu", "cpu"], help="Stage 2 full-exam finals physics/radar backend (default: auto=single-process GPU Strict-Order with CPU fallback)")
    ap.add_argument("--vis-backend", default="auto", choices=["auto", "opencl", "blender"], help="14-cam visibility scan backend (default: auto=in-VRAM OpenCL with Blender fallback)")
    ap.add_argument("--stage1-vis-cams", type=int, default=6, choices=[0, 4, 6, 14], help="OpenCL camera count for Stage 1 direct visual screening (default: 6; 0=off)")
    ap.add_argument("--gpu-chunk", type=int, default=32, help="GPU radar chunk size in candidates (default: 32)")
    ap.add_argument("--gpu-max-particles", type=int, default=1300, help="GPU particle guardrail limit before auto CPU fallback (default: 1300)")
    ap.add_argument("--radar-stride", type=int, default=2, choices=[1, 2, 3, 4], help="Short exam radar stride (default: 2)")
    ap.add_argument("--gpu-preset", default="RELEASE_FULL", choices=["RELEASE_FULL", "COMBAT_BACK"], help="GPU 14-cam visibility preset")
    ap.add_argument("--gpu-frame-stride", type=int, default=2, choices=[1, 2, 3, 4], help="Frame stride for headless GPU finals scan (default: 2 = 30Hz)")
    ap.add_argument("--no-gpu", action="store_true", help="Skip headless GPU 14-camera finals scan")
    ap.add_argument("--blender-exe", default="", help="Explicit blender.exe path for headless GPU worker")
    ap.add_argument("--allow-unverified-exam", action="store_true", help="Allow running unverified exam suites (debug only)")
    ap.add_argument("--out-dir", default="", help="Output directory (default: _qa_opt_runs/<timestamp>_<cloth>)")
    ap.add_argument("--progress-json", default="", help="Optional live progress JSON file path")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--threads", type=int, default=0, help="CPU thread limit (0 = auto)")
    ap.add_argument("--opt-colliders", default="auto", choices=["off", "auto"], help="Jointly optimize hotspot symmetric collider groups (default: auto)")
    ap.add_argument("--max-col-groups", type=int, default=3, help="Max symmetric collider groups when --opt-colliders auto (default: 3)")
    ap.add_argument("--sampler", default="cmaes", choices=["cmaes", "tpe"], help="Optimization engine: cmaes (v3.8 QMC+Morris+Tri-Style Full CMA-ES, default) or tpe (legacy 3-phase CL-TPE)")
    ap.add_argument("--fine-level", default="standard", choices=["standard", "full"], help="Collider dimension pruning: standard (Check-5 targeted len_ext + top-2 core 3D) or full (all 6D/group)")
    ap.add_argument("--no-morris", action="store_true", help="Disable multi-channel Morris sensitivity screening before Tri-Style CMA-ES")
    # v3.7 practical workflows [Antigravity]
    ap.add_argument("--calibrate-profile", action="store_true", help="One-click model measurement & calibrated profile JSON generator (~5-10s)")
    ap.add_argument("--compare-parts", default="", help="Comma-separated .partsbnd.dcx paths for unified blind comparison")
    ap.add_argument("--anchor-idx", type=int, default=0, help="0-based index of anchor baseline in --compare-parts (default: 0)")
    ap.add_argument("--seed-params", default="", help="Seed overrides JSON or historical candidates.json for local refinement")
    ap.add_argument("--seed-champion", type=int, default=2, help="Champion rank (1/2/3) when --seed-params points to a candidates.json (default: 2)")
    ap.add_argument("--local-radius", type=float, default=0.25, help="Normalized local search radius around --seed-params (0.05..0.50, default: 0.25)")
    # v3.8 M4 multi-domain auto-chaining [Antigravity]
    ap.add_argument("--chain-domains", default="", help="Multi-domain chained optimization: 'auto' (inner->outer heuristic) or comma-separated domain names")
    ap.add_argument("--chain-champion", type=int, default=2, choices=[1, 2, 3], help="Primary champion rank to lock per domain in --chain-domains (default: 2)")
    ap.add_argument("--chain-max-drop", type=float, default=1.5, help="Max allowed score drop on previously locked domains before triggering anti-regression gate (default: 1.5)")
    ap.add_argument("--chain-on-regress", default="try1_then_stop", choices=["try1_then_stop", "try1_then_keep", "stop"], help="Action when a later domain regresses an earlier locked domain (default: try1_then_stop)")
    ap.add_argument("--chain-calibrate", action="store_true", help="Run per-domain model calibration before each step in --chain-domains")
    ap.add_argument("--chain-no-sync-lo", action="store_true", help="Disable automatic sibling *_l.partsbnd.dcx sync in --chain-domains")
    ap.add_argument("--chain-verify-clips", default="a000_020300:1,a000_026260:1", help="60Hz writeback parity verification clips for --chain-domains")
    return ap


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()
    run_optimization(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
# [Antigravity]
