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

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except Exception:
    optuna = None  # type: ignore
    HAS_OPTUNA = False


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

# 8D Golden Knob Search Bounds (100% runtime _c.hkx writable; AirDrag/CollidersEnable/LocalRangeEnable FORBIDDEN)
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

# Fixed physically-calibrated TransferMotion velocity thresholds (walk-free / sprint-guarded / spin-escort)
TM_TRANS_MIN_SPEED = 1.5
TM_TRANS_MAX_SPEED = 5.5
TM_TRANS_MIN_RATIO = 0.15
TM_ROT_MIN_SPEED = 240.0
TM_ROT_MAX_SPEED = 720.0
TM_ZERO_EPS = 0.02

# Symmetric collider group optimization bounds (meters, bind-pose world aligned, strict L/R mirror) [Antigravity]
COL_BOUNDS = {
    "dr": (-0.012, 0.018),        # Uniform radius delta: -12mm .. +18mm
    "dr_taper": (-0.008, 0.008),  # Tapered small-vs-big radius differential: +/-8mm
    "dx_out": (-0.012, 0.012),    # Symmetric outward/inward X shift (L gets -dx, R gets +dx)
    "dz": (-0.016, 0.016),        # Forward(-Z) / Backward(+Z) shift: +/-16mm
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


def build_symmetric_collider_groups(
    colliders_meta: List[Dict[str, Any]],
    cloth_name: str,
    max_groups: int = 3,
) -> List[Dict[str, Any]]:
    """Group enabled colliders into up to `max_groups` symmetric semantic groups with low-dim knobs."""
    enabled_cols = [c for c in (colliders_meta or []) if c.get("enabled", True) and c.get("type") in ("tapered", "capsule", "sphere")]
    if not enabled_cols:
        return []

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
                "has_tapered": False,
                "has_lr_pair": False,
                "members": [],
            }
        b = buckets[gid]
        if c.get("type") == "tapered":
            b["has_tapered"] = True
        b["members"].append({
            "index": int(c["index"]),
            "name": cname,
            "type": str(c.get("type", "")),
            "side": side,  # -1=L, +1=R, 0=center
            "radiusA": float(c.get("radiusA", 0.0)),
            "radiusB": float(c.get("radiusB", 0.0)),
        })

    groups = sorted(buckets.values(), key=lambda g: (g["priority"], g["group_id"]))[: max(1, int(max_groups))]
    for g in groups:
        sides = {m["side"] for m in g["members"]}
        g["has_lr_pair"] = (-1 in sides and 1 in sides) or any(m["side"] != 0 for m in g["members"])
        # Build explicit knob keys for this group
        klist: List[Tuple[str, Tuple[float, float]]] = [
            (f"col_{g['group_id']}_dr", COL_BOUNDS["dr"]),
            (f"col_{g['group_id']}_dz", COL_BOUNDS["dz"]),
        ]
        if g["has_lr_pair"]:
            klist.append((f"col_{g['group_id']}_dx", COL_BOUNDS["dx_out"]))
        if g["has_tapered"]:
            klist.append((f"col_{g['group_id']}_taper", COL_BOUNDS["dr_taper"]))
        g["knob_specs"] = klist
    return groups


def expand_collider_patches(
    knobs: Dict[str, float],
    col_groups: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Expand symmetric group knobs into concrete per-collider patches for C# & _c.hkx writeback."""
    if not col_groups:
        return []
    patches: List[Dict[str, Any]] = []
    for g in col_groups:
        gid = g["group_id"]
        dr = float(knobs.get(f"col_{gid}_dr", 0.0))
        dz = float(knobs.get(f"col_{gid}_dz", 0.0))
        dx_out = float(knobs.get(f"col_{gid}_dx", 0.0)) if g.get("has_lr_pair") else 0.0
        taper = float(knobs.get(f"col_{gid}_taper", 0.0)) if g.get("has_tapered") else 0.0
        if abs(dr) < COL_ZERO_EPS:
            dr = 0.0
        if abs(dz) < COL_ZERO_EPS:
            dz = 0.0
        if abs(dx_out) < COL_ZERO_EPS:
            dx_out = 0.0
        if abs(taper) < COL_ZERO_EPS:
            taper = 0.0
        if dr == 0.0 and dz == 0.0 and dx_out == 0.0 and taper == 0.0:
            continue
        for m in g["members"]:
            side = int(m["side"])
            # Mirror X shift strictly: right (+1) gets +dx_out, left (-1) gets -dx_out, center (0) gets 0
            eff_dx = dx_out * side if side != 0 else 0.0
            is_tap = (m.get("type") == "tapered")
            dr_s = -taper if is_tap else 0.0
            dr_b = +taper if is_tap else 0.0
            patches.append({
                "index": int(m["index"]),
                "name": str(m["name"]),
                "radius_delta_m": round(dr, 5),
                "radius_small_delta_m": round(dr_s, 5),
                "radius_big_delta_m": round(dr_b, 5),
                "offset_x": round(eff_dx, 5),
                "offset_y": 0.0,
                "offset_z": round(dz, 5),
            })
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


def load_exam_suites(exam_refs_csv: str, allow_unverified: bool = False) -> Tuple[Dict[str, Any], Path]:
    """Load one or comma-separated multiple verified exam suites, deduplicating shared common clips."""
    parts = [x.strip() for x in exam_refs_csv.split(",") if x.strip()]
    if not parts:
        raise ValueError("Empty --exam specification.")
    if len(parts) == 1:
        return load_exam_suite(parts[0], allow_unverified=allow_unverified)

    loaded = [load_exam_suite(ref, allow_unverified=allow_unverified) for ref in parts]
    short_merged: List[str] = []
    full_merged: List[str] = []
    seen_s: set[str] = set()
    seen_f: set[str] = set()
    ids: List[str] = []
    names: List[str] = []
    for ed, _ep in loaded:
        ids.append(str(ed.get("suite_id", "")))
        names.append(str(ed.get("target_role", ed.get("name", ""))))
        for c in ed.get("short_exam", {}).get("clips", []):
            if c not in seen_s:
                seen_s.add(c)
                short_merged.append(c)
        for c in ed.get("full_exam", {}).get("clips", []):
            if c not in seen_f:
                seen_f.add(c)
                full_merged.append(c)

    first_ed, first_ep = loaded[0]
    merged: Dict[str, Any] = {
        "schema_version": 1,
        "suite_id": "+".join(ids),
        "name": "联合考卷：" + " + ".join(names),
        "verified": True,
        "anim_dir": first_ed.get("anim_dir"),
        "skeleton_archive": first_ed.get("skeleton_archive"),
        "short_exam": {"clips": short_merged},
        "full_exam": {"clips": full_merged},
    }
    return merged, first_ep


def knobs_to_overrides(
    knobs: Dict[str, float],
    col_groups: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Convert 8D physics (+ optional symmetric collider group) knobs to a 100% _c.hkx-writable override dict."""
    damp = round(float(np.clip(knobs["damping"], 0.90, 0.999)), 5)
    s_scale = round(float(np.clip(knobs["stretch_scale"], 0.25, 3.0)), 4)
    b_scale = round(float(np.clip(knobs["bend_scale"], 0.20, 3.5)), 4)
    lr_scale = round(float(np.clip(knobs["lr_scale"], 0.40, 2.5)), 4)
    g_scale = round(float(np.clip(knobs.get("gravity_scale", 1.0), 0.40, 2.0)), 4)
    tm_max = float(np.clip(knobs["tm_max_blend"], 0.0, 0.95))
    tm_min_ratio = float(np.clip(knobs.get("tm_min_ratio", TM_TRANS_MIN_RATIO), 0.05, 1.0))
    tm_rot = float(np.clip(knobs["tm_rot_max_blend"], 0.0, 0.85))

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
    c_patches = expand_collider_patches(knobs, col_groups)
    if c_patches:
        ov["collider_patches"] = c_patches
    # Redline guard: assert forbidden keys never leak in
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
        if skel_path and skel_path.is_file():
            self.cmd.extend(["--skel", str(skel_path)])
        if threads > 0:
            self.cmd.extend(["--threads", str(threads)])
        if (not self.use_gpu) and export_base_dir is not None:
            self.cmd.extend(["--export-base-dir", str(export_base_dir)])
        self.proc: Optional[subprocess.Popen[str]] = None
        self.ready_info: Dict[str, Any] = {}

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

    def eval_batch(self, candidates: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        req = json.dumps({"candidates": candidates}, ensure_ascii=False)
        self.proc.stdin.write(req + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"ClothQaRunner --batch-eval terminated unexpectedly:\n{err}")
        resp = json.loads(line)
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
    """Normalized L2 distance in 8D golden knob space for diversity filtering."""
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
    lines.append(f"# 布料自动进化炼丹复查报告 · `{meta['cloth']}`")
    lines.append("")
    lines.append(f"- **生成时间**：{meta['created_at']}")
    lines.append(f"- **目标资产**：`{meta['parts']}`（绝未改动原档）")
    lines.append(f"- **目标布料域**：`{meta['cloth']}`（背景互穿墙：{', '.join(meta['bg_cloths']) if meta['bg_cloths'] else '无'}）")
    lines.append(f"- **考卷**：{meta['exam_name']}（初试 {meta['short_frames']} 帧 × {meta['short_trials']} 组 → 复试 {meta['full_frames']} 帧 × {meta['finals_count']} 名）")
    lines.append(f"- **评分卡**：{meta['profile_name']}（`{meta['profile_id']}`）")
    lines.append(f"- **优化器与显卡**：`{meta['optimizer_backend']}` | 初试引擎：`{meta.get('stage1_backend', 'cpu')}` | GPU 14机位复试：`{'已启用 (' + meta.get('gpu_renderer', '') + ')' if meta['used_gpu_finals'] else '未启用'}`")
    lines.append(f"- **总耗时**：**`{meta['timings']['total_s']:.1f} s`**（初试 `{meta['timings']['short_stage_s']:.1f} s` / 复试 C# `{meta['timings']['full_batch_s']:.1f} s` / GPU 复试 `{meta['timings'].get('gpu_total_s', 0.0):.1f} s`）")
    lines.append("")

    lines.append("## 1. 原文件 vs 帕累托 Top 3 成绩对照（复试全卷 60Hz + 14机位显眼度）")
    lines.append("")
    lines.append("| 方案 | 定位 | 综合总分 | 评级 | 防穿模 | 飘逸动感 | 稳定顺滑 | 廓形保真 | 平均摆动(mm) | 静立膨胀(均/P95) | 急转卡中线 | GPU均分/峰值 |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    def _row(tag: str, role: str, sc_d: Dict[str, Any], ov_d: Dict[str, Any], gpu_d: Optional[Dict[str, Any]]) -> str:
        d = sc_d["dimensions"]
        bm = float(ov_d.get("rest_bulge_mean_mm", 0.0))
        bp = float(ov_d.get("rest_bulge_p95_mm", 0.0))
        b_s = f"{bm:.1f}/{bp:.1f}mm"
        g_s = f"{gpu_d['mean_vis_score']:.1f} / {gpu_d['peak_vis_score']:.0f}" if (gpu_d and gpu_d.get("ok")) else "-"
        return (
            f"| **{tag}** | {role} | **{sc_d['total_score']:.2f}** | {sc_d['grade']} | "
            f"{d['anti_clip']:.1f} | {d['liveliness']:.1f} | {d['stability']:.1f} | {d['silhouette']:.1f} | "
            f"{ov_d.get('lag_swing_mean_mm', 0.0):.1f} | {b_s} | {ov_d.get('turn_cross_midline_ratio', 0.0) * 100:.2f}% | {g_s} |"
        )

    lines.append(_row("原文件 (authored)", "当前基线", a_sc, a_ov, a_gpu))
    for ch in champs:
        lines.append(_row(f"#{ch['champion_rank']} {ch['role_title']}", f"`{ch['id']}`", ch["full_score"], ch["full_telemetry"]["overall"], ch.get("gpu_visibility")))
    lines.append("")

    lines.append("## 2. 三冠军 8 维黄金旋钮清单（100% 真机 `_c.hkx` 可写回）")
    lines.append("")
    au_m = meta["authored_meta"]
    lines.append(
        f"> 原档基线：阻尼 `{au_m.get('authoredDamping', 0):.4f}` | 重力Y `{au_m.get('authoredGravityY', 0):.1f}` | "
        f"TM=`{'开' if au_m.get('authoredTmEnabled') else '关'}` "
        f"(平移 `{au_m.get('authoredTmMinBlend', 0):.2f}→{au_m.get('authoredTmMaxBlend', 0):.2f}`, 旋转上限 `{au_m.get('authoredTmRotMaxBlend', 0):.2f}`) | "
        f"拉伸/弯曲/限位/重力倍率 = `1.00`"
    )
    lines.append("")
    lines.append("| 冠军方案 | 阻尼 `damping` | 拉伸 `stretch` | 弯曲 `bend` | 限位 `lr` | 重力 `grav` | 平移随动 `TM(走→跑)` | 旋转随动 `Rot(240→720°/s)` |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for ch in champs:
        ov = ch["overrides"]
        tm_s = f"{ov['tm_min_blend']:.2f} → {ov['tm_max_blend']:.2f}" if ov["tm_max_blend"] > 0 else "关 (0.00)"
        rot_s = f"0.00 → {ov['tm_rot_max_blend']:.2f}" if ov["tm_rot_enable"] else "关 (0.00)"
        lines.append(
            f"| **#{ch['champion_rank']} {ch['role_title']}** (`{ch['id']}`) | `{ov['damping']:.4f}` | "
            f"`{ov['stretch_scale']:.2f}×` | `{ov['bend_scale']:.2f}×` | `{ov['lr_scale']:.2f}×` | "
            f"`{ov.get('gravity_scale', 1.0):.2f}×` | `{tm_s}` | `{rot_s}` |"
        )
    lines.append("")

    col_groups = meta.get("collider_groups") or []
    if col_groups:
        lines.append("## 2.5 对称碰撞体联合微调清单（绑定姿态世界坐标系 · 严格左右镜像 · 100% 真机 `_c.hkx` 可写回）")
        lines.append("")
        lines.append("| 冠军方案 | 碰撞体组（成员） | 半径微调 `dr` | 锥形端差 `±taper` | 左右外推 `dx` | 前(-)后(+)移 `dz` |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: |")
        for ch in champs:
            kn = ch.get("knobs") or {}
            for g in col_groups:
                gid = g["group_id"]
                dr_mm = float(kn.get(f"col_{gid}_dr", 0.0)) * 1000.0
                tp_mm = float(kn.get(f"col_{gid}_taper", 0.0)) * 1000.0 if g.get("has_tapered") else 0.0
                dx_mm = float(kn.get(f"col_{gid}_dx", 0.0)) * 1000.0 if g.get("has_lr_pair") else 0.0
                dz_mm = float(kn.get(f"col_{gid}_dz", 0.0)) * 1000.0
                mnames = ", ".join(m["name"] for m in g.get("members", []))
                lines.append(
                    f"| **#{ch['champion_rank']}** (`{ch['id']}`) | **{g['label']}** (`{mnames}`) | "
                    f"`{dr_mm:+.1f} mm` | `{tp_mm:+.1f} mm` | `{dx_mm:+.1f} mm` | `{dz_mm:+.1f} mm` |"
                )
        lines.append("")

    lines.append("## 3. GPU 14 机位剩余最显眼穿帮预警（方便进 Blender 直接跳转复查）")
    lines.append("")
    for ch in champs:
        gpu_d = ch.get("gpu_visibility")
        lines.append(f"### #{ch['champion_rank']} {ch['role_title']} (`{ch['id']}`) — {ch['role_desc']}")
        if gpu_d and gpu_d.get("ok"):
            evs = gpu_d.get("top5_events", [])[:3]
            if not evs:
                lines.append("- 14 机位显眼穿帮：**0 起（全卷干净！）**")
            else:
                for ev in evs:
                    trk_lbl = "穿身" if ev["track"] == 0 else "互穿"
                    lines.append(
                        f"- 第 **{ev['peak_frame']} 帧**（`{ev['clip_name']}` · 持续 {ev['duration_frames']} 帧）"
                        f"｜`{ev['pair_name']}`（{trk_lbl}）｜最显眼机位：**{ev['worst_cam_label']}**（{ev['peak_px']} px，显眼分 `{ev['peak_score']}`）"
                    )
        else:
            lines.append("- 本次未启用 GPU 14 机位复试，仅参考 C# 粗显眼度。")
        lines.append("")

    lines.append("## 4. 真机 ME3 补位检查提醒（离线无法 100% 替代的实机细节）")
    lines.append("")
    lines.append("1. **游戏真实光照与法线折痕**：离线只测了网格压扁与显眼穿模，进圆桌/赐福点实机旋转相机，重点看褶皱高光和布面阴影是否自然。")
    lines.append("2. **极端人工狂转鼠标回中**：若新开启了 `TransferMotion` 旋转随动，实机猛甩鼠标 360° 急停，确认后摆/下摆回弹不过分生硬、不卡中线。")
    lines.append("3. **台阶与高落差落地**：实机在楼梯斜坡、高台跳落测试贴地自然度与碰撞体摩擦力手感。")
    lines.append("4. **快捷试穿命令**：用 `ClothQaRunner.exe --apply-params` 克隆独立 ME3 测试副本 `.partsbnd.dcx`（原文件零改动），或在 Blender 第 5 面板一键 A/B 对比后再另存测试副本。")
    lines.append("")
    lines.append("*—— by Antigravity*")
    return "\n".join(lines) + "\n"


def run_optimization(args: argparse.Namespace) -> Dict[str, Any]:
    t_all = time.perf_counter()
    timings: Dict[str, float] = {}

    runner_exe = find_runner_exe()
    parts_path = Path(args.parts).resolve()
    if not parts_path.is_file():
        raise FileNotFoundError(f"Parts archive not found: {parts_path}")

    exam_data: Optional[Dict[str, Any]] = None
    exam_path: Optional[Path] = None
    if args.exam:
        exam_data, exam_path = load_exam_suites(args.exam, allow_unverified=args.allow_unverified_exam)
        short_clips = args.short_clips or ",".join(exam_data["short_exam"]["clips"])
        full_clips = args.full_clips or ",".join(exam_data["full_exam"]["clips"])
        exam_name = str(exam_data.get("name", exam_data.get("suite_id", args.exam)))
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

    profile_id = args.profile.strip() or scorer.recommend_profile_id(args.cloth)
    user_pdir = Path(args.user_profiles_dir) if args.user_profiles_dir else None
    profile = scorer.load_profile(profile_id, user_dir=user_pdir)

    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_cloth = "".join(c if (c.isalnum() or c in "_-") else "_" for c in args.cloth)
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (SCRIPT_DIR / "_qa_opt_runs" / f"{stamp}_{safe_cloth}")
    out_dir.mkdir(parents=True, exist_ok=True)
    prog_path = Path(args.progress_json).resolve() if args.progress_json else None

    blender_exe = None if args.no_gpu else find_blender_exe(args.blender_exe)
    use_gpu = (not args.no_gpu) and (blender_exe is not None)
    if (not args.no_gpu) and (blender_exe is None):
        print("[WARN] Blender executable not found; falling back to C# full-exam scoring without GPU 14-cam scan.", file=sys.stderr)

    extra_runner_args: List[str] = []
    if getattr(args, "smithbox", ""):
        extra_runner_args.extend(["--smithbox", str(args.smithbox)])
    if getattr(args, "libs_dir", ""):
        extra_runner_args.extend(["--libs-dir", str(args.libs_dir)])
    if getattr(args, "res", ""):
        extra_runner_args.extend(["--res", str(args.res)])
    if getattr(args, "oodle", ""):
        extra_runner_args.extend(["--oodle", str(args.oodle)])

    stage1_mode = str(getattr(args, "stage1_backend", "auto") or "auto").strip().lower()
    use_gpu_stage1 = stage1_mode in ("auto", "gpu")
    print(f"[M3 OPT] target={args.cloth} | exam={exam_name} | profile={profile['name']}({profile['id']}) | optimizer={'Optuna '+optuna.__version__ if HAS_OPTUNA else 'NumPy-Evo'} | stage1={'GPU-OpenCL' if use_gpu_stage1 else 'CPU-MT'} | finals_gpu={'ON' if use_gpu else 'OFF'}")
    _write_progress(prog_path, "init", 0, args.trials, "正在解包并初始化 OpenCL GPU 初试常驻引擎..." if use_gpu_stage1 else "正在解包并初始化多核 CPU 初试常驻引擎...")

    # =========================================================================
    # STAGE 1: Short Exam Screening (persistent OpenCL GPU or multi-core CPU server)
    # =========================================================================
    t_s1 = time.perf_counter()
    all_short_trials: List[Dict[str, Any]] = []
    authored_short_rec: Dict[str, Any] = {}
    stage1_backend_actual = "cpu"

    with BatchEvalServer(
        runner_exe=runner_exe,
        parts_path=parts_path,
        cloth_name=args.cloth,
        clips_spec=short_clips,
        anim_dir=anim_dir,
        skel_path=skel_path,
        radar_stride=args.radar_stride,
        threads=args.threads,
        use_gpu=use_gpu_stage1,
        gpu_chunk=int(getattr(args, "gpu_chunk", 32)),
        gpu_max_particles=int(getattr(args, "gpu_max_particles", 1300)),
        extra_runner_args=extra_runner_args,
    ) as srv:
        ready = srv.ready_info
        authored_meta = ready.get("authored", {})
        bg_cloths = ready.get("bg_cloths", [])
        short_total_frames = int(ready.get("total_frames", 0))
        actual_be = str(ready.get("backend", "cpu"))
        actual_dev = str(ready.get("device", ""))
        stage1_gpu_active = (actual_be == "gpu_opencl")
        if stage1_gpu_active:
            stage1_backend_actual = f"gpu_opencl ({actual_dev})" if actual_dev else "gpu_opencl"
        elif ready.get("gpu_fallback"):
            stage1_backend_actual = f"cpu_fallback ({ready.get('fallback_reason', '')})"
        else:
            stage1_backend_actual = "cpu_16t"

        opt_col_mode = str(getattr(args, "opt_colliders", "off") or "off").strip().lower()
        col_groups: List[Dict[str, Any]] = []
        if opt_col_mode == "auto":
            col_groups = build_symmetric_collider_groups(
                authored_meta.get("colliders") or [],
                args.cloth,
                max_groups=int(getattr(args, "max_col_groups", 3)),
            )
            col_dim_cnt = sum(len(g.get("knob_specs", [])) for g in col_groups)
            gdesc = ", ".join(f"{g['label']}({len(g['members'])}个)" for g in col_groups)
            print(f"  [Stage 1] Joint Collider Opt ENABLED: {len(col_groups)} symmetric groups (+{col_dim_cnt}D) -> {gdesc}")
        print(f"  [Stage 1] Server READY [{stage1_backend_actual}] in {ready.get('init_ms', 0)} ms (frames={short_total_frames}, stride={args.radar_stride}, bg_cloths={len(bg_cloths)})")

        warm_knobs = build_warm_start_knobs(authored_meta)
        for wk in warm_knobs:
            for g in col_groups:
                for kname, _ in g.get("knob_specs", []):
                    wk.setdefault(kname, 0.0)
        n_total = max(16, int(args.trials))
        req_bs = int(args.batch_size)
        if req_bs <= 0:
            batch_sz = (48 if n_total >= 240 else 32) if stage1_gpu_active else 16
        else:
            batch_sz = max(4, min(64, req_bs))

        # Two-phase Stage 1 when collider opt is enabled:
        #   Phase 1A (40% budget): pure 8D physics search (colliders=0) to lock strong physics sweet-spots
        #   Phase 1B (60% budget): joint physics + symmetric collider search warm-started from Phase 1A elites
        # This mathematically guarantees joint optimization is ALWAYS >= pure-physics baseline! [Antigravity]
        use_two_phase = bool(col_groups) and (n_total >= 48)
        n_phase1a = int(round(n_total * 0.42)) if use_two_phase else n_total

        study_phys = None
        study_joint = None
        np_opt = None
        if HAS_OPTUNA:
            if use_two_phase:
                sampler_a = optuna.samplers.TPESampler(seed=args.seed, multivariate=True, n_startup_trials=min(20, max(12, n_phase1a // 4)))
                study_phys = optuna.create_study(directions=["maximize", "maximize", "maximize"], sampler=sampler_a)
                sampler_b = optuna.samplers.TPESampler(seed=args.seed + 101, multivariate=True, n_startup_trials=20)
                study_joint = optuna.create_study(directions=["maximize", "maximize", "maximize"], sampler=sampler_b)
            else:
                startup_n = min(24, max(12, n_total // 5))
                sampler_a = optuna.samplers.TPESampler(seed=args.seed, multivariate=True, n_startup_trials=startup_n)
                study_phys = optuna.create_study(directions=["maximize", "maximize", "maximize"], sampler=sampler_a)
        else:
            np_opt = _NumpyFallbackOptimizer(seed=args.seed, col_groups=col_groups)

        def _suggest_phys_dict(t_obj) -> Dict[str, float]:
            ld = t_obj.suggest_float("one_minus_damp_log10", *SEARCH_BOUNDS["one_minus_damp_log10"])
            return {
                "damping": 1.0 - (10.0 ** ld),
                "stretch_scale": t_obj.suggest_float("stretch_scale", *SEARCH_BOUNDS["stretch_scale"]),
                "bend_scale": t_obj.suggest_float("bend_scale", *SEARCH_BOUNDS["bend_scale"]),
                "lr_scale": t_obj.suggest_float("lr_scale", *SEARCH_BOUNDS["lr_scale"]),
                "gravity_scale": t_obj.suggest_float("gravity_scale", *SEARCH_BOUNDS["gravity_scale"]),
                "tm_max_blend": t_obj.suggest_float("tm_max_blend", *SEARCH_BOUNDS["tm_max_blend"]),
                "tm_min_ratio": t_obj.suggest_float("tm_min_ratio", *SEARCH_BOUNDS["tm_min_ratio"]),
                "tm_rot_max_blend": t_obj.suggest_float("tm_rot_max_blend", *SEARCH_BOUNDS["tm_rot_max_blend"]),
            }

        def _knobs_to_enq(wk: Dict[str, float], include_cols: bool) -> Dict[str, float]:
            enq = {
                "one_minus_damp_log10": float(np.clip(math.log10(max(1e-4, 1.0 - wk["damping"])), *SEARCH_BOUNDS["one_minus_damp_log10"])),
                "stretch_scale": float(np.clip(wk["stretch_scale"], *SEARCH_BOUNDS["stretch_scale"])),
                "bend_scale": float(np.clip(wk["bend_scale"], *SEARCH_BOUNDS["bend_scale"])),
                "lr_scale": float(np.clip(wk["lr_scale"], *SEARCH_BOUNDS["lr_scale"])),
                "gravity_scale": float(np.clip(wk.get("gravity_scale", 1.0), *SEARCH_BOUNDS["gravity_scale"])),
                "tm_max_blend": float(np.clip(wk["tm_max_blend"], *SEARCH_BOUNDS["tm_max_blend"])),
                "tm_min_ratio": float(np.clip(wk.get("tm_min_ratio", 0.25), *SEARCH_BOUNDS["tm_min_ratio"])),
                "tm_rot_max_blend": float(np.clip(wk["tm_rot_max_blend"], *SEARCH_BOUNDS["tm_rot_max_blend"])),
            }
            if include_cols:
                for g in col_groups:
                    for kname, (lo, hi) in g.get("knob_specs", []):
                        enq[kname] = float(np.clip(wk.get(kname, 0.0), lo, hi))
            return enq

        # Evaluate authored anchor + warm-start seeds first (Phase 1A pure physics)
        init_batch_specs: List[Dict[str, Any]] = [{"id": "authored", "overrides": None}]
        warm_meta: List[Tuple[str, Dict[str, float], Dict[str, Any], Any]] = []
        for idx_w, wk in enumerate(warm_knobs, 1):
            cid = f"t{idx_w:03d}"
            ov = knobs_to_overrides(wk, None)
            init_batch_specs.append({"id": cid, "overrides": ov})
            t_obj = None
            if study_phys is not None:
                study_phys.enqueue_trial(_knobs_to_enq(wk, include_cols=False))
                t_obj = study_phys.ask()
                _ = _suggest_phys_dict(t_obj)
            warm_meta.append((cid, wk, ov, t_obj))

        res_init, ms_init = srv.eval_batch(init_batch_specs)
        # Process authored anchor (self-anchored so short domains/calm exams never trigger false iron-board)
        auth_tel = res_init[0]
        auth_sc = scorer.score_candidate(auth_tel, profile, authored_overall=auth_tel)
        authored_short_rec = {"id": "authored", "knobs": {}, "overrides": None, "short_telemetry": auth_tel, "short_score": auth_sc}
        all_short_trials.append(authored_short_rec)

        # Process warm seeds
        for (cid, wk, ov, t_obj), tel in zip(warm_meta, res_init[1:]):
            sc = scorer.score_candidate(tel, profile, authored_overall=auth_tel)
            all_short_trials.append({"id": cid, "knobs": wk, "overrides": ov, "short_telemetry": tel, "short_score": sc})
            po = sc["pareto_objectives"]
            pen = 0.35 if sc["disqualified"] else 1.0
            if study_phys is not None and t_obj is not None:
                study_phys.tell(t_obj, [po["anti_clip"] * pen, po["liveliness"] * pen, po["stability_shape"] * pen])
            elif np_opt is not None:
                np_opt.tell_batch([wk], [sc["total_score"]])

        done_cnt = len(warm_meta)
        _write_progress(prog_path, "short_exam", done_cnt, n_total, f"初试暖启动完成 {done_cnt}/{n_total}（原版短卷 {auth_sc['total_score']:.1f} 分）")
        print(f"    batch 0 (authored + {done_cnt} warm): {ms_init} ms | authored short={auth_sc['total_score']:.2f}")

        next_tid = done_cnt + 1
        phase1b_seeded = False
        while done_cnt < n_total:
            in_phase1b = use_two_phase and (done_cnt >= n_phase1a)
            if in_phase1b and not phase1b_seeded and study_joint is not None:
                phase1b_seeded = True
                # Transfer top Phase 1A pure-physics elites into Phase 1B joint study with zero & gentle collider probes
                p1a_elites = sorted(
                    [t for t in all_short_trials if t["id"] != "authored" and not t["short_score"]["disqualified"]],
                    key=lambda t: t["short_score"]["total_score"],
                    reverse=True,
                )[:6]
                rng_seed = np.random.default_rng(args.seed + 777)
                for ei, el in enumerate(p1a_elites):
                    # Enqueue exact elite with colliders=0 so TPE knows the pure-physics ridge
                    study_joint.enqueue_trial(_knobs_to_enq(el["knobs"], include_cols=True))
                    # Also enqueue 2 small symmetric collider perturbations around top 3 elites
                    if ei < 3:
                        for _ in range(2):
                            pert = dict(el["knobs"])
                            for g in col_groups:
                                for kname, (lo, hi) in g.get("knob_specs", []):
                                    pert[kname] = float(np.clip(rng_seed.normal(0.0, (hi - lo) * 0.22), lo, hi))
                            study_joint.enqueue_trial(_knobs_to_enq(pert, include_cols=True))
                best_1a = p1a_elites[0]["short_score"]["total_score"] if p1a_elites else 0.0
                print(f"  [Phase 1A->1B] Pure physics peak={best_1a:.2f} -> seeding {len(p1a_elites)} elites into Joint Collider+Physics TPE")

            rem_phase = (n_phase1a - done_cnt) if (use_two_phase and not in_phase1b) else (n_total - done_cnt)
            cur_n = min(batch_sz, rem_phase)
            batch_specs: List[Dict[str, Any]] = []
            batch_meta: List[Tuple[str, Dict[str, float], Dict[str, Any], Any, bool]] = []

            if study_phys is not None:
                active_study = study_joint if (in_phase1b and study_joint is not None) else study_phys
                active_cols = col_groups if in_phase1b else None
                for _ in range(cur_n):
                    t_obj = active_study.ask()
                    wk = _suggest_phys_dict(t_obj)
                    if in_phase1b:
                        for g in col_groups:
                            for kname, (lo, hi) in g.get("knob_specs", []):
                                wk[kname] = t_obj.suggest_float(kname, lo, hi)
                    else:
                        for g in col_groups:
                            for kname, _ in g.get("knob_specs", []):
                                wk[kname] = 0.0
                    cid = f"t{next_tid:03d}"
                    next_tid += 1
                    ov = knobs_to_overrides(wk, active_cols)
                    batch_specs.append({"id": cid, "overrides": ov})
                    batch_meta.append((cid, wk, ov, t_obj, in_phase1b))
            else:
                assert np_opt is not None
                asked = np_opt.ask_batch(cur_n)
                for wk in asked:
                    cid = f"t{next_tid:03d}"
                    next_tid += 1
                    ov = knobs_to_overrides(wk, col_groups if in_phase1b else None)
                    batch_specs.append({"id": cid, "overrides": ov})
                    batch_meta.append((cid, wk, ov, None, in_phase1b))

            res_b, ms_b = srv.eval_batch(batch_specs)
            np_k_list: List[Dict[str, float]] = []
            np_s_list: List[float] = []
            best_b = 0.0
            for (cid, wk, ov, t_obj, is_1b), tel in zip(batch_meta, res_b):
                sc = scorer.score_candidate(tel, profile, authored_overall=auth_tel)
                if sc["total_score"] > best_b:
                    best_b = sc["total_score"]
                all_short_trials.append({"id": cid, "knobs": wk, "overrides": ov, "short_telemetry": tel, "short_score": sc})
                po = sc["pareto_objectives"]
                pen = 0.35 if sc["disqualified"] else 1.0
                if study_phys is not None and t_obj is not None:
                    tgt_s = study_joint if (is_1b and study_joint is not None) else study_phys
                    tgt_s.tell(t_obj, [po["anti_clip"] * pen, po["liveliness"] * pen, po["stability_shape"] * pen])
                else:
                    np_k_list.append(wk)
                    np_s_list.append(sc["total_score"])
            if np_opt is not None:
                np_opt.tell_batch(np_k_list, np_s_list)

            done_cnt += cur_n
            best_so_far = max(t["short_score"]["total_score"] for t in all_short_trials)
            tag_ph = "1B联合" if in_phase1b else ("1A物理" if use_two_phase else "初试")
            _write_progress(prog_path, "short_exam", done_cnt, n_total, f"{tag_ph} {done_cnt}/{n_total}（当前最高 {best_so_far:.1f} 分）")
            print(f"    [{tag_ph}] {done_cnt:>3d}/{n_total}: {ms_b:>4d} ms | batch_best={best_b:.2f} | overall_best={best_so_far:.2f}")

    timings["short_stage_s"] = round(time.perf_counter() - t_s1, 2)

    # =========================================================================
    # STAGE 2: Full Exam Finals (60Hz exact C# batch + GPU 14-Cam Scan)
    # =========================================================================
    n_finals = max(6, min(32, int(args.finals)))
    finalists_picked = select_diverse_finalists(all_short_trials, max_finals=n_finals)
    finalists_all = [authored_short_rec] + finalists_picked
    print(f"  [Stage 2] Selected {len(finalists_picked)} diverse finalists (+ authored) -> full exam 60Hz...")
    _write_progress(prog_path, "full_exam_sim", 0, len(finalists_all), f"晋级 {len(finalists_picked)} 名进复试全卷 60Hz 精算...")

    t_s2 = time.perf_counter()
    gpu_results_by_id: Dict[str, Any] = {}
    gpu_renderer = ""
    with tempfile.TemporaryDirectory(prefix="cloth_opt_finals_") as tmp_root_s:
        tmp_root = Path(tmp_root_s)
        base_dir = (tmp_root / "base_cache") if use_gpu else None
        with BatchEvalServer(
            runner_exe=runner_exe,
            parts_path=parts_path,
            cloth_name=args.cloth,
            clips_spec=full_clips,
            anim_dir=anim_dir,
            skel_path=skel_path,
            radar_stride=1,
            threads=args.threads,
            export_base_dir=base_dir,
            extra_runner_args=extra_runner_args,
        ) as srv_full:
            full_total_frames = int(srv_full.ready_info.get("total_frames", 0))
            full_specs: List[Dict[str, Any]] = []
            manifest_cands: List[Dict[str, Any]] = []
            for f in finalists_all:
                cid = str(f["id"])
                spec: Dict[str, Any] = {"id": cid, "overrides": f["overrides"]}
                if use_gpu:
                    cdir = tmp_root / f"cand_{cid}"
                    spec["export_dir"] = str(cdir)
                    manifest_cands.append({"id": cid, "dir": str(cdir)})
                full_specs.append(spec)
            full_res_list, full_batch_ms = srv_full.eval_batch(full_specs)
        timings["full_batch_s"] = round(time.perf_counter() - t_s2, 2)
        print(f"    full-exam C# 60Hz batch{' + zero-copy radar export' if use_gpu else ''} ({len(finalists_all)} cands × {full_total_frames}f): {timings['full_batch_s']:.2f} s")

        if use_gpu and blender_exe is not None and base_dir is not None:
            _write_progress(prog_path, "gpu_scan", 0, len(finalists_all), "GPU 14 机位显眼度批量复试扫描中...")
            gpu_payload, gpu_s = _run_gpu_worker_on_exported(
                blender_exe=blender_exe,
                base_dir=base_dir,
                target_cloth=args.cloth,
                manifest_cands=manifest_cands,
                gpu_preset=args.gpu_preset,
                gpu_frame_stride=args.gpu_frame_stride,
                tmp_root=tmp_root,
            )
            timings["gpu_scan_s"] = gpu_s
            timings["gpu_total_s"] = gpu_s
            gpu_renderer = str(gpu_payload.get("renderer", ""))
            gpu_results_by_id = gpu_payload.get("results", {})
            print(f"    GPU 14-cam finals done: {gpu_s:.2f} s (stride={args.gpu_frame_stride}, {gpu_renderer})")

    authored_full_tel = full_res_list[0]
    authored_full_gpu = gpu_results_by_id.get("authored")
    authored_full_gpu_arg = authored_full_gpu if (isinstance(authored_full_gpu, dict) and authored_full_gpu.get("ok")) else None
    final_records: List[Dict[str, Any]] = []
    for cand_base, full_tel in zip(finalists_all, full_res_list):
        cid = str(cand_base["id"])
        gvis = gpu_results_by_id.get(cid)
        gvis_arg = gvis if (isinstance(gvis, dict) and gvis.get("ok")) else None
        f_sc = scorer.score_candidate(
            full_tel,
            profile,
            gpu_visibility=gvis_arg,
            authored_overall=authored_full_tel,
            authored_gpu=authored_full_gpu_arg,
        )
        final_records.append({
            "id": cid,
            "knobs": cand_base["knobs"],
            "overrides": cand_base["overrides"],
            "short_score": cand_base["short_score"],
            "full_score": f_sc,
            "full_telemetry": {
                "ok": full_tel.get("ok"),
                "exploded": full_tel.get("exploded"),
                "eval_ms": full_tel.get("eval_ms"),
                "overall": full_tel.get("overall"),
            },
            "gpu_visibility": gvis_arg,
        })

    authored_final = next(r for r in final_records if r["id"] == "authored")
    champions = select_pareto_top3(final_records, authored_final)
    timings["total_s"] = round(time.perf_counter() - t_all, 2)

    payload: Dict[str, Any] = {
        "schema_version": 1,
        "meta": {
            "created_at": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "parts": str(parts_path),
            "cloth": args.cloth,
            "bg_cloths": bg_cloths,
            "exam_id": exam_data.get("suite_id", "") if exam_data else "custom",
            "exam_name": exam_name,
            "short_clips": short_clips,
            "full_clips": full_clips,
            "short_frames": short_total_frames,
            "full_frames": full_total_frames,
            "short_trials": n_total,
            "finals_count": len(finalists_picked),
            "radar_stride_short": args.radar_stride,
            "profile_id": profile["id"],
            "profile_name": profile["name"],
            "profile_source": profile.get("_source", "builtin"),
            "optimizer_backend": f"optuna-{optuna.__version__}" if HAS_OPTUNA else "numpy-evo-fallback",
            "stage1_backend": stage1_backend_actual,
            "stage1_batch_size": batch_sz,
            "used_gpu_finals": bool(gpu_results_by_id),
            "gpu_preset": args.gpu_preset,
            "gpu_renderer": gpu_renderer,
            "authored_meta": authored_meta,
            "opt_colliders": opt_col_mode,
            "collider_groups": [
                {
                    "group_id": g["group_id"],
                    "label": g["label"],
                    "has_tapered": g["has_tapered"],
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
            [r for r in final_records if r["id"] != "authored"],
            key=lambda r: (not r["full_score"]["disqualified"], r["full_score"]["total_score"]),
            reverse=True,
        ),
        "short_exam_stats": {
            "total_evaluated": len(all_short_trials) - 1,
            "passed_hard_gates": sum(1 for t in all_short_trials if t["id"] != "authored" and not t["short_score"]["disqualified"]),
            "best_short_score": round(max(t["short_score"]["total_score"] for t in all_short_trials if t["id"] != "authored"), 2),
        },
    }

    cand_json_path = out_dir / "candidates.json"
    summary_md_path = out_dir / "review_summary.md"
    cand_json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_md_path.write_text(render_review_markdown(payload), encoding="utf-8")
    _write_progress(prog_path, "done", n_total, n_total, f"炼丹完成！总耗时 {timings['total_s']:.1f} s -> {out_dir.name}")

    print(f"\n[M3 OPT DONE] total={timings['total_s']:.1f}s -> {out_dir}")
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
    ap = argparse.ArgumentParser(description="Cloth QA v3.5.0 Auto-Evolution Optimizer (OpenCL GPU + Multi-Core CPU)")
    ap.add_argument("--parts", required=True, help="Input .partsbnd.dcx path (NEVER modified)")
    ap.add_argument("--cloth", required=True, help="Target MeshSim cloth domain name (e.g. FK_Skirt)")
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
    ap.add_argument("--trials", type=int, default=150, help="Short exam trial count (default: 150)")
    ap.add_argument("--finals", type=int, default=16, help="Finalists advancing to full exam + GPU 14-cam (default: 16)")
    ap.add_argument("--batch-size", type=int, default=0, help="Batch size per JSONL wave (0=auto: 32~48 on GPU, 16 on CPU)")
    ap.add_argument("--stage1-backend", default="auto", choices=["auto", "gpu", "cpu"], help="Stage 1 screening backend (default: auto=OpenCL GPU with CPU fallback)")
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
    ap.add_argument("--opt-colliders", default="off", choices=["off", "auto"], help="Jointly optimize symmetric collider groups (default: off)")
    ap.add_argument("--max-col-groups", type=int, default=3, help="Max symmetric collider groups when --opt-colliders auto (default: 3)")
    return ap


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()
    run_optimization(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
# [Antigravity]
