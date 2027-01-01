# -*- coding: utf-8 -*-
"""
Permanent fast & GPU regression test entry for cloth_qa v3.8.0.

Usage:
  python tests/run_regression.py           # default: --fast (5~15s, pure static + unit tests)
  python tests/run_regression.py --fast    # static consistency + redlines + scorer/samplers + zip audit
  python tests/run_regression.py --gpu     # OpenCL GPU hardware regression locks (S1/M2/M3/M1)
  python tests/run_regression.py --all     # run both --fast and --gpu

Design principles:
  - Strictly read-only on source archives and project files; zero leftover temp directories.
  - Zero hardcoded personal absolute paths; auto-discovers Smithbox, animation library, and sample .partsbnd.dcx.
  - Cleanly SKIPs GPU/sample-dependent tests on machines missing external assets instead of false failures.
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


TOOL_DIR = Path(__file__).resolve().parent.parent
RUNNER_EXE = TOOL_DIR / "bin" / "ClothQaRunner.exe"
MANIFEST_PATH = TOOL_DIR / "blender_extension" / "blender_manifest.toml"
EXPECTED_VERSION = "3.8.2"
ZIP_PATH = TOOL_DIR / "dist" / f"nightreign_cloth_qa_v{EXPECTED_VERSION}.zip"

if str(TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(TOOL_DIR))


@dataclass
class CaseResult:
    suite: str
    name: str
    status: str  # PASS | FAIL | SKIP
    elapsed_s: float
    detail: str


class SkipTest(Exception):
    pass


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# Auto-Discovery (Zero Hardcoded Personal Paths)
# =============================================================================

def _is_valid_smithbox(p: Path) -> bool:
    return (
        p.is_dir()
        and (p / "Libs" / "Havok.hk2018.dll").is_file()
        and (p / "Res" / "HavokTypeRegistry20180100_NR.xml").is_file()
    )


def detect_smithbox_dir(explicit: str = "") -> Optional[Path]:
    cands: List[Path] = []
    if explicit:
        cands.append(Path(explicit))
    env_sb = os.environ.get("SMITHBOX_DIR", "").strip()
    if env_sb:
        cands.append(Path(env_sb))
    cur = TOOL_DIR
    for _ in range(6):
        cands.append(cur / "Smithbox")
        for sub_name in ("工具", "Tools", "tools"):
            cands.append(cur / sub_name / "Smithbox")
        if cur.parent == cur:
            break
        cur = cur.parent
    for c in cands:
        try:
            if _is_valid_smithbox(c):
                return c.resolve()
        except OSError:
            continue
    return None


def detect_anim_dir(explicit: str = "") -> Optional[Path]:
    cands: List[Path] = []
    if explicit:
        cands.append(Path(explicit))
    env_ad = os.environ.get("CLOTH_QA_ANIM_DIR", "").strip()
    if env_ad:
        cands.append(Path(env_ad))
    cands.append(TOOL_DIR.parent / "nr_c0000_anims")
    cands.append(TOOL_DIR / "nr_c0000_anims")
    appdata = os.environ.get("APPDATA", "").strip()
    if appdata:
        bl_root = Path(appdata) / "Blender Foundation" / "Blender"
        if bl_root.is_dir():
            for ver_dir in sorted(bl_root.iterdir(), key=lambda x: x.name, reverse=True):
                cands.append(
                    ver_dir / "extensions" / ".user" / "user_default" / "nightreign_cloth_qa" / "nr_c0000_anims"
                )
    for c in cands:
        try:
            if c.is_dir() and (c / "c0000.anibnd.dcx").is_file():
                return c.resolve()
        except OSError:
            continue
    return None


def _probe_domains_via_runner(
    parts_path: Path,
    smithbox_dir: Optional[Path],
) -> List[Dict[str, Any]]:
    if not RUNNER_EXE.is_file():
        return []
    cmd = [str(RUNNER_EXE), "--audit-structure", "--parts", str(parts_path)]
    if smithbox_dir is not None:
        cmd += ["--smithbox", str(smithbox_dir)]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        return []
    raw = (r.stdout or "").strip()
    idx = raw.find("{")
    if idx < 0:
        return []
    try:
        data = json.loads(raw[idx:])
        return list(data.get("Domains") or data.get("domains") or [])
    except Exception:
        return []


def detect_sample_parts(
    explicit_parts: str,
    explicit_cloth: str,
    smithbox_dir: Optional[Path],
) -> Tuple[Optional[Path], Optional[str]]:
    """Auto-discover a read-only .partsbnd.dcx sample and suitable cloth domain."""
    cand_files: List[Path] = []
    if explicit_parts:
        p = Path(explicit_parts)
        if p.is_file():
            cand_files.append(p.resolve())
    elif os.environ.get("CLOTH_QA_TEST_PARTS", "").strip():
        p = Path(os.environ["CLOTH_QA_TEST_PARTS"].strip())
        if p.is_file():
            cand_files.append(p.resolve())
    else:
        search_root = TOOL_DIR.parent.parent  # sibling project workspace root
        if search_root.is_dir():
            skip_dirs = {"_工具", "dist", "_qa_demo", "_qa_opt_runs", "me3_final", "__pycache__"}
            for root, dirs, files in os.walk(search_root):
                dirs[:] = [d for d in dirs if d not in skip_dirs and not d.startswith(".")]
                for fn in files:
                    fl = fn.lower()
                    if not fl.endswith(".partsbnd.dcx") or fl.endswith("_l.partsbnd.dcx"):
                        continue
                    fp = Path(root) / fn
                    cand_files.append(fp.resolve())

            def _rank_sample(fp: Path) -> Tuple[int, int, str]:
                s = str(fp).lower()
                # Prefer isolated experiment / standard parts layout over legacy backups
                prio = 0
                if "exp_" in s and "parts" in s:
                    prio = 3
                elif "output" in s and "parts" in s:
                    prio = 2
                elif "build_" in s:
                    prio = 1
                try:
                    sz = fp.stat().st_size
                except OSError:
                    sz = 0
                return (-prio, -sz, str(fp))

            cand_files.sort(key=_rank_sample)

    for fp in cand_files[:8]:
        doms = _probe_domains_via_runner(fp, smithbox_dir)
        if not doms:
            continue
        if explicit_cloth:
            names = [str(d.get("ClothName", "")) for d in doms]
            if explicit_cloth in names:
                return fp, explicit_cloth
            continue
        # Pick the primary closed-hem domain with the most particles (fallback: largest domain)
        doms_sorted = sorted(
            doms,
            key=lambda d: (
                bool((d.get("HemCoverageBudget") or {}).get("IsClosedHem", False)),
                int(d.get("NumParticles", 0)),
            ),
            reverse=True,
        )
        chosen = str(doms_sorted[0].get("ClothName", "")).strip()
        if chosen:
            return fp, chosen
    return None, None


# =============================================================================
# --fast Suite (Pure Static + Unit Tests, Target: 5~15s)
# =============================================================================

_FLAG_RE = re.compile(r"^--[a-z][a-z0-9-]+$")


def _parse_engine_cli_flags(engine_py: Path) -> Set[str]:
    tree = ast.parse(engine_py.read_text(encoding="utf-8"), filename=str(engine_py))
    flags: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and _FLAG_RE.match(arg.value):
                    flags.add(arg.value)
    return flags


def _parse_runner_cli_flags(program_cs: Path) -> Set[str]:
    txt = program_cs.read_text(encoding="utf-8")
    flags: Set[str] = set()
    for m in re.finditer(r'case\s+"(--[a-z][a-z0-9-]+)"\s*:', txt):
        flags.add(m.group(1))
    for m in re.finditer(r'==\s*"(--[a-z][a-z0-9-]+)"', txt):
        flags.add(m.group(1))
    for m in re.finditer(r'\bis\b[^\n;]*?"(--[a-z][a-z0-9-]+)"', txt):
        flags.add(m.group(1))
    return flags


def _collect_emitted_flags_from_py(py_path: Path, engine_markers: Sequence[str] = ("cloth_opt_engine.py",)) -> Tuple[Set[str], Set[str]]:
    """Use AST to extract emitted CLI flags and classify them by target (runner vs engine)."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    # External non-cloth_qa CLI flags that legitimately appear in helper commands (e.g. dotnet / pip)
    external_ignore = {"--list-runtimes", "--upgrade", "--user"}

    runner_used: Set[str] = set()
    engine_used: Set[str] = set()

    def _extract_flags_in_node(subtree: ast.AST) -> Set[str]:
        found: Set[str] = set()
        for n in ast.walk(subtree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                s = n.value.strip()
                if _FLAG_RE.match(s) and s not in external_ignore:
                    found.add(s)
        return found

    def _subtree_has_engine_marker(subtree: ast.AST) -> bool:
        for n in ast.walk(subtree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                if any(mk in n.value for mk in engine_markers):
                    return True
        return False

    # Inspect every FunctionDef (including class methods) independently so engine-launchers are separated cleanly
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            fset = _extract_flags_in_node(node)
            if not fset:
                continue
            if _subtree_has_engine_marker(node):
                engine_used.update(fset)
            else:
                runner_used.update(fset)
    return runner_used, engine_used


def test_fast_cli_consistency() -> str:
    engine_py = TOOL_DIR / "cloth_opt_engine.py"
    program_cs = TOOL_DIR / "runner_proj" / "Program.cs"
    blender_py = TOOL_DIR / "load_qa_blender.py"
    ext_init_py = TOOL_DIR / "blender_extension" / "__init__.py"
    workflows_py = TOOL_DIR / "cloth_opt_workflows.py"

    engine_flags = _parse_engine_cli_flags(engine_py)
    runner_flags = _parse_runner_cli_flags(program_cs)
    assert len(engine_flags) >= 40, f"Parsed too few engine flags: {len(engine_flags)}"
    assert len(runner_flags) >= 60, f"Parsed too few runner flags: {len(runner_flags)}"

    bl_runner, bl_engine = _collect_emitted_flags_from_py(blender_py)
    ext_runner, ext_engine = _collect_emitted_flags_from_py(ext_init_py)
    wf_runner, _ = _collect_emitted_flags_from_py(workflows_py)

    assert len(bl_runner) >= 30, f"Expected >=30 runner flags in load_qa_blender.py, got {len(bl_runner)}"
    assert len(bl_engine) >= 10, f"Expected >=10 engine flags in load_qa_blender.py, got {len(bl_engine)}"
    assert len(ext_runner) >= 4, f"Expected >=4 runner flags in blender_extension/__init__.py, got {len(ext_runner)}"

    errors: List[str] = []
    for src_name, used, valid, target_name in (
        ("load_qa_blender.py", bl_runner, runner_flags, "Program.cs"),
        ("load_qa_blender.py", bl_engine, engine_flags, "cloth_opt_engine.py"),
        ("blender_extension/__init__.py", ext_runner, runner_flags, "Program.cs"),
        ("blender_extension/__init__.py", ext_engine, engine_flags, "cloth_opt_engine.py"),
        ("cloth_opt_workflows.py", wf_runner, runner_flags, "Program.cs"),
    ):
        bad = sorted(used - valid)
        if bad:
            errors.append(f"{src_name} -> {target_name} unknown flags: {bad}")

    assert not errors, " | ".join(errors)
    return (
        f"engine={len(engine_flags)} runner={len(runner_flags)} | "
        f"load_qa_blender(runner={len(bl_runner)}, engine={len(bl_engine)}) "
        f"__init__(runner={len(ext_runner)}) workflows(runner={len(wf_runner)}) 100% matched"
    )


def test_fast_redline_guard() -> str:
    import cloth_opt_engine as eng

    required_forbidden = {"air_drag", "colliders_enable", "lr_enable", "local_range_enable"}
    missing = required_forbidden - set(eng.FORBIDDEN_KEYS)
    assert not missing, f"Python FORBIDDEN_KEYS missing: {missing}"

    # Verify optimizer knob definitions never expose forbidden keys
    all_knob_names: Set[str] = set()
    for attr in ("MACRO_KNOBS", "FINE_KNOBS", "P3_DOMAIN_KNOBS", "FINE_NEUTRAL_DEFAULTS"):
        obj = getattr(eng, attr, None)
        if isinstance(obj, dict):
            all_knob_names.update(k.lower() for k in obj.keys())
        elif isinstance(obj, (list, tuple, set)):
            all_knob_names.update(str(k).lower() for k in obj)
    leaked = all_knob_names & set(eng.FORBIDDEN_KEYS)
    assert not leaked, f"Forbidden keys leaked into Python knob definitions: {leaked}"

    # Runtime filter check in overrides_to_cli_flags
    filtered = eng.overrides_to_cli_flags({
        "air_drag": 2.5,
        "colliders_enable": False,
        "lr_enable": False,
        "local_range_enable": False,
    })
    assert filtered == [], f"overrides_to_cli_flags failed to drop forbidden keys: {filtered}"

    # C# GPU pipeline redline guard static verification
    gpu_pipe_txt = (TOOL_DIR / "runner_proj" / "ClothQaGpuPipeline.cs").read_text(encoding="utf-8")
    for pattern in (
        r"ValidateRedlines\s*\(",
        r"ov\.AirDrag\.HasValue",
        r"ov\.CollidersEnable\.HasValue\s*&&\s*!ov\.CollidersEnable\.Value",
        r"ov\.LocalRangeEnable\.HasValue\s*&&\s*!ov\.LocalRangeEnable\.Value",
    ):
        assert re.search(pattern, gpu_pipe_txt), f"ClothQaGpuPipeline.cs missing redline guard: {pattern}"

    # C# HKX writer redline guard static verification
    writer_txt = (TOOL_DIR / "runner_proj" / "ClothQaHkxWriter.cs").read_text(encoding="utf-8")
    for token in ('"airdrag"', '"collidersenable"', '"localrangeenable"', '"lrenable"'):
        assert token in writer_txt, f"ClothQaHkxWriter.cs ForbiddenKeys missing {token}"
    assert "ForbiddenKeys.Contains" in writer_txt, "ClothQaHkxWriter.cs missing ForbiddenKeys enforcement check"

    return "Python FORBIDDEN_KEYS + C# ClothQaGpuPipeline.ValidateRedlines + ClothQaHkxWriter.ForbiddenKeys verified"


def test_fast_scorer_and_samplers() -> str:
    import cloth_scorer as scorer
    import cloth_opt_samplers as samplers

    # 1) cloth_scorer: continuous >=4f clipping streak penalized significantly harder than isolated single frames
    prof = scorer.load_profile("regular_skirt")
    base_ov = {
        "total_frames": 600,
        "nan_or_explode_frames": 0,
        "body_coarse_vis_sum": 4800.0,
        "body_coarse_vis_peak": 120.0,
        "body_streak_ge4_frames": 10,
        "cloth_coarse_vis_sum": 600.0,
        "cloth_hit_frames": 20,
        "lag_swing_mean_mm": 95.0,
        "lr_lock_ratio": 0.02,
        "has_idle_clip": True,
        "idle_jitter_mean_mm": 0.15,
        "jitter_spike_p95_mm": 3.5,
        "turn_cross_midline_ratio": 0.01,
        "turn_recovery_err_mm": 8.0,
        "visual_stretch_p95_ratio": 1.04,
        "fold_crease_ratio": 0.005,
        "hem_lift_p95_mm": 110.0,
        "ground_pen_excess_max_mm": 5.0,
        "rest_bulge_mean_mm": 0.5,
        "rest_bulge_p95_mm": 1.5,
        "rel_vel_mean_mps": 0.95,
        "pop_frame_ratio": 0.02,
        "pop_max_mm": 90.0,
        "ring_stretch_p99": 1.20,
        "ring_stretch_max": 1.60,
        "ring_tear_ratio": 0.0,
        "dyn_area_p95_ratio": 1.15,
        "dyn_area_max_ratio": 1.28,
        "dyn_zone_max_p95_ratio": 1.22,
        "limb_exposure_enabled": False,
        "self_hit_frames": 0,
        "self_hit_ratio": 0.0,
        "self_hit_area_cm2": 0.0,
    }
    cand_base = {"id": "synth", "ok": True, "exploded": False, "overall": base_ov}
    g_streak = {
        "ok": True,
        "mean_vis_score": 25.0,
        "cvar05_vis_score": 90.0,
        "peak_vis_score": 150.0,
        "streak_event_score": 20.0,
    }
    g_isolated = {
        "ok": True,
        "mean_vis_score": 25.0,
        "cvar05_vis_score": 90.0,
        "peak_vis_score": 150.0,
        "streak_event_score": 0.0,
    }
    sc_gpu_streak = scorer.score_candidate(cand_base, prof, gpu_visibility=g_streak)
    sc_gpu_iso = scorer.score_candidate(cand_base, prof, gpu_visibility=g_isolated)
    gpu_delta = sc_gpu_iso["total_score"] - sc_gpu_streak["total_score"]
    assert gpu_delta >= 2.0, f"GPU streak penalty too weak: iso={sc_gpu_iso['total_score']} vs streak={sc_gpu_streak['total_score']}"
    assert sc_gpu_streak["breakdown"]["gpu_streak_event_score"] < sc_gpu_iso["breakdown"]["gpu_streak_event_score"] - 40.0

    cand_cpu_streak = {"id": "cpu_stk", "ok": True, "exploded": False, "overall": {**base_ov, "body_streak_ge4_frames": 150}}
    cand_cpu_iso = {"id": "cpu_iso", "ok": True, "exploded": False, "overall": {**base_ov, "body_streak_ge4_frames": 0}}
    sc_cpu_stk = scorer.score_candidate(cand_cpu_streak, prof)
    sc_cpu_iso = scorer.score_candidate(cand_cpu_iso, prof)
    cpu_delta = sc_cpu_iso["total_score"] - sc_cpu_stk["total_score"]
    assert cpu_delta >= 1.5, f"CPU streak penalty too weak: iso={sc_cpu_iso['total_score']} vs streak={sc_cpu_stk['total_score']}"

    # 2) Morris multi-channel screening: preserves inverted-U + coupled/canceling dims & freezes dead dims
    keys = ["inv_u", "coupled_a", "coupled_b", "mono_eff", "dead_0", "dead_1", "dead_2", "dead_3"]
    center = np.full(len(keys), 0.5, dtype=np.float64)
    pts, steps = samplers.build_morris_trajectories(len(keys), center, n_trajectories=4, delta=0.25, seed=2026)
    synth_scores = []
    for u in pts:
        inv_u = 100.0 - 360.0 * ((u[0] - 0.5) ** 2)
        # Channel cancellation on u[1] + strong oblique coupling u[1]*u[2]
        ac = 50.0 + 35.0 * (u[1] - 0.5) + 30.0 * math.sin(math.pi * (u[1] - u[2]))
        lv = 50.0 - 35.0 * (u[1] - 0.5) + 28.0 * u[3]
        ss = 60.0 + 25.0 * ((u[1] - 0.5) * (u[2] - 0.5) * 4.0)
        tot = 0.4 * inv_u + 0.3 * ac + 0.3 * lv
        synth_scores.append({
            "total_score": tot,
            "raw_total_score": tot,
            "disqualified": False,
            "dimensions": {"anti_clip": ac, "liveliness": lv, "stability": ss, "silhouette": ss},
            "pareto_objectives": {"stability_shape": ss},
        })
    mres = samplers.analyze_morris_multichannel(
        keys, steps, synth_scores, min_active=4, max_active=6, rel_thresh=0.05, abs_thresh=1.0
    )
    assert set(mres["active_keys"]) == {"inv_u", "coupled_a", "coupled_b", "mono_eff"}, f"Morris active mismatch: {mres['active_keys']}"
    assert set(mres["frozen_keys"]) == {"dead_0", "dead_1", "dead_2", "dead_3"}, f"Morris frozen mismatch: {mres['frozen_keys']}"

    # 3) Tri-Style Full CMA-ES batch generation, bounds, diversity & oblique-valley improvement
    dim = 12
    c0 = np.full(dim, 0.5, dtype=np.float64)
    orch = samplers.TriStyleCmaEsOrchestrator(
        dim=dim,
        centers_by_style={"balanced": c0, "safe_anti_clip": c0, "lively_flowing": c0},
        batch_size=48,
        sigma=0.22,
        seed=42,
    )
    target = np.linspace(0.20, 0.80, dim)
    gen0_best = -1e9
    for g in range(5):
        batch = orch.ask_batch(48)
        assert len(batch) == 48, f"Expected 48 samples, got {len(batch)}"
        styles_seen = {st for st, _, _ in batch}
        assert styles_seen == set(orch.STYLES), f"Missing styles in Tri-CMA batch: {styles_seen}"
        mat = np.array([u for _, u, _ in batch], dtype=np.float64)
        assert np.all(np.isfinite(mat)), "Tri-CMA produced NaN/Inf"
        assert float(mat.min()) >= -1e-12 and float(mat.max()) <= 1.0 + 1e-12, "Tri-CMA out of [0, 1]"
        # Ensure non-degenerate spread inside batch
        assert float(mat.std(axis=0).mean()) > 0.01, "Tri-CMA collapsed prematurely"

        sc_batch = []
        for _, u, _ in batch:
            d = u - target
            # Rotated oblique penalty
            oblique = float(np.sum(d * d) + 2.5 * ((d[0] + d[1]) ** 2) + 2.5 * ((d[2] - d[3]) ** 2))
            tot = 100.0 - 20.0 * oblique
            sc_batch.append({
                "total_score": tot,
                "raw_total_score": tot,
                "disqualified": False,
                "dimensions": {
                    "anti_clip": 100.0 - 22.0 * float(np.sum(d[:6] ** 2)),
                    "liveliness": 100.0 - 22.0 * float(np.sum(d[6:] ** 2)),
                    "stability": tot,
                    "silhouette": tot,
                },
                "pareto_objectives": {"stability_shape": tot},
            })
        if g == 0:
            gen0_best = max(x["total_score"] for x in sc_batch)
        orch.tell_batch(batch, sc_batch)
    assert orch.engines["balanced"].best_fit >= gen0_best, "Tri-CMA failed to retain/improve best fitness"

    return (
        f"scorer(gpu_streak_d={gpu_delta:+.2f}, cpu_streak_d={cpu_delta:+.2f}) | "
        f"morris(4/4 active, 4/4 frozen) | tri_cma(48x5 valid, best={orch.engines['balanced'].best_fit:.2f})"
    )


def test_fast_package_and_privacy() -> str:
    manifest_txt = MANIFEST_PATH.read_text(encoding="utf-8")
    m_ver = re.search(r'(?m)^version\s*=\s*"([^"]+)"', manifest_txt)
    assert m_ver and m_ver.group(1) == EXPECTED_VERSION, f"Manifest version mismatch: {m_ver.group(1) if m_ver else None}"
    assert ZIP_PATH.is_file(), f"Release zip missing: {ZIP_PATH}"

    game_exts = {".dcx", ".hkx", ".flver", ".tpf", ".bdt", ".bhd"}
    text_exts = {".py", ".toml", ".json", ".ps1", ".md"}
    privacy_re = re.compile(
        r"(?i)([a-z]:\\users\\|Desktop[\\/]AI|人物替换Mod|角色工程|DSAnimStudio|SoulsAssetPipeline|"
        r"防火女|深渊监视者|亚尔特留斯|firekeeper|abyss\s*watcher|artorias|A3_base|H4_sweet|m26_hugB|opt_proxy|v28_v\d+|exp_v28|"
        r"smooth_leg|recluse_preview|build_v27|build_v19|bd_m_5060|bd_m_5020|\bc1400\b|\bc3040\b|\bc7720\b|\bFK_[a-z0-9_]+|\bBD_cape\b)"
    )

    core_py = [
        "load_qa_blender.py",
        "qa_ui_panels.py",
        "qa_viewport_overlay.py",
        "qa_multi_compare.py",
        "gpu_visibility_scan.py",
        "run_contact_radar.py",
        "cloth_scorer.py",
        "cloth_opt_engine.py",
        "cloth_opt_workflows.py",
        "cloth_opt_samplers.py",
        "cloth_opt_gpu_worker.py",
    ]
    bin_files = ["bin/ClothQaRunner.exe", "bin/ClothQaRunner.dll", "bin/ClothQaRunner.runtimeconfig.json"]

    checked_hashes = 0
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        names = zf.namelist()
        assert len(names) >= 20, f"Unexpectedly few files in zip: {len(names)}"
        for name in names:
            if name.endswith("/"):
                continue
            ext = Path(name).suffix.lower()
            assert ext not in game_exts, f"Copyrighted game asset found in zip: {name}"
            if ext == ".dll":
                assert name == "bin/ClothQaRunner.dll", f"Third-party DLL found in zip: {name}"
            if ext in text_exts:
                txt = zf.read(name).decode("utf-8", errors="replace")
                hit = privacy_re.search(txt)
                assert hit is None, f"Privacy/private-project leak ('{hit.group(0)}') in zip entry: {name}"

        # SHA256 exact equality against source tree
        src_map: Dict[str, Path] = {
            "blender_manifest.toml": MANIFEST_PATH,
            "__init__.py": TOOL_DIR / "blender_extension" / "__init__.py",
            "anim_dict.json": TOOL_DIR / "anim_dict.json",
        }
        for pf in core_py:
            src_map[pf] = TOOL_DIR / pf
        for bf in bin_files:
            src_map[bf] = TOOL_DIR / bf

        for entry_name, src_path in src_map.items():
            assert entry_name in names, f"Missing expected entry in zip: {entry_name}"
            assert src_path.is_file(), f"Missing source file: {src_path}"
            z_sha = _sha256_bytes(zf.read(entry_name))
            s_sha = _sha256_file(src_path)
            assert z_sha == s_sha, f"SHA256 mismatch for {entry_name}: zip={z_sha[:16]} vs src={s_sha[:16]}"
            checked_hashes += 1

    zip_sha16 = _sha256_file(ZIP_PATH)[:16]
    return f"manifest={EXPECTED_VERSION} | zip({len(names)} files, sha16={zip_sha16}) 0 leaks & {checked_hashes}/{checked_hashes} SHA256 matched"


def test_fast_ui_panels_integrity() -> str:
    """Static regression lock for qa_ui_panels.py hierarchy, host symbols & dual-mode reload."""
    ui_path = TOOL_DIR / "qa_ui_panels.py"
    host_path = TOOL_DIR / "load_qa_blender.py"
    ui_src = ui_path.read_text(encoding="utf-8")
    host_src = host_path.read_text(encoding="utf-8")

    ui_tree = ast.parse(ui_src, filename=str(ui_path))
    host_tree = ast.parse(host_src, filename=str(host_path))

    # 1) Verify panel bl_idname & closed bl_parent_id graph
    panel_ids: Set[str] = set()
    parent_refs: List[Tuple[str, str]] = []
    for node in ui_tree.body:
        if isinstance(node, ast.ClassDef):
            bl_id = ""
            bl_parent = ""
            for stmt in node.body:
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    if stmt.targets[0].id == "bl_idname" and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                        bl_id = stmt.value.value
                    elif stmt.targets[0].id == "bl_parent_id" and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                        bl_parent = stmt.value.value
            if bl_id:
                panel_ids.add(bl_id)
                if bl_parent:
                    parent_refs.append((bl_id, bl_parent))
    assert len(panel_ids) == 9, f"Expected 9 UI panels (4 main + 5 sub), found {len(panel_ids)}: {sorted(panel_ids)}"
    for child, parent in parent_refs:
        assert parent in panel_ids, f"Broken bl_parent_id on {child}: parent '{parent}' not in qa_ui_panels.py"

    # 2) Verify all h.<attr> symbols exist in load_qa_blender.py
    host_defs: Set[str] = set()
    for node in host_tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            host_defs.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    host_defs.add(t.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            host_defs.add(node.target.id)
    used_attrs = sorted(set(re.findall(r"\bh\.([A-Za-z_][A-Za-z0-9_]*)", ui_src)))
    missing = [a for a in used_attrs if a not in host_defs]
    assert not missing, f"qa_ui_panels.py references missing host symbols: {missing}"

    # 3) Verify dual-mode __main__ proxy, reload & unregister unbind in host
    for marker in ("_DictHostProxy", "importlib.reload(_ui_panels_mod)", "_ui_panels_mod.bind_host(None)"):
        assert marker in host_src, f"Missing lifecycle safeguard in load_qa_blender.py: {marker}"

    # 4) Verify _SCENE_ALL_PROP_KEYS / _WM_ALL_PROP_KEYS match register_qa_ui() props / wm_props 1:1
    def _extract_str_tuple(expr: ast.AST, env: Dict[str, Tuple[str, ...]]) -> Tuple[str, ...]:
        if isinstance(expr, (ast.Tuple, ast.List)):
            out: List[str] = []
            for elt in expr.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    out.append(elt.value)
            return tuple(out)
        if isinstance(expr, ast.Name) and expr.id in env:
            return env[expr.id]
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
            return _extract_str_tuple(expr.left, env) + _extract_str_tuple(expr.right, env)
        return ()

    tuple_env: Dict[str, Tuple[str, ...]] = {}
    for node in host_tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            if node.target.id in ("_WM_TUNE_KEYS", "_WM_ALL_PROP_KEYS", "_SCENE_ALL_PROP_KEYS"):
                tuple_env[node.target.id] = _extract_str_tuple(node.value, tuple_env)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("_WM_TUNE_KEYS", "_WM_ALL_PROP_KEYS", "_SCENE_ALL_PROP_KEYS"):
                tuple_env[node.targets[0].id] = _extract_str_tuple(node.value, tuple_env)

    reg_scene_keys: Set[str] = set()
    reg_wm_keys: Set[str] = set()
    for node in host_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "register_qa_ui":
            for stmt in node.body:
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    if stmt.targets[0].id == "props" and isinstance(stmt.value, ast.Dict):
                        reg_scene_keys = {k.value for k in stmt.value.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}
                    elif stmt.targets[0].id == "wm_props" and isinstance(stmt.value, ast.Dict):
                        reg_wm_keys = {k.value for k in stmt.value.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}

    scene_all_set = set(tuple_env.get("_SCENE_ALL_PROP_KEYS", ()))
    wm_all_set = set(tuple_env.get("_WM_ALL_PROP_KEYS", ()))
    assert scene_all_set and scene_all_set == reg_scene_keys, (
        f"_SCENE_ALL_PROP_KEYS mismatch vs register_qa_ui props: "
        f"missing={sorted(reg_scene_keys - scene_all_set)}, extra={sorted(scene_all_set - reg_scene_keys)}"
    )
    assert wm_all_set and wm_all_set == reg_wm_keys, (
        f"_WM_ALL_PROP_KEYS mismatch vs register_qa_ui wm_props: "
        f"missing={sorted(reg_wm_keys - wm_all_set)}, extra={sorted(wm_all_set - reg_wm_keys)}"
    )

    # 5) Verify _build_ab_run_plan does not silently fall through empty/unknown preset into LR_ON_OFF
    ab_fn_src = ""
    for node in host_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_build_ab_run_plan":
            ab_fn_src = ast.get_source_segment(host_src, node) or ""
            break
    assert 'elif preset == "LR_ON_OFF":' in ab_fn_src, "_build_ab_run_plan must guard LR_ON_OFF with explicit elif"
    assert "当前 A/B 对比方案无效" in ab_fn_src, "_build_ab_run_plan must reject unknown/empty preset in else branch"

    return (
        f"panels={len(panel_ids)} (parents={len(parent_refs)} closed) | "
        f"host_attrs={len(used_attrs)}/{len(used_attrs)} | "
        f"props(scene={len(scene_all_set)}, wm={len(wm_all_set)}) 1:1 | reload+ab_guard ok"
    )


def test_fast_lo_and_radius_cliff_audit() -> str:
    """Verify v3.8.1 LO _l suffix audit & Check-5b collider radius cliff wiring (and live --audit-structure if sample exists)."""
    import shutil

    audit_cs = (TOOL_DIR / "runner_proj" / "ClothQaStructureAudit.cs").read_text(encoding="utf-8")
    prog_cs = (TOOL_DIR / "runner_proj" / "Program.cs").read_text(encoding="utf-8")
    for tok in (
        "AuditLoTextureSuffix",
        "LoTextureAuditResult",
        "ColliderRadiusCliffItem",
        "MaxColliderRadiusCliffMm",
        "lo_texture_audit",
        "loTpfAllNames.Contains(bn[..^2])",
        "IsDistalTerminalBone",
    ):
        assert tok in audit_cs, f"ClothQaStructureAudit.cs missing {tok}"
    assert "AuditLoTextureSuffix(outPartsPath" in prog_cs, "Program.cs missing post --sync-lo AuditLoTextureSuffix hook"
    assert "UnsafeRelaxedJsonEscaping" in prog_cs, "Program.cs missing UnsafeRelaxedJsonEscaping on writeback_report.json"

    sb = detect_smithbox_dir()
    pp, _ = detect_sample_parts("", "", sb)
    if RUNNER_EXE.is_file() and sb is not None and pp is not None:
        cmd = [str(RUNNER_EXE), "--audit-structure", "--parts", str(pp), "--smithbox", str(sb)]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        assert r.returncode == 0, f"--audit-structure failed on sample: {(r.stderr or r.stdout)[-400:]}"
        raw = (r.stdout or "").strip()
        data = json.loads(raw[raw.find("{"):])
        lo = data.get("lo_texture_audit")
        assert isinstance(lo, dict) and "Status" in lo and "LoTpfTextureCount" in lo, f"Invalid lo_texture_audit: {lo}"
        doms = data.get("domains") or []
        assert len(doms) >= 1 and "MaxColliderRadiusCliffMm" in doms[0], "Domain audit missing MaxColliderRadiusCliffMm"

        # Verify Check-5b never emits cross-bone false positives on knee-bridged skirt domains (L_Calf<->L_Toe0 or L_Thigh<->L_Calf)
        checked_skirt = False
        for dom in doms:
            cliffs = dom.get("ColliderRadiusCliffs") or []
            bone_pairs = {(str(c.get("ParentBone", "")), str(c.get("ChildBone", ""))) for c in cliffs}
            # No limb chain should ever skip Foot to compare Calf directly with Toe0
            for bad_pair in (("L_Calf", "L_Toe0"), ("R_Calf", "R_Toe0")):
                assert bad_pair not in bone_pairs, f"Check-5b cross-bone false positive {bad_pair} in {dom.get('ClothName')}: {cliffs}"
            cname_low = str(dom.get("ClothName", "")).lower()
            if "skirt" in cname_low or "dress" in cname_low or "robe" in cname_low:
                checked_skirt = True
                for bad_pair in (("L_Thigh", "L_Calf"), ("R_Thigh", "R_Calf"), ("L_Calf", "L_Toe0"), ("R_Calf", "R_Toe0")):
                    assert bad_pair not in bone_pairs, f"Check-5b false positive {bad_pair} on {dom.get('ClothName')}: {cliffs}"

        # Verify direct LO-only audit & corrupted-LO non-blocking WARN fallback
        lo_cand = pp.with_name(pp.name[:-len(".partsbnd.dcx")] + "_l.partsbnd.dcx") if pp.name.lower().endswith(".partsbnd.dcx") else None
        if lo_cand is None or not lo_cand.is_file():
            # Fallback: look for a sibling *_l.partsbnd.dcx under parent work dir if primary sample lacked companion LO
            for cand_lo in pp.parent.parent.rglob("*_l.partsbnd.dcx"):
                lo_cand = cand_lo
                break
        lo_direct_tag = "skip"
        if lo_cand is not None and lo_cand.is_file():
            r_lo = subprocess.run(
                [str(RUNNER_EXE), "--audit-structure", "--parts", str(lo_cand), "--smithbox", str(sb)],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            assert r_lo.returncode == 0, f"Direct LO --audit-structure failed: {(r_lo.stderr or r_lo.stdout)[-300:]}"
            raw_lo = (r_lo.stdout or "").strip()
            lo_d = json.loads(raw_lo[raw_lo.find("{"):]).get("lo_texture_audit") or {}
            assert lo_d.get("Status") in ("PASS", "WARN", "CRITICAL"), f"Unexpected direct LO status: {lo_d}"
            lo_direct_tag = str(lo_d.get("Status"))

        with tempfile.TemporaryDirectory(prefix="cloth_qa_lo_corrupt_") as td:
            tmp_hi = Path(td) / "sample_test.partsbnd.dcx"
            tmp_lo = Path(td) / "sample_test_l.partsbnd.dcx"
            shutil.copy2(pp, tmp_hi)
            tmp_lo.write_bytes(b"NOT_A_VALID_BND4_ARCHIVE_BYTES")
            r_cor = subprocess.run(
                [str(RUNNER_EXE), "--audit-structure", "--parts", str(tmp_hi), "--smithbox", str(sb)],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            assert r_cor.returncode == 0, f"Corrupted LO crashed --audit-structure: {(r_cor.stderr or r_cor.stdout)[-300:]}"
            raw_cor = (r_cor.stdout or "").strip()
            lo_cor = json.loads(raw_cor[raw_cor.find("{"):]).get("lo_texture_audit") or {}
            assert lo_cor.get("Status") == "WARN", f"Corrupted LO expected WARN fallback, got: {lo_cor}"

        return (
            f"live sample({pp.name}): LO={lo['Status']}({lo.get('LoTpfWithLSuffixCount', 0)}/{lo.get('LoTpfTextureCount', 0)}) "
            f"direct_lo={lo_direct_tag} corrupt_lo=WARN | domains={len(doms)} skirt_guard={checked_skirt} "
            f"maxCliff={max(float(d.get('MaxColliderRadiusCliffMm', 0.0)) for d in doms):.1f}mm"
        )
    return "static hooks verified (no local sample for live --audit-structure)"


def test_fast_crease_peak_anti_dilution() -> str:
    """Verify v3.8.1 long-suite localized sharp crease anti-dilution in cloth_scorer & Top-5 diagnosis cards."""
    import cloth_scorer as scorer
    import cloth_opt_workflows as wf

    prof = scorer.load_profile("regular_skirt")
    base_ov = {
        "total_frames": 1500,
        "nan_or_explode_frames": 0,
        "body_coarse_vis_sum": 1200.0,
        "body_coarse_vis_peak": 50.0,
        "body_streak_ge4_frames": 0,
        "cloth_coarse_vis_sum": 200.0,
        "cloth_hit_frames": 5,
        "lag_swing_mean_mm": 135.0,
        "lr_lock_ratio": 0.05,
        "has_idle_clip": True,
        "idle_jitter_mean_mm": 0.08,
        "jitter_spike_p95_mm": 6.0,
        "turn_cross_midline_ratio": 0.0,
        "turn_recovery_err_mm": 12.0,
        "visual_stretch_p95_ratio": 1.08,
        "fold_crease_ratio": 0.004,
        "hem_lift_p95_mm": 160.0,
        "ground_pen_excess_max_mm": 5.0,
        "hem_invert_ratio": 0.004,
        "hem_invert_max_mm": 160.0,
        "sim_crease_ratio": 0.003,
        "disp_crease_ratio": 0.002,
        "sim_min_zone_area_p05": 0.86,
        "disp_min_zone_area_p05": 0.86,
        "sim_local_bunch_frame_ratio": 0.0,
        "dyn_area_p95_ratio": 1.10,
        "dyn_area_max_ratio": 1.25,
        "dyn_zone_max_p95_ratio": 1.15,
        "ring_stretch_p99": 1.25,
        "ring_stretch_max": 1.50,
        "ring_tear_ratio": 0.0,
        "pop_frame_ratio": 0.01,
        "pop_max_mm": 60.0,
        "rel_vel_mean_mps": 1.2,
        "limb_exposure_enabled": False,
        "self_hit_frames": 0,
        "self_hit_ratio": 0.0,
        "self_hit_area_cm2": 0.0,
    }
    calm_clips = [
        {"name": "a000_000000", "frames": 60, "is_idle": True, "disp_crease_peak_edges": 0, "sim_crease_peak_edges": 0, "hem_invert_max_mm": 0.0}
    ] + [
        {"name": f"calm_{i}", "frames": 150, "is_idle": False, "disp_crease_peak_edges": 4, "sim_crease_peak_edges": 1, "hem_invert_max_mm": 8.0}
        for i in range(9)
    ]
    clean_cand = {"id": "clean", "ok": True, "exploded": False, "overall": base_ov, "per_clip": calm_clips}
    spike_clips = calm_clips[:-1] + [
        {"name": "a000_027171", "frames": 90, "is_idle": False, "disp_crease_peak_edges": 185, "sim_crease_peak_edges": 52, "hem_invert_max_mm": 160.0}
    ]
    spike_cand = {"id": "spike", "ok": True, "exploded": False, "overall": base_ov, "per_clip": spike_clips}

    sc_clean = scorer.score_candidate(clean_cand, prof)
    sc_spike = scorer.score_candidate(spike_cand, prof)
    diag = sc_spike["breakdown"].get("crease_peak_diagnostics")
    assert isinstance(diag, dict) and diag.get("diluted_guarded") is True, f"Expected diluted_guarded=True, got {diag}"
    assert diag["worst_clips"][0]["clip"] == "a000_027171", f"Unexpected worst crease clip: {diag}"
    dih_drop = float(sc_clean["breakdown"]["crease_dihedral_score"]) - float(sc_spike["breakdown"]["crease_dihedral_score"])
    assert dih_drop >= 15.0, f"Crease anti-dilution drop too weak: clean={sc_clean['breakdown']['crease_dihedral_score']} vs spike={sc_spike['breakdown']['crease_dihedral_score']}"

    cards = wf.build_top5_diagnosis_cards(
        cand_record={"full_telemetry": spike_cand, "full_score": sc_spike},
        authored_meta={"colliders": []},
        semantic_bucket_fn=lambda n, b, c: (0, "leg", "腿部"),
        cloth_name="Skirt",
    )
    crease_cards = [c for c in cards if c.get("cause") == "尖峰折痕" and c.get("clip") == "a000_027171"]
    assert len(crease_cards) == 1, f"Expected 1 sharp-crease diagnosis card for a000_027171, got {cards}"
    assert crease_cards[0].get("frame_end") is not None, f"Missing frame_end on sharp-crease card: {crease_cards[0]}"

    # P1-2(a): Mesh density scaling — same 45 sharp edges hurt a low-density belt far more than a high-density skirt
    mid_clips = calm_clips[:-3] + [
        {"name": f"mid_{i}", "frames": 90, "is_idle": False, "disp_crease_peak_edges": 45, "sim_crease_peak_edges": 14, "hem_invert_max_mm": 15.0}
        for i in range(3)
    ]
    mid_cand = {"id": "mid_mesh", "ok": True, "exploded": False, "overall": base_ov, "per_clip": mid_clips}
    sc_dense = scorer.score_candidate(mid_cand, prof, static_measure={"num_disp_verts": 4500, "num_particles": 1200})
    sc_light = scorer.score_candidate(mid_cand, prof, static_measure={"num_disp_verts": 300, "num_particles": 80})
    sc_nometa = scorer.score_candidate(mid_cand, prof)
    d_dense = sc_dense["breakdown"]["crease_peak_diagnostics"]
    d_light = sc_light["breakdown"]["crease_peak_diagnostics"]
    d_nometa = sc_nometa["breakdown"]["crease_peak_diagnostics"]
    assert d_nometa["mesh_disp_scale"] == 1.0 and d_nometa["mesh_sim_scale"] == 1.0, f"Expected fallback scale 1.0: {d_nometa}"
    assert float(d_dense["crease_peak_score"]) > float(d_light["crease_peak_score"]) + 15.0, (
        f"Expected dense skirt score > low-density belt score for identical 45 edges: dense={d_dense}, light={d_light}"
    )

    # P1-2(b): Zero discontinuity cliff at auth_hot=200 relative degradation threshold (thr = 200*0.18 = 36)
    auth200 = {
        "id": "authored", "ok": True, "exploded": False, "overall": base_ov,
        "per_clip": [
            {"name": f"c_{i}", "frames": 90, "is_idle": False, "disp_crease_peak_edges": 200, "sim_crease_peak_edges": 40, "hem_invert_max_mm": 20.0}
            for i in range(3)
        ],
    }
    below_thr = {
        "id": "cand_below", "ok": True, "exploded": False, "overall": base_ov,
        "per_clip": [
            {"name": f"c_{i}", "frames": 90, "is_idle": False, "disp_crease_peak_edges": 235, "sim_crease_peak_edges": 40, "hem_invert_max_mm": 20.0}
            for i in range(3)
        ],
    }
    above_thr = {
        "id": "cand_above", "ok": True, "exploded": False, "overall": base_ov,
        "per_clip": [
            {"name": f"c_{i}", "frames": 90, "is_idle": False, "disp_crease_peak_edges": 237, "sim_crease_peak_edges": 40, "hem_invert_max_mm": 20.0}
            for i in range(3)
        ],
    }
    s_below = float(scorer.score_candidate(below_thr, prof, authored_overall=auth200)["breakdown"]["crease_peak_diagnostics"]["crease_peak_score"])
    s_above = float(scorer.score_candidate(above_thr, prof, authored_overall=auth200)["breakdown"]["crease_peak_diagnostics"]["crease_peak_score"])
    cliff_jump = abs(s_below - s_above)
    assert cliff_jump < 1.5, f"Discontinuity cliff detected near auth_hot=200 threshold: below={s_below} vs above={s_above} (jump={cliff_jump})"

    # P1-3: 5 huge crease spikes must NOT crowd out clipping / limb-exposure cards in Top-5
    crowded_clips = [
        {"name": f"crease_{i}", "frames": 90, "is_idle": False, "disp_crease_peak_edges": 260, "sim_crease_peak_edges": 85, "hem_invert_max_mm": 180.0}
        for i in range(5)
    ] + [
        {"name": "limb_clip_1", "frames": 90, "is_idle": False, "limb_exposure_ratio": 0.12, "limb_exposure_max_mm": 160.0, "limb_peak_frame": 25},
        {"name": "limb_clip_2", "frames": 90, "is_idle": False, "limb_exposure_ratio": 0.10, "limb_exposure_max_mm": 140.0, "limb_peak_frame": 30},
    ]
    fake_gpu_vis = {
        "ok": True,
        "top5_events": [
            {"track": 0, "clip_name": "clip_body_1", "peak_frame": 42, "peak_score": 50.0, "peak_px": 180, "duration_frames": 8, "pair_name": "Skirt vs Body", "worst_cam_label": "Front"},
            {"track": 0, "clip_name": "clip_body_2", "peak_frame": 110, "peak_score": 45.0, "peak_px": 150, "duration_frames": 6, "pair_name": "Skirt vs Body", "worst_cam_label": "Back"},
        ],
    }
    crowded_cards = wf.build_top5_diagnosis_cards(
        cand_record={
            "full_telemetry": {"overall": base_ov, "per_clip": crowded_clips},
            "full_score": {"breakdown": {"limb_exposure_active": True}},
            "gpu_visibility": fake_gpu_vis,
        },
        authored_meta={"colliders": [], "numDispVerts": 1500, "numParticles": 400},
        semantic_bucket_fn=lambda n, b, c: (0, "leg", "腿部"),
        cloth_name="Skirt",
    )
    assert len(crowded_cards) == 5, f"Expected 5 cards, got {len(crowded_cards)}"
    causes = [c["cause"] for c in crowded_cards]
    assert causes.count("尖峰折痕") <= 2, f"Crease cards monopolized Top-5: {causes}"
    assert "穿身" in causes and "肢体外露" in causes, f"Clipping/limb cards crowded out by crease spikes: {causes}"
    assert all(c["severity"] <= 75.0 for c in crowded_cards if c["cause"] == "尖峰折痕"), f"Crease severity exceeded cap 75: {crowded_cards}"

    return (
        f"diluted_guarded=True | dih_drop={dih_drop:.1f} | scale(dense={d_dense['crease_peak_score']} vs light={d_light['crease_peak_score']}) | "
        f"thr_jump={cliff_jump:.2f} | top5_anti_monopoly={causes}"
    )


def test_fast_overlay_and_multi_compare() -> str:
    """Verify process-level singleton draw_handler across File->Open/reload & real qa_multi_compare execution + host AST checks."""
    import builtins
    import importlib
    import types
    import qa_viewport_overlay as overlay
    import qa_multi_compare as mcmp

    # 1) Build lightweight mock bpy with driver_namespace & SpaceView3D registry
    live_handles: List[Tuple[int, str, str]] = []
    seq = [0]

    class _FakeSpaceView3D:
        @staticmethod
        def draw_handler_add(cb, args, region, stage):
            seq[0] += 1
            tok = (seq[0], region, stage)
            live_handles.append(tok)
            return tok

        @staticmethod
        def draw_handler_remove(handle, region):
            assert handle in live_handles, f"Attempted to remove unknown handle: {handle}"
            live_handles.remove(handle)

    fake_bpy = types.SimpleNamespace(
        app=types.SimpleNamespace(driver_namespace={}),
        types=types.SimpleNamespace(SpaceView3D=_FakeSpaceView3D),
    )

    try:
        # Simulate 2 installs, then File -> Open (driver_namespace.clear()), then importlib.reload + install
        for _ in range(2):
            overlay.install_handlers(lambda: None, lambda: None, bpy_mod=fake_bpy)
        fake_bpy.app.driver_namespace.clear()
        overlay = importlib.reload(overlay)
        overlay.install_handlers(lambda: None, lambda: None, bpy_mod=fake_bpy)

        counts = overlay.get_active_handler_counts(bpy_mod=fake_bpy)
        assert counts["POST_VIEW"] == 1 and counts["POST_PIXEL"] == 1 and len(live_handles) == 2, (
            f"Singleton draw_handler violated after File->Open + reload: counts={counts}, live={live_handles}"
        )
        removed = overlay.remove_all_handlers(bpy_mod=fake_bpy)
        assert removed == 2 and len(live_handles) == 0, f"Cleanup left dangling handlers: removed={removed}, live={live_handles}"
    finally:
        if hasattr(sys, overlay._REGISTRY_KEY):
            delattr(sys, overlay._REGISTRY_KEY)

    # 2) Real execution test of attach_multi_compare_dirs() & refresh_multi_slots() with lightweight mock bpy
    class _FakeColMap(dict):
        def __iter__(self):
            return iter(self.values())

        def link(self, item):
            self[item.name] = item

        def unlink(self, item):
            self.pop(item.name, None)

        def remove(self, item, do_unlink=True):
            self.pop(item.name, None)

    class _FakeCollection:
        def __init__(self, name: str):
            self.name = name
            self.children = _FakeColMap()
            self.objects = _FakeColMap()

    class _FakeVec:
        def __init__(self, x: float = 0.0):
            self.x = x

    class _FakeAttrData:
        def __init__(self, n: int):
            self.n = n
            self.writes = 0
            self.last_data = None

        def __len__(self) -> int:
            return self.n

        def foreach_set(self, prop: str, vals):
            self.writes += 1
            self.last_data = np.array(vals, copy=True)

    class _FakeMesh:
        def __init__(self, name: str, nv: int):
            self.name = name
            self.users = 1
            self.vertices = [None] * nv
            self._pos_data = _FakeAttrData(nv)
            self.attributes = {"position": types.SimpleNamespace(data=self._pos_data)}
            self.update_calls = 0

        def update(self):
            self.update_calls += 1

        def clear_geometry(self):
            self.clear_calls = getattr(self, "clear_calls", 0) + 1

        def from_pydata(self, verts, edges, faces):
            self.from_pydata_calls = getattr(self, "from_pydata_calls", 0) + 1

    class _FakeObj:
        def __init__(self, name: str, mesh: _FakeMesh):
            self.name = name
            self.type = "MESH"
            self.data = mesh
            self.location = _FakeVec(0.0)
            self.hide_viewport = False
            self.hide_render = False
            self.display_type = "TEXTURED"
            self.color = (1.0, 1.0, 1.0, 1.0)
            self.show_in_front = False

    fake_objs = _FakeColMap()
    fake_cols = _FakeColMap()
    fake_meshes = _FakeColMap()
    fake_meshes.new = lambda nm: fake_meshes.setdefault(nm, _FakeMesh(nm, 0))
    fake_objs.new = lambda nm, me: fake_objs.setdefault(nm, _FakeObj(nm, me))
    mock_bpy = types.SimpleNamespace(
        data=types.SimpleNamespace(objects=fake_objs, collections=fake_cols, meshes=fake_meshes)
    )
    fast_pos_calls = [0]
    gpu_rebuild_calls = [0]
    solid_rgba_resets = [0]
    fake_gpu_cache: Dict[str, Any] = {}

    class _FakeHost:
        _GPU_BATCH_CACHE = fake_gpu_cache

        @staticmethod
        def _clear_ab_collection(scene, recreate=False):
            pass

        @staticmethod
        def _ensure_collection(scene, name, parent=None):
            col = fake_cols.get(name)
            if col is None:
                col = _FakeCollection(name)
                fake_cols[name] = col
                target = parent.children if parent is not None else scene.collection.children
                target[name] = col
            return col

        @staticmethod
        def _flver_to_blender_coords(verts):
            return verts.copy()

        @staticmethod
        def _pick_material(m, mats):
            return "Mat_Default"

        @staticmethod
        def _create_mesh_obj(name, verts0, tris, col, mat_name, init_rgba=None):
            me = _FakeMesh(name, len(verts0))
            fake_meshes[name] = me
            obj = _FakeObj(name, me)
            fake_objs[name] = obj
            col.objects[name] = obj
            return obj

        @staticmethod
        def _set_mesh_positions_fast(me, v_arr):
            fast_pos_calls[0] += 1
            me.attributes["position"].data.foreach_set("vector", v_arr.ravel())
            return True

        @staticmethod
        def _rebuild_gpu_hit_batches(scene, state, fr):
            gpu_rebuild_calls[0] += 1
            fake_gpu_cache[scene.name] = {"fr": fr, "has_mc": bool(state.get("multi_compare"))}
            return {}

        @staticmethod
        def _set_hide_lazy(obj, hide):
            obj.hide_viewport = bool(hide)

        @staticmethod
        def _set_solid_mesh_rgba(obj, rgba):
            solid_rgba_resets[0] += 1

        @staticmethod
        def _ensure_color_attr(me, name):
            if name not in me.attributes:
                me.attributes[name] = types.SimpleNamespace(data=_FakeAttrData(len(me.vertices)))
            return me.attributes[name]

        @staticmethod
        def _project_sim_colors_to_disp(sim_rgba, sim_tris, dispmap, nv):
            return np.zeros((nv, 4), dtype=np.float32)

        @staticmethod
        def _colorize_jitter(j_fr, eps, fmask):
            return np.ones((len(fmask), 4), dtype=np.float32)

        @staticmethod
        def _tag_view3d_redraw():
            pass

    prev_bpy = sys.modules.get("bpy")
    sys.modules["bpy"] = mock_bpy
    try:
        with tempfile.TemporaryDirectory(prefix="cloth_qa_mc_test_") as td:
            d1 = Path(td) / "variant_b"
            d1.mkdir(parents=True, exist_ok=True)
            n_frames, n_verts, n_tris = 4, 3, 1
            verts_bin = np.arange(n_frames * n_verts * 3, dtype="<f4").reshape(n_frames, n_verts, 3)
            tris_bin = np.array([[0, 1, 2]], dtype="<i4")
            verts_bin.tofile(d1 / "m0_verts.f32")
            tris_bin.tofile(d1 / "m0_tris.i32")
            (d1 / "qa_meta.json").write_text(
                json.dumps({
                    "totalFrames": n_frames,
                    "sourceParts": "variant_b/test.partsbnd.dcx",
                    "meshes": [{
                        "meshIndex": 0,
                        "numVerts": n_verts,
                        "numTris": n_tris,
                        "vertsFile": "m0_verts.f32",
                        "trisFile": "m0_tris.i32",
                        "isCloth": True,
                        "clothName": "TestSkirt",
                        "material": "ClothMat",
                    }],
                }),
                encoding="utf-8",
            )
            fake_scene = types.SimpleNamespace(
                name="ClothQA",
                frame_current=0,
                qa_multi_offset=1.35,
                qa_source_parts="base/test.partsbnd.dcx",
                collection=_FakeCollection("SceneRoot"),
            )
            fake_state: Dict[str, Any] = {
                "mats": {},
                "totalFrames": n_frames,
                "source_parts": "base/test.partsbnd.dcx",
                "focus_cloth": "TestSkirt",
                "ab": None,
                "multi_compare": None,
            }
            # Note: _FakeHost intentionally has NO _get_part_rgba -> locks P0-1 fix!
            ok, msg = mcmp.attach_multi_compare_dirs(_FakeHost, fake_scene, fake_state, [d1])
            assert ok, f"attach_multi_compare_dirs failed: {msg}"
            slot0 = fake_state["multi_compare"]["slots"][0]
            obj0 = fake_objs[slot0["meshes"][0]["obj_name"]]
            assert abs(obj0.location.x - 1.35) < 1e-5, f"Wrong slot X offset: {obj0.location.x}"
            assert fast_pos_calls[0] == 1, f"Expected 1 initial fast vertex write, got {fast_pos_calls[0]}"
            assert gpu_rebuild_calls[0] == 1 and fake_gpu_cache.get("ClothQA", {}).get("has_mc") is True, (
                "attach_multi_compare_dirs must immediately rebuild GPU hit batches for current frame (P1-2)"
            )

            # Manual hide must be preserved & same-frame refresh (even when offset slider changes) must skip vertex rewrite!
            obj0.hide_viewport = True
            fake_scene.qa_multi_offset = 1.80
            mcmp.refresh_multi_slots(fake_scene, fake_state, 0, force=True, host=_FakeHost)
            assert abs(obj0.location.x - 1.80) < 1e-5, f"Offset slider update failed: {obj0.location.x}"
            assert fast_pos_calls[0] == 1, f"Same-frame refresh redundantly rewrote vertices: {fast_pos_calls[0]}"
            assert obj0.hide_viewport is True, "refresh_multi_slots overwrote user's manual hide_viewport=True"

            # Changing frame must rewrite vertices via fast path
            mcmp.refresh_multi_slots(fake_scene, fake_state, 2, force=False, host=_FakeHost)
            assert fast_pos_calls[0] == 2, f"Frame-change refresh did not write vertices: {fast_pos_calls[0]}"

            # Overlay runtime tests (P1-3): missing heatmap channel resets stale color + LR needle skips same-frame rebuild
            slot0["telemetry_loaded"] = True
            slot0["sims"] = [{
                "name": "TestSkirt",
                "verts_bl": np.zeros((n_frames, 2, 3), dtype=np.float32),
                "sim_tris": np.array([[0, 1, 0]], dtype=np.int32),
                "fixed_mask": np.array([False, False], dtype=bool),
                "strain": None,
                "flags": np.ones((n_frames, 2), dtype=np.uint8),
                "depth": None,
                "ref": np.zeros((n_frames, 2, 6), dtype=np.float32),
                "lr_limits": np.array([[-0.05, 0.05, 0.1], [-0.05, 0.05, 0.1]], dtype=np.float32),
                "dispmap": {"dummy": True},
                "jitter": np.zeros((n_frames, 2), dtype=np.float32),
                "needle_obj_name": "",
            }]
            fake_scene.qa_multi_sync_overlays = True
            fake_scene.qa_color_mode = "JITTER"
            fake_scene.qa_show_lr_needles = True
            fake_scene.qa_lr_needles_all = False
            mcmp.refresh_multi_slots(fake_scene, fake_state, 2, force=True, host=_FakeHost)
            assert slot0["meshes"][0]["hm_cleared"] is False, "JITTER heatmap should mark hm_cleared=False"
            needle_obj = fake_objs[slot0["sims"][0]["needle_obj_name"]]
            assert getattr(needle_obj.data, "from_pydata_calls", 0) == 1, "Initial LR needle geometry should build once"
            # Switch to STRAIN where strain telemetry is None -> must reset stale JITTER color; same frame LR needle must not rebuild
            fake_scene.qa_color_mode = "STRAIN"
            fake_scene.qa_multi_offset = 2.05
            mcmp.refresh_multi_slots(fake_scene, fake_state, 2, force=True, host=_FakeHost)
            assert slot0["meshes"][0]["hm_cleared"] is True and solid_rgba_resets[0] >= 1, (
                "Missing STRAIN telemetry failed to reset stale JITTER heatmap color (P1-3)"
            )
            assert getattr(needle_obj.data, "from_pydata_calls", 0) == 1, (
                "Same-frame offset drag redundantly rebuilt LR needle geometry (P1-3)"
            )
            assert abs(needle_obj.location.x - 2.05) < 1e-5, "LR needle X offset did not track qa_multi_offset"

            # clear_multi_compare must purge _GPU_BATCH_CACHE for scene to prevent ghost red triangles (P1-2)
            mcmp.clear_multi_compare(_FakeHost, fake_scene, fake_state)
            assert fake_state["multi_compare"] is None and "ClothQA" not in fake_gpu_cache, (
                "clear_multi_compare failed to purge host._GPU_BATCH_CACHE (P1-2)"
            )
    finally:
        if prev_bpy is None:
            sys.modules.pop("bpy", None)
        else:
            sys.modules["bpy"] = prev_bpy

    # 3) AST check: verify VIEW3D_OT_ClothQaRunMultiCompare & ClearMultiCompare reference only defined host symbols
    host_path = TOOL_DIR / "load_qa_blender.py"
    host_src = host_path.read_text(encoding="utf-8")
    host_tree = ast.parse(host_src, filename=str(host_path))
    host_globals: Set[str] = set(dir(builtins)) | {"__name__", "__file__"}

    def _collect_top_defs(stmts: Sequence[ast.stmt]) -> None:
        for node in stmts:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                host_globals.add(node.name)
            elif isinstance(node, ast.Import):
                for al in node.names:
                    host_globals.add(al.asname or al.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for al in node.names:
                    host_globals.add(al.asname or al.name)
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        host_globals.add(t.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                host_globals.add(node.target.id)
            elif isinstance(node, ast.If):
                _collect_top_defs(node.body)
                _collect_top_defs(node.orelse)
            elif isinstance(node, ast.Try):
                _collect_top_defs(node.body)
                for h in node.handlers:
                    if h.name:
                        host_globals.add(h.name)
                    _collect_top_defs(h.body)
                _collect_top_defs(node.orelse)
                _collect_top_defs(node.finalbody)
            elif isinstance(node, (ast.With, ast.For)):
                _collect_top_defs(node.body)

    _collect_top_defs(host_tree.body)

    checked_ops = 0
    for node in host_tree.body:
        if isinstance(node, ast.ClassDef) and node.name in ("VIEW3D_OT_ClothQaRunMultiCompare", "VIEW3D_OT_ClothQaClearMultiCompare"):
            checked_ops += 1
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    local_defs: Set[str] = {a.arg for a in item.args.args}
                    for sub in ast.walk(item):
                        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                            local_defs.add(sub.id)
                        elif isinstance(sub, ast.ExceptHandler) and sub.name:
                            local_defs.add(sub.name)
                    for sub in ast.walk(item):
                        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                            assert sub.id in local_defs or sub.id in host_globals, (
                                f"Undefined symbol '{sub.id}' in {node.name}.{item.name} (P0-5 regression!)"
                            )
    assert checked_ops == 2, f"Expected to AST-verify 2 multi-compare operators, checked {checked_ops}"

    # Verify all host.<attr> references in qa_multi_compare.py exist in load_qa_blender.py (except getattr-guarded _get_part_rgba)
    mc_src = (TOOL_DIR / "qa_multi_compare.py").read_text(encoding="utf-8")
    mc_host_attrs = sorted(set(re.findall(r"\bhost\.([A-Za-z_][A-Za-z0-9_]*)", mc_src)))
    missing_mc_attrs = [a for a in mc_host_attrs if a not in host_globals]
    assert not missing_mc_attrs, f"qa_multi_compare.py references missing host symbols: {missing_mc_attrs}"
    assert "reset_file=True, preserve_ui=True" in mc_src, "run_multi_compare_from_parts must pass reset_file=True, preserve_ui=True (P0-2)"

    # Verify qa_multi_compare public entrypoints & load_qa_blender wiring
    for fn_name in ("clear_multi_compare", "attach_multi_compare_dirs", "refresh_multi_slots", "run_multi_compare_from_parts", "load_qa_multi_compare"):
        assert callable(getattr(mcmp, fn_name, None)), f"qa_multi_compare missing callable {fn_name}"
    for marker in ("qa_viewport_overlay as _overlay_mod", "qa_multi_compare as _multi_cmp_mod", "cloth_qa.run_multi_compare", "cloth_qa.clear_multi_compare", "_overlay_mod.reset_shader_cache()"):
        assert marker in host_src, f"load_qa_blender.py missing integration marker: {marker}"
    ps1_src = (TOOL_DIR / "build_blender_extension.ps1").read_text(encoding="utf-8")
    assert "[switch]$SyncLocalBlender" in ps1_src and "SYNC_3WAY_SHA256_MISMATCH" in ps1_src, "build_blender_extension.ps1 missing -SyncLocalBlender / 3-way SHA256 check"
    assert "ThreadPoolExecutor" in mc_src and "qa_multi_sync_overlays" in mc_src, "qa_multi_compare.py missing v3.8.2 concurrent solver or tiered overlay sync"
    assert "qa_multi_sync_overlays" in host_src and "show_mc_hits" in host_src, "load_qa_blender.py missing v3.8.2 multi-compare GPU hit sync"
    return (
        f"singleton_handles=1+1 after File->Open+reload | cleanup=0 | "
        f"live_mc_mock(fast_pos_skip_same_frame=ok, hide_preserved=ok) | AST_ops={checked_ops} host_attrs={len(mc_host_attrs)} ok"
    )


def test_fast_v382_deadlock_and_multidisp() -> str:
    """v3.8.2 regression lock: Optuna backend tag, Pareto deadlock stop-loss, multi-display matcher, and maxN/BB audit. [Gemini-Web]"""
    import types
    import cloth_opt_engine as eng
    import cloth_opt_workflows as wf

    # 1) Accurate optimizer_backend label (no more mislabeling CMA-ES without Optuna as numpy-evo-fallback)
    assert eng.format_optimizer_backend("cmaes", True, "5.1.0") == "tri-cmaes+optuna-5.1.0"
    assert eng.format_optimizer_backend("cmaes", False) == "tri-cmaes(p1-numpy-fallback)"
    assert eng.format_optimizer_backend("tpe", True, "5.1.0") == "optuna-5.1.0"
    assert eng.format_optimizer_backend("tpe", False) == "numpy-evo-fallback"

    # 2) Calibration deadlock detector (mutual exclusion & all-disqualified vs healthy 0 false positive)
    cal_ok = wf.diagnose_calibration_deadlock(
        {"total_score": 74.0, "disqualified": False, "gate_failures": []},
        {"total_score": 68.0, "disqualified": False, "gate_failures": []},
        {"total_score": 71.0, "disqualified": False, "gate_failures": []},
    )
    assert cal_ok["alert"] == "NONE" and not cal_ok["recommend_cancel_auto_writeback"]

    cal_mutex = wf.diagnose_calibration_deadlock(
        {"total_score": 52.0, "disqualified": False, "gate_failures": []},
        {"total_score": 32.0, "disqualified": True, "gate_failures": ["限位死锁（锁死率 48.0% > 上限 25.0%）"]},
        {"total_score": 32.0, "disqualified": True, "gate_failures": ["肢体大面积外露（外露率 18.0% > 上限 8.0%）"]},
    )
    assert cal_mutex["alert"] == "STOP_PURE_SIM_DEADLOCK", f"Real scorer strings missed mutual exclusion: {cal_mutex}"
    assert "CALIB_STIFF_VS_LOOSE_MUTUAL_EXCLUSION" in cal_mutex["signals"]
    assert "clip_vs_iron_plate" in cal_mutex["deadlock_conflicts"]
    assert "clip_vs_balloon" not in cal_mutex["deadlock_conflicts"], (
        "False overlap: '肢体大面积外露' must NOT match balloon conflict tag!"
    )

    cal_real_strs = wf.diagnose_calibration_deadlock(
        {"total_score": 50.0, "disqualified": False, "gate_failures": []},
        {"total_score": 30.0, "disqualified": True, "gate_failures": ["单区动态吹爆（单区面积 P95=1.62× > 上限 1.35×）", "局部揉成一团（最差区面积保留率 P05=31.0% < 下限 45.0%）"]},
        {"total_score": 30.0, "disqualified": True, "gate_failures": ["下摆严重反卷（反卷率 14.0% > 上限 5.0%）", "站立狂抖（站立微抖 2.40 mm > 上限 0.90 mm）"]},
    )
    assert cal_real_strs["alert"] == "STOP_PURE_SIM_DEADLOCK"
    assert "CALIB_STIFF_VS_LOOSE_MUTUAL_EXCLUSION" in cal_real_strs["signals"]

    # 3) Optimization deadlock detector (all-disqualified & low-score zero-gain vs healthy)
    auth_dead = {"full_score": {"total_score": 29.6, "disqualified": True, "gate_failures": ["肢体外露深度超限（P95 外露 28.0 mm > 上限 15 mm）"]}}
    fins_dead = [
        {"id": "t1", "full_score": {"total_score": 31.5, "disqualified": True, "gate_failures": ["肢体外露深度超限（P95 外露 24.0 mm > 上限 15 mm）", "动态气球鼓包（总面积 P95=1.42× > 上限 1.25×）"]}},
        {"id": "t2", "full_score": {"total_score": 31.3, "disqualified": True, "gate_failures": ["肢体大面积外露（外露率 16.0% > 上限 8.0%）"]}},
    ]
    dl_all = wf.diagnose_optimization_deadlock(
        auth_dead,
        fins_dead,
        structure_audit={"LegMaxNSeverity": "CRITICAL", "LegTightMaxNCount": 240},
    )
    assert dl_all["alert"] == "STOP_PURE_SIM_DEADLOCK"
    assert "ALL_FINALISTS_DISQUALIFIED" in dl_all["signals"]
    assert "clip_vs_balloon" in dl_all["deadlock_conflicts"]
    assert dl_all["recommend_cancel_auto_writeback"] is True
    assert dl_all["structural_suspects"]

    dl_ceil = wf.diagnose_optimization_deadlock(
        {"full_score": {"total_score": 54.0, "disqualified": False, "gate_failures": []}},
        [{"id": "t1", "full_score": {"total_score": 55.2, "disqualified": False, "gate_failures": []}}],
    )
    assert dl_ceil["alert"] == "STOP_PURE_SIM_DEADLOCK" and "LOW_SCORE_ZERO_GAIN_CEILING" in dl_ceil["signals"]

    dl_ok = wf.diagnose_optimization_deadlock(
        {"full_score": {"total_score": 72.0, "disqualified": False, "gate_failures": []}},
        [{"id": "t1", "full_score": {"total_score": 75.5, "disqualified": False, "gate_failures": []}}],
    )
    assert dl_ok["alert"] == "NONE" and dl_ok["recommend_cancel_auto_writeback"] is False

    # 3b) --chain-domains must NEVER auto-writeback #2 when a step triggers STOP_PURE_SIM_DEADLOCK (P0-1)
    wb_called = [0]
    orig_resolve = wf.resolve_chain_domain_order
    orig_apply = wf._apply_champion_and_verify
    try:
        with tempfile.TemporaryDirectory(prefix="cloth_qa_chain_dl_") as td:
            fake_parts = Path(td) / "dummy.partsbnd.dcx"
            fake_parts.write_bytes(b"FAKEPARTS")
            wf.resolve_chain_domain_order = lambda spec, exe, sp, ex: (
                [{"cloth_name": "TestSkirt", "layer_tier": 1, "height_span_mm": 700.0, "num_particles": 200, "is_closed_hem": True, "azimuth_coverage": 0.9, "layer_reason": "test"}],
                {},
            )

            def _forbidden_apply(**kwargs):
                wb_called[0] += 1
                raise AssertionError("Writeback must NOT be called on STOP_PURE_SIM_DEADLOCK!")

            wf._apply_champion_and_verify = _forbidden_apply
            fake_args = types.SimpleNamespace(
                parts=str(fake_parts),
                chain_domains="auto",
                chain_champion=2,
                chain_max_drop=1.5,
                chain_on_regress="try1_then_stop",
                chain_calibrate=False,
                chain_no_sync_lo=True,
                chain_verify_clips="a000_020300:1",
                vis_backend="auto",
                finals_backend="auto",
                profile="",
                user_profiles_dir="",
                threads=4,
                gpu_preset="RELEASE_FULL",
                gpu_frame_stride=1,
                gpu_max_particles=1300,
            )

            def _fake_run_opt(step_args):
                return {
                    "feasibility_alert": "STOP_PURE_SIM_DEADLOCK",
                    "deadlock_report": dl_all,
                    "champions": [{"champion_rank": 2, "id": "t1", "full_score": {"total_score": 31.5}}],
                    "authored_baseline": {"full_score": {"total_score": 29.6}, "full_telemetry": {}},
                    "meta": {"authored_meta": {}},
                }

            chain_res = wf.run_chain_domains(
                args=fake_args,
                runner_exe=RUNNER_EXE,
                anim_dir=Path(td),
                skel_path=None,
                exam_name="TestExam",
                short_clips="a000_020300:1",
                full_clips="a000_020300:1",
                clip_weights=None,
                core_clips=None,
                blender_exe=None,
                use_gpu=False,
                extra_runner_args=[],
                out_dir=Path(td) / "out",
                prog_path=None,
                run_opt_fn=_fake_run_opt,
                batch_server_cls=None,
                gpu_worker_fn=lambda *a, **k: ({}, 0.0),
                semantic_bucket_fn=lambda *a, **k: (0, "body", "body"),
                resolve_active_knobs_fn=lambda *a, **k: [],
            )
            assert chain_res["status"] == "stopped_on_deadlock", f"Expected stopped_on_deadlock, got {chain_res['status']}"
            assert wb_called[0] == 0, "run_chain_domains called writeback despite STOP_PURE_SIM_DEADLOCK!"
            assert chain_res["steps"][0]["accepted_writeback"] is None
    finally:
        wf.resolve_chain_domain_order = orig_resolve
        wf._apply_champion_and_verify = orig_apply

    # 4) C# single-source-of-truth multi-display matcher (all 8 sites) + NaN/Inf + optional OP[5] guards
    runner_cs = (TOOL_DIR / "ClothQaRunner.cs").read_text(encoding="utf-8")
    assert "MatchClothDisplayMeshes(" in runner_cs, "ClothQaRunner.cs missing MatchClothDisplayMeshes"
    assert "FirstOrDefault(o => o.m_objectSpaceDeformer != null && o.m_objectSpaceDeformer.m_partialWrite)" in runner_cs, (
        "ClothQaRunner.cs ClothSimRuntime must handle missing OP[5] via FirstOrDefault (P0-4)"
    )
    cs_sites = (
        "ClothQaBatchEval.cs",
        "ClothQaGpuPipeline.cs",
        "ClothQaGpuRadar.cs",
        "ClothQaStructureAudit.cs",
        "ClothQaValidator.cs",
        "ClothQaGpuBatch.cs",
        "ClothQaHkxWriter.cs",
    )
    for nm in cs_sites:
        src = (TOOL_DIR / "runner_proj" / nm).read_text(encoding="utf-8")
        assert "MatchClothDisplayMeshes(" in src, f"{nm} must call shared ClothQaRunner.MatchClothDisplayMeshes"
        assert "m_bufferDefinitions[2]" not in src, f"{nm} still has residual m_bufferDefinitions[2] lookup (P1-4)"
    audit_cs = (TOOL_DIR / "runner_proj" / "ClothQaStructureAudit.cs").read_text(encoding="utf-8")
    assert "AuditLegFiniteMaxN(" in audit_cs and "AuditFlverBoundingBoxes(" in audit_cs, "ClothQaStructureAudit.cs missing v3.8.2 maxN / BB deterministic checks"
    assert "float.IsFinite(" in audit_cs and "IsFiniteVec3(" in audit_cs, "ClothQaStructureAudit.cs missing NaN/Inf finite guards (P0-3)"
    eng_src = (TOOL_DIR / "cloth_opt_engine.py").read_text(encoding="utf-8")
    assert "DEADLOCK EARLY STOP" in eng_src, "cloth_opt_engine.py missing Round-1 deadlock early stop before rounds 2..N (P1-1)"

    # 5) Live --audit-structure JSON schema check when Smithbox + sample are available
    sb = detect_smithbox_dir()
    sample_p, _ = detect_sample_parts("", "", sb) if sb else (None, None)
    live_note = "live=skip"
    if sb and sample_p and RUNNER_EXE.is_file():
        r = subprocess.run(
            [str(RUNNER_EXE), "--audit-structure", "--parts", str(sample_p), "--smithbox", str(sb)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        assert r.returncode == 0, f"--audit-structure failed: {r.stderr[-300:]}"
        raw = (r.stdout or "").strip()
        j = json.loads(raw[raw.index("{"):])
        assert "bounding_box_audit" in j and "Status" in j["bounding_box_audit"], "Missing bounding_box_audit in --audit-structure JSON"
        doms = j.get("domains") or []
        assert doms and "LegMaxNSeverity" in doms[0] and "SecondaryDisplayMeshCount" in doms[0], "Missing v3.8.2 domain audit fields"
        live_note = f"live({sample_p.name}: BB={j['bounding_box_audit']['Status']}, doms={len(doms)})"

    return f"optuna_tag=ok | deadlock(cal+opt+0fp)=ok | multidisp+maxN+BB=ok | {live_note}"


# =============================================================================
# --gpu Suite (OpenCL Hardware Regression Locks, Target: 30~45s)
# =============================================================================

@dataclass
class GpuEnv:
    smithbox_dir: Optional[Path]
    anim_dir: Optional[Path]
    parts_path: Optional[Path]
    cloth_name: Optional[str]
    opencl_ok: bool = False
    opencl_info: Optional[Dict[str, Any]] = None

    def extra_runner_args(self) -> List[str]:
        out: List[str] = []
        if self.smithbox_dir is not None:
            out += ["--smithbox", str(self.smithbox_dir)]
        return out


class _GpuJsonlSession:
    """Minimal context-managed client for ClothQaRunner.exe --gpu-batch-eval -."""

    def __init__(self, cmd: List[str]):
        self.cmd = cmd
        self.proc: Optional[subprocess.Popen[str]] = None
        self.ready: Dict[str, Any] = {}
        self._stderr_tail: List[str] = []
        self._stderr_thread: Optional[threading.Thread] = None

    def _drain_stderr(self) -> None:
        if self.proc is None or self.proc.stderr is None:
            return
        try:
            for ln in self.proc.stderr:
                self._stderr_tail.append(ln)
                if len(self._stderr_tail) > 40:
                    del self._stderr_tail[:-40]
        except Exception:
            pass

    def _err_text(self) -> str:
        return "".join(self._stderr_tail)[-600:]

    def __enter__(self) -> "_GpuJsonlSession":
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if not line:
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=1.0)
            raise RuntimeError(f"Runner exited before READY: {self._err_text()}")
        self.ready = json.loads(line)
        if self.ready.get("status") != "READY":
            raise RuntimeError(f"Unexpected handshake: {self.ready}")
        return self

    def request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=1.0)
            raise RuntimeError(f"Runner closed stdout unexpectedly: {self._err_text()}")
        resp = json.loads(line)
        if resp.get("status") != "OK":
            raise RuntimeError(f"Runner returned error: {resp}")
        return resp

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None and self.proc.stdin is not None:
                self.proc.stdin.write('{"cmd":"quit"}\n')
                self.proc.stdin.flush()
                self.proc.stdin.close()
                if self.proc.stdout is not None:
                    try:
                        self.proc.stdout.readline()
                    except Exception:
                        pass
            self.proc.wait(timeout=8)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        finally:
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=1.0)


def _require_gpu_assets(env: GpuEnv) -> Tuple[Path, Path, str]:
    if not RUNNER_EXE.is_file():
        raise SkipTest(f"ClothQaRunner.exe missing: {RUNNER_EXE}")
    if not env.opencl_ok:
        raise SkipTest("No working OpenCL GPU detected")
    if env.smithbox_dir is None:
        raise SkipTest("Smithbox directory not found (set --smithbox or SMITHBOX_DIR)")
    if env.anim_dir is None:
        raise SkipTest("Animation library (c0000.anibnd.dcx) not found (set --anim-dir or CLOTH_QA_ANIM_DIR)")
    if env.parts_path is None or not env.cloth_name:
        raise SkipTest("Sample .partsbnd.dcx not found (set --parts or CLOTH_QA_TEST_PARTS)")
    return env.anim_dir, env.parts_path, env.cloth_name


def test_gpu_check_opencl(env: GpuEnv) -> str:
    if not RUNNER_EXE.is_file():
        raise SkipTest(f"ClothQaRunner.exe missing: {RUNNER_EXE}")
    r = subprocess.run(
        [str(RUNNER_EXE), "--check-opencl"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    assert r.returncode == 0, f"--check-opencl exit={r.returncode}: {r.stderr}"
    raw = (r.stdout or "").strip()
    idx = raw.find("{")
    assert idx >= 0, f"Unexpected --check-opencl output: {raw[:200]}"
    info = json.loads(raw[idx:])
    if not info.get("ok"):
        raise SkipTest(f"OpenCL device unavailable: {info.get('error', info)}")
    assert float(info.get("global_mem_mb", 0.0)) > 0.0, f"Missing/invalid global_mem_mb: {info}"
    assert float(info.get("max_mem_alloc_mb", 0.0)) > 0.0, f"Missing/invalid max_mem_alloc_mb: {info}"
    env.opencl_ok = True
    env.opencl_info = info
    return (
        f"device={info.get('device', '?')} | global_mem_mb={info['global_mem_mb']} | "
        f"max_mem_alloc_mb={info['max_mem_alloc_mb']}"
    )


def test_gpu_s1_single_vs_dual(env: GpuEnv) -> str:
    """S1 lock: single-exam mode='short' vs dual-exam mode='full' (vis_frame_stride=2) bit-identical."""
    anim_dir, parts_path, cloth_name = _require_gpu_assets(env)
    clips_full = "a000_020300:1,a000_026260:1"
    clips_short = "a000_020300:1"
    base_cmd = [
        str(RUNNER_EXE),
        "--gpu-batch-eval", "-",
        "--parts", str(parts_path),
        "--cloth", cloth_name,
        "--anim-dir", str(anim_dir),
        "--vis-enable",
        "--vis-frame-stride", "2",
    ] + env.extra_runner_args()

    cmd_single = base_cmd + ["--clips", clips_full, "--radar-stride", "1"]
    cmd_dual = base_cmd + [
        "--clips", clips_short,
        "--full-clips", clips_full,
        "--radar-stride", "2",
        "--full-radar-stride", "1",
    ]

    req_single = {
        "mode": "short",
        "strict_order": True,
        "emit_hits": True,
        "vis_cams": 14,
        "vis_frame_stride": 2,
        "candidates": [{"id": "authored", "overrides": None}],
    }
    req_dual = {
        "mode": "full",
        "strict_order": True,
        "emit_hits": True,
        "vis_cams": 14,
        "vis_frame_stride": 2,
        "candidates": [{"id": "authored", "overrides": None}],
    }

    def _run_one(cmd: List[str], req: Dict[str, Any], tag: str) -> Dict[str, Any]:
        with _GpuJsonlSession(cmd) as sess:
            assert sess.ready.get("backend") == "gpu_opencl", f"{tag} session fell back: {sess.ready}"
            assert sess.ready.get("vis_opencl") is True, f"{tag} session vis_opencl=False: {sess.ready}"
            return sess.request(req)["results"][0].get("gpu_visibility") or {}

    with ThreadPoolExecutor(max_workers=2) as ex:
        f_single = ex.submit(_run_one, cmd_single + ["--threads", "6"], req_single, "Single")
        f_dual = ex.submit(_run_one, cmd_dual + ["--threads", "6"], req_dual, "Dual")
        gv_single = f_single.result()
        gv_dual = f_dual.result()

    assert gv_single.get("ok") is True and gv_dual.get("ok") is True, f"vis not ok: single={gv_single} dual={gv_dual}"
    keys = (
        "frame_stride",
        "sampled_frames",
        "visible_frames",
        "mean_vis_score",
        "cvar05_vis_score",
        "streak_event_score",
        "streak_event_count",
        "total_events",
    )
    diffs = []
    for k in keys:
        vs = gv_single.get(k)
        vd = gv_dual.get(k)
        if vs != vd:
            diffs.append(f"{k}: single={vs} vs dual={vd}")
    assert not diffs, "S1 mismatch between single(short) and dual(full): " + "; ".join(diffs)
    return (
        f"8/8 metrics bit-identical ({cloth_name} | stride={gv_single['frame_stride']}, "
        f"sampled={gv_single['sampled_frames']}, mean={gv_single['mean_vis_score']})"
    )


def test_gpu_m2_cam6_vs_cam14(env: GpuEnv) -> str:
    """M2 lock: Stage-1 6-cam vs 14-cam mean visibility ratio stays in [0.90, 1.06]."""
    anim_dir, parts_path, cloth_name = _require_gpu_assets(env)
    clips_spec = "a000_020300:2,a000_026260:1,a000_027170:1,a000_027162:1,a273_030000:1"
    cmd = [
        str(RUNNER_EXE),
        "--gpu-batch-eval", "-",
        "--parts", str(parts_path),
        "--cloth", cloth_name,
        "--anim-dir", str(anim_dir),
        "--clips", clips_spec,
        "--radar-stride", "2",
        "--vis-enable",
        "--vis-frame-stride", "1",
    ] + env.extra_runner_args()

    with _GpuJsonlSession(cmd) as sess:
        assert sess.ready.get("backend") == "gpu_opencl" and sess.ready.get("vis_opencl") is True
        r6 = sess.request({
            "mode": "short",
            "strict_order": True,
            "emit_hits": True,
            "vis_cams": 6,
            "vis_frame_stride": 1,
            "candidates": [{"id": "authored", "overrides": None}],
        })["results"][0].get("gpu_visibility") or {}
        r14 = sess.request({
            "mode": "short",
            "strict_order": True,
            "emit_hits": True,
            "vis_cams": 14,
            "vis_frame_stride": 1,
            "candidates": [{"id": "authored", "overrides": None}],
        })["results"][0].get("gpu_visibility") or {}

    assert r6.get("ok") is True and r14.get("ok") is True
    m6 = float(r6["mean_vis_score"])
    m14 = float(r14["mean_vis_score"])
    if m14 <= 0.5:
        raise SkipTest(f"Sample '{cloth_name}' has near-zero clipping (mean14={m14:.3f}); ratio check skipped")
    ratio = m6 / m14
    assert 0.90 <= ratio <= 1.06, f"M2 6c/14c mean ratio out of [0.90, 1.06]: {ratio:.4f} (m6={m6:.3f}, m14={m14:.3f})"
    return f"mean_6c={m6:.3f} / mean_14c={m14:.3f} => ratio={ratio:.4f} in [0.90, 1.06]"


def test_gpu_m3_lazy_vis_rebuild(env: GpuEnv) -> str:
    """M3 lock: start with --vis-enable OFF, then run full(s=2) -> short(6c) -> full(s=1) with zero dropped frames."""
    anim_dir, parts_path, cloth_name = _require_gpu_assets(env)
    clips_short = "a000_020300:1"
    clips_full = "a000_020300:1,a000_026260:1"
    cmd = [
        str(RUNNER_EXE),
        "--gpu-batch-eval", "-",
        "--parts", str(parts_path),
        "--cloth", cloth_name,
        "--anim-dir", str(anim_dir),
        "--clips", clips_short,
        "--full-clips", clips_full,
        "--radar-stride", "2",
        "--full-radar-stride", "1",
    ] + env.extra_runner_args()

    with _GpuJsonlSession(cmd) as sess:
        assert sess.ready.get("backend") == "gpu_opencl", f"Unexpected backend: {sess.ready}"
        assert sess.ready.get("vis_opencl") is False, "Expected vis_opencl=False when --vis-enable is omitted"
        short_frames = int(sess.ready["total_frames"])
        full_frames = int(sess.ready["full_total_frames"])
        exp_full_s2 = (full_frames + 1) // 2
        exp_short_s1 = (short_frames + 1) // 2  # short radar_stride=2

        gv1 = sess.request({
            "mode": "full",
            "strict_order": True,
            "emit_hits": True,
            "vis_cams": 14,
            "vis_frame_stride": 2,
            "candidates": [{"id": "authored", "overrides": None}],
        })["results"][0].get("gpu_visibility") or {}
        assert gv1.get("ok") is True and gv1.get("active_cams") == 14 and gv1.get("frame_stride") == 2 and gv1.get("sampled_frames") == exp_full_s2, (
            f"Step 1 full(s=2) failed: got cams={gv1.get('active_cams')} stride={gv1.get('frame_stride')} sampled={gv1.get('sampled_frames')} exp={exp_full_s2}"
        )

        gv2 = sess.request({
            "mode": "short",
            "strict_order": False,
            "emit_hits": True,
            "vis_cams": 6,
            "vis_frame_stride": 1,
            "candidates": [{"id": "authored", "overrides": None}],
        })["results"][0].get("gpu_visibility") or {}
        # Short view uses radar_stride=2, so effective frame_stride=2 while covering all short eval frames
        assert gv2.get("ok") is True and gv2.get("active_cams") == 6 and gv2.get("frame_stride") == 2 and gv2.get("sampled_frames") == exp_short_s1, (
            f"Step 2 short(6c) failed: got cams={gv2.get('active_cams')} stride={gv2.get('frame_stride')} sampled={gv2.get('sampled_frames')} exp={exp_short_s1}"
        )

        gv3 = sess.request({
            "mode": "full",
            "strict_order": True,
            "emit_hits": True,
            "vis_cams": 14,
            "vis_frame_stride": 1,
            "candidates": [{"id": "authored", "overrides": None}],
        })["results"][0].get("gpu_visibility") or {}
        assert gv3.get("ok") is True and gv3.get("active_cams") == 14 and gv3.get("frame_stride") == 1 and gv3.get("sampled_frames") == full_frames, (
            f"Step 3 full(s=1) rebuild failed: got cams={gv3.get('active_cams')} stride={gv3.get('frame_stride')} sampled={gv3.get('sampled_frames')} exp={full_frames}"
        )

    return f"lazy rebuild OK: full(s=2:{exp_full_s2}f) -> short(6c:{exp_short_s1}f) -> full(s=1:{full_frames}f)"


def _run_monitored_engine(
    args: List[str],
    tmp_sandbox: Path,
    out_dir: Path,
    timeout_s: int = 120,
) -> Tuple[subprocess.CompletedProcess[str], int, bool]:
    """Run cloth_opt_engine.py with isolated TEMP/TMP while actively polling for any .f32 or base_cache creation."""
    sub_env = os.environ.copy()
    sub_env["TEMP"] = str(tmp_sandbox)
    sub_env["TMP"] = str(tmp_sandbox)
    sub_env["TMPDIR"] = str(tmp_sandbox)
    sub_env["PYTHONIOENCODING"] = "utf-8"

    stop_ev = threading.Event()
    observed = {"f32_max": 0, "base_cache_seen": False}

    def _watcher() -> None:
        while not stop_ev.is_set():
            f32_cnt = 0
            for root_dir in (tmp_sandbox, out_dir):
                if not root_dir.exists():
                    continue
                for dirpath, dirnames, filenames in os.walk(root_dir):
                    if "base_cache" in dirnames or os.path.basename(dirpath) == "base_cache":
                        observed["base_cache_seen"] = True
                    for fn in filenames:
                        if fn.lower().endswith(".f32"):
                            f32_cnt += 1
            if f32_cnt > observed["f32_max"]:
                observed["f32_max"] = f32_cnt
            stop_ev.wait(0.04)

    t = threading.Thread(target=_watcher, daemon=True)
    t.start()
    try:
        proc = subprocess.run(
            [sys.executable, str(TOOL_DIR / "cloth_opt_engine.py")] + args,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=sub_env,
            timeout=timeout_s,
        )
    finally:
        stop_ev.set()
        t.join(timeout=2.0)

    # One final synchronous scan after process exit
    for root_dir in (tmp_sandbox, out_dir):
        if root_dir.exists():
            for dirpath, dirnames, filenames in os.walk(root_dir):
                if "base_cache" in dirnames or os.path.basename(dirpath) == "base_cache":
                    observed["base_cache_seen"] = True
                for fn in filenames:
                    if fn.lower().endswith(".f32"):
                        observed["f32_max"] = max(observed["f32_max"], 1)

    return proc, int(observed["f32_max"]), bool(observed["base_cache_seen"])


def test_gpu_m1_engine_routing_and_compare(env: GpuEnv) -> str:
    """M1 lock:
      (a) --stage1-backend cpu --finals-backend auto --vis-backend opencl -> gpu_strict_standalone + opencl_in_vram & 0 .f32
      (b) --finals-backend cpu --vis-backend opencl -> explicit warning & no base_cache
      (c) --compare-parts --vis-backend opencl (with invalid --blender-exe) -> 0 .f32 & real opencl_in_vram score
    """
    anim_dir, parts_path, cloth_name = _require_gpu_assets(env)
    short_clips = "a000_020300:1"
    full_clips = "a000_020300:1,a000_026260:1"
    common = [
        "--cloth", cloth_name,
        "--anim-dir", str(anim_dir),
        "--allow-unverified-exam",
    ] + env.extra_runner_args()

    with tempfile.TemporaryDirectory(prefix="cloth_qa_reg_m1_") as td:
        root = Path(td)
        fake_blender = root / "nonexistent_blender_5_99.exe"

        def _case_a() -> None:
            out_a, tmp_a = root / "out_a", root / "tmp_a"
            tmp_a.mkdir(parents=True, exist_ok=True)
            pa, f32_a, bc_a = _run_monitored_engine(
                common + [
                    "--parts", str(parts_path),
                    "--short-clips", short_clips,
                    "--full-clips", full_clips,
                    "--trials", "6",
                    "--finals", "6",
                    "--rounds", "1",
                    "--threads", "5",
                    "--opt-colliders", "off",
                    "--no-morris",
                    "--stage1-backend", "cpu",
                    "--finals-backend", "auto",
                    "--vis-backend", "opencl",
                    "--blender-exe", str(fake_blender),
                    "--out-dir", str(out_a),
                ],
                tmp_sandbox=tmp_a,
                out_dir=out_a,
            )
            assert pa.returncode == 0, f"M1(a) failed (exit={pa.returncode}): {(pa.stderr or pa.stdout)[-600:]}"
            cand_a = json.loads((out_a / "candidates.json").read_text(encoding="utf-8"))
            meta_a = cand_a["meta"]
            assert meta_a.get("finals_backend") == "gpu_strict_standalone", f"M1(a) finals_backend={meta_a.get('finals_backend')}"
            assert meta_a.get("vis_backend") == "opencl_in_vram", f"M1(a) vis_backend={meta_a.get('vis_backend')}"
            assert f32_a == 0 and not bc_a, f"M1(a) leaked disk files: f32={f32_a} base_cache={bc_a}"

        def _case_b() -> None:
            out_b, tmp_b = root / "out_b", root / "tmp_b"
            tmp_b.mkdir(parents=True, exist_ok=True)
            pb, f32_b, bc_b = _run_monitored_engine(
                common + [
                    "--parts", str(parts_path),
                    "--short-clips", short_clips,
                    "--full-clips", full_clips,
                    "--trials", "6",
                    "--finals", "6",
                    "--rounds", "1",
                    "--threads", "5",
                    "--opt-colliders", "off",
                    "--no-morris",
                    "--stage1-backend", "cpu",
                    "--finals-backend", "cpu",
                    "--vis-backend", "opencl",
                    "--blender-exe", str(fake_blender),
                    "--out-dir", str(out_b),
                ],
                tmp_sandbox=tmp_b,
                out_dir=out_b,
            )
            assert pb.returncode == 0, f"M1(b) failed (exit={pb.returncode}): {(pb.stderr or pb.stdout)[-600:]}"
            combined_b = (pb.stderr or "") + "\n" + (pb.stdout or "")
            assert "--vis-backend opencl requires GPU finals" in combined_b, f"M1(b) missing warning:\n{combined_b[-500:]}"
            cand_b = json.loads((out_b / "candidates.json").read_text(encoding="utf-8"))
            meta_b = cand_b["meta"]
            assert meta_b.get("finals_backend") == "cpu_16t", f"M1(b) finals_backend={meta_b.get('finals_backend')}"
            assert meta_b.get("vis_backend") == "off", f"M1(b) vis_backend={meta_b.get('vis_backend')}"
            assert f32_b == 0 and not bc_b, f"M1(b) unexpectedly wrote base_cache/f32: f32={f32_b} base_cache={bc_b}"

        def _case_c() -> Dict[str, Any]:
            out_c, tmp_c = root / "out_c", root / "tmp_c"
            tmp_c.mkdir(parents=True, exist_ok=True)
            pc, f32_c, bc_c = _run_monitored_engine(
                common + [
                    "--compare-parts", f"{parts_path},{parts_path}",
                    "--full-clips", full_clips,
                    "--threads", "5",
                    "--vis-backend", "opencl",
                    "--blender-exe", str(fake_blender),
                    "--out-dir", str(out_c),
                ],
                tmp_sandbox=tmp_c,
                out_dir=out_c,
            )
            assert pc.returncode == 0, f"M1(c) compare-parts failed (exit={pc.returncode}): {(pc.stderr or pc.stdout)[-600:]}"
            rep_md = (out_c / "compare_report.md").read_text(encoding="utf-8")
            assert "opencl_in_vram" in rep_md, "M1(c) compare_report.md did not record opencl_in_vram"
            cmp_json = json.loads((out_c / "compare_results.json").read_text(encoding="utf-8"))
            top0 = cmp_json["ranked"][0]
            gv_c_local = top0.get("gpu_visibility") or {}
            assert gv_c_local.get("ok") is True and gv_c_local.get("mean_vis_score") is not None, f"M1(c) missing real GPU score: {gv_c_local}"
            assert top0["score"]["used_gpu_visibility"] is True, "M1(c) score did not consume OpenCL GPU visibility"
            assert f32_c == 0 and not bc_c, f"M1(c) leaked disk files: f32={f32_c} base_cache={bc_c}"
            return gv_c_local

        with ThreadPoolExecutor(max_workers=3) as ex:
            fa = ex.submit(_case_a)
            fb = ex.submit(_case_b)
            fc = ex.submit(_case_c)
            fa.result()
            fb.result()
            gv_c = fc.result()

    return (
        f"(a) gpu_strict_standalone+opencl_in_vram 0-f32 | "
        f"(b) cpu+opencl warned & 0-base_cache | "
        f"(c) compare-parts opencl_in_vram mean={float(gv_c['mean_vis_score']):.2f} 0-f32"
    )


# =============================================================================
# Runner & CLI Entry
# =============================================================================

def _run_case(suite: str, name: str, fn: Callable[[], str]) -> CaseResult:
    t0 = time.perf_counter()
    try:
        detail = fn()
        status = "PASS"
    except SkipTest as sk:
        detail = str(sk)
        status = "SKIP"
    except Exception as ex:
        detail = f"{type(ex).__name__}: {ex}"
        status = "FAIL"
    dt = time.perf_counter() - t0
    print(f"[{status:4s}] {suite}/{name:<34s} ({dt:5.2f}s)  {detail}")
    return CaseResult(suite=suite, name=name, status=status, elapsed_s=dt, detail=detail)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Permanent regression suite for cloth_qa v3.8.0 (--fast / --gpu / --all)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--fast", action="store_true", help="Run fast static + unit tests only (default, 5~15s)")
    mode.add_argument("--gpu", action="store_true", help="Run OpenCL GPU hardware regression locks only (30~45s)")
    mode.add_argument("--all", action="store_true", help="Run both --fast and --gpu suites")
    ap.add_argument("--smithbox", default="", help="Optional Smithbox root override")
    ap.add_argument("--anim-dir", default="", help="Optional animation library override")
    ap.add_argument("--parts", default="", help="Optional read-only .partsbnd.dcx sample override")
    ap.add_argument("--cloth", default="", help="Optional cloth domain override")
    args = ap.parse_args(argv)

    run_fast = args.all or args.fast or (not args.gpu)
    run_gpu = args.all or args.gpu

    results: List[CaseResult] = []
    t_total = time.perf_counter()

    if run_fast:
        print(f"=== cloth_qa v{EXPECTED_VERSION} Regression [--fast] ===")
        t_f0 = time.perf_counter()
        for name, fn in (
            ("cli_consistency", test_fast_cli_consistency),
            ("redline_guard", test_fast_redline_guard),
            ("scorer_and_samplers", test_fast_scorer_and_samplers),
            ("package_and_privacy", test_fast_package_and_privacy),
            ("ui_panels_integrity", test_fast_ui_panels_integrity),
            ("lo_and_radius_cliff_audit", test_fast_lo_and_radius_cliff_audit),
            ("crease_peak_anti_dilution", test_fast_crease_peak_anti_dilution),
            ("overlay_and_multi_compare", test_fast_overlay_and_multi_compare),
            ("v382_deadlock_and_multidisp", test_fast_v382_deadlock_and_multidisp),
        ):
            results.append(_run_case("fast", name, fn))
        print(f"--- --fast elapsed: {time.perf_counter() - t_f0:.2f}s ---\n")

    if run_gpu:
        print(f"=== cloth_qa v{EXPECTED_VERSION} Regression [--gpu] ===")
        t_g0 = time.perf_counter()
        sb = detect_smithbox_dir(args.smithbox)
        ad = detect_anim_dir(args.anim_dir)
        pp, cloth = detect_sample_parts(args.parts, args.cloth, sb)
        print(
            f"  Auto-detect: smithbox={'OK' if sb else 'MISSING'} | "
            f"anim_dir={'OK' if ad else 'MISSING'} | "
            f"sample={pp.name + ':' + str(cloth) if (pp and cloth) else 'MISSING'}"
        )
        genv = GpuEnv(smithbox_dir=sb, anim_dir=ad, parts_path=pp, cloth_name=cloth)
        # Run check_opencl first to populate env.opencl_ok, then run M2 & M3 in parallel after S1
        results.append(_run_case("gpu", "check_opencl", lambda: test_gpu_check_opencl(genv)))
        results.append(_run_case("gpu", "s1_single_vs_dual", lambda: test_gpu_s1_single_vs_dual(genv)))
        with ThreadPoolExecutor(max_workers=2) as ex:
            fm2 = ex.submit(_run_case, "gpu", "m2_cam6_vs_cam14_ratio", lambda: test_gpu_m2_cam6_vs_cam14(genv))
            fm3 = ex.submit(_run_case, "gpu", "m3_lazy_vis_rebuild", lambda: test_gpu_m3_lazy_vis_rebuild(genv))
            results.append(fm2.result())
            results.append(fm3.result())
        results.append(_run_case("gpu", "m1_engine_routing_and_compare", lambda: test_gpu_m1_engine_routing_and_compare(genv)))
        print(f"--- --gpu elapsed: {time.perf_counter() - t_g0:.2f}s ---\n")

    n_pass = sum(1 for r in results if r.status == "PASS")
    n_fail = sum(1 for r in results if r.status == "FAIL")
    n_skip = sum(1 for r in results if r.status == "SKIP")
    print(
        f"SUMMARY: PASS={n_pass} FAIL={n_fail} SKIP={n_skip} | total={time.perf_counter() - t_total:.2f}s"
    )
    return 1 if n_fail > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
# [Antigravity]
