"""Reusable Blender 5.x Cloth QA Workshop (v3.1.0: 16-Core Dual-Track Radar + RTX GPU Depth Overlay).

Features:
- 1 + 4 native collapsible & drag-reorderable panels in N-sidebar ("Cloth QA"):
    0 · 布料工坊 · 主控 (Status/Readout, Source Parts, Playback/Clip-Step/Speed, Viewport/Color Quick Bar, Eyedropper Focus + Single-Domain Toggle, Unified A/B Compare)
    透视观察 (Heatmap Fine-Tune, 3-state Colliders +pR, LocalRange Needles, RTX GPU Dual-Track Clipping Overlay with Hardware Depth Test, Detailed Readout)
    动作词典 (Built-in anim_dict.json + external JSON import + custom_dicts/ + .anibnd/.hkx auto-scan + manual ClothQaRunner.exe preview)
    实时调参 (Authored Reference, Physics Switches/Sliders, Strict Manual Refresh Preview with Zero-Flicker Hot-Patch, Reset/Copy)
    游戏摄像机 (QA_GameCam Presets Toggle & Distance/Pitch/Yaw/TargetZ/FOV/Follow)
- Full plain-language Simplified Chinese tooltips for every property, enum option, and operator.
- Official Blender eyedropper PointerProperty for clicking any cloth part in 3D Viewport to isolate & dim others.
- Intuitive playback speed slider (0.05x ~ 2.0x) + quick preset buttons + play/pause & frame step.
- Third-person game camera (QA_GameCam) anchored to pelvis_pos.f32 + GPU hardware depth-tested dual-track clipping overlay (Track A cloth-vs-body deep red, Track B cloth-vs-cloth orange-red).

Blender 5.2 MCP Safety Rules:
- SOLID shading vertex color_type MUST be "VERTEX" (never "ATTRIBUTE").
- NEVER call bpy.ops.wm.read_homefile() under MCP timer context (use _clear_scene_gentle).
- NEVER set space.show_region_ui = True in scripts (user toggles N-sidebar manually).
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import bpy
import bmesh
import blf
import gpu
from gpu_extras.batch import batch_for_shader
from bpy_extras.view3d_utils import location_3d_to_region_2d
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from mathutils import Vector, Matrix

try:
    from . import gpu_visibility_scan as _vis_scan_mod
except ImportError:
    _this_dir = str(Path(__file__).resolve().parent)
    if _this_dir not in sys.path:
        sys.path.insert(0, _this_dir)
    import gpu_visibility_scan as _vis_scan_mod

# Tool & dictionary paths (updated dynamically via configure_extension_paths() when running as Blender Extension)
_TOOL_DIR = Path(__file__).resolve().parent
_DEFAULT_ANIM_DIR = _TOOL_DIR.parent / "nr_c0000_anims"

_RUNNER_EXE = _TOOL_DIR / "bin" / "ClothQaRunner.exe"
_RADAR_PY = _TOOL_DIR / "run_contact_radar.py"
_BUILTIN_DICT = _TOOL_DIR / "anim_dict.json"
_CUSTOM_DICTS_DIR = _TOOL_DIR / "custom_dicts"
_IMPORTED_LIST_FILE = _TOOL_DIR / "_imported_dicts.json"
_LIVE_CACHE_DIR = _TOOL_DIR / "_qa_live_cache"
_TUNE_CACHE_DIR = _TOOL_DIR / "_qa_tune_cache"

_EXT_PACKAGE: str = ""
_USER_DATA_DIR: Path | None = None
_ENV_PROBE_CACHE: dict | None = None
_ENV_PROBE_TS: float = 0.0


def invalidate_env_cache():
    global _ENV_PROBE_CACHE, _ENV_PROBE_TS
    _ENV_PROBE_CACHE = None
    _ENV_PROBE_TS = 0.0


def _probe_steam_game_dirs() -> list[Path]:
    cands: list[Path] = []
    env_g = os.environ.get("NIGHTREIGN_GAME_DIR", "").strip().strip('"')
    if env_g:
        cands.append(Path(env_g))
    for drv in ("C", "D", "E", "F", "G", "H"):
        cands.append(Path(rf"{drv}:\Program Files (x86)\Steam\steamapps\common\ELDEN RING NIGHTREIGN\Game"))
        cands.append(Path(rf"{drv}:\Program Files\Steam\steamapps\common\ELDEN RING NIGHTREIGN\Game"))
        cands.append(Path(rf"{drv}:\SteamLibrary\steamapps\common\ELDEN RING NIGHTREIGN\Game"))
        cands.append(Path(rf"{drv}:\Steam\steamapps\common\ELDEN RING NIGHTREIGN\Game"))
    return cands


def _get_smithbox_dir() -> Path | None:
    prefs = _get_prefs()
    if prefs is not None:
        p = _clean_path(getattr(prefs, "smithbox_dir", ""))
        if p is not None:
            if (p / "Libs" / "Havok.hk2018.dll").is_file():
                return p
            if (p / "Havok.hk2018.dll").is_file() and p.name.lower() == "libs":
                return p.parent
    env_sb = os.environ.get("SMITHBOX_DIR", "").strip().strip('"')
    if env_sb:
        p = Path(env_sb)
        if (p / "Libs" / "Havok.hk2018.dll").is_file():
            return p
    for cand in (_TOOL_DIR / "Smithbox", _TOOL_DIR.parent / "Smithbox"):
        if (cand / "Libs" / "Havok.hk2018.dll").is_file():
            return cand
    return None


def _get_game_dir() -> Path | None:
    prefs = _get_prefs()
    if prefs is not None:
        gdir = _clean_path(getattr(prefs, "game_dir", ""))
        if gdir is not None:
            if (gdir / "oo2core_9_win64.dll").is_file():
                return gdir
            if (gdir / "Game" / "oo2core_9_win64.dll").is_file():
                return gdir / "Game"
    for cand in _probe_steam_game_dirs():
        if (cand / "oo2core_9_win64.dll").is_file():
            return cand
    return None


def configure_extension_paths(package_name: str, addon_dir: str | Path, user_data_dir: str | Path | None = None):
    """Configure runtime directories when loaded as a Blender 4.2+/5.x Extension."""
    global _EXT_PACKAGE, _TOOL_DIR, _RUNNER_EXE, _RADAR_PY, _BUILTIN_DICT
    global _CUSTOM_DICTS_DIR, _IMPORTED_LIST_FILE, _LIVE_CACHE_DIR, _TUNE_CACHE_DIR, _USER_DATA_DIR

    _EXT_PACKAGE = str(package_name or "")
    base = Path(addon_dir).resolve()
    _TOOL_DIR = base
    _RUNNER_EXE = base / "bin" / "ClothQaRunner.exe"
    _RADAR_PY = base / "run_contact_radar.py"
    _BUILTIN_DICT = base / "anim_dict.json"

    if user_data_dir is not None:
        udir = Path(user_data_dir).resolve()
        udir.mkdir(parents=True, exist_ok=True)
        _USER_DATA_DIR = udir
        _CUSTOM_DICTS_DIR = udir / "custom_dicts"
        _CUSTOM_DICTS_DIR.mkdir(parents=True, exist_ok=True)
        _IMPORTED_LIST_FILE = udir / "_imported_dicts.json"
        _LIVE_CACHE_DIR = udir / "cache" / "_qa_live_cache"
        _TUNE_CACHE_DIR = udir / "cache" / "_qa_tune_cache"

        # Seed example custom dictionary files once without overwriting user edits
        bundled_custom = base / "custom_dicts"
        if bundled_custom.is_dir():
            for fp in bundled_custom.iterdir():
                if fp.is_file():
                    dst = _CUSTOM_DICTS_DIR / fp.name
                    if not dst.exists():
                        try:
                            shutil.copy2(fp, dst)
                        except Exception:
                            pass


def _get_prefs():
    if not _EXT_PACKAGE:
        return None
    try:
        addons = bpy.context.preferences.addons
        if _EXT_PACKAGE in addons:
            return addons[_EXT_PACKAGE].preferences
    except Exception:
        pass
    return None


def _clean_path(raw: str) -> Path | None:
    if not raw or not str(raw).strip():
        return None
    s = str(raw).strip()
    try:
        s = bpy.path.abspath(s)
    except Exception:
        pass
    return Path(s)


def _get_anim_dir() -> Path:
    prefs = _get_prefs()
    if prefs is not None:
        p = _clean_path(getattr(prefs, "anim_dir", ""))
        if p is not None and p.is_dir():
            return p
    env_a = os.environ.get("CLOTH_QA_ANIM_DIR", "").strip().strip('"')
    cands: list[Path] = []
    if env_a:
        cands.append(Path(env_a))
    if _USER_DATA_DIR is not None:
        cands.append(_USER_DATA_DIR / "nr_c0000_anims")
    cands.extend([_DEFAULT_ANIM_DIR, _TOOL_DIR / "nr_c0000_anims"])
    for cand in cands:
        if cand.is_dir() and (cand / "c0000.anibnd.dcx").is_file():
            return cand
    for cand in cands:
        if cand.is_dir():
            return cand
    return (_USER_DATA_DIR / "nr_c0000_anims") if _USER_DATA_DIR is not None else _DEFAULT_ANIM_DIR


def _get_cache_root() -> Path:
    prefs = _get_prefs()
    if prefs is not None:
        p = _clean_path(getattr(prefs, "cache_dir", ""))
        if p is not None:
            return p
    if _USER_DATA_DIR is not None:
        return _USER_DATA_DIR / "cache"
    return _TOOL_DIR


def _get_live_cache_dir() -> Path:
    return _get_cache_root() / "_qa_live_cache"


def _get_tune_cache_dir() -> Path:
    return _get_cache_root() / "_qa_tune_cache"


def _get_custom_dicts_dir() -> Path:
    return _CUSTOM_DICTS_DIR


def _get_imported_list_file() -> Path:
    return _IMPORTED_LIST_FILE


def _get_oodle_path() -> Path | None:
    prefs = _get_prefs()
    if prefs is not None:
        p = _clean_path(getattr(prefs, "oodle_path", ""))
        if p is not None and p.is_file():
            return p
    gdir = _get_game_dir()
    if gdir is not None and (gdir / "oo2core_9_win64.dll").is_file():
        return gdir / "oo2core_9_win64.dll"
    for cand in (
        _RUNNER_EXE.parent / "oo2core_9_win64.dll",
        _RUNNER_EXE.parent / "libs" / "oo2core_9_win64.dll",
    ):
        if cand.is_file():
            return cand
    return None


def _get_res_dir() -> Path | None:
    prefs = _get_prefs()
    if prefs is not None:
        p = _clean_path(getattr(prefs, "res_dir", ""))
        if p is not None and (p / "HavokTypeRegistry20180100_NR.xml").is_file():
            return p
    sb = _get_smithbox_dir()
    cands: list[Path] = []
    if sb is not None:
        cands.append(sb / "Res")
    cands.append(_RUNNER_EXE.parent / "res")
    for cand in cands:
        if (cand / "HavokTypeRegistry20180100_NR.xml").is_file():
            return cand
    return None


def _get_aliases_path() -> Path | None:
    sb = _get_smithbox_dir()
    cands: list[Path] = []
    if sb is not None:
        cands.append(sb / "Assets" / "Aliases" / "NR" / "Animations.json")
    cands.append(_RUNNER_EXE.parent / "res" / "Animations.json")
    for cand in cands:
        if cand.is_file():
            return cand
    return None


def _get_libs_dir_arg() -> str:
    prefs = _get_prefs()
    dirs: list[str] = []
    if prefs is not None:
        p = _clean_path(getattr(prefs, "libs_dir", ""))
        if p is not None and p.is_dir():
            dirs.append(str(p))
    sb = _get_smithbox_dir()
    if sb is not None and (sb / "Libs").is_dir():
        sbl = str(sb / "Libs")
        if sbl not in dirs:
            dirs.append(sbl)
    bundled = _RUNNER_EXE.parent / "libs"
    if bundled.is_dir():
        bd = str(bundled)
        if bd not in dirs:
            dirs.append(bd)
    return ";".join(dirs)


def _get_extra_runner_args() -> list[str]:
    extra: list[str] = []
    sb = _get_smithbox_dir()
    if sb is not None:
        extra += ["--smithbox", str(sb)]
    libs_arg = _get_libs_dir_arg()
    if libs_arg:
        extra += ["--libs-dir", libs_arg]
    res_dir = _get_res_dir()
    if res_dir is not None:
        extra += ["--res", str(res_dir)]
    oodle = _get_oodle_path()
    if oodle is not None:
        extra += ["--oodle", str(oodle)]
    return extra


def _probe_slow_env_once() -> dict:
    """Cached probe for .NET 10 runtime, Optuna Python package, and OpenCL GPU device."""
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    dotnet_ok = False
    dotnet_ver = ""
    try:
        r = subprocess.run(
            ["dotnet", "--list-runtimes"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=4, creationflags=creationflags,
        )
        if r.returncode == 0:
            for line in r.stdout.splitlines():
                m = re.match(r"Microsoft\.NETCore\.App\s+(10\.\S+)", line.strip())
                if m:
                    dotnet_ok = True
                    dotnet_ver = m.group(1)
    except Exception:
        pass

    optuna_ok = False
    optuna_ver = ""
    try:
        import importlib
        import site
        # Include user site-packages in case pip installed with --user
        usite = site.getusersitepackages()
        if usite and os.path.isdir(usite) and usite not in sys.path:
            sys.path.append(usite)
        opt_mod = importlib.import_module("optuna")
        optuna_ok = True
        optuna_ver = str(getattr(opt_mod, "__version__", ""))
    except Exception:
        pass

    opencl_ok = False
    opencl_device = ""
    opencl_error = ""
    if dotnet_ok and _RUNNER_EXE.is_file():
        try:
            r = subprocess.run(
                [str(_RUNNER_EXE), "--check-opencl"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=5, creationflags=creationflags,
            )
            if r.returncode == 0 and r.stdout.strip():
                info = json.loads(r.stdout.strip().splitlines()[-1])
                opencl_ok = bool(info.get("ok", False))
                opencl_device = str(info.get("device", ""))
                opencl_error = str(info.get("error", ""))
        except Exception as e:
            opencl_error = str(e)

    return {
        "dotnet_ok": dotnet_ok,
        "dotnet_ver": dotnet_ver,
        "optuna_ok": optuna_ok,
        "optuna_ver": optuna_ver,
        "opencl_ok": opencl_ok,
        "opencl_device": opencl_device,
        "opencl_error": opencl_error,
    }


def check_runtime_env(force_refresh: bool = False) -> dict:
    """7-item health check for Blender Preferences & empty-scene onboarding (subprocess probes cached)."""
    global _ENV_PROBE_CACHE, _ENV_PROBE_TS
    now = time.time()
    if force_refresh or _ENV_PROBE_CACHE is None or (now - _ENV_PROBE_TS) > 300.0:
        _ENV_PROBE_CACHE = _probe_slow_env_once()
        _ENV_PROBE_TS = now
    slow = _ENV_PROBE_CACHE

    anim_dir = _get_anim_dir()
    has_skel = (anim_dir / "c0000.anibnd.dcx").is_file()
    has_hi = (anim_dir / "c0000_a00_hi.anibnd.dcx").is_file()
    opt_archives = ["c0000_a00_lo.anibnd.dcx", "c0000_a2x.anibnd.dcx", "c0000_a4x.anibnd.dcx", "c0000_a9x.anibnd.dcx"]
    anim_missing_opt = [fn.replace(".anibnd.dcx", "") for fn in opt_archives if not (anim_dir / fn).is_file()]

    sb_dir = _get_smithbox_dir()
    has_sb_dlls = bool(sb_dir and (sb_dir / "Libs" / "Havok.hk2018.dll").is_file() and (sb_dir / "Libs" / "Andre.SoulsFormats.dll").is_file())
    prefs = _get_prefs()
    pref_libs = _clean_path(getattr(prefs, "libs_dir", "")) if prefs else None
    has_pref_dlls = bool(pref_libs and (pref_libs / "Havok.hk2018.dll").is_file() and (pref_libs / "Andre.SoulsFormats.dll").is_file())
    bundled_libs = _RUNNER_EXE.parent / "libs"
    has_bundled_dlls = (bundled_libs / "Havok.hk2018.dll").is_file() and (bundled_libs / "Andre.SoulsFormats.dll").is_file()

    gdir = _get_game_dir()
    oodle = _get_oodle_path()
    res_dir = _get_res_dir()
    libs_arg = _get_libs_dir_arg()
    deps_mode = "Smithbox 目录" if has_sb_dlls else ("自定义 DLL 目录" if has_pref_dlls else ("本地 libs" if has_bundled_dlls else "缺失"))
    return {
        "exe_ok": _RUNNER_EXE.is_file(),
        "exe_path": str(_RUNNER_EXE),
        "dotnet_ok": bool(slow.get("dotnet_ok")),
        "dotnet_ver": str(slow.get("dotnet_ver", "")),
        "anim_ok": has_skel and has_hi,
        "anim_dir": str(anim_dir),
        "anim_missing_optional": anim_missing_opt,
        "smithbox_dir": str(sb_dir) if sb_dir else "",
        "deps_ok": has_sb_dlls or has_pref_dlls or has_bundled_dlls,
        "deps_mode": deps_mode,
        "libs_dir": libs_arg,
        "game_dir": str(gdir) if gdir else "",
        "oodle_ok": oodle is not None,
        "oodle_path": str(oodle) if oodle else "",
        "res_ok": res_dir is not None,
        "res_dir": str(res_dir) if res_dir else "",
        "optuna_ok": bool(slow.get("optuna_ok")),
        "optuna_ver": str(slow.get("optuna_ver", "")),
        "opencl_ok": bool(slow.get("opencl_ok")),
        "opencl_device": str(slow.get("opencl_device", "")),
        "user_data_dir": str(_USER_DATA_DIR or _TOOL_DIR),
        "is_extension": bool(_EXT_PACKAGE),
    }

# Global runtime cache keyed by scene name for fast frame_change_post updates
_QA_CACHE: dict[str, dict] = {}
_REGISTERED_CLASSES: list = []
_REGISTERED_PROPS: list[str] = []
_REGISTERED_WM_PROPS: list[str] = []
_NEXT_SESSION_ID = 1
_QA_HISTORY_MAX_STEPS = 10
_SYNCING_FOCUS = False
_SYNCING_DICT = False
_SYNCING_TUNE = False
_ENUM_CACHE: dict[str, list] = {}
_DICT_LAST_STATUS: str = ""
_TUNE_LAST_STATUS: str = ""

_WM_TUNE_KEYS: tuple[str, ...] = (
    "qa_tune_ab_preset",
    "qa_source_parts_b",
    "qa_tune_tm_mode",
    "qa_tune_tm_blend",
    "qa_tune_tm_graded",
    "qa_tune_tm_min_speed",
    "qa_tune_tm_max_speed",
    "qa_tune_tm_min_blend",
    "qa_tune_tm_max_blend",
    "qa_tune_tm_rot_enable",
    "qa_tune_tm_rot_min_speed",
    "qa_tune_tm_rot_max_speed",
    "qa_tune_tm_rot_min_blend",
    "qa_tune_tm_rot_max_blend",
    "qa_tune_col_enable",
    "qa_tune_lr_enable",
    "qa_tune_gravity_scale",
    "qa_tune_stretch_scale",
    "qa_tune_bend_scale",
    "qa_tune_lr_scale",
    "qa_tune_air_drag",
    "qa_tune_damping_override",
    "qa_tune_damping",
    "qa_tune_substeps_override",
    "qa_tune_substeps",
    "qa_tune_focus_only",
)


def _get_wm(context=None):
    if context is not None and getattr(context, "window_manager", None) is not None:
        return context.window_manager
    return getattr(bpy.context, "window_manager", None)


def _capture_wm_tune_state(wm) -> dict:
    if wm is None:
        return {}
    out = {}
    for k in _WM_TUNE_KEYS:
        if hasattr(wm, k):
            out[k] = getattr(wm, k)
    return out


def _apply_wm_tune_state(wm, snap_wm: dict | None):
    global _SYNCING_TUNE
    if wm is None or not snap_wm:
        return
    _SYNCING_TUNE = True
    try:
        for k, v in snap_wm.items():
            if hasattr(wm, k):
                try:
                    setattr(wm, k, v)
                except Exception:
                    pass
    finally:
        _SYNCING_TUNE = False

TUNE_TM_MODES = [
    ("AUTHORED", "默认", "不覆写 TransferMotion，直接按当前皮肤包 _c.hkx 文件里写好的设定运行（TransferMotion 可让布料按比例跟随骨盆平移或旋转，减轻高速奔跑迎风凹坑与急转甩飞）"),
    ("ON", "强制开", "强制开启 TransferMotion 并展开下方滑条手动调节随动比例（0=完全不随动，1=完全跟着骨盆移动；可压平疾跑迎风贴腿凹坑并防 180° 急转甩飞打结）"),
    ("OFF", "强制关", "强制关闭 TransferMotion，让布料 100% 吃真实风阻与惯性，方便排查奔跑贴腿凹坑或后摆拖尾问题"),
]

TUNE_AB_PRESETS = [
    ("OPT_CHAMPION", "炼丹冠军 vs 原文件", "A 版用当前第 5 面板所选的炼丹冠军参数（含碰撞体微调），B 版用未改动的原文件默认结果，避免误切回双版本皮肤包"),
    ("DUAL_PARTS", "双版本皮肤包（A vs B）", "A 版用顶部主控的皮肤包，B 版用下方指定的 B 版皮肤包（均按各自文件默认 _c.hkx 参数比对并列出全部配置差异）"),
    ("TUNE_VS_BASE", "当前调参 vs 未调参", "A 版用你现在面板改好的参数，B 版用未调参的文件默认结果，直观看出这次调参改了多少毫米"),
    ("TM_ON_OFF", "TransferMotion：开 vs 关", "A 版开启 TransferMotion（防迎风随动），B 版强制关闭，一眼看清奔跑迎风凹坑和后摆拖尾差异"),
    ("TM_ROT_ON_OFF", "旋转随动：开 vs 关", "A 版开启 TransferMotion 旋转随动（急转防甩），B 版关闭旋转随动（平移随动完全一致），专看 180° 急转甩身与打结差异"),
    ("COL_ON_OFF", "身体碰撞体：开 vs 关", "A 版开碰撞胶囊，B 版关碰撞胶囊，立刻找出是不是粗胶囊把布料顶翘或顶瘪"),
    ("LR_ON_OFF", "LocalRange 限位：开 vs 关", "A 版开限位笼，B 版关限位笼，一眼判断是不是限位把布料锁成木板或挡不住穿模"),
]

_AB_PRESET_SHORT_LABELS: dict[str, str] = {
    "OPT_CHAMPION": "炼丹冠军 vs 原文件",
    "DUAL_PARTS": "双版本皮肤包",
    "TUNE_VS_BASE": "当前调参 vs 未调参",
    "TM_ON_OFF": "TransferMotion 开/关",
    "TM_ROT_ON_OFF": "旋转随动 开/关",
    "COL_ON_OFF": "身体碰撞体 开/关",
    "LR_ON_OFF": "LocalRange 限位 开/关",
}
_OPT_ACTIVE_AB_RANK: int = 2
_OPT_ACTIVE_AB_RUN_KEY: str = ""

_ANIM_DB: dict = {
    "categories": [],      # list[dict]
    "clips": [],           # list[dict]
    "clips_by_key": {},    # key -> dict
    "clips_by_id": {},     # clip_id -> dict (for CN name lookup)
    "clips_by_cat": {},    # cat_id -> list[dict]
    "presets": [],         # list[dict]
    "presets_by_key": {},  # key -> dict
    "sources": [],         # list[{path, name, kind, clips, presets}]
}

_CLOTH_CN_NAMES = {
    "FK_Skirt": "长裙",
    "FK_MidSkirt": "中裙",
    "FK_RearCape": "后纱披风",
    "FK_ShoulderCape": "肩披风",
    "FK_Sleeve_L": "左垂袖",
    "FK_Sleeve_R": "右垂袖",
    "FK_Belt": "腰带",
    "FK_Ponytail": "马尾",
}

_HIT_PAIR_CN_NAMES = {
    "Skirt_vs_LegsShoes": "长裙 × 腿鞋",
    "Skirt_vs_RearCape": "长裙 × 后纱",
    "ShoulderCape_vs_ArmsBody": "肩披风 × 手臂躯干",
    "MidSkirt_vs_Legs": "中裙 × 腿部",
}

COLOR_MODES = [
    ("PART_COLOR", "分件原色", "用区分明显的不同颜色显示各布料和身体部件，方便日常看轮廓和层次"),
    ("STRAIN", "拉伸/压扁图", "看布料是不是被扯太紧或挤成一团：蓝=被压扁，灰绿=自然，黄橙红=被拉扯过头"),
    ("LOCAL_RANGE", "限位锁死图", "看哪些点撞上了 Havok 限位笼：黄=拉到最远距离，青=压到底板，紫红=顶到天花板"),
    ("COLLISION", "碰撞接触图", "看哪些粒子本帧正被身体胶囊或地面顶开：橙红=身体碰撞体顶开，明绿=踩到地面"),
    ("JITTER", "微抖雷达图", "标出相邻帧速度突然掉头（折返超 110°）的抖动粒子，越亮偏紫说明抖得越厉害"),
    ("AB_DIFF", "A/B 差异图", "对比同拓扑 A/B 两版每个点的位置差：灰=0~3mm 几乎没变，绿黄=3~35mm，红=超 35mm 大变化"),
]

HEATMAP_TARGETS = [
    ("BOTH", "布面+模拟网", "同时把热力图涂到玩家看到的布面和隐藏的模拟粒子网格上"),
    ("DISPLAY", "仅展示布面", "只把热力图涂到展示布面上，画面更干净"),
    ("SIM", "仅模拟网", "只显示并着色底层物理粒子线框，方便看单个粒子的受力状态"),
]

AB_MODES = [
    ("GHOST_ALPHA", "半透明残影", "A 版正常实体显示，B 版原地叠一层半透明青色残影，最适合直观比对飘动差异"),
    ("WIRE_OVERLAY", "线框叠影", "A 版实体显示，B 版原地叠亮青色线框，回放最流畅（60fps 首选）"),
    ("SIDE_BY_SIDE", "左右并排", "把 A 版和 B 版沿左右方向分开并排播放，适合同时看整体轮廓与动作"),
    ("HIDDEN", "隐藏 B 版", "暂时收起 B 版，只专注看 A 版"),
]

VIS_HIDDEN_MODES = [
    ("HIDE", "硬件遮挡隐藏", "GPU 深度缓冲自动挡住被外层衣服/身体盖住的穿模，只亮当前镜头真能看到的双面穿模（零 CPU 开销）"),
    ("DIM", "被挡半透明暗灰", "被挡住的穿模以半透明暗灰留底复盘，当前镜头真能看到的穿模保持高亮深红/橙红"),
    ("XRAY", "透视全显", "忽略深度遮挡，把所有被检测出的穿模双面直接透视叠在最上层（查内部隐蔽穿透用）"),
]

_COLOR_LEGENDS = {
    "STRAIN": "图例：蓝=被压扁  灰绿=自然  黄→红=拉扯过狠",
    "LOCAL_RANGE": "图例：黄=拉到最远  青=碰底板  紫红=顶天花板",
    "COLLISION": "图例：橙红=被碰撞体顶开  明绿=地面顶起",
    "JITTER": "图例：黄→橙→紫红=帧间突然折返抖动越强",
    "AB_DIFF": "图例：灰=<3mm  绿黄=3~35mm  红=>35mm",
}


def _cloth_label(cname: str) -> str:
    cn = _CLOTH_CN_NAMES.get(cname, "")
    return f"{cn} ({cname})" if cn else cname


def _pair_label(pname: str) -> str:
    if pname in _HIT_PAIR_CN_NAMES:
        return _HIT_PAIR_CN_NAMES[pname]
    if "_vs_" in pname:
        left, right = pname.split("_vs_", 1)
        l_cn = _CLOTH_CN_NAMES.get(left, left)
        if right.lower() == "body":
            return f"{l_cn} × 身体"
        r_cn = _CLOTH_CN_NAMES.get(right, right)
        return f"{l_cn} × {r_cn}"
    return pname


# ===================== Animation Dictionary Manager (Stage 2) =====================

DICT_MODES = [
    ("CLIP", "单个动作", "从分类下拉里选一个具体动作并指定循环次数，手动点运行预览"),
    ("PRESET", "一键组合套", "直接运行整套多动作组合（如女爵跑闪一套、隐士施法一套、高危极限一套）"),
]


def _load_imported_dict_paths() -> list[str]:
    imp_f = _get_imported_list_file()
    if not imp_f.is_file():
        return []
    try:
        raw = json.loads(imp_f.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [str(p) for p in raw if isinstance(p, str) and p.strip()]
    except Exception:
        pass
    return []


def _save_imported_dict_paths(paths: list[str]):
    try:
        imp_f = _get_imported_list_file()
        imp_f.parent.mkdir(parents=True, exist_ok=True)
        imp_f.write_text(
            json.dumps(paths, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        pass


def _resolve_dict_path(raw: str, json_parent: Path, dict_anim_dir: Path | None) -> str:
    if not raw or not str(raw).strip():
        return ""
    s = str(raw).strip()
    p = Path(s)
    if p.is_absolute():
        if p.exists():
            return str(p)
        # Fallback by filename inside configured anim_dir
        cand_name = _get_anim_dir() / p.name
        if cand_name.exists():
            return str(cand_name)
        return str(p)
    anim_dir = _get_anim_dir()
    for base in (json_parent, dict_anim_dir, anim_dir, _DEFAULT_ANIM_DIR):
        if base is None:
            continue
        cand = (base / p).resolve()
        if cand.exists():
            return str(cand)
    # Fallback: if relative path pointed to ../nr_c0000_anims/xxx.anibnd.dcx from moved user_data_dir
    cand_leaf = (anim_dir / p.name).resolve()
    if cand_leaf.exists():
        return str(cand_leaf)
    return s


def _resolve_clip_spec_token(tok: str, json_parent: Path, dict_anim_dir: Path | None) -> str:
    s = tok.strip()
    trim_tail = ""
    at_idx = s.rfind("@")
    if at_idx > 0:
        at_val = s[at_idx + 1:].strip()
        if at_val.isdigit():
            trim_tail = f"@{at_val}"
            s = s[:at_idx].strip()
    loops_tail = ""
    last_colon = s.rfind(":")
    if last_colon > 1:
        tail = s[last_colon + 1:].strip()
        if tail.isdigit():
            loops_tail = f":{tail}"
            s = s[:last_colon].strip()
    suffix = f"{loops_tail}{trim_tail}"
    if "|" in s:
        arc_part, cid_part = s.rsplit("|", 1)
        resolved_arc = _resolve_dict_path(arc_part.strip(), json_parent, dict_anim_dir)
        return f"{resolved_arc}|{cid_part.strip()}{suffix}"
    if s.lower().endswith(".hkx"):
        resolved_hkx = _resolve_dict_path(s, json_parent, dict_anim_dir)
        return f"{resolved_hkx}{suffix}"
    # Bare clip id: check if dict knows its archive
    known = _ANIM_DB["clips_by_id"].get(s)
    if known and known.get("archive_resolved"):
        return f"{known['archive_resolved']}|{s}{suffix}"
    return f"{s}{suffix}"


def _ingest_one_anim_dict(json_path: Path, kind: str, src_idx: int):
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as e:
        return f"读取词典失败 {json_path.name}: {e}"
    if not isinstance(data, dict):
        return f"词典格式无效 {json_path.name}"

    json_parent = json_path.parent.resolve()
    raw_anim_dir = str(data.get("anim_dir", "") or "").strip()
    dict_anim_dir = (json_parent / raw_anim_dir).resolve() if raw_anim_dir else json_parent
    if not dict_anim_dir.exists():
        dict_anim_dir = _get_anim_dir()

    raw_skel = str(data.get("skeleton_archive", "") or "").strip()
    dict_skel = _resolve_dict_path(raw_skel, json_parent, dict_anim_dir) if raw_skel else ""
    src_name = str(data.get("name", "") or json_path.stem)

    existing_cat_ids = {c["id"] for c in _ANIM_DB["categories"]}
    fallback_cat_id = f"src_{src_idx}"
    cats_in = data.get("categories", [])
    if isinstance(cats_in, list):
        for c in cats_in:
            cid = str(c.get("id", "")).strip()
            cname = str(c.get("name", cid)).strip()
            if not cid:
                continue
            if kind != "builtin" and not cname.startswith("["):
                cname = f"[外部] {cname}"
            if cid not in existing_cat_ids:
                _ANIM_DB["categories"].append({
                    "id": cid,
                    "name": cname,
                    "kind": kind,
                    "source_path": str(json_path),
                })
                existing_cat_ids.add(cid)
            if fallback_cat_id == f"src_{src_idx}":
                fallback_cat_id = cid

    n_clips = 0
    clips_in = data.get("clips", [])
    if isinstance(clips_in, list):
        for idx_c, c in enumerate(clips_in):
            cid = str(c.get("id", "")).strip()
            if not cid:
                continue
            cat_id = str(c.get("category", "") or fallback_cat_id).strip()
            if cat_id not in existing_cat_ids:
                cat_lbl = f"[外部] {src_name}" if kind != "builtin" else src_name
                _ANIM_DB["categories"].append({
                    "id": cat_id,
                    "name": cat_lbl,
                    "kind": kind,
                    "source_path": str(json_path),
                })
                existing_cat_ids.add(cat_id)

            raw_arc = str(c.get("archive", "") or "").strip()
            arc_res = _resolve_dict_path(raw_arc, json_parent, dict_anim_dir) if raw_arc else ""
            raw_cskel = str(c.get("skeleton_archive", "") or "").strip()
            c_skel = _resolve_dict_path(raw_cskel, json_parent, dict_anim_dir) if raw_cskel else dict_skel
            cn_name = str(c.get("cn_name", "") or c.get("en_name", "") or cid).strip()
            en_name = str(c.get("en_name", "") or "").strip()
            note = str(c.get("note", "") or "").strip()
            loops = max(1, min(10, int(c.get("default_loops", 1) or 1)))

            key = cid if kind == "builtin" else f"ext{src_idx}_{idx_c}_{cid}"
            rec = {
                "key": key,
                "id": cid,
                "cn_name": cn_name,
                "en_name": en_name,
                "category": cat_id,
                "archive_raw": raw_arc,
                "archive_resolved": arc_res,
                "skeleton_archive": c_skel,
                "default_loops": loops,
                "note": note,
                "kind": kind,
                "source_name": src_name,
                "source_path": str(json_path),
            }
            _ANIM_DB["clips"].append(rec)
            _ANIM_DB["clips_by_key"][key] = rec
            if cid not in _ANIM_DB["clips_by_id"] or kind == "builtin":
                _ANIM_DB["clips_by_id"][cid] = rec
            _ANIM_DB["clips_by_cat"].setdefault(cat_id, []).append(rec)
            n_clips += 1

    n_presets = 0
    presets_in = data.get("presets", [])
    if isinstance(presets_in, list):
        for idx_p, pr in enumerate(presets_in):
            pid = str(pr.get("id", "") or f"preset_{idx_p}").strip()
            pname = str(pr.get("name", pid)).strip()
            if kind != "builtin" and not pname.startswith("["):
                pname = f"[外部] {pname}"
            pnote = str(pr.get("note", "") or "").strip()
            raw_list = pr.get("clips", [])
            if not isinstance(raw_list, list) or not raw_list:
                continue
            resolved_tokens = [_resolve_clip_spec_token(str(t), json_parent, dict_anim_dir) for t in raw_list]
            raw_pskel = str(pr.get("skeleton_archive", "") or "").strip()
            p_skel = _resolve_dict_path(raw_pskel, json_parent, dict_anim_dir) if raw_pskel else dict_skel
            pkey = pid if kind == "builtin" else f"ext{src_idx}_{pid}"
            prec = {
                "key": pkey,
                "id": pid,
                "name": pname,
                "note": pnote,
                "clips_spec": ";".join(resolved_tokens),
                "clip_count": len(resolved_tokens),
                "skeleton_archive": p_skel,
                "kind": kind,
                "source_name": src_name,
                "source_path": str(json_path),
            }
            _ANIM_DB["presets"].append(prec)
            _ANIM_DB["presets_by_key"][pkey] = prec
            n_presets += 1

    _ANIM_DB["sources"].append({
        "path": str(json_path),
        "name": src_name,
        "kind": kind,
        "clips": n_clips,
        "presets": n_presets,
    })
    return ""


def _reload_anim_dicts() -> list[str]:
    _ANIM_DB["categories"].clear()
    _ANIM_DB["clips"].clear()
    _ANIM_DB["clips_by_key"].clear()
    _ANIM_DB["clips_by_id"].clear()
    _ANIM_DB["clips_by_cat"].clear()
    _ANIM_DB["presets"].clear()
    _ANIM_DB["presets_by_key"].clear()
    _ANIM_DB["sources"].clear()
    _ENUM_CACHE.clear()

    warnings = []
    seen_paths = set()
    src_idx = 0

    if _BUILTIN_DICT.is_file():
        rp = str(_BUILTIN_DICT.resolve()).lower()
        seen_paths.add(rp)
        w = _ingest_one_anim_dict(_BUILTIN_DICT, "builtin", src_idx)
        if w:
            warnings.append(w)
        src_idx += 1

    custom_dir = _get_custom_dicts_dir()
    if custom_dir.is_dir():
        for fp in sorted(custom_dir.glob("*.json")):
            rp = str(fp.resolve()).lower()
            if rp in seen_paths:
                continue
            seen_paths.add(rp)
            w = _ingest_one_anim_dict(fp, "custom_dir", src_idx)
            if w:
                warnings.append(w)
            src_idx += 1

    valid_imported = []
    for raw_p in _load_imported_dict_paths():
        fp = Path(raw_p)
        if not fp.is_file():
            continue
        rp = str(fp.resolve()).lower()
        if rp in seen_paths:
            continue
        seen_paths.add(rp)
        w = _ingest_one_anim_dict(fp, "imported", src_idx)
        if w:
            warnings.append(w)
        else:
            valid_imported.append(str(fp.resolve()))
        src_idx += 1

    return warnings


def _clip_cn_label(clip_id: str) -> str:
    rec = _ANIM_DB["clips_by_id"].get(clip_id)
    if rec and rec.get("cn_name"):
        return f"{rec['cn_name']} ({clip_id})"
    return clip_id


def _enum_dict_categories(self, context):
    if not _ANIM_DB["categories"]:
        _reload_anim_dicts()
    items = []
    for c in _ANIM_DB["categories"]:
        cnt = len(_ANIM_DB["clips_by_cat"].get(c["id"], []))
        desc = f"包含 {cnt} 条动作（来源：{Path(c['source_path']).name}）"
        items.append((c["id"], f"{c['name']} ({cnt})", desc))
    if not items:
        items.append(("NONE", "（无可用分类）", "未找到 anim_dict.json"))
    _ENUM_CACHE["categories"] = items
    return items


def _enum_dict_clips(self, context):
    if not _ANIM_DB["categories"]:
        _reload_anim_dicts()
    cat_id = getattr(self, "qa_dict_category", "") if self is not None else ""
    clips = _ANIM_DB["clips_by_cat"].get(cat_id, [])
    if not clips and _ANIM_DB["categories"]:
        clips = _ANIM_DB["clips_by_cat"].get(_ANIM_DB["categories"][0]["id"], [])
    items = []
    for c in clips:
        tip = c["note"] or c["en_name"] or c["id"]
        if c["en_name"] and c["en_name"] not in tip:
            tip = f"{tip} [{c['en_name']}]"
        items.append((c["key"], f"{c['cn_name']} [{c['id']}]", tip))
    if not items:
        items.append(("NONE", "（该分类暂无动作）", "请切换其他分类或导入外部词典"))
    _ENUM_CACHE["clips"] = items
    return items


def _enum_dict_presets(self, context):
    if not _ANIM_DB["categories"]:
        _reload_anim_dicts()
    items = []
    for p in _ANIM_DB["presets"]:
        tip = p["note"] or f"包含 {p['clip_count']} 段动作组合"
        items.append((p["key"], p["name"], tip))
    if not items:
        items.append(("NONE", "（暂无组合预设）", "可在 anim_dict.json 或外部词典的 presets 中添加组合"))
    _ENUM_CACHE["presets"] = items
    return items


def _on_dict_category_change(self, context):
    global _SYNCING_DICT
    if _SYNCING_DICT or self is None:
        return
    clips = _ANIM_DB["clips_by_cat"].get(self.qa_dict_category, [])
    if clips:
        _SYNCING_DICT = True
        try:
            self.qa_dict_clip = clips[0]["key"]
            self.qa_dict_loops = int(clips[0]["default_loops"])
        except Exception:
            pass
        finally:
            _SYNCING_DICT = False


def _on_dict_clip_change(self, context):
    global _SYNCING_DICT
    if _SYNCING_DICT or self is None:
        return
    rec = _ANIM_DB["clips_by_key"].get(self.qa_dict_clip)
    if rec:
        _SYNCING_DICT = True
        try:
            self.qa_dict_loops = int(rec["default_loops"])
        except Exception:
            pass
        finally:
            _SYNCING_DICT = False


def _find_python_for_radar() -> str:
    cand = Path(sys.prefix) / "bin" / "python.exe"
    if cand.is_file():
        return str(cand)
    return "py"


def _run_cloth_qa_exe(
    parts_path: str,
    out_dir: Path,
    clips_spec: str,
    skel_path: str = "",
    cloth_filter: str = "",
    skip_static: bool = False,
    overrides: dict | None = None,
    run_radar: bool = False,
    static_cache_dir: Path | None = None,
    max_threads: int = 0,
) -> tuple[bool, str, float]:
    if not _RUNNER_EXE.is_file():
        return False, f"未找到高速求解器：{_RUNNER_EXE}", 0.0
    if not parts_path or not Path(parts_path).is_file():
        return False, f"找不到目标皮肤包（.partsbnd.dcx）：{parts_path}", 0.0

    # Clean stale meta/hit files so partial runs always write a fresh qa_meta.json / qa_hits_v2.bin
    out_dir.mkdir(parents=True, exist_ok=True)
    stale_names = ["qa_meta.json", "qa_partial.json"] if skip_static else ["qa_hit_vis.json", "qa_hits_v2.bin", "qa_report.json", "qa_partial.json", "pelvis_pos.f32"]
    if skip_static and run_radar:
        stale_names += ["qa_hits_v2.bin", "qa_report.json"]
    for stale in stale_names:
        sp = out_dir / stale
        if sp.is_file():
            try:
                sp.unlink()
            except Exception:
                pass

    cmd = [
        str(_RUNNER_EXE),
        "--parts", str(parts_path),
        "--anim-dir", str(_get_anim_dir()),
        "--out", str(out_dir),
        "--clips", clips_spec,
    ]
    cmd += _get_extra_runner_args()
    if skel_path and Path(skel_path).is_file():
        cmd += ["--skel", str(skel_path)]
    if cloth_filter:
        cmd += ["--cloth", cloth_filter]
    if skip_static:
        cmd.append("--skip-static")
    if max_threads > 0:
        cmd += ["--threads", str(int(max_threads))]
    if run_radar:
        cmd.append("--radar")
        if skip_static and static_cache_dir is not None and Path(static_cache_dir).is_dir():
            cmd += ["--static-cache-dir", str(static_cache_dir)]
    if overrides:
        for k, v in overrides.items():
            if v is not None:
                cmd += [k, str(v)]

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    t0 = time.time()
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=creationflags,
        timeout=180,
    )
    if proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip().splitlines()[-1]
        return False, f"求解失败：{err_msg}", time.time() - t0

    return True, "OK", time.time() - t0


def _run_cloth_qa_exe_pair(
    kwargs_a: dict, kwargs_b: dict
) -> tuple[tuple[bool, str, float], tuple[bool, str, float]]:
    """Run two independent ClothQaRunner.exe jobs concurrently (A/B) with balanced per-process CPU threads."""
    half_t = max(1, (os.cpu_count() or 4) // 2)
    ka = dict(kwargs_a)
    kb = dict(kwargs_b)
    ka.setdefault("max_threads", half_t)
    kb.setdefault("max_threads", half_t)
    with ThreadPoolExecutor(max_workers=2) as pool:
        fa = pool.submit(_run_cloth_qa_exe, **ka)
        fb = pool.submit(_run_cloth_qa_exe, **kb)
        return fa.result(), fb.result()


# ===================== Stage 3: Live Parameter Tuning & Zero-Flicker Hot-Patch =====================

def _on_tune_prop_change(self, context):
    """Strictly mark dirty only; NEVER launch background solver automatically."""
    if _SYNCING_TUNE:
        return
    scene = context.scene if (context and getattr(context, "scene", None)) else getattr(bpy.context, "scene", None)
    if scene is None:
        return
    state = _QA_CACHE.get(scene.name)
    if state is not None:
        state["tune_dirty"] = True


def _short_parts_label(parts_path: str) -> str:
    """Turn full .partsbnd.dcx path into a concise readable version tag like 'build_v27 · bd_m_5060'."""
    if not parts_path or not str(parts_path).strip():
        return "（未指定）"
    p = Path(str(parts_path).strip())
    stem = p.name
    for suf in (".partsbnd.dcx", ".partsbnd", ".dcx"):
        if stem.lower().endswith(suf):
            stem = stem[:-len(suf)]
            break
    parent = p.parent.name
    if parent.lower() in ("parts", "output", "work") and p.parent.parent.name:
        grand = p.parent.parent.name
        if grand.lower() in ("work", "output") and p.parent.parent.parent.name:
            folder = f"{p.parent.parent.parent.name}/{parent}"
        else:
            folder = f"{grand}/{parent}"
    else:
        folder = parent
    return f"{folder} · {stem}" if folder else stem


def _format_meta_overrides(ov: dict | None) -> str:
    """Format serialized ClothOverrides (PascalCase JSON) into concise Chinese tag."""
    if not ov or not isinstance(ov, dict):
        return ""
    parts = []
    tm_en = ov.get("TmEnable")
    tm_bl = ov.get("TmBlend")
    tm_min_b = ov.get("TmMinBlend")
    tm_max_b = ov.get("TmMaxBlend")
    tm_min_s = ov.get("TmMinSpeed")
    tm_max_s = ov.get("TmMaxSpeed")
    has_tm_curve = any(v is not None for v in (tm_min_b, tm_max_b, tm_min_s, tm_max_s))
    if tm_en is False:
        parts.append("TM=关")
    elif has_tm_curve:
        b0 = float(tm_min_b) if tm_min_b is not None else 0.0
        b1 = float(tm_max_b) if tm_max_b is not None else 0.65
        s0 = float(tm_min_s) if tm_min_s is not None else 0.0
        s1 = float(tm_max_s) if tm_max_s is not None else 7.0
        parts.append(f"TM={b0:.2f}→{b1:.2f}({s0:.1f}~{s1:.1f}m/s)")
    elif tm_en is True:
        parts.append(f"TM=开({float(tm_bl):.2f})" if tm_bl is not None else "TM=开")
    tm_rot_en = ov.get("TmRotEnable")
    if tm_rot_en is True:
        rb0 = float(ov.get("TmRotMinBlend")) if ov.get("TmRotMinBlend") is not None else 0.0
        rb1 = float(ov.get("TmRotMaxBlend")) if ov.get("TmRotMaxBlend") is not None else 0.60
        rs0 = float(ov.get("TmRotMinSpeed")) if ov.get("TmRotMinSpeed") is not None else 180.0
        rs1 = float(ov.get("TmRotMaxSpeed")) if ov.get("TmRotMaxSpeed") is not None else 720.0
        parts.append(f"旋随={rb0:.2f}→{rb1:.2f}({rs0:.0f}~{rs1:.0f}°/s)")
    elif tm_rot_en is False and tm_en is not False:
        parts.append("旋随=关")
    if ov.get("CollidersEnable") is False:
        parts.append("碰撞=关")
    if ov.get("LocalRangeEnable") is False:
        parts.append("限位=关")
    if ov.get("GravityScale") is not None:
        parts.append(f"重力×{float(ov['GravityScale']):.2f}")
    if ov.get("AirDrag") is not None:
        parts.append(f"风阻={float(ov['AirDrag']):.2f}")
    if ov.get("Damping") is not None:
        parts.append(f"阻尼={float(ov['Damping']):.3f}")
    if ov.get("SubSteps") is not None:
        parts.append(f"子步={int(ov['SubSteps'])}")
    return " · ".join(parts)


def _extract_authored_cloth_info(cl_meta: dict) -> dict | None:
    if "authoredDamping" not in cl_meta:
        return None
    return {
        "tm_enabled": bool(cl_meta.get("authoredTmEnabled", False)),
        "tm_trans_enabled": bool(cl_meta.get("authoredTmTransEnabled", cl_meta.get("authoredTmEnabled", False))),
        "tm_min_speed": float(cl_meta.get("authoredTmMinSpeed", 0.0)),
        "tm_max_speed": float(cl_meta.get("authoredTmMaxSpeed", 1.0)),
        "tm_blend": float(cl_meta.get("authoredTmBlend", 0.0)),
        "tm_min_blend": float(cl_meta.get("authoredTmMinBlend", 0.0)),
        "tm_rot_enabled": bool(cl_meta.get("authoredTmRotEnabled", False)),
        "tm_rot_min_speed": float(cl_meta.get("authoredTmRotMinSpeed", 180.0)),
        "tm_rot_max_speed": float(cl_meta.get("authoredTmRotMaxSpeed", 720.0)),
        "tm_rot_min_blend": float(cl_meta.get("authoredTmRotMinBlend", 0.0)),
        "tm_rot_max_blend": float(cl_meta.get("authoredTmRotMaxBlend", 0.60)),
        "damping": float(cl_meta.get("authoredDamping", 0.95)),
        "gravity_y": float(cl_meta.get("authoredGravityY", -9.81)),
        "substeps": int(cl_meta.get("authoredSubSteps", 1)),
        "solve_iters": int(cl_meta.get("authoredSolveIterations", 1)),
        "link_stiff": float(cl_meta.get("authoredLinkStiffMean", 0.0)),
        "bend_stiff": float(cl_meta.get("authoredBendStiffMean", 0.0)),
        "stretch_stiff": float(cl_meta.get("authoredStretchStiffMean", 0.0)),
        "lr_stiff": float(cl_meta.get("authoredLrStiff", 0.0)),
        "friction": float(cl_meta.get("authoredFrictionMean", 0.0)),
    }


def _fmt_lr_slice(vals: np.ndarray) -> str:
    """Format an array of LocalRange values (meters) into concise mm or '放开(无上限)'."""
    if vals.size == 0:
        return "无"
    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        return "未约束"
    unlim_hi = finite > 1e5
    unlim_lo = finite < -1e5
    if np.all(unlim_hi):
        return "放开(无上限)"
    if np.all(unlim_lo):
        return "放开(无下限)"
    normal = finite[(~unlim_hi) & (~unlim_lo)]
    parts = []
    if normal.size > 0:
        lo = float(normal.min()) * 1000.0
        hi = float(normal.max()) * 1000.0
        if abs(hi - lo) < 0.05:
            parts.append(f"{lo:+.1f}mm" if lo != 0 else "0.0mm")
        else:
            parts.append(f"{lo:+.1f}~{hi:+.1f}mm")
    if np.any(unlim_hi):
        parts.append("放开(无上限)")
    if np.any(unlim_lo):
        parts.append("放开(无下限)")
    return "/".join(parts)


def _capsule_dims_from_row(row: np.ndarray) -> tuple[float, float, float]:
    """Return (r_small_m, r_big_m, length_m) from a single collider row [type, ax,ay,az, bx,by,bz, rad]."""
    t = float(row[0])
    a = row[1:4]
    b = row[4:7]
    rad_b = float(row[7])
    if t >= 1.5:
        return float(t - 2.0), rad_b, float(np.linalg.norm(b - a))
    if t > 0.5:
        return rad_b, rad_b, float(np.linalg.norm(b - a))
    return rad_b, rad_b, 0.0


def _compute_ab_param_diff(state: dict, dir_b: Path, meta_b: dict) -> tuple[dict[str, list[str]], list[str]]:
    """Compute human-readable Simplified Chinese parameter diff between A (in state) and B (meta_b/dir_b)."""
    # 1. Panel override diff
    ov_a = state.get("overrides") or {}
    ov_b = meta_b.get("overrides") or {}
    override_lines: list[str] = []

    def _ov_bool(d, k, default_txt="默认"):
        v = d.get(k)
        if v is None:
            return default_txt
        return "开" if bool(v) else "关"

    def _fmt_tm_trans_ov(d):
        if d.get("TmEnable") is False:
            return "关"
        if any(d.get(k) is not None for k in ("TmMinBlend", "TmMaxBlend", "TmMinSpeed", "TmMaxSpeed")):
            b0 = float(d["TmMinBlend"]) if d.get("TmMinBlend") is not None else 0.0
            b1 = float(d["TmMaxBlend"]) if d.get("TmMaxBlend") is not None else 0.65
            s0 = float(d["TmMinSpeed"]) if d.get("TmMinSpeed") is not None else 0.0
            s1 = float(d["TmMaxSpeed"]) if d.get("TmMaxSpeed") is not None else 7.0
            return f"分级({b0:.2f}→{b1:.2f} @{s0:.1f}~{s1:.1f}m/s)"
        if d.get("TmEnable") is True:
            return f"开({float(d['TmBlend']):.2f})" if d.get("TmBlend") is not None else "开"
        return "默认"

    def _fmt_tm_rot_ov(d):
        if d.get("TmEnable") is False or d.get("TmRotEnable") is False:
            return "关"
        if d.get("TmRotEnable") is True or any(d.get(k) is not None for k in ("TmRotMinBlend", "TmRotMaxBlend", "TmRotMinSpeed", "TmRotMaxSpeed")):
            b0 = float(d["TmRotMinBlend"]) if d.get("TmRotMinBlend") is not None else 0.0
            b1 = float(d["TmRotMaxBlend"]) if d.get("TmRotMaxBlend") is not None else 0.60
            s0 = float(d["TmRotMinSpeed"]) if d.get("TmRotMinSpeed") is not None else 180.0
            s1 = float(d["TmRotMaxSpeed"]) if d.get("TmRotMaxSpeed") is not None else 720.0
            return f"开({b0:.2f}→{b1:.2f} @{s0:.0f}~{s1:.0f}°/s)"
        return "默认"

    tm_trans_keys = ("TmEnable", "TmBlend", "TmMinSpeed", "TmMaxSpeed", "TmMinBlend", "TmMaxBlend")
    if any(ov_a.get(k) != ov_b.get(k) for k in tm_trans_keys):
        ta, tb = _fmt_tm_trans_ov(ov_a), _fmt_tm_trans_ov(ov_b)
        if ta != tb:
            override_lines.append(f"TransferMotion 平移：{ta} → {tb}")
    tm_rot_keys = ("TmRotEnable", "TmRotMinSpeed", "TmRotMaxSpeed", "TmRotMinBlend", "TmRotMaxBlend")
    if any(ov_a.get(k) != ov_b.get(k) for k in tm_rot_keys):
        ra, rb = _fmt_tm_rot_ov(ov_a), _fmt_tm_rot_ov(ov_b)
        if ra != rb:
            override_lines.append(f"TransferMotion 旋转：{ra} → {rb}")
    if ov_a.get("CollidersEnable") != ov_b.get("CollidersEnable"):
        override_lines.append(f"身体碰撞体：{_ov_bool(ov_a, 'CollidersEnable')} → {_ov_bool(ov_b, 'CollidersEnable')}")
    if ov_a.get("LocalRangeEnable") != ov_b.get("LocalRangeEnable"):
        override_lines.append(f"LocalRange 限位：{_ov_bool(ov_a, 'LocalRangeEnable')} → {_ov_bool(ov_b, 'LocalRangeEnable')}")
    if ov_a.get("GravityScale") != ov_b.get("GravityScale"):
        ga = f"×{float(ov_a['GravityScale']):.2f}" if ov_a.get("GravityScale") is not None else "默认"
        gb = f"×{float(ov_b['GravityScale']):.2f}" if ov_b.get("GravityScale") is not None else "默认"
        override_lines.append(f"重力倍率：{ga} → {gb}")
    if ov_a.get("AirDrag") != ov_b.get("AirDrag"):
        da = f"{float(ov_a['AirDrag']):.2f}" if ov_a.get("AirDrag") is not None else "默认(0)"
        db = f"{float(ov_b['AirDrag']):.2f}" if ov_b.get("AirDrag") is not None else "默认(0)"
        override_lines.append(f"空气阻力：{da} → {db}")
    if ov_a.get("Damping") != ov_b.get("Damping"):
        xa = f"{float(ov_a['Damping']):.3f}" if ov_a.get("Damping") is not None else "默认"
        xb = f"{float(ov_b['Damping']):.3f}" if ov_b.get("Damping") is not None else "默认"
        override_lines.append(f"全局阻尼：{xa} → {xb}")
    if ov_a.get("SubSteps") != ov_b.get("SubSteps"):
        sa = str(int(ov_a["SubSteps"])) if ov_a.get("SubSteps") is not None else "默认"
        sb = str(int(ov_b["SubSteps"])) if ov_b.get("SubSteps") is not None else "默认"
        override_lines.append(f"求解子步：{sa} → {sb}")

    # 2. Per-cloth authored parameter, LocalRange & collider diff
    cloth_meta_a = state.get("cloth_meta_a", {})
    sim_by_cloth = {s["name"]: s for s in state.get("sims", [])}
    col_by_cloth = {c["name"]: c for c in state.get("colliders", [])}
    cloth_meta_b = {cl["name"]: cl for cl in meta_b.get("cloths", [])}
    nFb = int(meta_b.get("totalFrames", 1))

    diff_by_cloth: dict[str, list[str]] = {}
    for cname, cl_b in cloth_meta_b.items():
        cl_a = cloth_meta_a.get(cname)
        if cl_a is None:
            continue
        lines: list[str] = []

        # Topology / particles / radii
        if int(cl_a.get("numParticles", 0)) != int(cl_b.get("numParticles", 0)):
            lines.append(f"模拟粒子数：{cl_a['numParticles']} → {cl_b['numParticles']}")
        fa_cnt = len(cl_a.get("fixedParticles", []))
        fb_cnt = len(cl_b.get("fixedParticles", []))
        if fa_cnt != fb_cnt:
            lines.append(f"固定粒子数：{fa_cnt} → {fb_cnt}")

        def _med_pr(cl_m):
            fset = set(int(x) for x in cl_m.get("fixedParticles", []))
            rs = [float(r) for i, r in enumerate(cl_m.get("particleRadii", [])) if i not in fset and r > 0]
            return float(np.median(rs)) if rs else 0.0

        pra, prb = _med_pr(cl_a), _med_pr(cl_b)
        if abs(pra - prb) > 0.0002:
            lines.append(f"粒子半径：{pra * 1000:.1f} → {prb * 1000:.1f}mm")

        # Authored scalar physics parameters (when present on both)
        if "authoredDamping" in cl_a and "authoredDamping" in cl_b:
            tma_en = bool(cl_a.get("authoredTmEnabled", False))
            tmb_en = bool(cl_b.get("authoredTmEnabled", False))
            tma_bl = float(cl_a.get("authoredTmBlend", 0.0))
            tmb_bl = float(cl_b.get("authoredTmBlend", 0.0))
            tma_minb = float(cl_a.get("authoredTmMinBlend", tma_bl))
            tmb_minb = float(cl_b.get("authoredTmMinBlend", tmb_bl))
            tma_mins = float(cl_a.get("authoredTmMinSpeed", 0.0))
            tmb_mins = float(cl_b.get("authoredTmMinSpeed", 0.0))
            tma_maxs = float(cl_a.get("authoredTmMaxSpeed", 1.0))
            tmb_maxs = float(cl_b.get("authoredTmMaxSpeed", 1.0))
            if (
                tma_en != tmb_en
                or (tma_en and (
                    abs(tma_bl - tmb_bl) > 0.005
                    or abs(tma_minb - tmb_minb) > 0.005
                    or abs(tma_mins - tmb_mins) > 0.05
                    or abs(tma_maxs - tmb_maxs) > 0.05
                ))
            ):
                def _fmt_auth_tm(en, b0, b1, s0, s1):
                    if not en:
                        return "关"
                    if abs(b1 - b0) > 0.005:
                        return f"分级({b0:.2f}→{b1:.2f} @{s0:.1f}~{s1:.1f}m/s)"
                    return f"开({b1:.2f})"
                sa = _fmt_auth_tm(tma_en, tma_minb, tma_bl, tma_mins, tma_maxs)
                sb = _fmt_auth_tm(tmb_en, tmb_minb, tmb_bl, tmb_mins, tmb_maxs)
                lines.append(f"文件 TransferMotion：{sa} → {sb}")
            ra_en = bool(cl_a.get("authoredTmRotEnabled", False))
            rb_en = bool(cl_b.get("authoredTmRotEnabled", False))
            ra_b1 = float(cl_a.get("authoredTmRotMaxBlend", 0.0))
            rb_b1 = float(cl_b.get("authoredTmRotMaxBlend", 0.0))
            if ra_en != rb_en or (ra_en and abs(ra_b1 - rb_b1) > 0.005):
                sra = f"开({float(cl_a.get('authoredTmRotMinBlend', 0.0)):.2f}→{ra_b1:.2f})" if ra_en else "关"
                srb = f"开({float(cl_b.get('authoredTmRotMinBlend', 0.0)):.2f}→{rb_b1:.2f})" if rb_en else "关"
                lines.append(f"文件旋转随动：{sra} → {srb}")

            def _cmp_float(key, label, tol, fmt):
                if key in cl_a and key in cl_b:
                    va, vb = float(cl_a[key]), float(cl_b[key])
                    if abs(va - vb) > tol:
                        lines.append(f"{label}：{fmt.format(va)} → {fmt.format(vb)}")

            def _cmp_int(key, label):
                if key in cl_a and key in cl_b:
                    va, vb = int(cl_a[key]), int(cl_b[key])
                    if va != vb:
                        lines.append(f"{label}：{va} → {vb}")

            _cmp_float("authoredDamping", "全局阻尼", 0.0005, "{:.3f}")
            _cmp_float("authoredGravityY", "重力 Y", 0.05, "{:.1f}")
            _cmp_int("authoredSubSteps", "子步数")
            _cmp_int("authoredSolveIterations", "迭代数")
            _cmp_float("authoredLinkStiffMean", "拉压刚度均值", 0.005, "{:.2f}")
            _cmp_float("authoredBendStiffMean", "抗弯刚度均值", 0.005, "{:.2f}")
            _cmp_float("authoredStretchStiffMean", "防拉刚度均值", 0.005, "{:.2f}")
            _cmp_float("authoredLrStiff", "限位刚度", 0.005, "{:.2f}")
            _cmp_float("authoredFrictionMean", "碰撞摩擦", 0.005, "{:.2f}")

        # LocalRange per-particle limits diff
        sim_a = sim_by_cloth.get(cname)
        lra = sim_a.get("lr_limits") if sim_a else None
        lrb = None
        if cl_b.get("lrLimitsFile") and (dir_b / cl_b["lrLimitsFile"]).is_file():
            lrb = np.fromfile(dir_b / cl_b["lrLimitsFile"], dtype="<f4").reshape(int(cl_b["numParticles"]), 3)
        if lra is not None and lrb is not None and lra.shape == lrb.shape:
            for col_i, lr_lbl in ((0, "LR 底板(minN)"), (1, "LR 天花板(maxN)"), (2, "LR 球距(maxDist)")):
                va = lra[:, col_i]
                vb = lrb[:, col_i]
                both_nan = np.isnan(va) & np.isnan(vb)
                both_hi = (va > 1e5) & (vb > 1e5)
                both_lo = (va < -1e5) & (vb < -1e5)
                close = np.isfinite(va) & np.isfinite(vb) & (np.abs(va) <= 1e5) & (np.abs(vb) <= 1e5) & (np.abs(va - vb) < 1e-4)
                diff_idx = np.nonzero(~(both_nan | both_hi | both_lo | close))[0]
                if len(diff_idx) > 0:
                    lines.append(f"{lr_lbl}：{len(diff_idx)}粒 [{_fmt_lr_slice(va[diff_idx])} → {_fmt_lr_slice(vb[diff_idx])}]")

        # Collider names / enabled / frame-0 geometry diff
        names_a = list(cl_a.get("colliderNames", []))
        names_b = list(cl_b.get("colliderNames", []))
        en_a = list(cl_a.get("colliderEnabled", [True] * len(names_a)))
        en_b = list(cl_b.get("colliderEnabled", [True] * len(names_b)))
        set_a, set_b = set(names_a), set(names_b)
        added = [n for n in names_b if n not in set_a]
        removed = [n for n in names_a if n not in set_b]
        if added:
            lines.append(f"碰撞体新增：{', '.join(added[:3])}" + (f" 等{len(added)}个" if len(added) > 3 else ""))
        if removed:
            lines.append(f"碰撞体移除：{', '.join(removed[:3])}" + (f" 等{len(removed)}个" if len(removed) > 3 else ""))

        idx_a_map = {n: i for i, n in enumerate(names_a)}
        idx_b_map = {n: i for i, n in enumerate(names_b)}
        col_grp_a = col_by_cloth.get(cname)
        c_row_a0 = col_grp_a["data"][0] if (col_grp_a and col_grp_a.get("data") is not None and len(col_grp_a["data"]) > 0) else None
        c_row_b0 = None
        if cl_b.get("collidersFile") and (dir_b / cl_b["collidersFile"]).is_file() and len(names_b) > 0:
            raw_b = np.fromfile(dir_b / cl_b["collidersFile"], dtype="<f4", count=len(names_b) * 8)
            if raw_b.size == len(names_b) * 8:
                c_row_b0 = raw_b.reshape(len(names_b), 8)

        geom_diffs = []
        for nm in names_a:
            if nm not in idx_b_map:
                continue
            ia, ib = idx_a_map[nm], idx_b_map[nm]
            if ia < len(en_a) and ib < len(en_b) and bool(en_a[ia]) != bool(en_b[ib]):
                lines.append(f"碰撞体 {nm}：{'开' if en_a[ia] else '关'} → {'开' if en_b[ib] else '关'}")
            if c_row_a0 is not None and c_row_b0 is not None and ia < len(c_row_a0) and ib < len(c_row_b0):
                r1a, r2a, la = _capsule_dims_from_row(c_row_a0[ia])
                r1b, r2b, lb = _capsule_dims_from_row(c_row_b0[ib])
                d_r = max(abs(r1a - r1b), abs(r2a - r2b))
                d_l = abs(la - lb)
                if d_r > 0.0005 or d_l > 0.001:
                    seg = []
                    if d_r > 0.0005:
                        if abs(r1a - r2a) < 0.0005 and abs(r1b - r2b) < 0.0005:
                            seg.append(f"半径 {r1a*1000:.0f}→{r1b*1000:.0f}mm")
                        else:
                            seg.append(f"半径 {r1a*1000:.0f}/{r2a*1000:.0f}→{r1b*1000:.0f}/{r2b*1000:.0f}mm")
                    if d_l > 0.001:
                        seg.append(f"长 {la*1000:.0f}→{lb*1000:.0f}mm")
                    geom_diffs.append(f"胶囊 {nm}：{' · '.join(seg)}")

        if len(geom_diffs) <= 3:
            lines.extend(geom_diffs)
        else:
            lines.extend(geom_diffs[:2])
            lines.append(f"…另有 {len(geom_diffs) - 2} 根碰撞胶囊尺寸有变动")

        if lines:
            diff_by_cloth[cname] = lines

    return diff_by_cloth, override_lines


def _infer_clips_spec_from_state(state: dict) -> str:
    saved = (state.get("clips_spec") or "").strip()
    if saved:
        return saved
    clips = state.get("clips") or []
    if not clips:
        return "a000_020000:2,a000_023200:3,a000_027000:1,a000_050020:1"
    names = [c.get("name", "") for c in clips]
    frames = [int(c.get("frames", 0)) for c in clips]
    if names == ["a000_020000", "a000_023200", "a000_027000", "a000_050020"] and frames == [160, 102, 70, 164]:
        return "a000_020000:2;a000_023200:3;a000_027000:1;a000_050020:1"
    tokens = []
    if not _ANIM_DB["categories"]:
        _reload_anim_dicts()
    for c in clips:
        cid = str(c.get("name", "")).strip()
        if not cid:
            continue
        rec = _ANIM_DB["clips_by_id"].get(cid)
        loops = 1
        if rec:
            loops = int(rec.get("default_loops", 1))
            arc = rec.get("archive_resolved", "")
            if arc.lower().endswith(".hkx"):
                tokens.append(f"{arc}:{loops}")
            elif arc:
                tokens.append(f"{arc}|{cid}:{loops}")
            else:
                tokens.append(f"{cid}:{loops}")
        else:
            tokens.append(f"{cid}:1")
    return ";".join(tokens)


def _collect_tune_overrides(wm=None) -> dict[str, str]:
    src = wm if wm is not None else _get_wm()
    if src is None:
        return {}
    ov: dict[str, str] = {}
    tm_mode = getattr(src, "qa_tune_tm_mode", "AUTHORED")
    if tm_mode == "OFF":
        ov["--tm-enable"] = "0"
    elif tm_mode == "ON":
        ov["--tm-enable"] = "1"
        if bool(getattr(src, "qa_tune_tm_graded", False)):
            min_s = float(getattr(src, "qa_tune_tm_min_speed", 1.5))
            max_s = max(min_s, float(getattr(src, "qa_tune_tm_max_speed", 7.0)))
            min_b = float(getattr(src, "qa_tune_tm_min_blend", 0.10))
            max_b = float(getattr(src, "qa_tune_tm_max_blend", 0.65))
            ov["--tm-min-speed"] = f"{min_s:.2f}"
            ov["--tm-max-speed"] = f"{max_s:.2f}"
            ov["--tm-min-blend"] = f"{min_b:.3f}"
            ov["--tm-max-blend"] = f"{max_b:.3f}"
        else:
            ov["--tm-blend"] = f"{float(getattr(src, 'qa_tune_tm_blend', 0.50)):.3f}"
        if bool(getattr(src, "qa_tune_tm_rot_enable", False)):
            r_min_s = float(getattr(src, "qa_tune_tm_rot_min_speed", 180.0))
            r_max_s = max(r_min_s, float(getattr(src, "qa_tune_tm_rot_max_speed", 720.0)))
            r_min_b = float(getattr(src, "qa_tune_tm_rot_min_blend", 0.00))
            r_max_b = float(getattr(src, "qa_tune_tm_rot_max_blend", 0.65))
            ov["--tm-rot-enable"] = "1"
            ov["--tm-rot-min-speed"] = f"{r_min_s:.1f}"
            ov["--tm-rot-max-speed"] = f"{r_max_s:.1f}"
            ov["--tm-rot-min-blend"] = f"{r_min_b:.3f}"
            ov["--tm-rot-max-blend"] = f"{r_max_b:.3f}"
        else:
            ov["--tm-rot-enable"] = "0"
    if not bool(getattr(src, "qa_tune_col_enable", True)):
        ov["--colliders-enable"] = "0"
    if not bool(getattr(src, "qa_tune_lr_enable", True)):
        ov["--lr-enable"] = "0"
    g_scale = float(getattr(src, "qa_tune_gravity_scale", 1.0))
    if abs(g_scale - 1.0) > 1e-3:
        ov["--gravity-scale"] = f"{g_scale:.3f}"
    st_scale = float(getattr(src, "qa_tune_stretch_scale", 1.0))
    if abs(st_scale - 1.0) > 1e-3:
        ov["--stretch-scale"] = f"{st_scale:.3f}"
    bd_scale = float(getattr(src, "qa_tune_bend_scale", 1.0))
    if abs(bd_scale - 1.0) > 1e-3:
        ov["--bend-scale"] = f"{bd_scale:.3f}"
    lr_scale = float(getattr(src, "qa_tune_lr_scale", 1.0))
    if abs(lr_scale - 1.0) > 1e-3:
        ov["--lr-scale"] = f"{lr_scale:.3f}"
    air_drag = float(getattr(src, "qa_tune_air_drag", 0.0))
    if air_drag > 1e-4:
        ov["--air-drag"] = f"{air_drag:.3f}"
    if bool(getattr(src, "qa_tune_damping_override", False)):
        ov["--damping"] = f"{float(getattr(src, 'qa_tune_damping', 0.95)):.4f}"
    if bool(getattr(src, "qa_tune_substeps_override", False)):
        ov["--substeps"] = str(int(getattr(src, "qa_tune_substeps", 1)))
    return ov


def _format_overrides_summary(ov: dict[str, str] | None) -> str:
    if not ov:
        return "未调参（按文件默认）"
    parts = []
    if "--tm-enable" in ov:
        if ov["--tm-enable"] == "0":
            parts.append("TM=关")
        elif "--tm-min-blend" in ov or "--tm-max-blend" in ov:
            parts.append(
                f"TM={ov.get('--tm-min-blend', '0')}→{ov.get('--tm-max-blend', '0.65')}"
                f"({ov.get('--tm-min-speed', '1.5')}~{ov.get('--tm-max-speed', '7.0')}m/s)"
            )
        else:
            parts.append(f"TM=开({ov.get('--tm-blend', '默认')})")
    if ov.get("--tm-rot-enable") == "1":
        parts.append(
            f"旋随={ov.get('--tm-rot-min-blend', '0')}→{ov.get('--tm-rot-max-blend', '0.65')}"
            f"({ov.get('--tm-rot-min-speed', '180')}~{ov.get('--tm-rot-max-speed', '720')}°/s)"
        )
    if ov.get("--colliders-enable") == "0":
        parts.append("碰撞=关")
    if ov.get("--lr-enable") == "0":
        parts.append("限位=关")
    if "--gravity-scale" in ov:
        parts.append(f"重力×{ov['--gravity-scale']}")
    if "--stretch-scale" in ov:
        parts.append(f"拉伸×{ov['--stretch-scale']}")
    if "--bend-scale" in ov:
        parts.append(f"弯曲×{ov['--bend-scale']}")
    if "--lr-scale" in ov:
        parts.append(f"限位×{ov['--lr-scale']}")
    if "--air-drag" in ov:
        parts.append(f"风阻={ov['--air-drag']}")
    if "--damping" in ov:
        parts.append(f"阻尼={ov['--damping']}")
    if "--substeps" in ov:
        parts.append(f"子步={ov['--substeps']}")
    return " · ".join(parts) if parts else "未调参（按文件默认）"


def _hot_patch_cloths_from_dir(scene, state: dict, cache_dir: Path) -> tuple[bool, str, int]:
    """Zero-flicker in-place memory hot-patch for updated cloth domains."""
    meta_p = cache_dir / "qa_meta.json"
    if not meta_p.is_file():
        meta_p = cache_dir / "qa_partial.json"
    if not meta_p.is_file():
        return False, "未找到求解输出的 qa_meta.json", 0

    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    nF = int(meta["totalFrames"])
    if nF != state["totalFrames"]:
        return False, f"帧数不一致（新={nF} vs 当前={state['totalFrames']}）", 0

    mesh_by_cloth = {m["clothName"]: m for m in state["meshes"] if m["isCloth"]}
    sim_by_cloth = {s["name"]: s for s in state["sims"]}
    col_by_cloth = {c["name"]: c for c in state["colliders"]}
    ab = state.get("ab")

    patched = 0
    for m in meta.get("meshes", []):
        if not m.get("isCloth"):
            continue
        cname = m.get("clothName", "")
        rec = mesh_by_cloth.get(cname)
        if rec is None or int(m["numVerts"]) != rec["numVerts"]:
            continue
        nv = rec["numVerts"]
        verts = np.fromfile(cache_dir / m["vertsFile"], dtype="<f4").reshape(nF, nv, 3)
        rec["verts_bl"] = _flver_to_blender_coords(verts)
        if ab and cname in ab["by_cloth"]:
            ab_rec = ab["by_cloth"][cname]
            if ab_rec["numVerts"] == nv:
                n_min = min(nF, ab["totalFrames"])
                ab_diff = np.zeros((nF, nv), dtype=np.float32)
                ab_diff[:n_min] = np.linalg.norm(ab_rec["verts_bl"][:n_min] - rec["verts_bl"][:n_min], axis=-1)
                ab_rec["ab_diff"] = ab_diff
        patched += 1

    authored_map = state.setdefault("authored_by_cloth", {})
    cloth_meta_a = state.setdefault("cloth_meta_a", {})
    for cl in meta.get("cloths", []):
        cname = cl["name"]
        cloth_meta_a[cname] = cl
        ai = _extract_authored_cloth_info(cl)
        if ai is not None:
            authored_map[cname] = ai

        sim = sim_by_cloth.get(cname)
        if sim is not None:
            np_cnt = int(cl["numParticles"])
            sv = np.fromfile(cache_dir / cl["simVertsFile"], dtype="<f4").reshape(nF, np_cnt, 3)
            sv_bl = _flver_to_blender_coords(sv)
            sim["verts_bl"] = sv_bl
            fixed_list = [int(x) for x in cl.get("fixedParticles", [])]
            sim["jitter"] = _precompute_jitter(sv_bl, fixed_list)
            if cl.get("strainFile") and (cache_dir / cl["strainFile"]).is_file():
                sim["strain"] = np.fromfile(cache_dir / cl["strainFile"], dtype="<f4").reshape(nF, np_cnt, 2)
            if cl.get("flagsFile") and (cache_dir / cl["flagsFile"]).is_file():
                sim["flags"] = np.fromfile(cache_dir / cl["flagsFile"], dtype="u1").reshape(nF, np_cnt)
            if cl.get("depthFile") and (cache_dir / cl["depthFile"]).is_file():
                sim["depth"] = np.fromfile(cache_dir / cl["depthFile"], dtype="<f4").reshape(nF, np_cnt, 2)
            if cl.get("refFile") and (cache_dir / cl["refFile"]).is_file():
                ref_raw = np.fromfile(cache_dir / cl["refFile"], dtype="<f4").reshape(nF, np_cnt, 6)
                ref_bl = np.empty_like(ref_raw)
                ref_bl[..., 0:3] = _flver_to_blender_coords(ref_raw[..., 0:3])
                ref_bl[..., 3:6] = _flver_to_blender_coords(ref_raw[..., 3:6])
                sim["ref"] = ref_bl
            if cl.get("lrLimitsFile") and (cache_dir / cl["lrLimitsFile"]).is_file():
                sim["lr_limits"] = np.fromfile(cache_dir / cl["lrLimitsFile"], dtype="<f4").reshape(np_cnt, 3)

        col_grp = col_by_cloth.get(cname)
        if col_grp is not None:
            n_col = int(cl["numColliders"])
            if cl.get("collidersFile") and (cache_dir / cl["collidersFile"]).is_file():
                col_grp["data"] = np.fromfile(cache_dir / cl["collidersFile"], dtype="<f4").reshape(nF, n_col, 8)
            if cl.get("colHitFile") and (cache_dir / cl["colHitFile"]).is_file():
                col_grp["col_hits"] = np.fromfile(cache_dir / cl["colHitFile"], dtype="u1").reshape(nF, n_col)
            if "colliderEnabled" in cl:
                col_grp["enabled"] = [bool(x) for x in cl.get("colliderEnabled", [True] * n_col)]
            if "particleRadii" in cl:
                fixed_set = set(int(x) for x in cl.get("fixedParticles", []))
                radii = [float(r) for i, r in enumerate(cl.get("particleRadii", [])) if i not in fixed_set and r > 0]
                col_grp["med_pr"] = float(np.median(radii)) if radii else 0.0
            _sync_collider_group_meshes(col_grp)

    state["bvh_cache"] = None
    _GPU_BATCH_CACHE.pop(scene.name, None)
    if state.get("vis_scan") is not None:
        state["vis_scan"]["stale"] = True
    if (cache_dir / "qa_hits_v2.bin").is_file() or (cache_dir / "qa_hit_vis.json").is_file():
        mesh_data_by_idx = {int(m["meshIndex"]): (m["verts_bl"], m["tris"]) for m in state.get("meshes", [])}
        new_hits, new_rmeta = _load_qa_hits(cache_dir, meta, mesh_data_by_idx)
        state["hits"] = new_hits
        state["radar_meta"] = new_rmeta
    if meta.get("sourceParts"):
        state["source_parts"] = str(meta["sourceParts"])
    state["overrides"] = meta.get("overrides")
    state["tune_dirty"] = False
    if ab and ab.get("meta_b") and ab.get("qa_dir_b"):
        pdiff, odiff = _compute_ab_param_diff(state, Path(ab["qa_dir_b"]), ab["meta_b"])
        ab["param_diff_by_cloth"] = pdiff
        ab["override_diff_lines"] = odiff
        ab["source_parts_a"] = state.get("source_parts", "")
        ab["ver_a"] = _short_parts_label(ab["source_parts_a"])
        ab["ov_tag_a"] = _format_meta_overrides(state.get("overrides"))
    _refresh_qa_scene(scene, force=True)
    return True, "OK", patched


def _build_ab_run_plan(
    parts_a: str, preset: str, wm, fallback_parts_b: str = ""
) -> tuple[bool, str, dict]:
    """Build synchronized A/B solver parameters (parts paths, CLI overrides, labels) for a preset."""
    cur_ov = _collect_tune_overrides(wm) if wm is not None else {}
    parts_b = parts_a

    if preset == "OPT_CHAMPION":
        rank_use = int(_OPT_ACTIVE_AB_RANK or 2)
        run, ch, oerr = _get_selected_opt_run_and_champ(wm, rank_use)
        if oerr or not ch or not run:
            return False, oerr or "请先在第 5 面板选择有效的炼丹结果", {}
        ov_a = _opt_overrides_to_cli_dict(ch.get("overrides"))
        ov_b = {}
        label_a = f"冠军#{rank_use} {ch.get('role_title', '')} ({ch.get('id', '')})"
        label_b = "原文件默认"
        return True, "", {
            "preset": preset,
            "parts_a": parts_a,
            "parts_b": parts_a,
            "ov_a": ov_a,
            "ov_b": ov_b,
            "label_a": label_a,
            "label_b": label_b,
            "cloth_filter_override": str(run.get("cloth") or ""),
            "opt_run_key": str(run.get("key") or ""),
            "opt_rank": rank_use,
        }
    elif preset == "DUAL_PARTS":
        raw_b = getattr(wm, "qa_source_parts_b", "") if wm is not None else ""
        pb_clean = _clean_path(raw_b) or _clean_path(fallback_parts_b)
        parts_b = str(pb_clean) if pb_clean else ""
        if not parts_b or not Path(parts_b).is_file():
            return False, "请先在下方指定有效的 B 版皮肤包 (.partsbnd.dcx)", {}
        ov_a: dict[str, str] = {}
        ov_b: dict[str, str] = {}
        label_a = _short_parts_label(parts_a)
        label_b = _short_parts_label(parts_b)
    elif preset == "TUNE_VS_BASE":
        ov_a = dict(cur_ov)
        ov_b = {}
        label_a = "当前调参"
        label_b = "未调参"
    elif preset == "TM_ON_OFF":
        ov_a = dict(cur_ov)
        ov_a["--tm-enable"] = "1"
        if wm is None or getattr(wm, "qa_tune_tm_mode", "AUTHORED") != "ON":
            for k in ("--tm-blend", "--tm-min-speed", "--tm-max-speed", "--tm-min-blend", "--tm-max-blend",
                      "--tm-rot-enable", "--tm-rot-min-speed", "--tm-rot-max-speed", "--tm-rot-min-blend", "--tm-rot-max-blend"):
                ov_a.pop(k, None)
        ov_b = dict(cur_ov)
        for k in ("--tm-blend", "--tm-min-speed", "--tm-max-speed", "--tm-min-blend", "--tm-max-blend",
                  "--tm-rot-enable", "--tm-rot-min-speed", "--tm-rot-max-speed", "--tm-rot-min-blend", "--tm-rot-max-blend"):
            ov_b.pop(k, None)
        ov_b["--tm-enable"] = "0"
        label_a = "TM=开"
        label_b = "TM=关"
    elif preset == "TM_ROT_ON_OFF":
        r_min_s = float(getattr(wm, "qa_tune_tm_rot_min_speed", 180.0)) if wm is not None else 180.0
        r_max_s = max(r_min_s, float(getattr(wm, "qa_tune_tm_rot_max_speed", 720.0)) if wm is not None else 720.0)
        r_min_b = float(getattr(wm, "qa_tune_tm_rot_min_blend", 0.00)) if wm is not None else 0.00
        r_max_b = float(getattr(wm, "qa_tune_tm_rot_max_blend", 0.65)) if wm is not None else 0.65
        ov_a = dict(cur_ov)
        if ov_a.get("--tm-enable") == "0":
            ov_a.pop("--tm-enable", None)
        ov_a["--tm-enable"] = "1"
        ov_a["--tm-rot-enable"] = "1"
        ov_a["--tm-rot-min-speed"] = f"{r_min_s:.1f}"
        ov_a["--tm-rot-max-speed"] = f"{r_max_s:.1f}"
        ov_a["--tm-rot-min-blend"] = f"{r_min_b:.3f}"
        ov_a["--tm-rot-max-blend"] = f"{r_max_b:.3f}"
        ov_b = dict(cur_ov)
        for k in ("--tm-rot-min-speed", "--tm-rot-max-speed", "--tm-rot-min-blend", "--tm-rot-max-blend"):
            ov_b.pop(k, None)
        if ov_b.get("--tm-enable") == "0":
            ov_b.pop("--tm-enable", None)
        ov_b["--tm-rot-enable"] = "0"
        label_a = f"旋随=开({r_max_b:.2f})"
        label_b = "旋随=关"
    elif preset == "COL_ON_OFF":
        ov_a = dict(cur_ov)
        ov_a.pop("--colliders-enable", None)
        ov_b = dict(cur_ov)
        ov_b["--colliders-enable"] = "0"
        label_a = "碰撞=开"
        label_b = "碰撞=关"
    else:  # LR_ON_OFF
        ov_a = dict(cur_ov)
        ov_a.pop("--lr-enable", None)
        ov_b = dict(cur_ov)
        ov_b["--lr-enable"] = "0"
        label_a = "限位=开"
        label_b = "限位=关"

    return True, "", {
        "preset": preset,
        "parts_a": parts_a,
        "parts_b": parts_b,
        "ov_a": ov_a,
        "ov_b": ov_b,
        "label_a": label_a,
        "label_b": label_b,
    }


def _attach_ab_from_dir(
    scene,
    state: dict,
    dir_b: Path,
    label_a: str,
    label_b: str,
    ab_mode: str = "WIRE_OVERLAY",
    preset_id: str = "",
    cli_ov_a: dict | None = None,
    cli_ov_b: dict | None = None,
) -> tuple[bool, str, float]:
    """Attach or replace B comparison overlay in-place without clearing A scene."""
    meta_p = dir_b / "qa_meta.json"
    if not meta_p.is_file():
        meta_p = dir_b / "qa_partial.json"
    if not meta_p.is_file():
        return False, "未找到 B 版 qa_meta.json", 0.0

    meta_b = json.loads(meta_p.read_text(encoding="utf-8"))
    nFa = state["totalFrames"]
    nFb = int(meta_b["totalFrames"])
    warn = f"帧数不一致: A={nFa} vs B={nFb}" if nFb != nFa else ""

    col_ab = _clear_ab_collection(scene, recreate=True)

    mats = state["mats"]
    a_by_cloth = {m["clothName"]: m for m in state["meshes"] if m["isCloth"]}
    a_sim_by_cloth = {s["name"]: s for s in state.get("sims", [])}
    a_col_by_cloth = {c["name"]: c for c in state.get("colliders", [])}
    ab_meshes = []
    ab_by_cloth = {}
    ab_mesh_data_by_idx = {}
    peak_diff_mm = 0.0
    loaded_mesh_indices = set()

    for mb in meta_b.get("meshes", []):
        mi = int(mb["meshIndex"])
        nv = int(mb["numVerts"])
        nt = int(mb["numTris"])
        verts = np.fromfile(dir_b / mb["vertsFile"], dtype="<f4").reshape(nFb, nv, 3)
        verts_bl = _flver_to_blender_coords(verts)
        tris = np.fromfile(dir_b / mb["trisFile"], dtype="<i4").reshape(nt, 3)
        is_cloth = bool(mb["isCloth"])
        cname = mb.get("clothName", "")
        tag = cname if is_cloth else f"M{mi:02d}_{mb['material']}"
        obj_name = f"B_{tag}"
        orig_mat_name = _pick_material(mb, mats)
        init_rgba = (0.36, 0.38, 0.42, 1.0) if not is_cloth else (0.50, 0.52, 0.56, 1.0)
        obj = _create_mesh_obj(obj_name, verts_bl[0], tris, col_ab, "ab_ghost", init_rgba=init_rgba)

        ab_diff = None
        if is_cloth and cname in a_by_cloth:
            ma = a_by_cloth[cname]
            if ma["numVerts"] == nv:
                n_min = min(nFa, nFb)
                ab_diff = np.zeros((nFa, nv), dtype=np.float32)
                ab_diff[:n_min] = np.linalg.norm(verts_bl[:n_min] - ma["verts_bl"][:n_min], axis=-1)
                dm = float(ab_diff.max()) * 1000.0 if ab_diff.size else 0.0
                if dm > peak_diff_mm:
                    peak_diff_mm = dm

        rec = {
            "meshIndex": mi,
            "obj_name": obj.name,
            "isCloth": is_cloth,
            "clothName": cname,
            "numVerts": nv,
            "verts_bl": verts_bl,
            "tris": tris,
            "init_rgba": init_rgba,
            "orig_mat_name": orig_mat_name,
            "ab_diff": ab_diff,
            "dim_attr_applied": False,
            "was_dimmed": False,
            "hm_cleared": False,
        }
        ab_meshes.append(rec)
        ab_mesh_data_by_idx[mi] = (verts_bl, tris)
        loaded_mesh_indices.add(mi)
        if is_cloth:
            ab_by_cloth[cname] = rec

    # For --skip-static / single-cloth partial B caches, clone static body AND untouched
    # background cloth refs from A using native Mesh instancing (zero per-frame copy & half GPU VBO rebuild!)
    for ma in state["meshes"]:
        mi = int(ma["meshIndex"])
        if mi in loaded_mesh_indices:
            continue
        is_bg_cloth = bool(ma["isCloth"])
        obj_name = f"B_{ma['obj_name']}"
        ma_mat_name = ma.get("orig_mat_name", "body")
        obj_a = bpy.data.objects.get(ma["obj_name"])
        if obj_a is not None and obj_a.type == "MESH" and obj_a.data is not None:
            obj = bpy.data.objects.new(obj_name, obj_a.data)
            col_ab.objects.link(obj)
            shared_with_a = True
        else:
            obj = _create_mesh_obj(obj_name, ma["verts_bl"][0], ma["tris"], col_ab, ma_mat_name, init_rgba=ma["init_rgba"])
            shared_with_a = False
        rec_bg = {
            "meshIndex": mi,
            "obj_name": obj.name,
            "a_obj_name": ma["obj_name"],
            "shared_with_a": shared_with_a,
            "isCloth": is_bg_cloth,
            "isBgClone": is_bg_cloth,
            "clothName": ma.get("clothName", "") if is_bg_cloth else "",
            "numVerts": ma["numVerts"],
            "verts_bl": ma["verts_bl"],
            "tris": ma["tris"],
            "init_rgba": ma["init_rgba"],
            "orig_mat_name": ma_mat_name,
            "ab_diff": None,
            "dim_attr_applied": False,
            "was_dimmed": False,
            "hm_cleared": False,
        }
        ab_meshes.append(rec_bg)
        ab_mesh_data_by_idx[mi] = (ma["verts_bl"], ma["tris"])

    # Load B-side sims, telemetry, LR needles & colliders (plus background cloth mirrors for SIDE_BY_SIDE)
    sub_b_sim = _ensure_collection(scene, "07_AB_Sim", parent=col_ab)
    sub_b_lr = _ensure_collection(scene, "07_AB_LR", parent=col_ab)
    sub_b_col = _ensure_collection(scene, "07_AB_Col", parent=col_ab)
    sub_b_pr = _ensure_collection(scene, "07_AB_ColPR", parent=col_ab)

    ab_sims: list[dict] = []
    ab_colliders: list[dict] = []
    loaded_cloth_names: set[str] = set()

    for cl in meta_b.get("cloths", []):
        cname = cl["name"]
        loaded_cloth_names.add(cname)
        np_cnt = int(cl["numParticles"])
        nt_sim = int(cl["numSimTris"])
        sv_path = dir_b / cl["simVertsFile"]
        st_path = dir_b / cl["simTrisFile"]
        if sv_path.is_file() and st_path.is_file():
            sv = np.fromfile(sv_path, dtype="<f4").reshape(nFb, np_cnt, 3)
            sv_bl = _flver_to_blender_coords(sv)
            st = np.fromfile(st_path, dtype="<i4").reshape(nt_sim, 3)
            sim_obj = _create_mesh_obj(f"B_Sim_{cname}", sv_bl[0], st, sub_b_sim, mats["simwire"], init_rgba=(0.75, 0.75, 0.78, 1.0))
            sim_obj.display_type = "WIRE"
            sim_obj.color = (0.92, 0.92, 0.95, 1.0)
            sim_obj.hide_viewport = True
            sim_obj.hide_render = True

            fixed_list = [int(x) for x in cl.get("fixedParticles", [])]
            fixed_mask = np.zeros(np_cnt, dtype=bool)
            if fixed_list:
                fixed_mask[fixed_list] = True

            strain = flags = depth = ref_bl = col_hits = dispmap = lr_limits = None
            if cl.get("strainFile") and (dir_b / cl["strainFile"]).is_file():
                strain = np.fromfile(dir_b / cl["strainFile"], dtype="<f4").reshape(nFb, np_cnt, 2)
            if cl.get("flagsFile") and (dir_b / cl["flagsFile"]).is_file():
                flags = np.fromfile(dir_b / cl["flagsFile"], dtype="u1").reshape(nFb, np_cnt)
            if cl.get("depthFile") and (dir_b / cl["depthFile"]).is_file():
                depth = np.fromfile(dir_b / cl["depthFile"], dtype="<f4").reshape(nFb, np_cnt, 2)
            if cl.get("refFile") and (dir_b / cl["refFile"]).is_file():
                ref_raw = np.fromfile(dir_b / cl["refFile"], dtype="<f4").reshape(nFb, np_cnt, 6)
                ref_bl = np.empty_like(ref_raw)
                ref_bl[..., 0:3] = _flver_to_blender_coords(ref_raw[..., 0:3])
                ref_bl[..., 3:6] = _flver_to_blender_coords(ref_raw[..., 3:6])
            if cl.get("colHitFile") and (dir_b / cl["colHitFile"]).is_file():
                col_hits = np.fromfile(dir_b / cl["colHitFile"], dtype="u1").reshape(nFb, int(cl["numColliders"]))
            if cl.get("dispMapFile"):
                dispmap = _load_dispmap(dir_b / cl["dispMapFile"])
            if cl.get("lrLimitsFile") and (dir_b / cl["lrLimitsFile"]).is_file():
                lr_limits = np.fromfile(dir_b / cl["lrLimitsFile"], dtype="<f4").reshape(np_cnt, 3)

            jitter = _precompute_jitter(sv_bl, fixed_list)
            n_me = bpy.data.meshes.new(f"B_LRNeedle_{cname}")
            n_obj = bpy.data.objects.new(f"B_LRNeedle_{cname}", n_me)
            _set_mat_slot0(n_obj, "lr_needle")
            n_obj.display_type = "WIRE"
            n_obj.color = (1.00, 0.18, 0.92, 1.0)
            n_obj.show_in_front = True
            n_obj.hide_viewport = True
            n_obj.hide_render = True
            sub_b_lr.objects.link(n_obj)

            ab_sims.append({
                "name": cname,
                "isBgClone": False,
                "obj_name": sim_obj.name,
                "needle_obj_name": n_obj.name,
                "verts_bl": sv_bl,
                "sim_tris": st,
                "fixed_mask": fixed_mask,
                "strain": strain,
                "flags": flags,
                "depth": depth,
                "ref": ref_bl,
                "lr_limits": lr_limits,
                "dispmap": dispmap,
                "jitter": jitter,
                "hm_cleared": False,
            })

            n_col = int(cl.get("numColliders", 0))
            col_file = cl.get("collidersFile", "")
            if n_col > 0 and col_file and (dir_b / col_file).is_file():
                c_raw = np.fromfile(dir_b / col_file, dtype="<f4").reshape(nFb, n_col, 8)
                radii = [float(r) for i, r in enumerate(cl.get("particleRadii", [])) if not fixed_mask[i] and r > 0]
                med_pr = float(np.median(radii)) if radii else 0.0
                enabled_list = [bool(x) for x in cl.get("colliderEnabled", [True] * n_col)]
                default_vis = a_col_by_cloth[cname]["default_vis"] if cname in a_col_by_cloth else (cname in {"FK_Skirt", "FK_ShoulderCape"})
                raw_col_names = list(cl.get("colliderNames", [f"{cname}_Col{ci}" for ci in range(n_col)]))
                col_grp_b = _create_collider_group_objs(
                    cname=cname,
                    c_raw=c_raw,
                    col_hits=col_hits,
                    enabled_list=enabled_list,
                    med_pr=med_pr,
                    default_vis=default_vis,
                    raw_col_names=raw_col_names,
                    sub_col=sub_b_col,
                    sub_pr=sub_b_pr,
                    name_prefix="B_",
                    is_bg_clone=False,
                )
                ab_colliders.append(col_grp_b)

    # Mirror untouched background cloths from A so SIDE_BY_SIDE has full colliders/heatmaps/needles on B too
    for sa in state.get("sims", []):
        cname = sa["name"]
        if cname in loaded_cloth_names:
            continue
        sim_obj = _create_mesh_obj(f"B_Sim_{cname}", sa["verts_bl"][0], sa["sim_tris"], sub_b_sim, mats["simwire"], init_rgba=(0.75, 0.75, 0.78, 1.0))
        sim_obj.display_type = "WIRE"
        sim_obj.color = (0.92, 0.92, 0.95, 1.0)
        sim_obj.hide_viewport = True
        sim_obj.hide_render = True
        n_me = bpy.data.meshes.new(f"B_LRNeedle_{cname}")
        n_obj = bpy.data.objects.new(f"B_LRNeedle_{cname}", n_me)
        _set_mat_slot0(n_obj, "lr_needle")
        n_obj.display_type = "WIRE"
        n_obj.color = (1.00, 0.18, 0.92, 1.0)
        n_obj.show_in_front = True
        n_obj.hide_viewport = True
        n_obj.hide_render = True
        sub_b_lr.objects.link(n_obj)
        ab_sims.append({
            "name": cname,
            "isBgClone": True,
            "obj_name": sim_obj.name,
            "needle_obj_name": n_obj.name,
            "verts_bl": sa["verts_bl"],
            "sim_tris": sa["sim_tris"],
            "fixed_mask": sa["fixed_mask"],
            "strain": sa["strain"],
            "flags": sa["flags"],
            "depth": sa["depth"],
            "ref": sa["ref"],
            "lr_limits": sa["lr_limits"],
            "dispmap": sa["dispmap"],
            "jitter": sa["jitter"],
            "hm_cleared": False,
        })

    for ca in state.get("colliders", []):
        cname = ca["name"]
        if cname in loaded_cloth_names:
            continue
        col_grp_bg = _create_collider_group_objs(
            cname=cname,
            c_raw=ca["data"],
            col_hits=ca["col_hits"],
            enabled_list=list(ca["enabled"]),
            med_pr=float(ca.get("med_pr", 0.0)),
            default_vis=bool(ca.get("default_vis", False)),
            raw_col_names=list(ca.get("raw_names") or ca.get("obj_names", [])),
            sub_col=sub_b_col,
            sub_pr=sub_b_pr,
            name_prefix="B_",
            is_bg_clone=True,
        )
        ab_colliders.append(col_grp_bg)

    ab_hits, ab_radar_meta = _load_qa_hits(dir_b, meta_b, ab_mesh_data_by_idx)

    wm = _get_wm()
    src_a = state.get("source_parts", "") or str(getattr(scene, "qa_source_parts", "") or "")
    src_b = str(meta_b.get("sourceParts", "") or "")
    if src_b and wm is not None and not getattr(wm, "qa_source_parts_b", ""):
        wm.qa_source_parts_b = src_b
    ver_a = _short_parts_label(src_a) if src_a else label_a
    ver_b = _short_parts_label(src_b) if src_b else label_b
    ov_tag_a = _format_meta_overrides(state.get("overrides"))
    ov_tag_b = _format_meta_overrides(meta_b.get("overrides"))
    pdiff, odiff = _compute_ab_param_diff(state, dir_b, meta_b)

    state["ab"] = {
        "preset": preset_id or "",
        "qa_dir_b": str(dir_b),
        "meta_b": meta_b,
        "source_parts_a": src_a,
        "source_parts_b": src_b,
        "ver_a": ver_a,
        "ver_b": ver_b,
        "ov_tag_a": ov_tag_a,
        "ov_tag_b": ov_tag_b,
        "label_a": label_a,
        "label_b": label_b,
        "cli_ov_a": dict(cli_ov_a) if cli_ov_a is not None else None,
        "cli_ov_b": dict(cli_ov_b) if cli_ov_b is not None else None,
        "param_diff_by_cloth": pdiff,
        "override_diff_lines": odiff,
        "totalFrames": nFb,
        "warning": warn,
        "meshes": ab_meshes,
        "by_cloth": ab_by_cloth,
        "sims": ab_sims,
        "colliders": ab_colliders,
        "hits": ab_hits,
        "radar_meta": ab_radar_meta,
    }
    _GPU_BATCH_CACHE.pop(scene.name, None)
    scene.qa_ab_mode = ab_mode
    _refresh_qa_scene(scene, force=True)
    return True, "OK", peak_diff_mm


def _clone_ab_shallow(ab: dict | None) -> dict | None:
    if not ab:
        return None
    ab_c = dict(ab)
    meshes_c = [dict(r) for r in ab.get("meshes", [])]
    ab_c["meshes"] = meshes_c
    ab_c["by_cloth"] = {r["clothName"]: r for r in meshes_c if r.get("isCloth")}
    if isinstance(ab.get("sims"), list):
        ab_c["sims"] = [dict(s) for s in ab["sims"]]
    if isinstance(ab.get("colliders"), list):
        cols_c = []
        for c in ab["colliders"]:
            cc = dict(c)
            if isinstance(c.get("enabled"), list):
                cc["enabled"] = list(c["enabled"])
            if isinstance(c.get("dims"), list):
                cc["dims"] = list(c["dims"])
            if isinstance(c.get("raw_names"), list):
                cc["raw_names"] = list(c["raw_names"])
            if isinstance(c.get("obj_names"), list):
                cc["obj_names"] = list(c["obj_names"])
            if isinstance(c.get("pr_obj_names"), list):
                cc["pr_obj_names"] = list(c["pr_obj_names"])
            cols_c.append(cc)
        ab_c["colliders"] = cols_c
    if isinstance(ab.get("hits"), list):
        ab_c["hits"] = list(ab["hits"])
    if isinstance(ab.get("radar_meta"), dict):
        ab_c["radar_meta"] = dict(ab["radar_meta"])
    if isinstance(ab.get("cli_ov_a"), dict):
        ab_c["cli_ov_a"] = dict(ab["cli_ov_a"])
    if isinstance(ab.get("cli_ov_b"), dict):
        ab_c["cli_ov_b"] = dict(ab["cli_ov_b"])
    if isinstance(ab.get("param_diff_by_cloth"), dict):
        ab_c["param_diff_by_cloth"] = {k: list(v) for k, v in ab["param_diff_by_cloth"].items()}
    if isinstance(ab.get("override_diff_lines"), list):
        ab_c["override_diff_lines"] = list(ab["override_diff_lines"])
    return ab_c


def _record_qa_snapshot(scene, state: dict, wm=None, bump_rev: bool = True) -> int:
    """Save a copy-on-write snapshot of current cloth/A-B arrays + WM UI state (bounded to 10 steps)."""
    if scene is None or state is None:
        return 0
    if bump_rev:
        rev_id = int(state.get("next_rev_id", 1))
        state["next_rev_id"] = rev_id + 1
    else:
        rev_id = int(state.get("active_rev_id", 1))
        if rev_id <= 0:
            rev_id = 1
            state["next_rev_id"] = max(2, int(state.get("next_rev_id", 2)))
    state["active_rev_id"] = rev_id
    state["history_notice"] = ""
    scene.qa_state_session_id = int(state.get("session_id", 0))
    scene.qa_state_rev_id = rev_id

    snap = {
        "rev_id": rev_id,
        "meshes_by_name": {
            m["obj_name"]: {"verts_bl": m["verts_bl"], "numVerts": m["numVerts"]}
            for m in state.get("meshes", [])
        },
        "sims_by_name": {
            s["name"]: {
                "verts_bl": s["verts_bl"],
                "jitter": s["jitter"],
                "strain": s["strain"],
                "flags": s["flags"],
                "depth": s["depth"],
                "ref": s["ref"],
                "lr_limits": s["lr_limits"],
            }
            for s in state.get("sims", [])
        },
        "colliders_by_name": {
            c["name"]: {
                "data": c["data"],
                "col_hits": c["col_hits"],
                "enabled": list(c.get("enabled", [])),
                "med_pr": float(c.get("med_pr", 0.0)),
            }
            for c in state.get("colliders", [])
        },
        "hits": list(state.get("hits", [])),
        "radar_meta": dict(state.get("radar_meta") or {}),
        "ab": _clone_ab_shallow(state.get("ab")),
        "source_parts": state.get("source_parts", ""),
        "overrides": dict(state["overrides"]) if isinstance(state.get("overrides"), dict) else state.get("overrides"),
        "active_cli_overrides": dict(state.get("active_cli_overrides") or {}),
        "authored_by_cloth": dict(state.get("authored_by_cloth", {})),
        "cloth_meta_a": dict(state.get("cloth_meta_a", {})),
        "wm_tune": _capture_wm_tune_state(wm if wm is not None else _get_wm()),
        "tune_status": _TUNE_LAST_STATUS,
    }
    hist = state.setdefault("history", {})
    order = state.setdefault("history_order", [])
    hist[rev_id] = snap
    if rev_id in order:
        order.remove(rev_id)
    order.append(rev_id)
    while len(order) > _QA_HISTORY_MAX_STEPS:
        evict = order.pop(0)
        hist.pop(evict, None)
    return rev_id


def _ensure_ab_meshes_present(scene, ab: dict):
    """Safety net: if Blender Undo or manual deletion left any B_* mesh/sim/collider missing/mismatched, rebuild cleanly."""
    if not ab:
        return
    col_ab = _ensure_collection(scene, "07_AB_Compare_B")
    sub_b_sim = _ensure_collection(scene, "07_AB_Sim", parent=col_ab)
    sub_b_lr = _ensure_collection(scene, "07_AB_LR", parent=col_ab)
    sub_b_col = _ensure_collection(scene, "07_AB_Col", parent=col_ab)
    sub_b_pr = _ensure_collection(scene, "07_AB_ColPR", parent=col_ab)

    expected_names = {r["obj_name"] for r in ab.get("meshes", [])}
    for s in ab.get("sims", []):
        if s.get("obj_name"):
            expected_names.add(s["obj_name"])
        if s.get("needle_obj_name"):
            expected_names.add(s["needle_obj_name"])
    for cg in ab.get("colliders", []):
        for nm in cg.get("obj_names", []):
            if nm:
                expected_names.add(nm)
        for nm in cg.get("pr_obj_names", []):
            if nm:
                expected_names.add(nm)

    for grp_col in (col_ab, sub_b_sim, sub_b_lr, sub_b_col, sub_b_pr):
        for old_obj in list(grp_col.objects):
            if old_obj.name not in expected_names:
                old_me = old_obj.data if old_obj.type == "MESH" else None
                bpy.data.objects.remove(old_obj, do_unlink=True)
                if old_me is not None and old_me.users == 0:
                    try:
                        bpy.data.meshes.remove(old_me)
                    except Exception:
                        pass

    for rec in ab.get("meshes", []):
        obj = bpy.data.objects.get(rec["obj_name"])
        if rec.get("shared_with_a") and rec.get("a_obj_name"):
            obj_a = bpy.data.objects.get(rec["a_obj_name"])
            if obj_a is not None and obj_a.type == "MESH" and obj_a.data is not None:
                if obj is None or obj.type != "MESH":
                    if obj is not None:
                        bpy.data.objects.remove(obj, do_unlink=True)
                    obj = bpy.data.objects.new(rec["obj_name"], obj_a.data)
                    col_ab.objects.link(obj)
                elif obj.data != obj_a.data:
                    old_me = obj.data
                    obj.data = obj_a.data
                    if old_me is not None and old_me.users == 0:
                        try:
                            bpy.data.meshes.remove(old_me)
                        except Exception:
                            pass
                rec["dim_attr_applied"] = False
                rec["hm_cleared"] = False
                continue
        need_build = (
            obj is None
            or obj.type != "MESH"
            or obj.data is None
            or len(obj.data.vertices) != int(rec["numVerts"])
        )
        if need_build and rec.get("tris") is not None:
            if obj is not None:
                old_me = obj.data if obj.type == "MESH" else None
                bpy.data.objects.remove(obj, do_unlink=True)
                if old_me is not None and old_me.users == 0:
                    try:
                        bpy.data.meshes.remove(old_me)
                    except Exception:
                        pass
            mat_key = "ab_ghost" if rec.get("isCloth") else rec.get("orig_mat_name", "body")
            init_rgba = rec.get("init_rgba", (0.50, 0.52, 0.56, 1.0))
            _create_mesh_obj(rec["obj_name"], rec["verts_bl"][0], rec["tris"], col_ab, mat_key, init_rgba=init_rgba)
        rec["dim_attr_applied"] = False
        rec["hm_cleared"] = False

    for sim in ab.get("sims", []):
        sobj = bpy.data.objects.get(sim.get("obj_name", ""))
        need_s = (
            sobj is None
            or sobj.type != "MESH"
            or sobj.data is None
            or len(sobj.data.vertices) != len(sim["verts_bl"][0])
        )
        if need_s and sim.get("sim_tris") is not None:
            if sobj is not None:
                old_me = sobj.data if sobj.type == "MESH" else None
                bpy.data.objects.remove(sobj, do_unlink=True)
                if old_me is not None and old_me.users == 0:
                    try:
                        bpy.data.meshes.remove(old_me)
                    except Exception:
                        pass
            sobj = _create_mesh_obj(sim["obj_name"], sim["verts_bl"][0], sim["sim_tris"], sub_b_sim, "simwire", init_rgba=(0.75, 0.75, 0.78, 1.0))
            sobj.display_type = "WIRE"
            sobj.color = (0.92, 0.92, 0.95, 1.0)
            sobj.hide_viewport = True
            sobj.hide_render = True
        sim["hm_cleared"] = False

        n_nm = sim.get("needle_obj_name", "")
        if n_nm:
            nobj = bpy.data.objects.get(n_nm)
            if nobj is None or nobj.type != "MESH" or nobj.data is None:
                if nobj is not None:
                    bpy.data.objects.remove(nobj, do_unlink=True)
                n_me = bpy.data.meshes.new(n_nm)
                nobj = bpy.data.objects.new(n_nm, n_me)
                _set_mat_slot0(nobj, "lr_needle")
                nobj.display_type = "WIRE"
                nobj.color = (1.00, 0.18, 0.92, 1.0)
                nobj.show_in_front = True
                nobj.hide_viewport = True
                nobj.hide_render = True
                sub_b_lr.objects.link(nobj)

    for col_grp in ab.get("colliders", []):
        c_data = col_grp.get("data")
        if c_data is None or c_data.ndim < 2 or c_data.shape[0] == 0:
            continue
        n_col = int(c_data.shape[1])
        med_pr = float(col_grp.get("med_pr", 0.0))
        missing_any = False
        if len(col_grp.get("obj_names", [])) != n_col:
            missing_any = True
        else:
            for ci, nm in enumerate(col_grp.get("obj_names", [])):
                o = bpy.data.objects.get(nm)
                if o is None or o.type != "MESH" or o.data is None:
                    missing_any = True
                    break
                pr_nm = col_grp["pr_obj_names"][ci] if ci < len(col_grp.get("pr_obj_names", [])) else ""
                if med_pr > 1e-4 and pr_nm and bpy.data.objects.get(pr_nm) is None:
                    missing_any = True
                    break
        if missing_any:
            for nm in list(col_grp.get("obj_names", [])) + list(col_grp.get("pr_obj_names", [])):
                o = bpy.data.objects.get(nm) if nm else None
                if o is not None:
                    old_me = o.data if o.type == "MESH" else None
                    bpy.data.objects.remove(o, do_unlink=True)
                    if old_me is not None and old_me.users == 0:
                        try:
                            bpy.data.meshes.remove(old_me)
                        except Exception:
                            pass
            rebuilt = _create_collider_group_objs(
                cname=col_grp["name"],
                c_raw=c_data,
                col_hits=col_grp.get("col_hits"),
                enabled_list=list(col_grp.get("enabled", [True] * n_col)),
                med_pr=med_pr,
                default_vis=bool(col_grp.get("default_vis", False)),
                raw_col_names=list(col_grp.get("raw_names") or [f"{col_grp['name']}_Col{ci}" for ci in range(n_col)]),
                sub_col=sub_b_col,
                sub_pr=sub_b_pr,
                name_prefix="B_",
                is_bg_clone=bool(col_grp.get("isBgClone", False)),
            )
            col_grp.update(rebuilt)
        else:
            _sync_collider_group_meshes(col_grp)


def _restore_qa_snapshot(scene, state: dict, target_rev: int) -> bool:
    """Restore cloth arrays, A/B overlay state, and WM tuning controls from copy-on-write snapshot."""
    global _TUNE_LAST_STATUS
    snap = state.get("history", {}).get(target_rev)
    if snap is None:
        return False

    m_map = snap.get("meshes_by_name", {})
    for m in state.get("meshes", []):
        rec = m_map.get(m["obj_name"])
        if rec is not None:
            m["verts_bl"] = rec["verts_bl"]
            m["numVerts"] = rec["numVerts"]
        m["dim_attr_applied"] = False
        m["hm_cleared"] = False

    s_map = snap.get("sims_by_name", {})
    for s in state.get("sims", []):
        rec = s_map.get(s["name"])
        if rec is not None:
            s["verts_bl"] = rec["verts_bl"]
            s["jitter"] = rec["jitter"]
            s["strain"] = rec["strain"]
            s["flags"] = rec["flags"]
            s["depth"] = rec["depth"]
            s["ref"] = rec["ref"]
            s["lr_limits"] = rec["lr_limits"]
        s["hm_cleared"] = False

    c_map = snap.get("colliders_by_name", {})
    for c in state.get("colliders", []):
        rec = c_map.get(c["name"])
        if rec is not None:
            c["data"] = rec["data"]
            c["col_hits"] = rec["col_hits"]
            if "enabled" in rec:
                c["enabled"] = list(rec["enabled"])
            if "med_pr" in rec:
                c["med_pr"] = float(rec["med_pr"])
            _sync_collider_group_meshes(c)

    if "hits" in snap:
        state["hits"] = list(snap["hits"])
    if "radar_meta" in snap:
        state["radar_meta"] = dict(snap["radar_meta"])
    if state.get("vis_scan") is not None:
        state["vis_scan"]["stale"] = (int(state["vis_scan"].get("rev_id", -1)) != int(target_rev))
    _GPU_BATCH_CACHE.pop(scene.name, None)

    restored_ab = _clone_ab_shallow(snap.get("ab"))
    state["ab"] = restored_ab
    if restored_ab is not None:
        _ensure_ab_meshes_present(scene, restored_ab)
    else:
        _clear_ab_collection(scene, recreate=False)

    state["source_parts"] = snap.get("source_parts", state.get("source_parts", ""))
    ov_snap = snap.get("overrides")
    state["overrides"] = dict(ov_snap) if isinstance(ov_snap, dict) else ov_snap
    state["active_cli_overrides"] = dict(snap.get("active_cli_overrides") or {})
    state["authored_by_cloth"] = dict(snap.get("authored_by_cloth", {}))
    state["cloth_meta_a"] = dict(snap.get("cloth_meta_a", {}))
    state["tune_dirty"] = False
    state["active_rev_id"] = target_rev
    state["history_notice"] = ""
    state["bvh_cache"] = None
    _apply_wm_tune_state(_get_wm(), snap.get("wm_tune"))
    if snap.get("tune_status"):
        _TUNE_LAST_STATUS = snap["tune_status"]
    return True


def _get_ab_pending_mismatch(scene, state: dict, wm=None) -> str:
    """Return a concise Chinese notice if the pending A/B dropdown/pack differs from currently displayed A/B."""
    ab = state.get("ab") if state else None
    if not ab:
        return ""
    w = wm if wm is not None else _get_wm()
    cur_preset = str(ab.get("preset") or "")
    sel_preset = str(getattr(w, "qa_tune_ab_preset", "TUNE_VS_BASE") or "") if w is not None else ""
    if cur_preset and sel_preset and sel_preset != cur_preset:
        cur_lbl = _AB_PRESET_SHORT_LABELS.get(cur_preset, cur_preset)
        sel_lbl = _AB_PRESET_SHORT_LABELS.get(sel_preset, sel_preset)
        return f"当前显示：{cur_lbl}（点按钮切换为：{sel_lbl}）"
    if cur_preset == "DUAL_PARTS" and sel_preset == "DUAL_PARTS":
        sel_a = _clean_path(getattr(scene, "qa_source_parts", ""))
        sel_b = _clean_path(getattr(w, "qa_source_parts_b", "")) if w is not None else None
        cur_a = _clean_path(ab.get("source_parts_a", ""))
        cur_b = _clean_path(ab.get("source_parts_b", ""))
        if sel_b is not None and (cur_b is None or sel_b != cur_b):
            return f"B 版已改选为 {_short_parts_label(str(sel_b))}，点按钮更新"
        if sel_a is not None and (cur_a is None or sel_a != cur_a):
            return f"A 版已改选为 {_short_parts_label(str(sel_a))}，点按钮更新"
    if cur_preset == "OPT_CHAMPION" and sel_preset == "OPT_CHAMPION":
        sel_run_key = str(getattr(w, "qa_opt_run_select", "") or "") if w is not None else ""
        cur_run_key = str(ab.get("opt_run_key") or "")
        if cur_run_key and sel_run_key and sel_run_key != "__NONE__" and sel_run_key != cur_run_key:
            return "已改选另一份炼丹结果，点按钮更新冠军 A/B"
        if state.get("tune_dirty"):
            return "滑条已微调，点按钮刷新 A/B（或回第5面板重选冠军）"
        return ""
    if cur_preset == "TUNE_VS_BASE" and sel_preset == "TUNE_VS_BASE" and state.get("tune_dirty"):
        return "调参已改动，点按钮更新 A/B 对比"
    return ""


def _flver_to_blender_coords(arr_f32: np.ndarray) -> np.ndarray:
    """Convert FLVER (X, Y-up, Z-back/-Z-fwd) -> Blender (X, Y=Z, Z=Y)."""
    out = np.empty_like(arr_f32)
    out[..., 0] = arr_f32[..., 0]
    out[..., 1] = arr_f32[..., 2]
    out[..., 2] = arr_f32[..., 1]
    return out


_QA_MAT_SPECS: dict[str, tuple[str, tuple[float, float, float], float, float, float]] = {
    "skin":         ("QA_Skin",         (0.96, 0.72, 0.56), 0.45, 1.0,  0.0),
    "shoes":        ("QA_Shoes",        (0.95, 0.78, 0.18), 0.40, 1.0,  0.0),
    "arm":          ("QA_Arms",         (0.96, 0.44, 0.12), 0.45, 1.0,  0.0),
    "body":         ("QA_Body",         (0.32, 0.34, 0.38), 0.60, 1.0,  0.0),
    "hair":         ("QA_Hair",         (0.84, 0.85, 0.88), 0.50, 1.0,  0.0),
    "skirt":        ("QA_FK_Skirt",     (0.14, 0.36, 0.86), 0.55, 1.0,  0.0),
    "rearcape":     ("QA_FK_RearCape",  (0.08, 0.78, 0.72), 0.55, 1.0,  0.0),
    "shcape":       ("QA_FK_ShCape",    (0.62, 0.22, 0.86), 0.55, 1.0,  0.0),
    "midskirt":     ("QA_FK_MidSkirt",  (0.42, 0.46, 0.74), 0.55, 1.0,  0.0),
    "sleeve":       ("QA_FK_Sleeve",    (0.28, 0.52, 0.68), 0.55, 1.0,  0.0),
    "belt":         ("QA_FK_Belt",      (0.75, 0.62, 0.25), 0.55, 1.0,  0.0),
    "ponytail":     ("QA_FK_Ponytail",  (0.88, 0.68, 0.32), 0.50, 1.0,  0.0),
    "focus_dim":    ("QA_Focus_Dim",    (0.42, 0.43, 0.46), 0.70, 0.26, 0.0),
    "body_dim":     ("QA_Body_Dim",     (0.26, 0.27, 0.30), 0.75, 0.35, 0.0),
    "simwire":      ("QA_SimWire",      (0.95, 0.95, 0.95), 0.50, 1.0,  0.0),
    "col_idle":     ("QA_Col_Idle",     (0.12, 0.92, 0.32), 0.30, 0.32, 0.0),
    "col_active":   ("QA_Col_Active",   (1.00, 0.32, 0.05), 0.25, 0.55, 0.8),
    "col_disabled": ("QA_Col_Disabled", (0.45, 0.45, 0.48), 0.60, 0.18, 0.0),
    "col_pr":       ("QA_Col_PRShell",  (0.15, 0.82, 0.98), 0.30, 0.22, 0.0),
    "col_b_idle":   ("QA_Col_B_Idle",   (0.10, 0.85, 1.00), 0.30, 0.32, 0.0),
    "col_b_active": ("QA_Col_B_Active", (1.00, 0.86, 0.08), 0.25, 0.55, 0.8),
    "col_b_pr":     ("QA_Col_B_PRShell",(0.72, 0.45, 1.00), 0.30, 0.22, 0.0),
    "lr_needle":    ("QA_LR_Needle",    (0.98, 0.22, 0.92), 0.20, 1.0,  1.0),
    "lr_needle_b":  ("QA_LR_Needle_B",  (0.15, 0.92, 0.95), 0.20, 1.0,  1.0),
    "hitred":       ("QA_HitRed",       (1.00, 0.04, 0.04), 0.20, 1.0,  1.4),
    "hit_occluded": ("QA_HitOccluded",  (0.28, 0.30, 0.34), 0.65, 0.45, 0.0),
    "ab_ghost":     ("QA_AB_Ghost",     (0.12, 0.88, 0.98), 0.35, 0.28, 0.25),
    "ab_wire":      ("QA_AB_Wire",      (0.10, 0.95, 1.00), 0.25, 1.0,  0.8),
}
_QA_MAT_SPECS_BY_NAME: dict[str, tuple[str, tuple[float, float, float], float, float, float]] = {
    spec[0]: spec for spec in _QA_MAT_SPECS.values()
}


def _make_mat(name: str, rgba, roughness=0.55, alpha=1.0, emission=0.0):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_fake_user = True
    mat.use_nodes = True
    mat.diffuse_color = (rgba[0], rgba[1], rgba[2], alpha)
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (rgba[0], rgba[1], rgba[2], 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
        if "Alpha" in bsdf.inputs:
            bsdf.inputs["Alpha"].default_value = alpha
        if emission > 0.0 and "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = (rgba[0], rgba[1], rgba[2], 1.0)
            bsdf.inputs["Emission Strength"].default_value = emission
    if alpha < 0.99 and hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    elif hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "DITHERED"
    return mat


def _make_heatmap_mat(name: str = "QA_HeatmapMat"):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_fake_user = True
    mat.use_nodes = True
    mat.diffuse_color = (0.75, 0.75, 0.78, 1.0)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.52
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "QA_Heatmap"
    nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _ensure_qa_materials() -> dict[str, str]:
    """Create/refresh all QA materials with fake-user protection and return ONLY string names."""
    mat_names: dict[str, str] = {}
    for key, (mname, rgba, rough, alpha, emis) in _QA_MAT_SPECS.items():
        _make_mat(mname, rgba, roughness=rough, alpha=alpha, emission=emis)
        mat_names[key] = mname
    _make_heatmap_mat("QA_HeatmapMat")
    mat_names["heatmap"] = "QA_HeatmapMat"
    return mat_names


def _get_mat_safe(key_or_name: str):
    """Resolve a fresh Blender Material by key or name; auto-rebuild if lost across Undo/purge."""
    if not key_or_name:
        return None
    if key_or_name in ("heatmap", "QA_HeatmapMat"):
        mat = bpy.data.materials.get("QA_HeatmapMat")
        if mat is None:
            mat = _make_heatmap_mat("QA_HeatmapMat")
        else:
            mat.use_fake_user = True
        return mat
    spec = _QA_MAT_SPECS.get(key_or_name) or _QA_MAT_SPECS_BY_NAME.get(key_or_name)
    if spec is not None:
        mname, rgba, rough, alpha, emis = spec
        mat = bpy.data.materials.get(mname)
        if mat is None:
            mat = _make_mat(mname, rgba, roughness=rough, alpha=alpha, emission=emis)
        else:
            mat.use_fake_user = True
        return mat
    return bpy.data.materials.get(str(key_or_name))


def _set_mat_slot0(obj, mat_or_key):
    """Lazy, crash-safe assignment to obj.data.materials[0] (skips redundant writes)."""
    if obj is None or obj.type != "MESH" or obj.data is None:
        return
    mat = _get_mat_safe(mat_or_key) if isinstance(mat_or_key, str) else mat_or_key
    if mat is None:
        return
    mats_col = obj.data.materials
    if len(mats_col) == 0:
        mats_col.append(mat)
    elif mats_col[0] != mat:
        mats_col[0] = mat


def _ensure_collection(scene, name: str, parent=None):
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
    if parent is None:
        if col.name not in scene.collection.children:
            scene.collection.children.link(col)
    else:
        if col.name in scene.collection.children:
            scene.collection.children.unlink(col)
        if col.name not in parent.children:
            parent.children.link(col)
    return col


def _ensure_color_attr(me, name="QA_Heatmap", default_rgba=None):
    attr = me.color_attributes.get(name)
    created = False
    if attr is None:
        attr = me.color_attributes.new(name=name, type="FLOAT_COLOR", domain="POINT")
        created = True
    if default_rgba is not None:
        nv = len(me.vertices)
        if nv > 0:
            arr = np.empty((nv, 4), dtype=np.float32)
            arr[:] = default_rgba
            attr.data.foreach_set("color", arr.ravel())
    if created or me.color_attributes.active_color != attr:
        me.color_attributes.active_color = attr
    idx = me.color_attributes.find(name)
    if idx >= 0 and hasattr(me.color_attributes, "render_color_index"):
        me.color_attributes.render_color_index = idx
    return attr


def _set_mesh_positions_fast(me, v_fr: np.ndarray) -> bool:
    """Blender 4.x/5.x raw float3 attribute memcpy (~14x faster than legacy vertices.foreach_set('co'))."""
    if me is None or len(me.vertices) != len(v_fr):
        return False
    pos_attr = me.attributes.get("position")
    if pos_attr is not None:
        pos_attr.data.foreach_set("vector", v_fr.ravel())
    else:
        me.vertices.foreach_set("co", v_fr.ravel())
    return True


def _set_hide_lazy(obj, hide: bool):
    if obj.hide_viewport != hide:
        obj.hide_viewport = hide
    if obj.hide_render != hide:
        obj.hide_render = hide


def _create_mesh_obj(name: str, verts_bl: np.ndarray, tris: np.ndarray, col, mat=None, init_rgba=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts_bl.tolist(), [], tris.tolist())
    me.update()
    if len(me.polygons) > 0:
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    if init_rgba is not None:
        _ensure_color_attr(me, "QA_Heatmap", init_rgba)
    obj = bpy.data.objects.new(name, me)
    col.objects.link(obj)
    if mat is not None:
        _set_mat_slot0(obj, mat)
    return obj


def _build_capsule_bmesh(radius_a: float, length: float, segs=12, rings=4, radius_b: float | None = None):
    if radius_b is None:
        radius_b = radius_a
    bm = bmesh.new()
    if length < 1e-4:
        bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings * 2, radius=max(radius_a, radius_b))
        return bm
    half = length * 0.5
    bmesh.ops.create_cone(
        bm, cap_ends=False, cap_tris=False, segments=segs,
        radius1=radius_a, radius2=radius_b, depth=length,
        matrix=Matrix.Translation((0.0, 0.0, half)),
    )
    bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings * 2, radius=radius_a, matrix=Matrix.Translation((0.0, 0.0, 0.0)))
    bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings * 2, radius=radius_b, matrix=Matrix.Translation((0.0, 0.0, length)))
    return bm


def _capsule_matrix(a_bl: Vector, b_bl: Vector) -> Matrix:
    d = b_bl - a_bl
    l = d.length
    if l < 1e-5:
        return Matrix.Translation(a_bl)
    rot = Vector((0.0, 0.0, 1.0)).rotation_difference(d.normalized()).to_matrix().to_4x4()
    return Matrix.Translation(a_bl) @ rot


def _collider_dims_from_row(row) -> tuple[float, float, float]:
    is_taper = float(row[0]) >= 1.5
    is_cap = float(row[0]) > 0.5
    a0 = Vector((float(row[1]), float(row[3]), float(row[2])))
    b0 = Vector((float(row[4]), float(row[6]), float(row[5])))
    rad_b = float(row[7])
    rad_a = float(row[0] - 2.0) if is_taper else rad_b
    length = (b0 - a0).length if is_cap else 0.0
    return rad_a, rad_b, length


def _clear_ab_collection(scene, recreate: bool = False):
    """Recursively remove all objects and child sub-collections under 07_AB_Compare_B."""
    col_ab = bpy.data.collections.get("07_AB_Compare_B")
    if col_ab is not None:
        def _purge_tree(col, remove_self: bool):
            for ch in list(col.children):
                _purge_tree(ch, remove_self=True)
            for old_obj in list(col.objects):
                old_me = old_obj.data if old_obj.type == "MESH" else None
                bpy.data.objects.remove(old_obj, do_unlink=True)
                if old_me is not None and old_me.users == 0:
                    try:
                        bpy.data.meshes.remove(old_me)
                    except Exception:
                        pass
            if remove_self:
                try:
                    bpy.data.collections.remove(col)
                except Exception:
                    pass
        _purge_tree(col_ab, remove_self=not recreate)
    if recreate:
        return _ensure_collection(scene, "07_AB_Compare_B")
    return None


def _create_collider_group_objs(
    cname: str,
    c_raw: np.ndarray,
    col_hits: np.ndarray | None,
    enabled_list: list[bool],
    med_pr: float,
    default_vis: bool,
    raw_col_names: list[str],
    sub_col,
    sub_pr,
    name_prefix: str = "",
    is_bg_clone: bool = False,
) -> dict:
    """Create collider wireframe objects (+ optional pR shells) for A or B and cache dims for fast geometry sync."""
    n_col = int(c_raw.shape[1]) if c_raw.ndim >= 2 else 0
    col_obj_names: list[str] = []
    pr_obj_names: list[str] = []
    dims_list: list[tuple[float, float, float]] = []
    clean_raw_names: list[str] = []

    for ci in range(n_col):
        row0 = c_raw[0, ci]
        rad_a, rad_b, length = _collider_dims_from_row(row0)
        dims_list.append((rad_a, rad_b, length))
        a0 = Vector((float(row0[1]), float(row0[3]), float(row0[2])))
        b0 = Vector((float(row0[4]), float(row0[6]), float(row0[5])))
        base_nm = raw_col_names[ci] if ci < len(raw_col_names) else f"{cname}_Col{ci}"
        clean_raw_names.append(base_nm)
        obj_nm = f"{name_prefix}{base_nm}"
        is_en = enabled_list[ci] if ci < len(enabled_list) else True

        bm = _build_capsule_bmesh(rad_a, length, radius_b=rad_b)
        c_me = bpy.data.meshes.new(obj_nm)
        bm.to_mesh(c_me)
        bm.free()
        c_obj = bpy.data.objects.new(obj_nm, c_me)
        _set_mat_slot0(c_obj, "col_idle" if is_en else "col_disabled")
        c_obj.display_type = "WIRE"
        c_obj.color = (0.10, 0.92, 0.30, 1.0) if is_en else (0.45, 0.45, 0.48, 1.0)
        c_obj.matrix_world = _capsule_matrix(a0, b0)
        if name_prefix:
            c_obj.hide_viewport = True
            c_obj.hide_render = True
        sub_col.objects.link(c_obj)
        col_obj_names.append(c_obj.name)

        if med_pr > 1e-4:
            bm_p = _build_capsule_bmesh(rad_a + med_pr, length, radius_b=rad_b + med_pr)
            p_me = bpy.data.meshes.new(f"{obj_nm}_pR")
            bm_p.to_mesh(p_me)
            bm_p.free()
            p_obj = bpy.data.objects.new(f"{obj_nm}_pR", p_me)
            _set_mat_slot0(p_obj, "col_pr")
            p_obj.display_type = "WIRE"
            p_obj.color = (0.12, 0.85, 1.00, 1.0)
            p_obj.matrix_world = _capsule_matrix(a0, b0)
            p_obj.hide_viewport = True
            p_obj.hide_render = True
            sub_pr.objects.link(p_obj)
            pr_obj_names.append(p_obj.name)
        else:
            pr_obj_names.append("")

    return {
        "name": cname,
        "isBgClone": is_bg_clone,
        "data": c_raw,
        "col_hits": col_hits,
        "enabled": list(enabled_list),
        "med_pr": float(med_pr),
        "dims": dims_list,
        "dims_pr": float(med_pr),
        "default_vis": bool(default_vis),
        "raw_names": clean_raw_names,
        "obj_names": col_obj_names,
        "pr_obj_names": pr_obj_names,
    }


def _sync_collider_group_meshes(col_grp: dict, force: bool = False):
    """Rebuild capsule/sphere bmesh in-place whenever hot-patch or Undo changed collider radii/lengths."""
    data = col_grp.get("data")
    if data is None or data.ndim < 2 or data.shape[0] == 0:
        return
    n_col = int(data.shape[1])
    old_dims = col_grp.get("dims") or []
    med_pr = float(col_grp.get("med_pr", 0.0))
    old_pr = float(col_grp.get("dims_pr", med_pr))
    pr_changed = abs(med_pr - old_pr) > 1e-4
    new_dims: list[tuple[float, float, float]] = []

    for ci in range(n_col):
        rad_a, rad_b, length = _collider_dims_from_row(data[0, ci])
        new_dims.append((rad_a, rad_b, length))
        need = force or (ci >= len(old_dims))
        if not need:
            oa, ob, ol = old_dims[ci]
            if abs(rad_a - oa) > 1e-4 or abs(rad_b - ob) > 1e-4 or abs(length - ol) > 1e-4:
                need = True
        if need and ci < len(col_grp.get("obj_names", [])):
            obj = bpy.data.objects.get(col_grp["obj_names"][ci])
            if obj is not None and obj.type == "MESH" and obj.data is not None:
                bm = _build_capsule_bmesh(rad_a, length, radius_b=rad_b)
                bm.to_mesh(obj.data)
                bm.free()
                obj.data.update()
        if (need or pr_changed) and ci < len(col_grp.get("pr_obj_names", [])):
            pr_nm = col_grp["pr_obj_names"][ci]
            pr_obj = bpy.data.objects.get(pr_nm) if pr_nm else None
            if pr_obj is not None and pr_obj.type == "MESH" and pr_obj.data is not None and med_pr > 1e-4:
                bm_p = _build_capsule_bmesh(rad_a + med_pr, length, radius_b=rad_b + med_pr)
                bm_p.to_mesh(pr_obj.data)
                bm_p.free()
                pr_obj.data.update()

    col_grp["dims"] = new_dims
    col_grp["dims_pr"] = med_pr


def _pick_material(m_meta: dict, mats: dict):
    cn = m_meta.get("clothName", "")
    mat_name = m_meta.get("material", "").lower()
    if cn == "FK_Skirt":
        return mats["skirt"]
    if cn == "FK_RearCape":
        return mats["rearcape"]
    if cn == "FK_ShoulderCape":
        return mats["shcape"]
    if cn == "FK_MidSkirt":
        return mats["midskirt"]
    if cn.startswith("FK_Sleeve"):
        return mats["sleeve"]
    if cn == "FK_Belt":
        return mats["belt"]
    if cn == "FK_Ponytail":
        return mats["ponytail"]
    if "skin" in mat_name or "hand" in mat_name:
        return mats["skin"]
    if "leg_op" in mat_name or "shoe" in mat_name:
        return mats["shoes"]
    if "arm" in mat_name:
        return mats["arm"]
    if "hair" in mat_name:
        return mats["hair"]
    return mats["body"]


def _load_dispmap(path: Path):
    if not path.is_file():
        return None
    raw = path.read_bytes()
    if len(raw) < 8:
        return None
    n_op3 = struct.unpack_from("<i", raw, 0)[0]
    rec_dtype = np.dtype([
        ("idx", "<i4"), ("t0", "<i4"), ("t1", "<i4"), ("t2", "<i4"),
        ("w0", "<f4"), ("w1", "<f4"), ("w2", "<f4"),
    ])
    op3_bytes = n_op3 * rec_dtype.itemsize
    op3 = np.frombuffer(raw, dtype=rec_dtype, count=n_op3, offset=4)
    off5 = 4 + op3_bytes
    n_op5 = struct.unpack_from("<i", raw, off5)[0]
    op5 = np.frombuffer(raw, dtype="<i4", count=n_op5, offset=off5 + 4)
    return {"op3": op3.copy(), "op5": op5.copy()}


def _precompute_jitter(verts_bl: np.ndarray, fixed_idx: list[int]) -> np.ndarray:
    """Precompute per-frame per-particle velocity-reversal jitter magnitude (meters/frame)."""
    nF, nP, _ = verts_bl.shape
    jit = np.zeros((nF, nP), dtype=np.float32)
    if nF < 3:
        return jit
    v = np.diff(verts_bl, axis=0)
    v0 = v[:-1]
    v1 = v[1:]
    l0 = np.linalg.norm(v0, axis=-1)
    l1 = np.linalg.norm(v1, axis=-1)
    min_l = np.minimum(l0, l1)
    denom = np.maximum(l0 * l1, 1e-12)
    cos_t = np.sum(v0 * v1, axis=-1) / denom
    rev = np.where(cos_t < -0.342, (-cos_t) * min_l, 0.0).astype(np.float32)
    jit[1:-1] = rev
    if fixed_idx:
        jit[:, fixed_idx] = 0.0
    return jit


def _colorize_strain(strain_fr: np.ndarray, fixed_mask: np.ndarray, max_stretch: float) -> np.ndarray:
    nP = strain_fr.shape[0]
    rgba = np.empty((nP, 4), dtype=np.float32)
    rgba[:] = (0.30, 0.56, 0.42, 1.0)
    st = strain_fr[:, 0]
    cp = strain_fr[:, 1]
    hi = max(0.02, float(max_stretch))
    c_t = np.clip((cp - 0.05) / max(0.15, hi), 0.0, 1.0)
    c_mask = c_t > 0.0
    if np.any(c_mask):
        t = c_t[c_mask]
        rgba[c_mask, 0] = 0.30 * (1 - t) + 0.08 * t
        rgba[c_mask, 1] = 0.56 * (1 - t) + 0.38 * t
        rgba[c_mask, 2] = 0.42 * (1 - t) + 0.96 * t
    s_t = np.clip((st - 0.02) / hi, 0.0, 1.0)
    s_mask = s_t > 0.0
    if np.any(s_mask):
        t = s_t[s_mask]
        rgba[s_mask, 0] = 0.30 + 0.70 * np.minimum(1.0, t * 2.0)
        rgba[s_mask, 1] = np.where(t < 0.5, 0.56 + 0.34 * (t * 2.0), 0.90 * (1.0 - (t - 0.5) * 1.9))
        rgba[s_mask, 2] = 0.42 * (1.0 - np.minimum(1.0, t * 2.0))
    if np.any(fixed_mask):
        rgba[fixed_mask] = (0.20, 0.22, 0.26, 1.0)
    return rgba


def _colorize_local_range(flags_fr: np.ndarray, lr_clamp_fr: np.ndarray, fixed_mask: np.ndarray) -> np.ndarray:
    nP = flags_fr.shape[0]
    rgba = np.empty((nP, 4), dtype=np.float32)
    rgba[:] = (0.26, 0.28, 0.32, 1.0)
    boost = np.clip(0.45 + lr_clamp_fr * 45.0, 0.45, 1.0)
    m_dist = (flags_fr & 1) > 0
    m_min = (flags_fr & 2) > 0
    m_max = (flags_fr & 4) > 0
    if np.any(m_dist):
        b = boost[m_dist]
        rgba[m_dist, 0] = 0.98 * b
        rgba[m_dist, 1] = 0.85 * b
        rgba[m_dist, 2] = 0.08 * b
    if np.any(m_min):
        b = boost[m_min]
        rgba[m_min, 0] = 0.06 * b
        rgba[m_min, 1] = 0.92 * b
        rgba[m_min, 2] = 0.98 * b
    if np.any(m_max):
        b = boost[m_max]
        rgba[m_max, 0] = 0.98 * b
        rgba[m_max, 1] = 0.12 * b
        rgba[m_max, 2] = 0.86 * b
    if np.any(fixed_mask):
        rgba[fixed_mask] = (0.18, 0.20, 0.24, 1.0)
    return rgba


def _colorize_collision(flags_fr: np.ndarray, col_pen_fr: np.ndarray, fixed_mask: np.ndarray) -> np.ndarray:
    nP = flags_fr.shape[0]
    rgba = np.empty((nP, 4), dtype=np.float32)
    rgba[:] = (0.26, 0.28, 0.32, 1.0)
    m_col = (flags_fr & 8) > 0
    m_gnd = (flags_fr & 16) > 0
    if np.any(m_col):
        t = np.clip(0.35 + col_pen_fr[m_col] * 60.0, 0.35, 1.0)
        rgba[m_col, 0] = 1.00
        rgba[m_col, 1] = 0.55 * (1.0 - t) + 0.08 * t
        rgba[m_col, 2] = 0.06
    if np.any(m_gnd):
        rgba[m_gnd] = (0.12, 0.96, 0.30, 1.0)
    if np.any(fixed_mask):
        rgba[fixed_mask] = (0.18, 0.20, 0.24, 1.0)
    return rgba


def _colorize_jitter(jit_fr: np.ndarray, eps_m: float, fixed_mask: np.ndarray) -> np.ndarray:
    nP = jit_fr.shape[0]
    rgba = np.empty((nP, 4), dtype=np.float32)
    rgba[:] = (0.24, 0.26, 0.30, 1.0)
    scale = max(1e-4, eps_m * 6.0)
    t = np.clip((jit_fr - eps_m) / scale, 0.0, 1.0)
    m = t > 0.0
    if np.any(m):
        u = t[m]
        rgba[m, 0] = 1.0
        rgba[m, 1] = 0.92 * (1.0 - u) + 0.08 * u
        rgba[m, 2] = 0.10 + 0.85 * u
    if np.any(fixed_mask):
        rgba[fixed_mask] = (0.18, 0.20, 0.24, 1.0)
    return rgba


def _colorize_ab_diff(diff_m: np.ndarray) -> np.ndarray:
    n = diff_m.shape[0]
    rgba = np.empty((n, 4), dtype=np.float32)
    rgba[:] = (0.30, 0.32, 0.36, 1.0)
    t = np.clip((diff_m - 0.003) / 0.032, 0.0, 1.0)
    m = t > 0.0
    if np.any(m):
        u = t[m]
        rgba[m, 0] = np.where(u < 0.5, 0.20 + 1.50 * u, 1.00)
        rgba[m, 1] = np.where(u < 0.5, 0.80 + 0.15 * u, 0.88 * (1.0 - (u - 0.5) * 1.8))
        rgba[m, 2] = np.where(u < 0.5, 0.30 * (1.0 - 2.0 * u), 0.05)
    return rgba


def _project_sim_colors_to_disp(sim_rgba: np.ndarray, sim_tris: np.ndarray, dispmap: dict, n_disp: int) -> np.ndarray:
    out = np.empty((n_disp, 4), dtype=np.float32)
    out[:] = (0.30, 0.32, 0.36, 1.0)
    tri_mean = sim_rgba[sim_tris].mean(axis=1)
    op3 = dispmap["op3"]
    if len(op3) > 0:
        idx = op3["idx"]
        c = (
            tri_mean[op3["t0"]] * op3["w0"][:, None]
            + tri_mean[op3["t1"]] * op3["w1"][:, None]
            + tri_mean[op3["t2"]] * op3["w2"][:, None]
        )
        out[idx] = np.clip(c, 0.0, 1.0)
    op5 = dispmap["op5"]
    if len(op5) > 0:
        out[op5] = (0.22, 0.24, 0.28, 1.0)
    return out


def _apply_play_speed(scene):
    state = _QA_CACHE.get(scene.name)
    base_fps = int(state.get("base_fps", 60)) if state else 60
    speed = max(0.05, min(2.0, float(getattr(scene, "qa_play_speed", 1.0))))
    scene.render.fps = base_fps
    scene.render.fps_base = 1.0 / speed


def _resolve_cloth_from_obj(state: dict, obj) -> str | None:
    if obj is None or not state:
        return None
    oname = obj.name
    for item in state["meshes"]:
        if item["obj_name"] == oname:
            return item["clothName"] if item["isCloth"] else None
    ab = state.get("ab")
    if ab:
        for item in ab["meshes"]:
            if item["obj_name"] == oname:
                return item["clothName"] if item["isCloth"] else None
    for sim in state["sims"]:
        if oname in (sim["obj_name"], sim.get("needle_obj_name", "")):
            return sim["name"]
    for col_grp in state["colliders"]:
        if oname in col_grp["obj_names"] or oname in col_grp["pr_obj_names"]:
            return col_grp["name"]
    for h in state["hits"]:
        if oname and oname in (h.get("obj_name", ""), h.get("dim_obj_name", "")):
            if h.get("cloth_names"):
                return next(iter(h["cloth_names"]))
    return None


def _get_gamecam_anchor_xy(state: dict, fr: int) -> tuple[float, float]:
    pel = state.get("pelvis_bl")
    if pel is not None and 0 <= fr < len(pel):
        return float(pel[fr, 0]), float(pel[fr, 1])
    anchor_item = state.get("anchor_mesh")
    if anchor_item is not None:
        v = anchor_item["verts_bl"][fr]
        return float(v[:, 0].mean()), float(v[:, 1].mean())
    if state["meshes"]:
        v = state["meshes"][0]["verts_bl"][fr]
        return float(v[:, 0].mean()), float(v[:, 1].mean())
    return 0.0, 0.0


def _update_game_cam(scene, state: dict, fr: int):
    cam_obj = bpy.data.objects.get(state.get("game_cam_name", "QA_GameCam"))
    if cam_obj is None or cam_obj.type != "CAMERA":
        return
    follow = bool(getattr(scene, "qa_gamecam_follow_char", True))
    ax, ay = _get_gamecam_anchor_xy(state, fr) if follow else (0.0, 0.0)
    tz = float(getattr(scene, "qa_gamecam_target_z", 1.45))
    dist = max(0.6, float(getattr(scene, "qa_gamecam_dist", 3.8)))
    pitch = math.radians(float(getattr(scene, "qa_gamecam_pitch", 12.0)))
    yaw = math.radians(float(getattr(scene, "qa_gamecam_yaw", 0.0)))
    fov = max(15.0, min(95.0, float(getattr(scene, "qa_gamecam_fov", 48.0))))

    target = Vector((ax, ay, tz))
    # Verified from v27 FLVER->Blender coords: Fire Keeper eyes (-0.149 Y) face -Y, so +Y is behind back (yaw=0°)
    offset = Vector((
        math.sin(yaw) * math.cos(pitch),
        math.cos(yaw) * math.cos(pitch),
        math.sin(pitch),
    )) * dist
    cam_pos = target + offset
    cam_obj.location = cam_pos
    cam_obj.rotation_euler = (target - cam_pos).to_track_quat("-Z", "Y").to_euler()
    # Force VERTICAL sensor fit so cam.data.angle strictly matches NR regulation.bin camFovY (vertical FOV)
    cam_obj.data.sensor_fit = "VERTICAL"
    cam_obj.data.lens_unit = "FOV"
    cam_obj.data.angle = math.radians(fov)
    cam_obj.data.clip_start = 0.05
    cam_obj.data.clip_end = 50.0
    state["game_cam_pos"] = cam_pos.copy()


def _obj_world_pos(obj) -> Vector:
    if obj.parent is None:
        return obj.location.copy()
    try:
        bpy.context.view_layer.update()
    except Exception:
        pass
    return obj.matrix_world.translation.copy()


def _get_view_eye_pos(scene, state: dict) -> tuple[Vector, str]:
    use_gamecam = bool(getattr(scene, "qa_vis_use_gamecam", True))
    cam_obj = bpy.data.objects.get(state.get("game_cam_name", "QA_GameCam"))
    if use_gamecam and cam_obj is not None:
        return _obj_world_pos(cam_obj), "游戏视角"
    # Fallback / Free viewport eye
    best_area = None
    best_px = -1
    for win in bpy.context.window_manager.windows:
        scr = win.screen
        if scr is None:
            continue
        for area in scr.areas:
            if area.type == "VIEW_3D":
                px = area.width * area.height
                if px > best_px:
                    best_px = px
                    best_area = area
    if best_area is not None:
        for sp in best_area.spaces:
            if sp.type == "VIEW_3D" and sp.region_3d is not None:
                r3d = sp.region_3d
                if r3d.view_perspective == "CAMERA" and scene.camera is not None:
                    return _obj_world_pos(scene.camera), "相机视角"
                try:
                    inv = r3d.view_matrix.inverted()
                    return inv.translation.copy(), "当前自由视角"
                except Exception:
                    pass
    if cam_obj is not None:
        return _obj_world_pos(cam_obj), "游戏视角"
    return Vector((0.0, 3.2, 1.4)), "默认视角"


# ===================== v3.1.0: Universal Dual-Track QAH2 Loader & RTX GPU Depth Overlay =====================

_GPU_DRAW_HANDLE = None
_GPU_BADGE_HANDLE = None
_GPU_SHADER_BIAS = None
_GPU_SHADER_2D = None
_GPU_BATCH_CACHE: dict[str, dict] = {}


def _tag_view3d_redraw():
    try:
        wm = bpy.context.window_manager
        if wm is None:
            return
        for win in wm.windows:
            scr = win.screen
            if scr is None:
                continue
            for area in scr.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()
    except Exception:
        pass


def _get_gpu_bias_shader():
    global _GPU_SHADER_BIAS
    if _GPU_SHADER_BIAS is not None:
        return _GPU_SHADER_BIAS
    si = gpu.types.GPUShaderCreateInfo()
    si.push_constant("MAT4", "viewProjMat")
    si.push_constant("VEC4", "camPosBias")  # xyz=camera eye world pos, w=bias meters toward camera
    si.push_constant("VEC4", "uColor")
    si.vertex_in(0, "VEC3", "pos")
    si.fragment_out(0, "VEC4", "fragColor")
    si.vertex_source(
        """
        void main() {
            vec3 toCam = camPosBias.xyz - pos;
            float len = length(toCam);
            vec3 p = pos + (len > 1e-5 ? toCam * (camPosBias.w / len) : vec3(0.0));
            gl_Position = viewProjMat * vec4(p, 1.0);
        }
        """
    )
    si.fragment_source(
        """
        void main() {
            fragColor = uColor;
        }
        """
    )
    _GPU_SHADER_BIAS = gpu.shader.create_from_info(si)
    return _GPU_SHADER_BIAS


def _load_qa_hits(qa_dir: Path, meta: dict, mesh_data_by_idx: dict) -> tuple[list[dict], dict]:
    """Load compact dual-track qa_hits_v2.bin (preferred) or fall back to legacy qa_hit_vis.json."""
    bin_path = qa_dir / "qa_hits_v2.bin"
    rep_path = qa_dir / "qa_report.json"
    rep = {}
    if rep_path.is_file():
        try:
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
        except Exception:
            rep = {}

    meta_by_idx = {int(m["meshIndex"]): m for m in meta.get("meshes", [])}
    hits_out: list[dict] = []

    if bin_path.is_file():
        data = bin_path.read_bytes()
        if len(data) >= 20 and data[0:4] == b"QAH2":
            off = 4
            ver, nF, nPairs, flags = struct.unpack_from("<IIII", data, off)
            off += 16
            for _ in range(nPairs):
                track, mesh_a, mesh_b = struct.unpack_from("<Bii", data, off)
                off += 9

                def _rstr():
                    nonlocal off
                    ln = struct.unpack_from("<I", data, off)[0]
                    off += 4
                    s = data[off:off + ln].decode("utf-8", errors="replace")
                    off += ln
                    return s

                pname = _rstr()
                cn_a = _rstr()
                cn_b = _rstr()
                n_hf = struct.unpack_from("<I", data, off)[0]
                off += 4
                frames: dict[int, tuple[int, np.ndarray, np.ndarray]] = {}
                for _ in range(n_hf):
                    fr, cp, na = struct.unpack_from("<iII", data, off)
                    off += 12
                    tris_a = np.frombuffer(data, dtype="<i4", count=na, offset=off).copy()
                    off += na * 4
                    nb = struct.unpack_from("<I", data, off)[0]
                    off += 4
                    pairs_b = np.frombuffer(data, dtype="<i4", count=nb * 2, offset=off).reshape(nb, 2).copy()
                    off += nb * 8
                    frames[int(fr)] = (int(cp), tris_a, pairs_b)
                if mesh_a not in mesh_data_by_idx:
                    continue
                cnames = {cn_a} if track == 0 else {cn_a, cn_b}
                cnames.discard("")
                hits_out.append({
                    "name": pname,
                    "track": int(track),
                    "cloth_names": cnames,
                    "mesh_idx_a": int(mesh_a),
                    "mesh_idx_b": int(mesh_b),
                    "cn_a": cn_a,
                    "cn_b": cn_b,
                    "frames": frames,
                })
            radar_meta = {
                "version": int(ver),
                "root_exempt": bool(flags & 1) or bool(rep.get("rootExemptEnabled", False)),
                "cloth_cloth": bool(flags & 2) or bool(rep.get("clothClothEnabled", False)),
                "elapsed_ms": int(rep.get("elapsedMs", 0)),
                "summary": dict(rep.get("summary") or {}),
            }
            return hits_out, radar_meta

    # Legacy fallback: qa_hit_vis.json
    leg_path = qa_dir / "qa_hit_vis.json"
    if leg_path.is_file():
        try:
            hit_vis = json.loads(leg_path.read_text(encoding="utf-8"))
        except Exception:
            hit_vis = {}
        rep_pairs = {p["name"]: p for p in rep.get("pairs", [])}
        for pname, pdata in hit_vis.items():
            a_list = pdata.get("a", [])
            if len(a_list) != 1 or int(a_list[0]) not in mesh_data_by_idx:
                continue
            mi = int(a_list[0])
            b_list = [int(x) for x in rep_pairs.get(pname, {}).get("b", [])]
            is_cc = bool(b_list) and all(bool(meta_by_idx.get(bi, {}).get("isCloth")) for bi in b_list)
            cnames = _infer_pair_cloths(pname, a_list, b_list, meta_by_idx)
            frames = {}
            empty_b = np.zeros((0, 2), dtype="<i4")
            for fk, tri_list in pdata.get("frames", {}).items():
                if tri_list:
                    ta = np.asarray(tri_list, dtype="<i4")
                    frames[int(fk)] = (len(ta), ta, empty_b)
            cn_a = str(meta_by_idx.get(mi, {}).get("clothName", ""))
            cn_b = str(meta_by_idx.get(b_list[0], {}).get("clothName", "")) if (is_cc and len(b_list) == 1) else ""
            hits_out.append({
                "name": pname,
                "track": 1 if is_cc else 0,
                "cloth_names": cnames,
                "mesh_idx_a": mi,
                "mesh_idx_b": b_list[0] if (is_cc and len(b_list) == 1) else -1,
                "cn_a": cn_a,
                "cn_b": cn_b,
                "frames": frames,
            })
        return hits_out, {
            "version": 1,
            "root_exempt": False,
            "cloth_cloth": any(h["track"] == 1 for h in hits_out),
            "elapsed_ms": 0,
            "summary": {},
        }

    return [], {"version": 0, "root_exempt": False, "cloth_cloth": False, "elapsed_ms": 0, "summary": {}}


def _rebuild_gpu_hit_batches(scene, state: dict, fr: int) -> dict:
    """Build flat triangle GPU batches for Track A (cloth_vs_body) & Track B (cloth_vs_cloth) on current frame."""
    show_hits = bool(getattr(scene, "qa_show_hits", True))
    show_body = show_hits and bool(getattr(scene, "qa_show_hits_body", True))
    show_cloth = show_hits and bool(getattr(scene, "qa_show_hits_cloth", True))
    focus = state.get("focus_cloth", "")
    rev_id = int(state.get("active_rev_id", 0))
    ab = state.get("ab")
    ab_mode = getattr(scene, "qa_ab_mode", "GHOST_ALPHA") if ab else "HIDDEN"
    sync_b_ov = bool(getattr(scene, "qa_ab_sync_overlays", True))
    offset_x = float(getattr(scene, "qa_ab_offset", 1.15)) if (ab and ab_mode == "SIDE_BY_SIDE") else 0.0
    show_b_hits = bool(ab and ab.get("hits") and ab_mode == "SIDE_BY_SIDE" and sync_b_ov)
    sig = (
        int(state.get("session_id", 0)),
        rev_id,
        fr,
        focus,
        show_hits,
        show_body,
        show_cloth,
        show_b_hits,
        round(offset_x, 4),
    )

    cached = _GPU_BATCH_CACHE.get(scene.name)
    if cached and cached.get("sig") == sig:
        return cached["stats"]

    body_verts_chunks: list[np.ndarray] = []
    cloth_verts_chunks: list[np.ndarray] = []
    body_faces = 0
    cloth_faces = 0
    b_body_faces = 0
    b_cloth_faces = 0
    pair_stats: list[tuple[str, int, int, int]] = []  # (name, track, facesA, facesB)

    def _collect_hits_into_chunks(hits_list, mesh_by_idx_map, fr_idx: int, x_shift: float, record_pairs: bool):
        # Pure-NumPy deduplication per (track, mesh_idx): eliminates Python per-triangle set loops
        chunks_by_track: dict[int, dict[int, list[np.ndarray]]] = {0: {}, 1: {}}
        for item in hits_list:
            track = int(item.get("track", 0))
            if track == 0 and not show_body:
                continue
            if track == 1 and not show_cloth:
                continue
            if focus and focus not in item.get("cloth_names", set()):
                continue
            fh = item["frames"].get(fr_idx)
            if not fh:
                continue
            _, tris_a, pairs_b = fh
            na = int(len(tris_a))
            nb = int(len(pairs_b))
            tmap = chunks_by_track[track]
            if na > 0:
                mi_a = int(item["mesh_idx_a"])
                if mi_a in mesh_by_idx_map:
                    tmap.setdefault(mi_a, []).append(tris_a)
            if nb > 0:
                mi_col = pairs_b[:, 0]
                ti_col = pairs_b[:, 1]
                mi_min = int(mi_col.min())
                mi_max = int(mi_col.max())
                if mi_min == mi_max:
                    if mi_min in mesh_by_idx_map:
                        tmap.setdefault(mi_min, []).append(ti_col)
                else:
                    for mi_b in np.unique(mi_col):
                        mi_bi = int(mi_b)
                        if mi_bi in mesh_by_idx_map:
                            tmap.setdefault(mi_bi, []).append(ti_col[mi_col == mi_b])
            if record_pairs:
                pair_stats.append((item["name"], track, na, nb))

        out_b = 0
        out_c = 0
        shift_vec = np.array([x_shift, 0.0, 0.0], dtype=np.float32) if abs(x_shift) > 1e-6 else None
        for tr, mdict in chunks_by_track.items():
            chunks = body_verts_chunks if tr == 0 else cloth_verts_chunks
            total_f = 0
            for mi, arr_list in mdict.items():
                rec = mesh_by_idx_map.get(mi)
                if rec is None or not arr_list:
                    continue
                v_arr = rec["verts_bl"]
                if fr_idx >= len(v_arr):
                    continue
                v_bl = v_arr[fr_idx]
                t_arr = rec["tris"]
                merged = arr_list[0] if len(arr_list) == 1 else np.concatenate(arr_list)
                idx_arr = np.unique(merged)
                valid = idx_arr[(idx_arr >= 0) & (idx_arr < len(t_arr))]
                if len(valid) == 0:
                    continue
                tri_pos = v_bl[t_arr[valid]].reshape(-1, 3).astype(np.float32, copy=(shift_vec is not None))
                if shift_vec is not None:
                    tri_pos += shift_vec
                chunks.append(tri_pos)
                total_f += len(valid)
            if tr == 0:
                out_b = total_f
            else:
                out_c = total_f
        return out_b, out_c

    mesh_by_idx = {int(m["meshIndex"]): m for m in state.get("meshes", [])}
    if show_hits and state.get("hits"):
        body_faces, cloth_faces = _collect_hits_into_chunks(state["hits"], mesh_by_idx, fr, 0.0, record_pairs=True)

    if show_hits and show_b_hits:
        nFb = int(ab.get("totalFrames", 1))
        fr_b = max(0, min(nFb - 1, fr))
        ab_mesh_by_idx = {int(m["meshIndex"]): m for m in ab.get("meshes", []) if "meshIndex" in m}
        b_body_faces, b_cloth_faces = _collect_hits_into_chunks(ab["hits"], ab_mesh_by_idx, fr_b, offset_x, record_pairs=False)

    shader = None
    batch_body = None
    batch_cloth = None
    if body_verts_chunks or cloth_verts_chunks:
        try:
            shader = _get_gpu_bias_shader()
            if body_verts_chunks:
                arr_b = np.ascontiguousarray(np.vstack(body_verts_chunks), dtype=np.float32)
                batch_body = batch_for_shader(shader, "TRIS", {"pos": arr_b})
            if cloth_verts_chunks:
                arr_c = np.ascontiguousarray(np.vstack(cloth_verts_chunks), dtype=np.float32)
                batch_cloth = batch_for_shader(shader, "TRIS", {"pos": arr_c})
        except Exception as ex:
            print(f"[ClothQA GPU] Batch build warning: {ex}")
            batch_body = None
            batch_cloth = None

    # Sort pairs by Track A first then total hit faces desc
    pair_stats.sort(key=lambda x: (x[1], -(x[2] + x[3])))
    stats = {
        "body_faces": body_faces,
        "cloth_faces": cloth_faces,
        "b_has_hits": show_b_hits,
        "b_body_faces": b_body_faces,
        "b_cloth_faces": b_cloth_faces,
        "pair_stats": pair_stats,
    }
    _GPU_BATCH_CACHE[scene.name] = {
        "sig": sig,
        "batch_body": batch_body,
        "batch_cloth": batch_cloth,
        "stats": stats,
    }
    return stats


def _draw_gpu_hit_overlay():
    """POST_VIEW draw callback: RTX hardware depth-tested dual-track clipping overlay (0 bpy.data writes)."""
    try:
        ctx = bpy.context
        scene = getattr(ctx, "scene", None)
        if scene is None:
            return
        state = _QA_CACHE.get(scene.name)
        if not state:
            return
        if not bool(getattr(scene, "qa_show_hits", True)):
            return
        if int(state.get("session_id", 0)) > 0 and int(getattr(scene, "qa_state_session_id", 0)) != int(state.get("session_id", 0)):
            return
        entry = _GPU_BATCH_CACHE.get(scene.name)
        if not entry:
            return
        batch_body = entry.get("batch_body")
        batch_cloth = entry.get("batch_cloth")
        if batch_body is None and batch_cloth is None:
            return

        r3d = getattr(ctx, "region_data", None)
        if r3d is None:
            return
        shader = _get_gpu_bias_shader()
        vp_mat = r3d.perspective_matrix
        inv_vm = r3d.view_matrix.inverted()
        if getattr(r3d, "is_perspective", True):
            eye = inv_vm.translation
        else:
            view_z = (inv_vm.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
            eye = inv_vm.translation + view_z * 1000.0

        vis_mode = getattr(scene, "qa_vis_hidden_mode", "HIDE")
        if not bool(getattr(scene, "qa_vis_filter_enabled", True)):
            vis_mode = "XRAY"

        prev_depth = gpu.state.depth_test_get()
        prev_mask = gpu.state.depth_mask_get()
        prev_blend = gpu.state.blend_get()
        try:
            gpu.state.face_culling_set("NONE")
            gpu.state.blend_set("ALPHA")
            shader.bind()
            shader.uniform_float("viewProjMat", vp_mat)

            if vis_mode == "DIM":
                # Pass 1: Occluded triangles behind surface in translucent dim gray (no bias, no depth write)
                gpu.state.depth_test_set("GREATER")
                gpu.state.depth_mask_set(False)
                shader.uniform_float("camPosBias", (eye.x, eye.y, eye.z, 0.0))
                shader.uniform_float("uColor", (0.28, 0.30, 0.34, 0.35))
                if batch_cloth is not None:
                    batch_cloth.draw(shader)
                if batch_body is not None:
                    batch_body.draw(shader)

                # Pass 2: Visible triangles in front with 0.6mm camera-facing bias
                gpu.state.depth_test_set("LESS_EQUAL")
                gpu.state.depth_mask_set(True)
                shader.uniform_float("camPosBias", (eye.x, eye.y, eye.z, 0.0006))
                if batch_cloth is not None:
                    shader.uniform_float("uColor", (1.00, 0.36, 0.02, 0.90))
                    batch_cloth.draw(shader)
                if batch_body is not None:
                    shader.uniform_float("uColor", (0.98, 0.02, 0.02, 0.96))
                    batch_body.draw(shader)
            elif vis_mode == "XRAY":
                gpu.state.depth_test_set("NONE")
                gpu.state.depth_mask_set(False)
                shader.uniform_float("camPosBias", (eye.x, eye.y, eye.z, 0.0))
                if batch_cloth is not None:
                    shader.uniform_float("uColor", (1.00, 0.36, 0.02, 0.78))
                    batch_cloth.draw(shader)
                if batch_body is not None:
                    shader.uniform_float("uColor", (0.98, 0.02, 0.02, 0.88))
                    batch_body.draw(shader)
            else:
                # HIDE: pure hardware depth test (visible dual-sided triangles only)
                gpu.state.depth_test_set("LESS_EQUAL")
                gpu.state.depth_mask_set(True)
                shader.uniform_float("camPosBias", (eye.x, eye.y, eye.z, 0.0006))
                if batch_cloth is not None:
                    shader.uniform_float("uColor", (1.00, 0.36, 0.02, 0.92))
                    batch_cloth.draw(shader)
                if batch_body is not None:
                    shader.uniform_float("uColor", (0.98, 0.02, 0.02, 0.96))
                    batch_body.draw(shader)
        finally:
            gpu.state.depth_test_set(prev_depth)
            gpu.state.depth_mask_set(prev_mask)
            gpu.state.blend_set(prev_blend)
            gpu.state.face_culling_set("NONE")
    except Exception:
        pass


def _get_gpu_2d_shader():
    global _GPU_SHADER_2D
    if _GPU_SHADER_2D is None:
        _GPU_SHADER_2D = gpu.shader.from_builtin("UNIFORM_COLOR")
    return _GPU_SHADER_2D


def _draw_ab_badges_2d():
    """POST_PIXEL draw callback: always camera-facing crisp 'A' (blue) / 'B' (orange) badges above heads in SIDE_BY_SIDE."""
    try:
        ctx = bpy.context
        scene = getattr(ctx, "scene", None)
        if scene is None:
            return
        state = _QA_CACHE.get(scene.name)
        if not state or not state.get("ab"):
            return
        if getattr(scene, "qa_ab_mode", "GHOST_ALPHA") != "SIDE_BY_SIDE":
            return
        if not bool(getattr(scene, "qa_ab_show_badges", True)):
            return
        if int(state.get("session_id", 0)) > 0 and int(getattr(scene, "qa_state_session_id", 0)) != int(state.get("session_id", 0)):
            return

        region = getattr(ctx, "region", None)
        r3d = getattr(ctx, "region_data", None)
        if region is None or r3d is None:
            return

        nF = int(state.get("totalFrames", 1))
        fr = max(0, min(nF - 1, int(scene.frame_current)))
        top_pos_arr = state.get("char_top_pos")
        if top_pos_arr is not None and fr < len(top_pos_arr):
            ax = float(top_pos_arr[fr, 0])
            ay = float(top_pos_arr[fr, 1])
            az = float(top_pos_arr[fr, 2]) + 0.18
        else:
            ax, ay = _get_gamecam_anchor_xy(state, fr)
            az = 1.88
        offset_x = float(getattr(scene, "qa_ab_offset", 1.15))

        items = [
            ("A", Vector((ax, ay, az)), (0.12, 0.46, 0.94, 0.92), (0.65, 0.85, 1.00, 0.95)),
            ("B", Vector((ax + offset_x, ay, az)), (0.92, 0.46, 0.08, 0.92), (1.00, 0.84, 0.58, 0.95)),
        ]
        ui_scale = float(getattr(getattr(ctx.preferences, "system", None), "ui_scale", 1.0) or 1.0)
        box_half = max(12.0, 14.0 * ui_scale)
        font_px = max(14.0, 17.0 * ui_scale)
        shader2d = _get_gpu_2d_shader()
        prev_blend = gpu.state.blend_get()
        try:
            gpu.state.blend_set("ALPHA")
            blf.size(0, font_px)
            for label, pos3d, bg_rgba, border_rgba in items:
                p2d = location_3d_to_region_2d(region, r3d, pos3d)
                if p2d is None:
                    continue
                cx, cy = float(p2d.x), float(p2d.y)
                if cx < -40 or cy < -40 or cx > region.width + 40 or cy > region.height + 40:
                    continue
                x0, x1 = cx - box_half, cx + box_half
                y0, y1 = cy - box_half, cy + box_half
                # Background fill
                tris_bg = [(x0, y0), (x1, y0), (x1, y1), (x0, y0), (x1, y1), (x0, y1)]
                shader2d.bind()
                shader2d.uniform_float("color", bg_rgba)
                batch_for_shader(shader2d, "TRIS", {"pos": tris_bg}).draw(shader2d)
                # Crisp 1px border
                lines_bd = [(x0, y0), (x1, y0), (x1, y0), (x1, y1), (x1, y1), (x0, y1), (x0, y1), (x0, y0)]
                shader2d.uniform_float("color", border_rgba)
                batch_for_shader(shader2d, "LINES", {"pos": lines_bd}).draw(shader2d)
                # Centered letter facing viewer
                tw, th = blf.dimensions(0, label)
                tx = cx - tw * 0.5
                ty = cy - th * 0.42
                blf.color(0, 0.0, 0.0, 0.0, 0.65)
                blf.position(0, tx + 1.0, ty - 1.0, 0.0)
                blf.draw(0, label)
                blf.color(0, 1.0, 1.0, 1.0, 1.0)
                blf.position(0, tx, ty, 0.0)
                blf.draw(0, label)
        finally:
            gpu.state.blend_set(prev_blend)
    except Exception:
        pass


def _install_gpu_hit_handler():
    global _GPU_DRAW_HANDLE, _GPU_BADGE_HANDLE
    _remove_gpu_hit_handler()
    try:
        _GPU_DRAW_HANDLE = bpy.types.SpaceView3D.draw_handler_add(_draw_gpu_hit_overlay, (), "WINDOW", "POST_VIEW")
    except Exception as ex:
        _GPU_DRAW_HANDLE = None
        print(f"[ClothQA GPU] draw_handler_add failed: {ex}")
    try:
        _GPU_BADGE_HANDLE = bpy.types.SpaceView3D.draw_handler_add(_draw_ab_badges_2d, (), "WINDOW", "POST_PIXEL")
    except Exception as ex:
        _GPU_BADGE_HANDLE = None
        print(f"[ClothQA GPU] badge draw_handler_add failed: {ex}")


def _remove_gpu_hit_handler():
    global _GPU_DRAW_HANDLE, _GPU_BADGE_HANDLE
    if _GPU_DRAW_HANDLE is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_GPU_DRAW_HANDLE, "WINDOW")
        except Exception:
            pass
        _GPU_DRAW_HANDLE = None
    if _GPU_BADGE_HANDLE is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_GPU_BADGE_HANDLE, "WINDOW")
        except Exception:
            pass
        _GPU_BADGE_HANDLE = None
    _GPU_BATCH_CACHE.clear()


def _set_solid_mesh_rgba(obj, rgba):
    if obj is None or obj.type != "MESH" or len(obj.data.vertices) == 0:
        return
    _ensure_color_attr(obj.data, "QA_Heatmap", rgba)
    obj.data.update()


def _apply_viewport_shading(scene, color_mode: str):
    use_attr = (color_mode != "PART_COLOR")
    for win in bpy.context.window_manager.windows:
        scr = win.screen
        if scr is None:
            continue
        for area in scr.areas:
            if area.type == "VIEW_3D":
                for space in area.spaces:
                    if space.type == "VIEW_3D":
                        if space.shading.type == "SOLID":
                            space.shading.color_type = "VERTEX" if use_attr else "MATERIAL"
                        if hasattr(space.shading, "wireframe_color_type"):
                            space.shading.wireframe_color_type = "OBJECT"
                        space.shading.show_backface_culling = False
                        space.clip_start = 0.01


def _sync_ab_visibility(scene, state: dict):
    ab = state.get("ab")
    if not ab:
        return
    mode = getattr(scene, "qa_ab_mode", "GHOST_ALPHA")
    offset_x = float(getattr(scene, "qa_ab_offset", 1.15)) if mode == "SIDE_BY_SIDE" else 0.0
    sync_b_ov = bool(getattr(scene, "qa_ab_sync_overlays", True))
    color_mode = getattr(scene, "qa_color_mode", "PART_COLOR")
    hm_target = getattr(scene, "qa_heatmap_target", "BOTH")
    use_disp = (color_mode != "PART_COLOR") and (hm_target in ("DISPLAY", "BOTH"))
    use_sim = (color_mode != "PART_COLOR") and (hm_target in ("SIM", "BOTH"))

    focus = state.get("focus_cloth", "")
    hm_mat = _get_mat_safe("heatmap")
    simwire_mat = _get_mat_safe("simwire")
    focus_dim_mat = _get_mat_safe("focus_dim")
    body_dim_mat = _get_mat_safe("body_dim")
    ab_wire_mat = _get_mat_safe("ab_wire")
    ab_ghost_mat = _get_mat_safe("ab_ghost")

    for item in ab["meshes"]:
        obj = bpy.data.objects.get(item["obj_name"])
        if obj is None:
            continue
        is_cloth = item["isCloth"]
        is_focused = (not focus) or (is_cloth and item["clothName"] == focus)
        if mode == "HIDDEN":
            obj.hide_viewport = True
            obj.hide_render = True
            continue
        if mode == "SIDE_BY_SIDE":
            _set_hide_lazy(obj, False)
            obj.display_type = "TEXTURED"
            obj.show_in_front = False
            obj.color = (1.0, 1.0, 1.0, 1.0)
            obj.location.x = offset_x
            if item.get("shared_with_a"):
                # Mesh data & DATA material slot are natively shared with A (already synced identically in _sync_material_slots)
                continue
            is_dimmed = not is_focused
            if is_dimmed:
                _set_mat_slot0(obj, focus_dim_mat if is_cloth else body_dim_mat)
                if color_mode != "PART_COLOR" and not item.get("dim_attr_applied", False):
                    dim_rgba = (0.28, 0.29, 0.32, 1.0) if is_cloth else (0.22, 0.23, 0.26, 1.0)
                    _set_solid_mesh_rgba(obj, dim_rgba)
                    item["dim_attr_applied"] = True
                    item["hm_cleared"] = False
            else:
                item["dim_attr_applied"] = False
                if is_cloth and sync_b_ov and use_disp:
                    _set_mat_slot0(obj, hm_mat)
                    if item.get("was_dimmed", False):
                        item["hm_cleared"] = False
                else:
                    _set_mat_slot0(obj, _get_mat_safe(item.get("orig_mat_name", "body")))
                    if item.get("was_dimmed", False) or (is_cloth and (not use_disp or not sync_b_ov) and not item.get("hm_cleared", False)):
                        _set_solid_mesh_rgba(obj, item["init_rgba"])
                        if is_cloth:
                            item["hm_cleared"] = True
            item["was_dimmed"] = is_dimmed
            continue
        obj.location.x = 0.0
        if not is_cloth or item.get("isBgClone", False) or (focus and not is_focused):
            obj.hide_viewport = True
            obj.hide_render = True
            continue
        obj.hide_viewport = False
        obj.hide_render = False
        if mode == "WIRE_OVERLAY":
            obj.display_type = "WIRE"
            obj.show_in_front = True
            obj.color = (0.08, 0.95, 1.00, 1.0)
            _set_mat_slot0(obj, ab_wire_mat)
        else:
            obj.display_type = "TEXTURED"
            obj.show_in_front = False
            obj.color = (1.0, 1.0, 1.0, 1.0)
            _set_mat_slot0(obj, ab_ghost_mat)

    for sim in ab.get("sims", []):
        obj = bpy.data.objects.get(sim["obj_name"])
        if obj is None:
            continue
        in_focus = (not focus) or (sim["name"] == focus)
        if mode == "SIDE_BY_SIDE" and sync_b_ov and use_sim and in_focus:
            obj.hide_viewport = False
            obj.hide_render = False
            obj.location.x = offset_x
            _set_mat_slot0(obj, hm_mat)
        else:
            obj.hide_viewport = True
            obj.hide_render = True
            obj.location.x = offset_x if mode == "SIDE_BY_SIDE" else 0.0
            _set_mat_slot0(obj, simwire_mat)


def _sync_material_slots(scene, state: dict):
    mode = getattr(scene, "qa_color_mode", "PART_COLOR")
    target = getattr(scene, "qa_heatmap_target", "BOTH")
    focus = state.get("focus_cloth", "")
    hm_mat = _get_mat_safe("heatmap")
    focus_dim_mat = _get_mat_safe("focus_dim")
    body_dim_mat = _get_mat_safe("body_dim")
    simwire_mat = _get_mat_safe("simwire")
    use_disp = (mode != "PART_COLOR") and (target in ("DISPLAY", "BOTH"))
    use_sim = (mode != "PART_COLOR") and (target in ("SIM", "BOTH"))

    for item in state["meshes"]:
        obj = bpy.data.objects.get(item["obj_name"])
        if obj is None or obj.type != "MESH":
            continue
        is_cloth = item["isCloth"]
        is_dimmed = bool(focus) and ((not is_cloth) or item["clothName"] != focus)
        if is_dimmed:
            _set_mat_slot0(obj, focus_dim_mat if is_cloth else body_dim_mat)
            if mode != "PART_COLOR" and not item.get("dim_attr_applied", False):
                dim_rgba = (0.28, 0.29, 0.32, 1.0) if is_cloth else (0.22, 0.23, 0.26, 1.0)
                _set_solid_mesh_rgba(obj, dim_rgba)
                item["dim_attr_applied"] = True
                item["hm_cleared"] = False
        else:
            item["dim_attr_applied"] = False
            if is_cloth and use_disp:
                _set_mat_slot0(obj, hm_mat)
                if item.get("was_dimmed", False):
                    item["hm_cleared"] = False
            else:
                _set_mat_slot0(obj, _get_mat_safe(item.get("orig_mat_name", "body")))
                if item.get("was_dimmed", False) or (is_cloth and not use_disp and not item.get("hm_cleared", False)):
                    _set_solid_mesh_rgba(obj, item["init_rgba"])
                    if is_cloth:
                        item["hm_cleared"] = True
        item["was_dimmed"] = is_dimmed

    for sim in state["sims"]:
        obj = bpy.data.objects.get(sim["obj_name"])
        if obj is None:
            continue
        if focus and sim["name"] != focus:
            obj.hide_viewport = True
            obj.hide_render = True
        else:
            if mode != "PART_COLOR" and target in ("SIM", "BOTH"):
                obj.hide_viewport = False
                obj.hide_render = False
                _set_mat_slot0(obj, hm_mat)
            else:
                obj.hide_viewport = True
                obj.hide_render = True
                _set_mat_slot0(obj, simwire_mat)


def _refresh_qa_scene(scene, force: bool = False):
    state = _QA_CACHE.get(scene.name)
    if not state:
        return
    # Hard anti-crosstalk guard: if Undo rolled across an action/session reload boundary,
    # NEVER overwrite older-session meshes with newer-session Python arrays on timeline scrub/play!
    cur_sid = int(state.get("session_id", 0))
    scene_sid = int(getattr(scene, "qa_state_session_id", 0))
    if cur_sid > 0 and scene_sid != cur_sid:
        return
    nF = state["totalFrames"]
    fr = max(0, min(nF - 1, int(scene.frame_current)))
    if not force and state.get("last_frame") == fr:
        return
    state["last_frame"] = fr

    mode = getattr(scene, "qa_color_mode", "PART_COLOR")
    hm_target = getattr(scene, "qa_heatmap_target", "BOTH")
    max_stretch = float(getattr(scene, "qa_strain_max_pct", 15.0)) / 100.0
    jit_eps_m = float(getattr(scene, "qa_jitter_eps_mm", 0.30)) / 1000.0
    show_col = bool(getattr(scene, "qa_show_colliders", True))
    show_pr = bool(getattr(scene, "qa_show_pr_shell", False))
    hide_dis_col = bool(getattr(scene, "qa_hide_disabled_colliders", True))
    only_active_col = bool(getattr(scene, "qa_only_active_colliders", False))
    show_lr_needles = bool(getattr(scene, "qa_show_lr_needles", False))
    lr_needles_all = bool(getattr(scene, "qa_lr_needles_all", False))
    show_hits = bool(getattr(scene, "qa_show_hits", True))
    vis_filter = bool(getattr(scene, "qa_vis_filter_enabled", True))
    vis_hidden_mode = getattr(scene, "qa_vis_hidden_mode", "HIDE")
    focus = state.get("focus_cloth", "")

    ab = state.get("ab")
    ab_mode = getattr(scene, "qa_ab_mode", "GHOST_ALPHA") if ab else "HIDDEN"
    sync_b_ov = bool(getattr(scene, "qa_ab_sync_overlays", True))
    ab_offset_x = float(getattr(scene, "qa_ab_offset", 1.15)) if (ab and ab_mode == "SIDE_BY_SIDE") else 0.0

    col_disabled_mat = _get_mat_safe("col_disabled")
    col_active_mat = _get_mat_safe("col_active")
    col_idle_mat = _get_mat_safe("col_idle")

    # Only run viewport shading & material/visibility sync when visual state actually changed (0.002ms check on playback!)
    vis_sig = (
        mode,
        hm_target,
        focus,
        ab_mode,
        round(ab_offset_x, 4),
        sync_b_ov,
        bool(ab is not None),
        int(state.get("active_rev_id", 0)),
    )
    if force or state.get("last_vis_sig") != vis_sig:
        state["last_vis_sig"] = vis_sig
        _apply_viewport_shading(scene, mode)
        _sync_material_slots(scene, state)
        _sync_ab_visibility(scene, state)

    # 1. Update A display meshes (Blender 5.x native float3 position attribute memcpy)
    disp_objs_by_cloth = {}
    for item in state["meshes"]:
        obj = bpy.data.objects.get(item["obj_name"])
        if obj is None or obj.type != "MESH" or obj.data is None:
            continue
        v_fr = item["verts_bl"][fr]
        if _set_mesh_positions_fast(obj.data, v_fr):
            if item["isCloth"]:
                disp_objs_by_cloth[item["clothName"]] = (obj, item)
            obj.data.update()

    # 2. Update B display meshes (skip shared_with_a instanced meshes: zero copy & zero redundant VBO rebuild!)
    max_ab_diff_m = 0.0
    b_disp_objs_by_cloth = {}
    fr_b = 0
    if ab:
        nFb = ab["totalFrames"]
        fr_b = max(0, min(nFb - 1, fr))
        for item in ab["meshes"]:
            if not item.get("shared_with_a"):
                obj = bpy.data.objects.get(item["obj_name"])
                if obj is not None and obj.type == "MESH" and obj.data is not None:
                    if ab_mode != "HIDDEN" and not obj.hide_viewport:
                        vb_fr = item["verts_bl"][fr_b]
                        if _set_mesh_positions_fast(obj.data, vb_fr):
                            if item["isCloth"]:
                                b_disp_objs_by_cloth[item["clothName"]] = (obj, item)
                            obj.data.update()
            if (not focus or item["clothName"] == focus) and item.get("ab_diff") is not None:
                d_fr = item["ab_diff"][fr]
                dm = float(d_fr.max()) if d_fr.size else 0.0
                if dm > max_ab_diff_m:
                    max_ab_diff_m = dm

    # 3. Update Game Camera (tracks character XY if enabled)
    _update_game_cam(scene, state, fr)

    # 4. Update sim wireframes, heatmaps & LocalRange needles
    tot_lr_hits = 0
    tot_col_hits = 0
    peak_stretch = 0.0
    peak_jitter_m = 0.0

    for sim in state["sims"]:
        cname = sim["name"]
        in_focus = (not focus) or (cname == focus)
        sim_obj = bpy.data.objects.get(sim["obj_name"])
        sim_vis = (sim_obj is not None and sim_obj.type == "MESH" and sim_obj.data is not None and not sim_obj.hide_viewport and in_focus)
        if sim_vis:
            sv_fr = sim["verts_bl"][fr]
            _set_mesh_positions_fast(sim_obj.data, sv_fr)

        fl_fr = sim["flags"][fr] if sim["flags"] is not None else None
        st_fr = sim["strain"][fr] if sim["strain"] is not None else None
        dp_fr = sim["depth"][fr] if sim["depth"] is not None else None
        jt_fr = sim["jitter"][fr]
        fmask = sim["fixed_mask"]

        if in_focus:
            if fl_fr is not None:
                tot_lr_hits += int(np.count_nonzero((fl_fr & 7) > 0))
                tot_col_hits += int(np.count_nonzero((fl_fr & 8) > 0))
            if st_fr is not None and st_fr.size:
                ps = float(st_fr[:, 0].max())
                if ps > peak_stretch:
                    peak_stretch = ps
            if jt_fr is not None and jt_fr.size:
                pj = float(jt_fr.max())
                if pj > peak_jitter_m:
                    peak_jitter_m = pj

        if mode != "PART_COLOR" and in_focus:
            sim_rgba = None
            disp_rgba = None
            if mode == "STRAIN" and st_fr is not None:
                sim_rgba = _colorize_strain(st_fr, fmask, max_stretch)
            elif mode == "LOCAL_RANGE" and fl_fr is not None and dp_fr is not None:
                sim_rgba = _colorize_local_range(fl_fr, dp_fr[:, 0], fmask)
            elif mode == "COLLISION" and fl_fr is not None and dp_fr is not None:
                sim_rgba = _colorize_collision(fl_fr, dp_fr[:, 1], fmask)
            elif mode == "JITTER" and jt_fr is not None:
                sim_rgba = _colorize_jitter(jt_fr, jit_eps_m, fmask)
            elif mode == "AB_DIFF" and ab:
                ab_item = ab["by_cloth"].get(cname)
                if ab_item is not None and ab_item.get("ab_diff") is not None:
                    disp_rgba = _colorize_ab_diff(ab_item["ab_diff"][fr])

            if sim_vis and hm_target in ("SIM", "BOTH"):
                if sim_rgba is not None:
                    attr = _ensure_color_attr(sim_obj.data, "QA_Heatmap")
                    if len(attr.data) == len(sim_rgba):
                        attr.data.foreach_set("color", sim_rgba.ravel())
                        sim["hm_cleared"] = False
                elif not sim.get("hm_cleared", False):
                    _set_solid_mesh_rgba(sim_obj, (0.30, 0.32, 0.36, 1.0))
                    sim["hm_cleared"] = True

            disp_pair = disp_objs_by_cloth.get(cname)
            if disp_pair is not None:
                disp_obj, disp_item = disp_pair
                if hm_target in ("DISPLAY", "BOTH"):
                    if disp_rgba is None and sim_rgba is not None and sim["dispmap"] is not None:
                        disp_rgba = _project_sim_colors_to_disp(sim_rgba, sim["sim_tris"], sim["dispmap"], disp_item["numVerts"])
                    if disp_rgba is not None:
                        attr = _ensure_color_attr(disp_obj.data, "QA_Heatmap")
                        if len(attr.data) == len(disp_rgba):
                            attr.data.foreach_set("color", disp_rgba.ravel())
                            disp_obj.data.update()
                            disp_item["hm_cleared"] = False
                    elif not disp_item.get("hm_cleared", False):
                        _set_solid_mesh_rgba(disp_obj, (0.30, 0.32, 0.36, 1.0))
                        disp_obj.data.update()
                        disp_item["hm_cleared"] = True
                elif not disp_item.get("hm_cleared", False):
                    _set_solid_mesh_rgba(disp_obj, disp_item["init_rgba"])
                    disp_obj.data.update()
                    disp_item["hm_cleared"] = True

        if sim_vis:
            sim_obj.data.update()

        # LocalRange limit needles
        needle_obj = bpy.data.objects.get(sim.get("needle_obj_name", ""))
        if needle_obj is not None and needle_obj.type == "MESH":
            n_vis = show_lr_needles and in_focus
            _set_hide_lazy(needle_obj, not n_vis)
            if n_vis and sim["ref"] is not None and sim["lr_limits"] is not None:
                ref_fr = sim["ref"][fr]
                lims = sim["lr_limits"]
                has_norm = np.isfinite(lims[:, 0]) & np.isfinite(lims[:, 1])
                if lr_needles_all:
                    sel = np.nonzero(has_norm & (~fmask))[0]
                elif fl_fr is not None:
                    sel = np.nonzero(has_norm & ((fl_fr & 7) > 0))[0]
                else:
                    sel = np.array([], dtype=np.int32)
                me = needle_obj.data
                me.clear_geometry()
                if len(sel) > 0:
                    rp = ref_fr[sel, 0:3]
                    rn = ref_fr[sel, 3:6]
                    lo = np.clip(lims[sel, 0], -0.25, 0.25)[:, None]
                    hi = np.clip(lims[sel, 1], -0.25, 0.25)[:, None]
                    verts = np.vstack([rp + rn * lo, rp + rn * hi])
                    k = len(sel)
                    edges = [(i, i + k) for i in range(k)]
                    me.from_pydata(verts.tolist(), edges, [])
                    me.update()

    # 4b. Update B sim wireframes, heatmaps & LocalRange needles (SIDE_BY_SIDE + sync overlays)
    if ab:
        b_sbs_ov = (ab_mode == "SIDE_BY_SIDE") and sync_b_ov
        if b_sbs_ov or force:
            for sim in ab.get("sims", []):
                cname = sim["name"]
                in_focus = (not focus) or (cname == focus)
                sim_obj = bpy.data.objects.get(sim["obj_name"])
                sim_vis = (b_sbs_ov and in_focus and sim_obj is not None and sim_obj.type == "MESH" and sim_obj.data is not None and not sim_obj.hide_viewport)
                need_b_work = sim_vis or (b_sbs_ov and in_focus and (mode != "PART_COLOR") and (cname in b_disp_objs_by_cloth)) or (b_sbs_ov and show_lr_needles and in_focus)
                if need_b_work:
                    fl_fr = sim["flags"][fr_b] if (sim["flags"] is not None and fr_b < len(sim["flags"])) else None
                    st_fr = sim["strain"][fr_b] if (sim["strain"] is not None and fr_b < len(sim["strain"])) else None
                    dp_fr = sim["depth"][fr_b] if (sim["depth"] is not None and fr_b < len(sim["depth"])) else None
                    jt_fr = sim["jitter"][fr_b] if (sim["jitter"] is not None and fr_b < len(sim["jitter"])) else None
                    fmask = sim["fixed_mask"]

                    if sim_vis and fr_b < len(sim["verts_bl"]):
                        _set_mesh_positions_fast(sim_obj.data, sim["verts_bl"][fr_b])

                    if mode != "PART_COLOR" and (sim_vis or cname in b_disp_objs_by_cloth):
                        sim_rgba = None
                        disp_rgba = None
                        if mode == "STRAIN" and st_fr is not None:
                            sim_rgba = _colorize_strain(st_fr, fmask, max_stretch)
                        elif mode == "LOCAL_RANGE" and fl_fr is not None and dp_fr is not None:
                            sim_rgba = _colorize_local_range(fl_fr, dp_fr[:, 0], fmask)
                        elif mode == "COLLISION" and fl_fr is not None and dp_fr is not None:
                            sim_rgba = _colorize_collision(fl_fr, dp_fr[:, 1], fmask)
                        elif mode == "JITTER" and jt_fr is not None:
                            sim_rgba = _colorize_jitter(jt_fr, jit_eps_m, fmask)
                        elif mode == "AB_DIFF":
                            ab_item = ab["by_cloth"].get(cname)
                            if ab_item is not None and ab_item.get("ab_diff") is not None:
                                disp_rgba = _colorize_ab_diff(ab_item["ab_diff"][fr])

                        if sim_vis and hm_target in ("SIM", "BOTH"):
                            if sim_rgba is not None:
                                attr = _ensure_color_attr(sim_obj.data, "QA_Heatmap")
                                if len(attr.data) == len(sim_rgba):
                                    attr.data.foreach_set("color", sim_rgba.ravel())
                                    sim["hm_cleared"] = False
                            elif not sim.get("hm_cleared", False):
                                _set_solid_mesh_rgba(sim_obj, (0.30, 0.32, 0.36, 1.0))
                                sim["hm_cleared"] = True

                        disp_pair = b_disp_objs_by_cloth.get(cname)
                        if disp_pair is not None:
                            disp_obj, disp_item = disp_pair
                            if hm_target in ("DISPLAY", "BOTH"):
                                if disp_rgba is None and sim_rgba is not None and sim["dispmap"] is not None:
                                    disp_rgba = _project_sim_colors_to_disp(sim_rgba, sim["sim_tris"], sim["dispmap"], disp_item["numVerts"])
                                if disp_rgba is not None:
                                    attr = _ensure_color_attr(disp_obj.data, "QA_Heatmap")
                                    if len(attr.data) == len(disp_rgba):
                                        attr.data.foreach_set("color", disp_rgba.ravel())
                                        disp_obj.data.update()
                                        disp_item["hm_cleared"] = False
                                elif not disp_item.get("hm_cleared", False):
                                    _set_solid_mesh_rgba(disp_obj, (0.30, 0.32, 0.36, 1.0))
                                    disp_obj.data.update()
                                    disp_item["hm_cleared"] = True
                            elif not disp_item.get("hm_cleared", False):
                                _set_solid_mesh_rgba(disp_obj, disp_item["init_rgba"])
                                disp_obj.data.update()
                                disp_item["hm_cleared"] = True

                    if sim_vis:
                        sim_obj.data.update()

                needle_obj = bpy.data.objects.get(sim.get("needle_obj_name", ""))
                if needle_obj is not None and needle_obj.type == "MESH":
                    n_vis = b_sbs_ov and show_lr_needles and in_focus
                    _set_hide_lazy(needle_obj, not n_vis)
                    if n_vis:
                        needle_obj.location.x = ab_offset_x
                        if sim["ref"] is not None and sim["lr_limits"] is not None and fr_b < len(sim["ref"]):
                            ref_fr = sim["ref"][fr_b]
                            lims = sim["lr_limits"]
                            has_norm = np.isfinite(lims[:, 0]) & np.isfinite(lims[:, 1])
                            if lr_needles_all:
                                sel = np.nonzero(has_norm & (~fmask))[0]
                            elif fl_fr is not None:
                                sel = np.nonzero(has_norm & ((fl_fr & 7) > 0))[0]
                            else:
                                sel = np.array([], dtype=np.int32)
                            me = needle_obj.data
                            me.clear_geometry()
                            if len(sel) > 0:
                                rp = ref_fr[sel, 0:3]
                                rn = ref_fr[sel, 3:6]
                                lo = np.clip(lims[sel, 0], -0.25, 0.25)[:, None]
                                hi = np.clip(lims[sel, 1], -0.25, 0.25)[:, None]
                                verts = np.vstack([rp + rn * lo, rp + rn * hi])
                                k = len(sel)
                                edges = [(i, i + k) for i in range(k)]
                                me.from_pydata(verts.tolist(), edges, [])
                                me.update()

    # 5. Update colliders (short-circuit hidden colliders before Vector/_capsule_matrix math!)
    for col_grp in state["colliders"]:
        cname = col_grp["name"]
        base_vis = (cname == focus) if focus else col_grp["default_vis"]
        grp_vis = show_col and base_vis
        c_arr = col_grp["data"][fr] if grp_vis else None
        ch_fr = col_grp["col_hits"][fr] if (grp_vis and col_grp["col_hits"] is not None) else None
        enabled_list = col_grp["enabled"]
        for ci, obj_name in enumerate(col_grp["obj_names"]):
            obj = bpy.data.objects.get(obj_name)
            pr_nm = col_grp["pr_obj_names"][ci] if col_grp["pr_obj_names"] else ""
            pr_obj = bpy.data.objects.get(pr_nm) if pr_nm else None
            if not grp_vis:
                if obj is not None:
                    _set_hide_lazy(obj, True)
                if pr_obj is not None:
                    _set_hide_lazy(pr_obj, True)
                continue

            is_en = enabled_list[ci] if ci < len(enabled_list) else True
            is_hit = (ch_fr is not None and int(ch_fr[ci]) > 0)
            vis = True
            if hide_dis_col and not is_en:
                vis = False
            elif only_active_col and not is_hit:
                vis = False

            if not vis:
                if obj is not None:
                    _set_hide_lazy(obj, True)
                if pr_obj is not None:
                    _set_hide_lazy(pr_obj, True)
                continue

            row = c_arr[ci]
            a_bl = Vector((float(row[1]), float(row[3]), float(row[2])))
            b_bl = Vector((float(row[4]), float(row[6]), float(row[5])))
            mat_w = _capsule_matrix(a_bl, b_bl)

            if obj is not None:
                _set_hide_lazy(obj, False)
                obj.matrix_world = mat_w
                if not is_en:
                    obj.color = (0.45, 0.45, 0.48, 1.0)
                    _set_mat_slot0(obj, col_disabled_mat)
                elif is_hit:
                    obj.color = (1.00, 0.26, 0.04, 1.0)
                    _set_mat_slot0(obj, col_active_mat)
                else:
                    obj.color = (0.10, 0.92, 0.30, 1.0)
                    _set_mat_slot0(obj, col_idle_mat)

            if pr_obj is not None:
                _set_hide_lazy(pr_obj, not show_pr)
                if show_pr:
                    pr_obj.matrix_world = mat_w

    # 5b. Update B colliders (short-circuit hidden colliders + SIDE_BY_SIDE/Overlay palette)
    if ab:
        b_col_allowed = (ab_mode != "HIDDEN") and sync_b_ov and show_col
        is_overlay = (ab_mode != "SIDE_BY_SIDE")
        b_shift = Vector((ab_offset_x, 0.0, 0.0)) if not is_overlay else Vector((0.0, 0.0, 0.0))
        col_b_idle_mat = _get_mat_safe("col_b_idle") if (b_col_allowed and is_overlay) else None
        col_b_active_mat = _get_mat_safe("col_b_active") if (b_col_allowed and is_overlay) else None
        col_b_pr_mat = _get_mat_safe("col_b_pr") if (b_col_allowed and is_overlay and show_pr) else None
        col_pr_mat = _get_mat_safe("col_pr") if (b_col_allowed and not is_overlay and show_pr) else None

        for col_grp in ab.get("colliders", []):
            cname = col_grp["name"]
            skip_bg = is_overlay and bool(col_grp.get("isBgClone", False))
            base_vis = (cname == focus) if focus else bool(col_grp.get("default_vis", False))
            c_data = col_grp.get("data")
            grp_vis = b_col_allowed and (not skip_bg) and base_vis and (c_data is not None) and (fr_b < len(c_data))
            c_arr = c_data[fr_b] if grp_vis else None
            ch_arr = col_grp.get("col_hits") if grp_vis else None
            ch_fr = ch_arr[fr_b] if (ch_arr is not None and fr_b < len(ch_arr)) else None
            enabled_list = col_grp.get("enabled", [])

            for ci, obj_name in enumerate(col_grp.get("obj_names", [])):
                obj = bpy.data.objects.get(obj_name)
                pr_nm = col_grp["pr_obj_names"][ci] if ci < len(col_grp.get("pr_obj_names", [])) else ""
                pr_obj = bpy.data.objects.get(pr_nm) if pr_nm else None
                if not grp_vis:
                    if obj is not None:
                        _set_hide_lazy(obj, True)
                    if pr_obj is not None:
                        _set_hide_lazy(pr_obj, True)
                    continue

                is_en = enabled_list[ci] if ci < len(enabled_list) else True
                is_hit = (ch_fr is not None and ci < len(ch_fr) and int(ch_fr[ci]) > 0)
                vis = True
                if hide_dis_col and not is_en:
                    vis = False
                elif only_active_col and not is_hit:
                    vis = False

                if not vis:
                    if obj is not None:
                        _set_hide_lazy(obj, True)
                    if pr_obj is not None:
                        _set_hide_lazy(pr_obj, True)
                    continue

                row = c_arr[ci]
                a_bl = Vector((float(row[1]), float(row[3]), float(row[2]))) + b_shift
                b_bl = Vector((float(row[4]), float(row[6]), float(row[5]))) + b_shift
                mat_w = _capsule_matrix(a_bl, b_bl)

                if obj is not None:
                    _set_hide_lazy(obj, False)
                    obj.matrix_world = mat_w
                    if not is_en:
                        obj.color = (0.45, 0.45, 0.48, 1.0)
                        _set_mat_slot0(obj, col_disabled_mat)
                    elif is_overlay:
                        if is_hit:
                            obj.color = (1.00, 0.86, 0.08, 1.0)
                            _set_mat_slot0(obj, col_b_active_mat)
                        else:
                            obj.color = (0.10, 0.85, 1.00, 1.0)
                            _set_mat_slot0(obj, col_b_idle_mat)
                    else:
                        if is_hit:
                            obj.color = (1.00, 0.26, 0.04, 1.0)
                            _set_mat_slot0(obj, col_active_mat)
                        else:
                            obj.color = (0.10, 0.92, 0.30, 1.0)
                            _set_mat_slot0(obj, col_idle_mat)

                if pr_obj is not None:
                    _set_hide_lazy(pr_obj, not show_pr)
                    if show_pr:
                        pr_obj.matrix_world = mat_w
                        if is_overlay:
                            pr_obj.color = (0.72, 0.45, 1.00, 1.0)
                            _set_mat_slot0(pr_obj, col_b_pr_mat)
                        else:
                            pr_obj.color = (0.12, 0.85, 1.00, 1.0)
                            _set_mat_slot0(pr_obj, col_pr_mat)

    # 6. Update dual-track GPU hardware depth-tested hit batches (zero CPU BVHTree/mesh rebuild!)
    gpu_stats = _rebuild_gpu_hit_batches(scene, state, fr)
    body_hit_faces = int(gpu_stats.get("body_faces", 0))
    cloth_hit_faces = int(gpu_stats.get("cloth_faces", 0))
    total_hit_faces = body_hit_faces + cloth_hit_faces
    b_has_hits = bool(gpu_stats.get("b_has_hits", False))
    b_body_hit_faces = int(gpu_stats.get("b_body_faces", 0))
    b_cloth_hit_faces = int(gpu_stats.get("b_cloth_faces", 0))
    pair_stats = list(gpu_stats.get("pair_stats", []))

    # 7. Store live frame readout (including O(1) 14-cam visibility lookup if scanned)
    active_clip = ""
    for c in state.get("clips", []):
        if int(c["startFrame"]) <= fr <= int(c["endFrame"]):
            active_clip = c["name"]
            break

    vis_sc = 0.0
    vis_body_px = 0
    vis_cloth_px = 0
    vis_cam_lbl = ""
    vis_pair_name = ""
    vis_has = False
    vs = state.get("vis_scan")
    if vs is not None and 0 <= fr < int(vs.get("total_frames", 0)):
        vis_has = True
        vis_sc = float(vs["frame_scores"][fr])
        vis_body_px = int(vs["frame_body_px"][fr])
        vis_cloth_px = int(vs["frame_cloth_px"][fr])
        wc_i = int(vs["frame_worst_cam"][fr])
        if 0 <= wc_i < len(_vis_scan_mod.CAMERAS_14):
            vis_cam_lbl = _vis_scan_mod.CAMERAS_14[wc_i][1]
        vis_pair_name = str(vs["frame_worst_pair"][fr] or "")

    state["readout"] = {
        "frame": fr,
        "active_clip": active_clip,
        "lr_hits": tot_lr_hits,
        "col_hits": tot_col_hits,
        "peak_stretch_pct": peak_stretch * 100.0,
        "peak_jitter_mm": peak_jitter_m * 1000.0,
        "ab_max_diff_mm": max_ab_diff_m * 1000.0,
        "hit_total": total_hit_faces,
        "hit_body": body_hit_faces,
        "hit_cloth": cloth_hit_faces,
        "hit_b_has": b_has_hits,
        "hit_b_body": b_body_hit_faces,
        "hit_b_cloth": b_cloth_hit_faces,
        "hit_visible": total_hit_faces,
        "hit_occluded": 0,
        "hit_eye_src": "GPU硬件深测",
        "hit_pairs": pair_stats,
        "vis_has": vis_has,
        "vis_score": vis_sc,
        "vis_body_px": vis_body_px,
        "vis_cloth_px": vis_cloth_px,
        "vis_cam_label": vis_cam_lbl,
        "vis_worst_pair": vis_pair_name,
    }


def update_qa_frame(scene):
    _refresh_qa_scene(scene, force=False)


def _sync_state_after_undo_redo():
    """Re-align Python _QA_CACHE + WindowManager tuning UI with Blender scene data after Ctrl+Z / Ctrl+Shift+Z."""
    if not _QA_CACHE:
        return
    try:
        _ensure_qa_materials()
    except Exception:
        pass
    for sname in list(_QA_CACHE.keys()):
        state = _QA_CACHE.get(sname)
        scene = bpy.data.scenes.get(sname)
        if state is None or scene is None:
            _QA_CACHE.pop(sname, None)
            continue

        # If Undo rolled back to before QA scene existed, drop stale Python cache cleanly
        has_any_mesh = any(
            bpy.data.objects.get(m["obj_name"]) is not None
            for m in state.get("meshes", [])
        )
        if not has_any_mesh:
            _QA_CACHE.pop(sname, None)
            continue

        # 1. Re-sync eyedropper focus from scene.qa_focus_object
        picked = getattr(scene, "qa_focus_object", None)
        if picked is None:
            state["focus_cloth"] = ""
            state["focus_notice"] = ""
        else:
            resolved = _resolve_cloth_from_obj(state, picked)
            state["focus_cloth"] = resolved or ""
            state["focus_notice"] = ""

        # 2. Check session_id + rev_id snapshot synchronization
        scene_sid = int(getattr(scene, "qa_state_session_id", 0))
        scene_rev = int(getattr(scene, "qa_state_rev_id", 0))
        cur_sid = int(state.get("session_id", 0))
        cur_rev = int(state.get("active_rev_id", 0))

        skip_refresh = False
        if scene_sid != cur_sid:
            # Rolled back across a full action/session reload boundary: never overwrite meshes with wrong-session arrays!
            state["history_notice"] = "已撤回到上一段动作边界（跨动作不支持回溯，请点按钮重新载入或重算）"
            skip_refresh = True
        elif scene_rev != cur_rev:
            if _restore_qa_snapshot(scene, state, scene_rev):
                pass
            else:
                state["history_notice"] = f"已撤出最近 {_QA_HISTORY_MAX_STEPS} 步快照上限，请点按钮重算"
                # Still verify A/B objects exist so stale AB metadata isn't kept
                ab = state.get("ab")
                if ab:
                    has_ab_objs = any(
                        bpy.data.objects.get(m["obj_name"]) is not None
                        for m in ab.get("meshes", [])
                    )
                    if not has_ab_objs:
                        state["ab"] = None
        else:
            state["history_notice"] = ""
            # Same rev_id (user undid a non-snapshot scene edit like color mode or focus): verify A/B objects
            ab = state.get("ab")
            if ab:
                has_ab_objs = any(
                    bpy.data.objects.get(m["obj_name"]) is not None
                    for m in ab.get("meshes", [])
                )
                if not has_ab_objs:
                    state["ab"] = None

        # 3. Reset transient color/GPU caches & force-refresh scene + viewport redraw
        for m in state.get("meshes", []):
            m["dim_attr_applied"] = False
            m["hm_cleared"] = False
        state["bvh_cache"] = None
        _GPU_BATCH_CACHE.pop(sname, None)
        state["last_frame"] = -1
        if not skip_refresh:
            try:
                _apply_play_speed(scene)
                _refresh_qa_scene(scene, force=True)
            except Exception:
                pass

    _tag_view3d_redraw()


@bpy.app.handlers.persistent
def qa_on_undo_redo_post(_scene=None):
    _sync_state_after_undo_redo()


@bpy.app.handlers.persistent
def qa_on_load_post(_dummy=None):
    # Clear stale cache when user opens a different .blend file
    for sname in list(_QA_CACHE.keys()):
        state = _QA_CACHE.get(sname)
        scene = bpy.data.scenes.get(sname)
        if scene is None or state is None:
            _QA_CACHE.pop(sname, None)
            _GPU_BATCH_CACHE.pop(sname, None)
            continue
        has_any_mesh = any(
            bpy.data.objects.get(m["obj_name"]) is not None
            for m in state.get("meshes", [])
        )
        if not has_any_mesh:
            _QA_CACHE.pop(sname, None)
            _GPU_BATCH_CACHE.pop(sname, None)


def _install_qa_handlers():
    for hlist, fname, fn in (
        (bpy.app.handlers.frame_change_post, "update_qa_frame", update_qa_frame),
        (bpy.app.handlers.undo_post, "qa_on_undo_redo_post", qa_on_undo_redo_post),
        (bpy.app.handlers.redo_post, "qa_on_undo_redo_post", qa_on_undo_redo_post),
        (bpy.app.handlers.load_post, "qa_on_load_post", qa_on_load_post),
    ):
        hlist[:] = [h for h in hlist if getattr(h, "__name__", "") != fname]
        hlist.append(fn)
    _install_gpu_hit_handler()


def _remove_qa_handlers():
    for hlist, fname in (
        (bpy.app.handlers.frame_change_post, "update_qa_frame"),
        (bpy.app.handlers.undo_post, "qa_on_undo_redo_post"),
        (bpy.app.handlers.redo_post, "qa_on_undo_redo_post"),
        (bpy.app.handlers.load_post, "qa_on_load_post"),
    ):
        hlist[:] = [h for h in hlist if getattr(h, "__name__", "") != fname]
    _remove_gpu_hit_handler()


def _on_ui_prop_change(self, context):
    if context and context.scene:
        state = _QA_CACHE.get(context.scene.name)
        if state:
            for m in state.get("meshes", []):
                m["dim_attr_applied"] = False
                m["hm_cleared"] = False
            for s in state.get("sims", []):
                s["hm_cleared"] = False
        _GPU_BATCH_CACHE.pop(context.scene.name, None)
        _refresh_qa_scene(context.scene, force=True)
        _tag_view3d_redraw()


def _on_speed_change(self, context):
    if context and context.scene:
        _apply_play_speed(context.scene)


def _on_gamecam_change(self, context):
    if context and context.scene:
        scene = context.scene
        state = _QA_CACHE.get(scene.name)
        if state:
            fr = max(0, min(state["totalFrames"] - 1, int(scene.frame_current)))
            _update_game_cam(scene, state, fr)
            _tag_view3d_redraw()


def _poll_focus_obj(self, obj):
    return obj is not None and obj.type == "MESH"


def _on_focus_obj_change(self, context):
    global _SYNCING_FOCUS
    if _SYNCING_FOCUS or not context or not context.scene:
        return
    scene = context.scene
    state = _QA_CACHE.get(scene.name)
    if not state:
        return
    picked = scene.qa_focus_object
    if picked is None:
        state["focus_cloth"] = ""
        state["focus_notice"] = ""
    else:
        resolved = _resolve_cloth_from_obj(state, picked)
        if resolved:
            state["focus_cloth"] = resolved
            state["focus_notice"] = ""
        else:
            state["focus_cloth"] = ""
            state["focus_notice"] = f"点到的是静态部件（{picked.name}），没有布料物理，已保持看全部"
            _SYNCING_FOCUS = True
            try:
                scene.qa_focus_object = None
            finally:
                _SYNCING_FOCUS = False
    _refresh_qa_scene(scene, force=True)


# ===================== Operators =====================

class VIEW3D_OT_ClothQaSetShading(bpy.types.Operator):
    bl_idname = "cloth_qa.set_shading"
    bl_label = "切换视口着色"
    bl_description = "在「60fps 流畅实体」与「材质·半透明残影预览」之间切换视口显示方式"
    mode: EnumProperty(
        items=[
            ("SOLID", "Solid", "流畅实体模式，播放最跟手（支持顶点色热力图）"),
            ("MATERIAL", "Material Preview", "材质预览模式，可看到真正的半透明残影和碰撞体透明度"),
        ]
    )

    def execute(self, context):
        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                for sp in area.spaces:
                    if sp.type == "VIEW_3D":
                        sp.shading.type = self.mode
        _refresh_qa_scene(context.scene, force=True)
        return {"FINISHED"}


class VIEW3D_OT_ClothQaTogglePlay(bpy.types.Operator):
    bl_idname = "cloth_qa.toggle_play"
    bl_label = "播放 / 暂停"
    bl_description = "开始或暂停当前动画回放（快捷键也可按空格键）"

    def execute(self, context):
        bpy.ops.screen.animation_play()
        return {"FINISHED"}


class VIEW3D_OT_ClothQaStepFrame(bpy.types.Operator):
    bl_idname = "cloth_qa.step_frame"
    bl_label = "逐帧步进"
    bl_description = "把时间轴往前或往后挪一帧，方便定格细看穿模或抖动瞬间"
    delta: IntProperty(default=1)

    def execute(self, context):
        scene = context.scene
        if context.screen.is_animation_playing:
            bpy.ops.screen.animation_play()
        nxt = max(scene.frame_start, min(scene.frame_end, scene.frame_current + self.delta))
        scene.frame_set(nxt)
        return {"FINISHED"}


class VIEW3D_OT_ClothQaSetSpeed(bpy.types.Operator):
    bl_idname = "cloth_qa.set_speed"
    bl_label = "设置回放倍速"
    bl_description = "一键把动画播放速度切到指定倍速（慢放更方便抓拍穿模、翻滚和甩袖瞬间）"
    speed: FloatProperty(default=1.0, min=0.05, max=2.0)

    def execute(self, context):
        context.scene.qa_play_speed = float(self.speed)
        _apply_play_speed(context.scene)
        return {"FINISHED"}


class VIEW3D_OT_ClothQaClearFocus(bpy.types.Operator):
    bl_idname = "cloth_qa.clear_focus"
    bl_label = "取消聚焦"
    bl_description = "退出单部位聚焦模式，恢复显示全部布料、完整颜色、默认碰撞体和全部穿模提示"

    def execute(self, context):
        global _SYNCING_FOCUS
        scene = context.scene
        state = _QA_CACHE.get(scene.name)
        _SYNCING_FOCUS = True
        try:
            scene.qa_focus_object = None
        finally:
            _SYNCING_FOCUS = False
        if state:
            state["focus_cloth"] = ""
            state["focus_notice"] = ""
        _refresh_qa_scene(scene, force=True)
        return {"FINISHED"}


class VIEW3D_OT_ClothQaJumpClip(bpy.types.Operator):
    bl_idname = "cloth_qa.jump_clip"
    bl_label = "跳转动作"
    bl_description = "把时间轴直接跳到这段动作的起始帧"
    start_frame: IntProperty(default=0)

    def execute(self, context):
        context.scene.frame_set(self.start_frame)
        return {"FINISHED"}


class VIEW3D_OT_ClothQaStepClip(bpy.types.Operator):
    bl_idname = "cloth_qa.step_clip"
    bl_label = "切换上/下一段动作"
    bl_description = "在当前缓存包含的多段动作之间一键跳到上一段或下一段的起始帧（到头尾自动循环）"
    direction: IntProperty(default=1)

    def execute(self, context):
        scene = context.scene
        state = _QA_CACHE.get(scene.name)
        if not state:
            return {"CANCELLED"}
        clips = state.get("clips") or []
        if not clips:
            return {"CANCELLED"}
        cur_fr = int(scene.frame_current)
        cur_idx = 0
        for idx, c in enumerate(clips):
            if int(c["startFrame"]) <= cur_fr <= int(c["endFrame"]):
                cur_idx = idx
                break
        step = 1 if self.direction >= 0 else -1
        nxt_idx = (cur_idx + step) % len(clips)
        scene.frame_set(int(clips[nxt_idx]["startFrame"]))
        return {"FINISHED"}


class VIEW3D_OT_ClothQaToggleGameCam(bpy.types.Operator):
    bl_idname = "cloth_qa.toggle_game_cam"
    bl_label = "切入 / 退出游戏视角"
    bl_description = "把当前 3D 视口切进或退出模拟玩家眼睛的第三人称游戏相机（QA_GameCam）"

    def execute(self, context):
        scene = context.scene
        state = _QA_CACHE.get(scene.name)
        if state:
            cam_obj = bpy.data.objects.get(state.get("game_cam_name", "QA_GameCam"))
            if cam_obj is not None:
                scene.camera = cam_obj
                fr = max(0, min(state["totalFrames"] - 1, int(scene.frame_current)))
                _update_game_cam(scene, state, fr)
        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                for sp in area.spaces:
                    if sp.type == "VIEW_3D" and sp.region_3d is not None:
                        r3d = sp.region_3d
                        r3d.view_perspective = "PERSP" if r3d.view_perspective == "CAMERA" else "CAMERA"
        _refresh_qa_scene(scene, force=True)
        return {"FINISHED"}


_GAMECAM_PRESETS: dict[str, tuple[float, float, float, float, float]] = {
    # (dist_m, pitch_deg, yaw_deg, target_z_m, vertical_fov_deg)
    "BACK":     (3.80, 12.00, 0.00,   1.45, 48.0),
    "SPRINT":   (4.50, 12.00, 0.00,   1.45, 48.0),
    "WARDROBE": (5.10, 11.55, 161.28, 1.07, 25.0),
    "FRONT":    (3.40, 10.00, 180.00, 1.25, 48.0),
    "LEFT":     (3.50, 10.00, 90.00,  1.25, 48.0),
    "RIGHT":    (3.50, 10.00, -90.00, 1.25, 48.0),
    "TOP":      (4.20, 52.00, 20.00,  1.05, 48.0),
}


def _match_gamecam_preset(scene) -> str:
    """Return matching preset ID if scene GameCam sliders match a preset within tolerance."""
    d = float(getattr(scene, "qa_gamecam_dist", 3.80))
    p = float(getattr(scene, "qa_gamecam_pitch", 12.0))
    y = float(getattr(scene, "qa_gamecam_yaw", 0.0))
    tz = float(getattr(scene, "qa_gamecam_target_z", 1.45))
    fov = float(getattr(scene, "qa_gamecam_fov", 48.0))
    for pid, (pd, pp, py, ptz, pfov) in _GAMECAM_PRESETS.items():
        if (
            abs(d - pd) <= 0.02
            and abs(p - pp) <= 0.15
            and abs(y - py) <= 0.15
            and abs(tz - ptz) <= 0.02
            and abs(fov - pfov) <= 0.15
        ):
            return pid
    return ""


def _set_viewport_camera_mode(context, enter: bool):
    target = "CAMERA" if enter else "PERSP"
    for area in context.screen.areas:
        if area.type == "VIEW_3D":
            for sp in area.spaces:
                if sp.type == "VIEW_3D" and sp.region_3d is not None:
                    sp.region_3d.view_perspective = target
            area.tag_redraw()


class VIEW3D_OT_ClothQaSetGameCamPreset(bpy.types.Operator):
    bl_idname = "cloth_qa.set_gamecam_preset"
    bl_label = "视角预设"
    bl_description = "按《黑夜君临》regulation.bin 真机参数一键切入该预设游戏视角；已在当前预设时再点一次退出游戏视角"
    preset: EnumProperty(
        items=[
            ("BACK", "真机默认", "对齐游戏 LockCamParam ID=0：距离 3.80m、高度 1.45m、纵画角 FOV 48.0°、俯角 12°（点击直接进游戏视角，再点退出）"),
            ("SPRINT", "疾跑", "对齐游戏 LockCamParam ID=1064（Surge Sprint）：冲刺拉远至 4.50m、高度 1.45m、纵画角 FOV 48.0°（点击直接进游戏视角，再点退出）"),
            ("WARDROBE", "衣柜", "对齐游戏 HeroMenuCameraParam ID=5（圆桌换装标准体型）：距离 5.10m、高度 1.07m、俯角 11.55°、斜前 18.72°、长焦纵画角 25.0°（点击直接进游戏视角，再点退出）"),
            ("FRONT", "正前", "正对角色面部与前裙摆检查（距离 3.4m、高度 1.25m、纵画角 48°；点击直接进游戏视角，再点退出）"),
            ("LEFT", "左侧", "看角色左侧轮廓、左袖和后纱衔接（距离 3.5m、纵画角 48°；点击直接进游戏视角，再点退出）"),
            ("RIGHT", "右侧", "看角色右侧轮廓、右袖和腿部间距（距离 3.5m、纵画角 48°；点击直接进游戏视角，再点退出）"),
            ("TOP", "俯视", "从斜上方看肩披风、领口和裙摆一圈的层次（距离 4.2m、俯角 52°、纵画角 48°；点击直接进游戏视角，再点退出）"),
        ]
    )

    def execute(self, context):
        s = context.scene
        state = _QA_CACHE.get(s.name)
        in_cam = _is_in_camera_view(context)

        # Clicking the already-active preset while in GameCam acts as a quick toggle back to free view
        if in_cam and _match_gamecam_preset(s) == self.preset:
            _set_viewport_camera_mode(context, enter=False)
            _refresh_qa_scene(s, force=True)
            return {"FINISHED"}

        dist, pitch, yaw, tz, fov = _GAMECAM_PRESETS[self.preset]
        s.qa_gamecam_dist = dist
        s.qa_gamecam_pitch = pitch
        s.qa_gamecam_yaw = yaw
        s.qa_gamecam_target_z = tz
        s.qa_gamecam_fov = fov
        if state:
            cam_obj = bpy.data.objects.get(state.get("game_cam_name", "QA_GameCam"))
            if cam_obj is not None:
                s.camera = cam_obj
            fr = max(0, min(state["totalFrames"] - 1, int(s.frame_current)))
            _update_game_cam(s, state, fr)
        _set_viewport_camera_mode(context, enter=True)
        _refresh_qa_scene(s, force=True)
        return {"FINISHED"}


class VIEW3D_OT_ClothQaRefreshVis(bpy.types.Operator):
    bl_idname = "cloth_qa.refresh_vis_filter"
    bl_label = "按当前视角刷新遮挡"
    bl_description = "刷新当前视口的穿模高亮绘制"

    def execute(self, context):
        _refresh_qa_scene(context.scene, force=True)
        _tag_view3d_redraw()
        return {"FINISHED"}


class VIEW3D_OT_ClothQaRunVisScan(bpy.types.Operator):
    bl_idname = "cloth_qa.run_vis_scan"
    bl_label = "开始 14 机位显眼度体检"
    bl_description = "手动调用 RTX 显卡 2048×2048 离屏图集，从 14 个近景特写+360°实战角度一次性扫完全段动画，挑出玩家最容易一眼看到的 Top 5 穿模（500 帧约 1~2 秒）"

    def execute(self, context):
        scene = context.scene
        state = _QA_CACHE.get(scene.name)
        if not state:
            self.report({"ERROR"}, "请先加载一个布料 QA 场景")
            return {"CANCELLED"}
        if not state.get("hits"):
            self.report({"ERROR"}, "当前缓存没有穿模雷达数据，请先勾选「附带穿模雷达」并重跑动作")
            return {"CANCELLED"}
        inc_body = bool(getattr(scene, "qa_show_hits_body", True))
        inc_cloth = bool(getattr(scene, "qa_show_hits_cloth", True))
        if not inc_body and not inc_cloth:
            self.report({"ERROR"}, "请至少开启「布料穿身」或「布料互穿」中的一项")
            return {"CANCELLED"}

        preset = str(getattr(scene, "qa_vis_scan_preset", "RELEASE_FULL") or "RELEASE_FULL")
        focus = str(state.get("focus_cloth", "") or "")
        res = _vis_scan_mod.run_14cam_visibility_scan(
            state,
            preset=preset,
            include_body=inc_body,
            include_cloth=inc_cloth,
            focus_cloth=focus,
        )
        state["vis_scan"] = res
        _refresh_qa_scene(scene, force=True)
        # Force full-window GPU state sync & swap after GPUOffScreen to prevent Blender 5.2 black screen / broken picking
        try:
            wm = bpy.context.window_manager
            if wm is not None:
                for win in wm.windows:
                    if win.screen:
                        for area in win.screen.areas:
                            area.tag_redraw()
                            for reg in area.regions:
                                reg.tag_redraw()
            bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
        except Exception:
            _tag_view3d_redraw()

        dt_s = res["elapsed_ms"] / 1000.0
        top5 = res.get("top5_events", [])
        scope_txt = f"聚焦 {_cloth_label(focus)}" if focus else "全角色"
        if top5:
            t1 = top5[0]
            msg = (
                f"14 机位体检完成（{scope_txt} · {dt_s:.2f}s）："
                f"显眼帧 {res['visible_frames']}/{res['total_frames']}，"
                f"最显眼 #{t1['peak_frame']} {_pair_label(t1['pair_name'])}（{t1['worst_cam_label']} · {t1['peak_score']:.0f}分）"
            )
        else:
            msg = f"14 机位体检完成（{scope_txt} · {dt_s:.2f}s）：14 个角度均未看到任何穿模！"
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class VIEW3D_OT_ClothQaJumpVisEvent(bpy.types.Operator):
    bl_idname = "cloth_qa.jump_vis_event"
    bl_label = "跳到该穿模帧"
    bl_description = "直接跳到这条显眼穿模最严重的峰值帧，并可自动把视角对准最穿帮的机位角度"

    frame: IntProperty(name="目标帧", default=0)
    cam_idx: IntProperty(name="机位编号", default=-1)
    force_aim: BoolProperty(name="强制切视角", default=False)

    def execute(self, context):
        scene = context.scene
        state = _QA_CACHE.get(scene.name)
        if not state:
            return {"CANCELLED"}
        if context.screen and context.screen.is_animation_playing:
            try:
                bpy.ops.screen.animation_play()
            except Exception:
                pass

        fr = max(0, min(state["totalFrames"] - 1, int(self.frame)))
        scene.qa_show_hits = True
        scene.frame_set(fr)
        _refresh_qa_scene(scene, force=True)

        want_aim = bool(self.force_aim) or bool(getattr(scene, "qa_vis_scan_auto_aim", True))
        if want_aim and 0 <= self.cam_idx < len(_vis_scan_mod.CAMERAS_14):
            cam_def = _vis_scan_mod.CAMERAS_14[self.cam_idx]
            yaw_deg, pitch_deg, dist_m = float(cam_def[3]), float(cam_def[4]), float(cam_def[5])
            pel = state.get("pelvis_bl")
            if pel is not None and 0 <= fr < len(pel):
                anchor = Vector((float(pel[fr, 0]), float(pel[fr, 1]), float(pel[fr, 2])))
            else:
                ax, ay = _get_gamecam_anchor_xy(state, fr)
                anchor = Vector((ax, ay, 0.90))

            if _is_in_camera_view(context):
                scene.qa_gamecam_yaw = yaw_deg
                scene.qa_gamecam_pitch = pitch_deg
                scene.qa_gamecam_dist = dist_m
                scene.qa_gamecam_target_z = max(0.2, min(2.0, anchor.z))
                _update_game_cam(scene, state, fr)
            else:
                eye, tgt = _vis_scan_mod.compute_camera_pose(anchor, yaw_deg, pitch_deg, dist_m)
                rot_q = (eye - tgt).to_track_quat("Z", "Y")
                for win in bpy.context.window_manager.windows:
                    scr = win.screen
                    if scr is None:
                        continue
                    for area in scr.areas:
                        if area.type == "VIEW_3D":
                            for sp in area.spaces:
                                if sp.type == "VIEW_3D" and sp.region_3d is not None:
                                    r3d = sp.region_3d
                                    r3d.view_perspective = "PERSP"
                                    r3d.view_location = tgt
                                    r3d.view_distance = dist_m
                                    r3d.view_rotation = rot_q
        _tag_view3d_redraw()
        return {"FINISHED"}


class VIEW3D_OT_ClothQaRunDictAction(bpy.types.Operator):
    bl_idname = "cloth_qa.run_dict_action"
    bl_label = "运行并预览所选动作"
    bl_description = "手动调用独立高速 ClothQaRunner.exe，用上面选好的单个动作或组合套重新跑一次物理仿真并载入视口；若当前已开启 A/B 对比，会自动同步重算并保留 B 版对比"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        global _DICT_LAST_STATUS
        scene = context.scene
        wm = context.window_manager
        state = _QA_CACHE.get(scene.name)
        parts_raw = (getattr(scene, "qa_source_parts", "") or "").strip()
        parts_p = _clean_path(parts_raw)
        parts_path = str(parts_p) if parts_p else ""
        if not parts_path and state:
            parts_path = state.get("source_parts", "")
        if not parts_path or not Path(parts_path).is_file():
            msg = "请先指定有效的皮肤包（.partsbnd.dcx）路径"
            _DICT_LAST_STATUS = msg
            self.report({"ERROR"}, msg)
            return {"CANCELLED"}

        mode = getattr(scene, "qa_dict_mode", "CLIP")
        skel_path = ""
        if mode == "PRESET":
            pkey = getattr(scene, "qa_dict_preset", "")
            prec = _ANIM_DB["presets_by_key"].get(pkey)
            if not prec:
                self.report({"ERROR"}, "当前未选中有效的动作组合预设")
                return {"CANCELLED"}
            clips_spec = prec["clips_spec"]
            skel_path = prec.get("skeleton_archive", "")
            run_label = prec["name"]
        else:
            ckey = getattr(scene, "qa_dict_clip", "")
            crec = _ANIM_DB["clips_by_key"].get(ckey)
            if not crec:
                self.report({"ERROR"}, "当前未选中有效动作")
                return {"CANCELLED"}
            loops = max(1, min(10, int(getattr(scene, "qa_dict_loops", 1))))
            arc = crec.get("archive_resolved", "")
            if arc.lower().endswith(".hkx"):
                clips_spec = f"{arc}:{loops}"
            elif arc:
                clips_spec = f"{arc}|{crec['id']}:{loops}"
            else:
                clips_spec = f"{crec['id']}:{loops}"
            skel_path = crec.get("skeleton_archive", "")
            run_label = f"{crec['cn_name']} ×{loops}"

        # Detect active A/B overlay & applied tuning overrides BEFORE clearing scene
        prev_ab = state.get("ab") if state else None
        prev_ab_mode = getattr(scene, "qa_ab_mode", "WIRE_OVERLAY")
        prev_focus = state.get("focus_cloth", "") if state else ""
        prev_tune_dirty = bool(state.get("tune_dirty", False)) if state else False
        prev_active_ov = dict(state.get("active_cli_overrides") or {}) if state else {}
        focus_only = bool(getattr(wm, "qa_tune_focus_only", True)) and bool(prev_focus)
        ab_plan = None
        ab_warn = ""
        b_cloth_filter = ""
        if prev_ab:
            prev_preset = str(prev_ab.get("preset") or getattr(wm, "qa_tune_ab_preset", "TUNE_VS_BASE") or "TUNE_VS_BASE")
            if prev_ab.get("cli_ov_a") is not None and prev_ab.get("cli_ov_b") is not None:
                if prev_preset == "DUAL_PARTS":
                    pb_clean = _clean_path(prev_ab.get("source_parts_b", "")) or _clean_path(getattr(wm, "qa_source_parts_b", ""))
                    if pb_clean and pb_clean.is_file():
                        ab_plan = {
                            "preset": prev_preset,
                            "parts_a": parts_path,
                            "parts_b": str(pb_clean),
                            "ov_a": dict(prev_ab["cli_ov_a"]),
                            "ov_b": dict(prev_ab["cli_ov_b"]),
                            "label_a": prev_ab.get("label_a", _short_parts_label(parts_path)),
                            "label_b": prev_ab.get("label_b", _short_parts_label(str(pb_clean))),
                        }
                    else:
                        ab_warn = "找不到 B 版皮肤包 (.partsbnd.dcx)"
                else:
                    ab_plan = {
                        "preset": prev_preset,
                        "parts_a": parts_path,
                        "parts_b": parts_path,
                        "ov_a": dict(prev_ab["cli_ov_a"]),
                        "ov_b": dict(prev_ab["cli_ov_b"]),
                        "label_a": prev_ab.get("label_a", "A"),
                        "label_b": prev_ab.get("label_b", "B"),
                    }
            else:
                ok_plan, plan_err, plan = _build_ab_run_plan(
                    parts_path,
                    prev_preset,
                    wm,
                    fallback_parts_b=str(prev_ab.get("source_parts_b", "") or ""),
                )
                if ok_plan:
                    if prev_active_ov and not plan["ov_a"]:
                        plan["ov_a"] = dict(prev_active_ov)
                    ab_plan = plan
                else:
                    ab_warn = plan_err
            if ab_plan and focus_only and len(prev_ab.get("by_cloth", {})) == 1 and prev_focus in prev_ab.get("by_cloth", {}):
                b_cloth_filter = prev_focus

        run_ov_a = (ab_plan["ov_a"] or None) if ab_plan else (prev_active_ov or None)
        run_radar = bool(getattr(scene, "qa_dict_run_radar", False))
        live_dir = _get_live_cache_dir()
        dir_b = _get_tune_cache_dir() / "dict_ab_b"
        t_all = time.time()

        ok_b, msg_b = False, ""
        if ab_plan:
            (ok, msg, elapsed), (ok_b, msg_b, _) = _run_cloth_qa_exe_pair(
                dict(
                    parts_path=parts_path,
                    out_dir=live_dir,
                    clips_spec=clips_spec,
                    skel_path=skel_path,
                    overrides=run_ov_a,
                    run_radar=run_radar,
                ),
                dict(
                    parts_path=ab_plan["parts_b"],
                    out_dir=dir_b,
                    clips_spec=clips_spec,
                    skel_path=skel_path,
                    cloth_filter=b_cloth_filter,
                    skip_static=(not run_radar),
                    overrides=ab_plan["ov_b"] or None,
                    run_radar=run_radar,
                ),
            )
        else:
            ok, msg, elapsed = _run_cloth_qa_exe(
                parts_path=parts_path,
                out_dir=live_dir,
                clips_spec=clips_spec,
                skel_path=skel_path,
                overrides=run_ov_a,
                run_radar=run_radar,
            )
        if not ok:
            _DICT_LAST_STATUS = msg
            self.report({"ERROR"}, msg)
            return {"CANCELLED"}

        res = load_qa_scene(
            str(live_dir),
            scene_name=scene.name,
            save_blend_path="",
            reset_file=True,
            preserve_ui=True,
        )
        new_state = _QA_CACHE.get(scene.name)
        if new_state is not None:
            new_state["active_cli_overrides"] = dict(run_ov_a) if run_ov_a else {}
            new_state["tune_dirty"] = prev_tune_dirty

        if ab_plan:
            if ok_b and new_state is not None:
                ok_pb, msg_pb, peak_mm = _attach_ab_from_dir(
                    scene,
                    new_state,
                    dir_b,
                    ab_plan["label_a"],
                    ab_plan["label_b"],
                    ab_mode=prev_ab_mode,
                    preset_id=ab_plan["preset"],
                    cli_ov_a=ab_plan["ov_a"],
                    cli_ov_b=ab_plan["ov_b"],
                )
                if ok_pb:
                    _record_qa_snapshot(scene, new_state, wm=wm, bump_rev=False)
                    total_dt = time.time() - t_all
                    _DICT_LAST_STATUS = f"已载入「{run_label}」并同步保留 A/B（{res['frames']}帧 · 最大差 {peak_mm:.1f}mm · {total_dt:.2f}s）"
                    self.report({"INFO"}, _DICT_LAST_STATUS)
                    return {"FINISHED"}
                ab_warn = f"B 版叠加失败：{msg_pb}"
            elif not ok_b:
                ab_warn = f"B 版同步计算失败：{msg_b}"

        if ab_warn:
            _DICT_LAST_STATUS = f"已载入「{run_label}」（{res['frames']}帧，A/B 未保留：{ab_warn}）"
            self.report({"WARNING"}, _DICT_LAST_STATUS)
        else:
            ov_tag = f" · {_format_overrides_summary(run_ov_a)}" if run_ov_a else ""
            _DICT_LAST_STATUS = f"已载入「{run_label}」（{res['frames']}帧，耗时 {elapsed:.2f}s{ov_tag}）"
            self.report({"INFO"}, _DICT_LAST_STATUS)
        return {"FINISHED"}


class VIEW3D_OT_ClothQaReloadDicts(bpy.types.Operator):
    bl_idname = "cloth_qa.reload_dicts"
    bl_label = "刷新词典"
    bl_description = "重新读取内置 anim_dict.json、custom_dicts 目录和所有已导入的外部词典文件"

    def execute(self, context):
        global _DICT_LAST_STATUS
        warns = _reload_anim_dicts()
        n_src = len(_ANIM_DB["sources"])
        n_clips = len(_ANIM_DB["clips"])
        n_pre = len(_ANIM_DB["presets"])
        _DICT_LAST_STATUS = f"已刷新：{n_src} 份词典，共 {n_clips} 动作 / {n_pre} 组合"
        if warns:
            self.report({"WARNING"}, "; ".join(warns[:2]))
        else:
            self.report({"INFO"}, _DICT_LAST_STATUS)
        return {"FINISHED"}


class VIEW3D_OT_ClothQaImportDict(bpy.types.Operator):
    bl_idname = "cloth_qa.import_anim_dict"
    bl_label = "导入外部词典 (.json)"
    bl_description = "打开文件选择框，把第三方 Mod 或你自己编写的动作词典 JSON 合并进下拉菜单（不会覆盖内置词典）"

    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        global _DICT_LAST_STATUS
        fp = Path(bpy.path.abspath(self.filepath)).resolve()
        if not fp.is_file():
            self.report({"ERROR"}, f"文件不存在：{fp}")
            return {"CANCELLED"}
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception as e:
            self.report({"ERROR"}, f"JSON 解析失败：{e}")
            return {"CANCELLED"}
        if not isinstance(data, dict) or (not data.get("clips") and not data.get("presets")):
            self.report({"ERROR"}, "该 JSON 里没有 clips 或 presets 字段，无法作为动作词典导入")
            return {"CANCELLED"}

        cur = _load_imported_dict_paths()
        fp_str = str(fp)
        if not any(Path(p).resolve() == fp for p in cur if Path(p).exists()):
            cur.append(fp_str)
            _save_imported_dict_paths(cur)
        _reload_anim_dicts()

        # Switch category dropdown to the newly imported dictionary's first category
        for c in _ANIM_DB["categories"]:
            if Path(c["source_path"]).resolve() == fp:
                try:
                    context.scene.qa_dict_category = c["id"]
                except Exception:
                    pass
                break

        _DICT_LAST_STATUS = f"已导入外部词典：{fp.name}"
        self.report({"INFO"}, _DICT_LAST_STATUS)
        return {"FINISHED"}


class VIEW3D_OT_ClothQaUnloadDict(bpy.types.Operator):
    bl_idname = "cloth_qa.unload_anim_dict"
    bl_label = "卸载外部词典"
    bl_description = "从下拉列表中移除这份手动导入的外部词典（不会删除硬盘上的原文件）"
    dict_path: StringProperty(default="")

    def execute(self, context):
        global _DICT_LAST_STATUS
        target = Path(self.dict_path).resolve() if self.dict_path else None
        cur = _load_imported_dict_paths()
        nxt = [p for p in cur if not target or Path(p).resolve() != target]
        _save_imported_dict_paths(nxt)
        _reload_anim_dicts()
        if _ANIM_DB["categories"]:
            try:
                context.scene.qa_dict_category = _ANIM_DB["categories"][0]["id"]
            except Exception:
                pass
        _DICT_LAST_STATUS = f"已卸载外部词典：{target.name if target else ''}"
        self.report({"INFO"}, _DICT_LAST_STATUS)
        return {"FINISHED"}


class VIEW3D_OT_ClothQaScanAnibnd(bpy.types.Operator):
    bl_idname = "cloth_qa.scan_anibnd"
    bl_label = "从 .anibnd/.hkx 扫描生成词典"
    bl_description = "选中任意外部 Mod 的 .anibnd.dcx 动作包或单条 .hkx，自动扫出全部合法动画、时长与根运动并存成 JSON 词典直接载入面板"

    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.dcx;*.anibnd;*.hkx", options={"HIDDEN"})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        global _DICT_LAST_STATUS
        if not _RUNNER_EXE.is_file():
            self.report({"ERROR"}, f"未找到求解器：{_RUNNER_EXE}")
            return {"CANCELLED"}
        src = Path(bpy.path.abspath(self.filepath)).resolve()
        if not src.is_file():
            self.report({"ERROR"}, f"找不到目标动作文件：{src}")
            return {"CANCELLED"}

        custom_dir = _get_custom_dicts_dir()
        custom_dir.mkdir(parents=True, exist_ok=True)
        stem = src.name
        for suf in (".anibnd.dcx", ".anibnd", ".hkx", ".dcx"):
            if stem.lower().endswith(suf):
                stem = stem[:-len(suf)]
                break
        out_json = custom_dir / f"scan_{stem}.json"

        cmd = [
            str(_RUNNER_EXE),
            "--scan-anibnd", str(src),
            "--out-json", str(out_json),
            "--anim-dir", str(_get_anim_dir()),
            "--category-name", f"[扫描] {stem}",
        ]
        cmd += _get_extra_runner_args()
        aliases_p = _get_aliases_path()
        if aliases_p is not None:
            cmd += ["--aliases", str(aliases_p)]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        t0 = time.time()
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
            timeout=120,
        )
        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip().splitlines()[-1]
            _DICT_LAST_STATUS = f"扫描失败：{err_msg}"
            self.report({"ERROR"}, _DICT_LAST_STATUS)
            return {"CANCELLED"}

        _reload_anim_dicts()
        for c in _ANIM_DB["categories"]:
            if Path(c["source_path"]).resolve() == out_json.resolve():
                try:
                    context.scene.qa_dict_category = c["id"]
                except Exception:
                    pass
                break

        dt = time.time() - t0
        scan_detail = ""
        for ln in reversed((proc.stdout or "").splitlines()):
            if ln.startswith("SCAN_ANIBND_DONE:"):
                m_c = re.search(r"clips=(\d+)", ln)
                m_a = re.search(r"additive=(\d+)", ln)
                m_s = re.search(r"static=(\d+)", ln)
                if m_c:
                    parts_s = [f"{m_c.group(1)}条可用"]
                    if m_a and int(m_a.group(1)) > 0:
                        parts_s.append(f"已滤增量{m_a.group(1)}条")
                    if m_s and int(m_s.group(1)) > 0:
                        parts_s.append(f"滤静态{m_s.group(1)}条")
                    scan_detail = " · " + " / ".join(parts_s)
                break
        _DICT_LAST_STATUS = f"扫描完成 → custom_dicts/{out_json.name}（{dt:.2f}s{scan_detail}）"
        self.report({"INFO"}, _DICT_LAST_STATUS)
        return {"FINISHED"}


# ===================== Stage 3 Tuning Operators =====================

def _resolve_tune_context(scene):
    state = _QA_CACHE.get(scene.name)
    if not state:
        return None, "", "", "", "请先加载一个 Cloth QA 场景"
    p_clean = _clean_path(getattr(scene, "qa_source_parts", ""))
    parts_path = (str(p_clean) if p_clean else "") or state.get("source_parts", "")
    if not parts_path or not Path(parts_path).is_file():
        return None, "", "", "", "找不到有效的皮肤包（.partsbnd.dcx），请在顶部主控选择皮肤包"
    clips_spec = _infer_clips_spec_from_state(state)
    skel_path = state.get("skeleton_archive", "")
    return state, parts_path, clips_spec, skel_path, ""


class VIEW3D_OT_ClothQaTuneRefresh(bpy.types.Operator):
    bl_idname = "cloth_qa.tune_refresh"
    bl_label = "刷新预览"
    bl_description = "手动调用高速 ClothQaRunner.exe，按当前面板里的开关和滑条重算布料并原地热更新（支持 1 下 Ctrl+Z 撤销回上一版）"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        global _TUNE_LAST_STATUS
        scene = context.scene
        wm = context.window_manager
        state, parts_path, clips_spec, skel_path, err = _resolve_tune_context(scene)
        if err:
            _TUNE_LAST_STATUS = err
            self.report({"ERROR"}, err)
            return {"CANCELLED"}

        focus = state.get("focus_cloth", "")
        focus_only = bool(getattr(wm, "qa_tune_focus_only", True)) and bool(focus)
        cloth_filter = focus if focus_only else ""
        overrides = _collect_tune_overrides(wm)
        out_dir = _get_tune_cache_dir() / "tune_run"
        base_dir = Path(state["qa_dir"]) if state.get("qa_dir") else None
        want_radar = bool(state.get("hits")) or bool(getattr(scene, "qa_dict_run_radar", True))
        static_ref = base_dir if (base_dir and base_dir.is_dir() and base_dir.resolve() != out_dir.resolve()) else None

        ok, msg, elapsed = _run_cloth_qa_exe(
            parts_path=parts_path,
            out_dir=out_dir,
            clips_spec=clips_spec,
            skel_path=skel_path,
            cloth_filter=cloth_filter,
            skip_static=True,
            overrides=overrides,
            run_radar=want_radar and (static_ref is not None),
            static_cache_dir=static_ref,
        )
        if not ok:
            _TUNE_LAST_STATUS = msg
            self.report({"ERROR"}, msg)
            return {"CANCELLED"}

        ok_p, msg_p, n_patched = _hot_patch_cloths_from_dir(scene, state, out_dir)
        if not ok_p:
            # Frame count changed (e.g. inferred legacy spec differed); fallback to full reload safely
            ok2, msg2, elapsed2 = _run_cloth_qa_exe(
                parts_path=parts_path,
                out_dir=out_dir,
                clips_spec=clips_spec,
                skel_path=skel_path,
                cloth_filter="",
                skip_static=False,
                overrides=overrides,
                run_radar=want_radar,
            )
            if not ok2:
                _TUNE_LAST_STATUS = msg2
                self.report({"ERROR"}, msg2)
                return {"CANCELLED"}
            load_qa_scene(str(out_dir), scene_name=scene.name, reset_file=True, preserve_ui=True)
            new_st = _QA_CACHE.get(scene.name)
            if new_st is not None:
                new_st["active_cli_overrides"] = dict(overrides)
                _record_qa_snapshot(scene, new_st, wm=wm, bump_rev=False)
            _TUNE_LAST_STATUS = f"已重载刷新全部域（耗时 {elapsed + elapsed2:.2f}s · {_format_overrides_summary(overrides)}）"
            self.report({"INFO"}, _TUNE_LAST_STATUS)
            return {"FINISHED"}

        state["active_cli_overrides"] = dict(overrides)
        if state.get("ab"):
            state["ab"]["cli_ov_a"] = dict(overrides)
        scope_lbl = _cloth_label(focus) if focus_only else f"全部 {n_patched} 域"
        _TUNE_LAST_STATUS = f"已热刷新 {scope_lbl}（{elapsed:.2f}s · {_format_overrides_summary(overrides)}）"
        _record_qa_snapshot(scene, state, wm=wm, bump_rev=True)
        self.report({"INFO"}, _TUNE_LAST_STATUS)
        return {"FINISHED"}


class VIEW3D_OT_ClothQaTuneMakeAB(bpy.types.Operator):
    bl_idname = "cloth_qa.tune_make_ab"
    bl_label = "一键生成 A/B 对比"
    bl_description = "按上方所选的对比方案自动算出 A/B 两份结果并叠成同屏青色线框/残影（支持 1 下 Ctrl+Z / Ctrl+Shift+Z 秒撤秒重做）"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        global _TUNE_LAST_STATUS
        scene = context.scene
        wm = context.window_manager
        state, parts_path, clips_spec, skel_path, err = _resolve_tune_context(scene)
        if err:
            _TUNE_LAST_STATUS = err
            self.report({"ERROR"}, err)
            return {"CANCELLED"}

        preset = getattr(wm, "qa_tune_ab_preset", "TUNE_VS_BASE")
        ok_plan, plan_err, plan = _build_ab_run_plan(parts_path, preset, wm)
        if not ok_plan:
            _TUNE_LAST_STATUS = plan_err
            self.report({"ERROR"}, _TUNE_LAST_STATUS)
            return {"CANCELLED"}

        focus = state.get("focus_cloth", "")
        focus_only = bool(getattr(wm, "qa_tune_focus_only", True)) and bool(focus)
        cloth_filter = str(plan.get("cloth_filter_override") or "") or (focus if focus_only else "")
        parts_a = plan["parts_a"]
        parts_b = plan["parts_b"]
        ov_a = plan["ov_a"]
        ov_b = plan["ov_b"]
        label_a = plan["label_a"]
        label_b = plan["label_b"]

        dir_a = _get_tune_cache_dir() / "ab_a"
        dir_b = _get_tune_cache_dir() / "ab_b"
        base_dir = Path(state["qa_dir"]) if state.get("qa_dir") else None
        want_radar = bool(state.get("hits")) or bool(getattr(scene, "qa_dict_run_radar", True))
        static_ref = base_dir if (base_dir and base_dir.is_dir() and base_dir.resolve() != dir_a.resolve()) else None
        t_all = time.time()

        same_parts_ab = (Path(parts_a).resolve() == Path(parts_b).resolve())
        (ok_a, msg_a, _), (ok_b, msg_b, _) = _run_cloth_qa_exe_pair(
            dict(
                parts_path=parts_a,
                out_dir=dir_a,
                clips_spec=clips_spec,
                skel_path=skel_path,
                cloth_filter=cloth_filter,
                skip_static=True,
                overrides=ov_a,
                run_radar=want_radar and (static_ref is not None),
                static_cache_dir=static_ref,
            ),
            dict(
                parts_path=parts_b,
                out_dir=dir_b,
                clips_spec=clips_spec,
                skel_path=skel_path,
                cloth_filter=cloth_filter,
                skip_static=same_parts_ab,
                overrides=ov_b,
                run_radar=want_radar and ((not same_parts_ab) or (static_ref is not None)),
                static_cache_dir=(static_ref if same_parts_ab else None),
            ),
        )
        if not ok_a:
            _TUNE_LAST_STATUS = f"A 版计算失败：{msg_a}"
            self.report({"ERROR"}, _TUNE_LAST_STATUS)
            return {"CANCELLED"}
        if not ok_b:
            _TUNE_LAST_STATUS = f"B 版计算失败：{msg_b}"
            self.report({"ERROR"}, _TUNE_LAST_STATUS)
            return {"CANCELLED"}

        ok_pa, msg_pa, _ = _hot_patch_cloths_from_dir(scene, state, dir_a)
        if not ok_pa:
            _TUNE_LAST_STATUS = f"A 版热更新失败：{msg_pa}"
            self.report({"ERROR"}, _TUNE_LAST_STATUS)
            return {"CANCELLED"}

        cur_ab_mode = getattr(scene, "qa_ab_mode", "WIRE_OVERLAY")
        target_ab_mode = cur_ab_mode if cur_ab_mode in ("WIRE_OVERLAY", "GHOST_ALPHA", "SIDE_BY_SIDE") else "WIRE_OVERLAY"
        ok_pb, msg_pb, peak_mm = _attach_ab_from_dir(
            scene,
            state,
            dir_b,
            label_a,
            label_b,
            ab_mode=target_ab_mode,
            preset_id=preset,
            cli_ov_a=ov_a,
            cli_ov_b=ov_b,
        )
        if not ok_pb:
            _TUNE_LAST_STATUS = f"B 版叠加失败：{msg_pb}"
            self.report({"ERROR"}, _TUNE_LAST_STATUS)
            return {"CANCELLED"}

        if preset == "OPT_CHAMPION" and state.get("ab"):
            state["ab"]["opt_run_key"] = str(plan.get("opt_run_key") or "")
            state["ab"]["opt_rank"] = int(plan.get("opt_rank") or _OPT_ACTIVE_AB_RANK)
            state["ab"]["opt_cloth"] = cloth_filter
        total_s = time.time() - t_all
        state["active_cli_overrides"] = dict(ov_a)
        state["tune_dirty"] = False
        scope_lbl = _cloth_label(cloth_filter) if cloth_filter else "全部域"
        _TUNE_LAST_STATUS = f"A/B 已就绪 [{label_a} vs {label_b}] · {scope_lbl} · 最大差 {peak_mm:.1f}mm（{total_s:.2f}s）"
        _record_qa_snapshot(scene, state, wm=wm, bump_rev=True)
        self.report({"INFO"}, _TUNE_LAST_STATUS)
        return {"FINISHED"}


class VIEW3D_OT_ClothQaClearAB(bpy.types.Operator):
    bl_idname = "cloth_qa.clear_ab"
    bl_label = "退出 A/B"
    bl_description = "移除当前同屏 B 版对照模型，回到单版本试播模式（切换动作时不再额外算 B 版；支持 Ctrl+Z 撤销恢复）"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        global _TUNE_LAST_STATUS
        scene = context.scene
        wm = context.window_manager
        state = _QA_CACHE.get(scene.name)
        if not state or not state.get("ab"):
            return {"CANCELLED"}

        _clear_ab_collection(scene, recreate=False)
        _GPU_BATCH_CACHE.pop(scene.name, None)

        state["ab"] = None
        state["last_frame"] = -1
        _refresh_qa_scene(scene, force=True)
        _record_qa_snapshot(scene, state, wm=wm, bump_rev=True)
        _TUNE_LAST_STATUS = "已退出 A/B 对比（恢复单版本试播）"
        self.report({"INFO"}, _TUNE_LAST_STATUS)
        return {"FINISHED"}


class VIEW3D_OT_ClothQaTuneReset(bpy.types.Operator):
    bl_idname = "cloth_qa.tune_reset"
    bl_label = "重置全部调参"
    bl_description = "把本页所有物理开关和滑条全部重置为未调参（按文件默认运行），并立即刷新预览（支持 Ctrl+Z 撤销）"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        global _SYNCING_TUNE, _TUNE_LAST_STATUS
        scene = context.scene
        wm = context.window_manager
        _SYNCING_TUNE = True
        try:
            wm.qa_tune_tm_mode = "AUTHORED"
            wm.qa_tune_tm_blend = 0.50
            wm.qa_tune_tm_graded = False
            wm.qa_tune_tm_min_speed = 1.5
            wm.qa_tune_tm_max_speed = 7.0
            wm.qa_tune_tm_min_blend = 0.10
            wm.qa_tune_tm_max_blend = 0.65
            wm.qa_tune_tm_rot_enable = False
            wm.qa_tune_tm_rot_min_speed = 180.0
            wm.qa_tune_tm_rot_max_speed = 720.0
            wm.qa_tune_tm_rot_min_blend = 0.00
            wm.qa_tune_tm_rot_max_blend = 0.65
            wm.qa_tune_col_enable = True
            wm.qa_tune_lr_enable = True
            wm.qa_tune_gravity_scale = 1.0
            wm.qa_tune_stretch_scale = 1.0
            wm.qa_tune_bend_scale = 1.0
            wm.qa_tune_lr_scale = 1.0
            wm.qa_tune_air_drag = 0.0
            wm.qa_tune_damping_override = False
            wm.qa_tune_damping = 0.950
            wm.qa_tune_substeps_override = False
            wm.qa_tune_substeps = 1
        finally:
            _SYNCING_TUNE = False

        state, parts_path, clips_spec, skel_path, err = _resolve_tune_context(scene)
        if err:
            _TUNE_LAST_STATUS = "已重置全部调参为默认状态"
            return {"FINISHED"}

        focus = state.get("focus_cloth", "")
        focus_only = bool(getattr(wm, "qa_tune_focus_only", True)) and bool(focus)
        out_dir = _get_tune_cache_dir() / "tune_run"
        base_dir = Path(state["qa_dir"]) if state.get("qa_dir") else None
        want_radar = bool(state.get("hits")) or bool(getattr(scene, "qa_dict_run_radar", True))
        static_ref = base_dir if (base_dir and base_dir.is_dir() and base_dir.resolve() != out_dir.resolve()) else None
        ok, msg, elapsed = _run_cloth_qa_exe(
            parts_path=parts_path,
            out_dir=out_dir,
            clips_spec=clips_spec,
            skel_path=skel_path,
            cloth_filter=focus if focus_only else "",
            skip_static=True,
            overrides=None,
            run_radar=want_radar and (static_ref is not None),
            static_cache_dir=static_ref,
        )
        if ok:
            _hot_patch_cloths_from_dir(scene, state, out_dir)
            state["active_cli_overrides"] = {}
            if state.get("ab"):
                state["ab"]["cli_ov_a"] = {}
            _TUNE_LAST_STATUS = f"已重置为文件默认模拟（{elapsed:.2f}s）"
            _record_qa_snapshot(scene, state, wm=wm, bump_rev=True)
        else:
            _TUNE_LAST_STATUS = f"控件已重置，刷新失败：{msg}"
        self.report({"INFO"}, _TUNE_LAST_STATUS)
        return {"FINISHED"}


class VIEW3D_OT_ClothQaTuneReadAuthored(bpy.types.Operator):
    bl_idname = "cloth_qa.tune_read_authored"
    bl_label = "填入文件原值"
    bl_description = "把当前聚焦部位原本写在 _c.hkx 文件里的 TransferMotion、阻尼和子步数填进下方滑条，方便在此基础上微调"
    bl_options = set()

    def execute(self, context):
        global _SYNCING_TUNE, _TUNE_LAST_STATUS
        scene = context.scene
        wm = context.window_manager
        state = _QA_CACHE.get(scene.name)
        if not state:
            return {"CANCELLED"}
        focus = state.get("focus_cloth", "")
        authored_map = state.get("authored_by_cloth", {})
        info = authored_map.get(focus) if focus else (next(iter(authored_map.values()), None) if authored_map else None)
        if not info:
            self.report({"WARNING"}, "当前缓存未记录文件原值，请先点一次「应用调参并刷新」自动读取")
            return {"CANCELLED"}

        _SYNCING_TUNE = True
        try:
            tm_en = bool(info.get("tm_enabled", False))
            wm.qa_tune_tm_mode = "ON" if tm_en else "OFF"
            b_max = max(0.0, min(1.0, float(info["tm_blend"]))) if tm_en else 0.45
            b_min = max(0.0, min(1.0, float(info.get("tm_min_blend", b_max)))) if tm_en else 0.10
            s_min = max(0.0, min(20.0, float(info.get("tm_min_speed", 0.0))))
            s_max = max(s_min, min(25.0, float(info.get("tm_max_speed", 1.0))))
            is_graded = tm_en and (abs(b_max - b_min) > 0.005)
            wm.qa_tune_tm_blend = b_max
            wm.qa_tune_tm_graded = is_graded
            if is_graded:
                wm.qa_tune_tm_min_speed = s_min
                wm.qa_tune_tm_max_speed = s_max
                wm.qa_tune_tm_min_blend = b_min
                wm.qa_tune_tm_max_blend = b_max
            rot_en = tm_en and bool(info.get("tm_rot_enabled", False))
            wm.qa_tune_tm_rot_enable = rot_en
            if rot_en:
                wm.qa_tune_tm_rot_min_speed = max(0.0, min(1080.0, float(info.get("tm_rot_min_speed", 180.0))))
                wm.qa_tune_tm_rot_max_speed = max(wm.qa_tune_tm_rot_min_speed, min(1440.0, float(info.get("tm_rot_max_speed", 720.0))))
                wm.qa_tune_tm_rot_min_blend = max(0.0, min(1.0, float(info.get("tm_rot_min_blend", 0.0))))
                wm.qa_tune_tm_rot_max_blend = max(0.0, min(1.0, float(info.get("tm_rot_max_blend", 0.60))))
            wm.qa_tune_damping = max(0.0, min(0.999, float(info["damping"])))
            wm.qa_tune_substeps = max(1, min(4, int(info["substeps"])))
            wm.qa_tune_stretch_scale = 1.0
            wm.qa_tune_bend_scale = 1.0
            wm.qa_tune_lr_scale = 1.0
        finally:
            _SYNCING_TUNE = False
        tm_lbl = f"{info['tm_blend']:.2f}" if info.get("tm_enabled") else "关"
        _TUNE_LAST_STATUS = f"已填入文件原值：TM={tm_lbl} 阻尼={info['damping']:.3f} 子步={info['substeps']}"
        self.report({"INFO"}, _TUNE_LAST_STATUS)
        return {"FINISHED"}


class VIEW3D_OT_ClothQaTuneTmPreset(bpy.types.Operator):
    bl_idname = "cloth_qa.tune_tm_preset"
    bl_label = "TransferMotion 手感预设"
    bl_description = "一键把 TransferMotion 填为常用手感起点（仅填滑条、不占撤销点、不自动重算，改好后点「应用调参并刷新」生效）"
    bl_options = set()
    preset: EnumProperty(
        items=[
            ("CONST", "恒定随动", "常规固定中等随动（0.45 恒定，关闭旋转随动），适合重面料长裙稳妥防迎风"),
            ("GRADED", "走轻跑强", "按移速渐变（1.5~7.0 m/s 对应 0.10→0.65）：走路吃自然微风与脚步弹跳，疾跑自动加强防迎风凹坑"),
            ("ANTI_WHIP", "急转防甩", "走轻跑强 + 高速旋转随动（180~720°/s 对应 0.00→0.70）：走跑不干扰扭胯，180° 急转自动稳住裙摆与后纱防甩飞打结"),
        ]
    )

    def execute(self, context):
        global _SYNCING_TUNE, _TUNE_LAST_STATUS
        s = context.scene
        w = context.window_manager
        _SYNCING_TUNE = True
        try:
            w.qa_tune_tm_mode = "ON"
            if self.preset == "CONST":
                w.qa_tune_tm_graded = False
                w.qa_tune_tm_blend = 0.45
                w.qa_tune_tm_rot_enable = False
                msg = "已填入「恒定随动」(0.45)，请点应用调参并刷新"
            elif self.preset == "GRADED":
                w.qa_tune_tm_graded = True
                w.qa_tune_tm_min_speed = 1.5
                w.qa_tune_tm_max_speed = 7.0
                w.qa_tune_tm_min_blend = 0.10
                w.qa_tune_tm_max_blend = 0.65
                w.qa_tune_tm_rot_enable = False
                msg = "已填入「走轻跑强」(1.5~7.0m/s → 0.10~0.65)，请点应用调参并刷新"
            else:  # ANTI_WHIP
                w.qa_tune_tm_graded = True
                w.qa_tune_tm_min_speed = 1.5
                w.qa_tune_tm_max_speed = 7.0
                w.qa_tune_tm_min_blend = 0.10
                w.qa_tune_tm_max_blend = 0.60
                w.qa_tune_tm_rot_enable = True
                w.qa_tune_tm_rot_min_speed = 180.0
                w.qa_tune_tm_rot_max_speed = 720.0
                w.qa_tune_tm_rot_min_blend = 0.00
                w.qa_tune_tm_rot_max_blend = 0.70
                msg = "已填入「急转防甩」(含 180~720°/s 旋转随动)，请点应用调参并刷新"
        finally:
            _SYNCING_TUNE = False

        state = _QA_CACHE.get(s.name)
        if state is not None:
            state["tune_dirty"] = True
        _TUNE_LAST_STATUS = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class VIEW3D_OT_ClothQaTuneCopyParams(bpy.types.Operator):
    bl_idname = "cloth_qa.tune_copy_params"
    bl_label = "复制当前参数"
    bl_description = "把目前调参面板里的参数覆写整理成简明文本复制到剪贴板，方便直接回填到你的构建脚本"
    bl_options = set()

    def execute(self, context):
        global _TUNE_LAST_STATUS
        scene = context.scene
        wm = context.window_manager
        state = _QA_CACHE.get(scene.name)
        focus = state.get("focus_cloth", "") if state else ""
        ov = _collect_tune_overrides(wm)
        cli_str = " ".join(f"{k} {v}" for k, v in ov.items()) if ov else "(未调参·按文件默认)"
        summary = _format_overrides_summary(ov)
        text = f"[ClothQA 调参记录] 部位={focus or '全部'} | {summary} | CLI: {cli_str}"
        try:
            wm.clipboard = text
        except Exception:
            pass
        _TUNE_LAST_STATUS = f"已复制：{summary}"
        self.report({"INFO"}, f"已复制到剪贴板：{summary}")
        return {"FINISHED"}


# ===================== Empty-Scene Onboarding Operators (Extension Ready) =====================

class VIEW3D_OT_ClothQaQuickLaunch(bpy.types.Operator):
    bl_idname = "cloth_qa.quick_launch"
    bl_label = "一键快速试播"
    bl_description = "用选好的 A 版皮肤包和动作组合套立刻跑一次布料物理仿真，并直接载入 3D 视口开始排查"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        global _DICT_LAST_STATUS
        scene = context.scene
        p_clean = _clean_path(getattr(scene, "qa_source_parts", ""))
        if p_clean is None or not p_clean.is_file():
            self.report({"ERROR"}, "请先点击「A版包」右侧文件夹图标，选择一个 .partsbnd.dcx 皮肤包")
            return {"CANCELLED"}
        if not _ANIM_DB["categories"]:
            _reload_anim_dicts()
        pkey = getattr(scene, "qa_dict_preset", "")
        prec = _ANIM_DB["presets_by_key"].get(pkey)
        if prec is None and _ANIM_DB["presets"]:
            prec = _ANIM_DB["presets"][0]
        if prec is not None:
            clips_spec = prec["clips_spec"]
            skel_path = prec.get("skeleton_archive", "")
            run_label = prec["name"]
        else:
            clips_spec = "a000_020000:2,a000_023200:3,a000_027000:1,a000_050020:1"
            skel_path = ""
            run_label = "默认 4 动作"

        live_dir = _get_live_cache_dir()
        run_radar = bool(getattr(scene, "qa_dict_run_radar", False))
        ok, msg, elapsed = _run_cloth_qa_exe(
            parts_path=str(p_clean),
            out_dir=live_dir,
            clips_spec=clips_spec,
            skel_path=skel_path,
            run_radar=run_radar,
        )
        if not ok:
            _DICT_LAST_STATUS = msg
            self.report({"ERROR"}, msg)
            return {"CANCELLED"}

        res = load_qa_scene(str(live_dir), scene_name=scene.name or "ClothQA_Workshop", reset_file=True, preserve_ui=False)
        _DICT_LAST_STATUS = f"已开箱载入「{run_label}」（{res['frames']}帧，{elapsed:.2f}s）"
        self.report({"INFO"}, _DICT_LAST_STATUS)
        return {"FINISHED"}


class VIEW3D_OT_ClothQaQuickDualAB(bpy.types.Operator):
    bl_idname = "cloth_qa.quick_dual_ab"
    bl_label = "双版本 A/B 一键对比"
    bl_description = "用选好的 A 版和 B 版两个皮肤包各算一遍当前动作组合，并直接进入同屏青色线框/残影 A/B 对比（带自动参数 Diff）"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        global _TUNE_LAST_STATUS
        scene = context.scene
        wm = context.window_manager
        pa = _clean_path(getattr(scene, "qa_source_parts", ""))
        pb = _clean_path(getattr(wm, "qa_source_parts_b", ""))
        if pa is None or not pa.is_file():
            self.report({"ERROR"}, "请先指定有效的 A 版皮肤包 (.partsbnd.dcx)")
            return {"CANCELLED"}
        if pb is None or not pb.is_file():
            self.report({"ERROR"}, "请先指定有效的 B 版皮肤包 (.partsbnd.dcx)")
            return {"CANCELLED"}
        if not _ANIM_DB["categories"]:
            _reload_anim_dicts()
        pkey = getattr(scene, "qa_dict_preset", "")
        prec = _ANIM_DB["presets_by_key"].get(pkey) or (_ANIM_DB["presets"][0] if _ANIM_DB["presets"] else None)
        clips_spec = prec["clips_spec"] if prec else "a000_020000:2,a000_023200:3,a000_027000:1,a000_050020:1"
        skel_path = prec.get("skeleton_archive", "") if prec else ""
        run_radar = bool(getattr(scene, "qa_dict_run_radar", False))

        dir_a = _get_tune_cache_dir() / "quick_ab_a"
        dir_b = _get_tune_cache_dir() / "quick_ab_b"
        t0 = time.time()
        (ok_a, msg_a, _), (ok_b, msg_b, _) = _run_cloth_qa_exe_pair(
            dict(parts_path=str(pa), out_dir=dir_a, clips_spec=clips_spec, skel_path=skel_path, run_radar=run_radar),
            dict(parts_path=str(pb), out_dir=dir_b, clips_spec=clips_spec, skel_path=skel_path, run_radar=run_radar),
        )
        if not ok_a:
            self.report({"ERROR"}, f"A 版计算失败：{msg_a}")
            return {"CANCELLED"}
        if not ok_b:
            self.report({"ERROR"}, f"B 版计算失败：{msg_b}")
            return {"CANCELLED"}

        la = _short_parts_label(str(pa))
        lb = _short_parts_label(str(pb))
        wm.qa_tune_ab_preset = "DUAL_PARTS"
        res = load_qa_ab(str(dir_a), str(dir_b), label_a=la, label_b=lb, scene_name=scene.name or "ClothQA_AB", ab_mode="WIRE_OVERLAY", reset_file=True, preset_id="DUAL_PARTS")
        elapsed = time.time() - t0
        _TUNE_LAST_STATUS = f"双版对比就绪：{la} vs {lb} · 最大差 {res.get('ab_peak_diff_mm', 0.0)}mm（{elapsed:.2f}s）"
        st_cur = _QA_CACHE.get(scene.name)
        if st_cur is not None:
            _record_qa_snapshot(scene, st_cur, wm=wm, bump_rev=False)
        self.report({"INFO"}, _TUNE_LAST_STATUS)
        return {"FINISHED"}


class VIEW3D_OT_ClothQaOpenCacheDir(bpy.types.Operator):
    bl_idname = "cloth_qa.open_cache_dir"
    bl_label = "打开已有 QA 缓存目录"
    bl_description = "选中任意包含 qa_meta.json 的历史缓存文件夹（如 _qa_demo\\v27），无需重算直接秒开载入"
    bl_options = {"REGISTER", "UNDO"}

    directory: StringProperty(subtype="DIR_PATH")
    filepath: StringProperty(subtype="FILE_PATH")

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        cand = Path(bpy.path.abspath(self.directory or self.filepath)).resolve()
        if cand.is_file():
            cand = cand.parent
        if not (cand / "qa_meta.json").is_file():
            self.report({"ERROR"}, f"该目录里未找到 qa_meta.json：{cand}")
            return {"CANCELLED"}
        res = load_qa_scene(str(cand), scene_name=context.scene.name or "ClothQA_Workshop", reset_file=True)
        self.report({"INFO"}, f"已载入缓存：{cand.name}（{res['frames']}帧，{res['cloths']}布料域）")
        return {"FINISHED"}


class VIEW3D_OT_ClothQaOpenPrefs(bpy.types.Operator):
    bl_idname = "cloth_qa.open_prefs"
    bl_label = "插件路径与环境设置"
    bl_description = "打开 Blender 偏好设置并直接定位到「黑夜君临布料工坊」插件配置页（可改动作库、缓存目录与依赖路径）"

    def execute(self, context):
        if not _EXT_PACKAGE:
            self.report({"INFO"}, "当前为脚本直接运行模式，未以扩展包安装；拖入插件 zip 安装后即可在偏好设置中配置")
            return {"FINISHED"}
        try:
            bpy.ops.preferences.addon_show(module=_EXT_PACKAGE)
        except Exception as e:
            self.report({"WARNING"}, f"无法自动跳转偏好设置：{e}")
        return {"FINISHED"}


# ===================== 1 + 4 Top-Level Panels (Collapsible + Drag-Reorderable) =====================

def _is_in_camera_view(context) -> bool:
    for area in context.screen.areas:
        if area.type == "VIEW_3D":
            for sp in area.spaces:
                if sp.type == "VIEW_3D" and sp.region_3d is not None:
                    return sp.region_3d.view_perspective == "CAMERA"
    return False


def _get_viewport_shading_type(context) -> str:
    for area in context.screen.areas:
        if area.type == "VIEW_3D":
            for sp in area.spaces:
                if sp.type == "VIEW_3D":
                    return sp.shading.type
    return "SOLID"


class VIEW3D_PT_ClothQaHeader(bpy.types.Panel):
    bl_label = "布料工坊 · 主控"
    bl_idname = "VIEW3D_PT_ClothQaHeader"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Cloth QA"
    bl_order = 0

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        wm = context.window_manager
        state = _QA_CACHE.get(scene.name)

        # 1. Status + Compact Live Readout + Target Parts Package (Global Prerequisite)
        top = layout.box()
        col_top = top.column(align=True)
        if not state:
            if not _ANIM_DB["categories"]:
                _reload_anim_dicts()
            env = check_runtime_env()
            col_top.label(text="布料可视化工坊 v3.5.0 · 开箱即用", icon="OUTLINER_OB_ARMATURE")
            env_ok = env["exe_ok"] and env["dotnet_ok"] and env["anim_ok"] and env["deps_ok"] and env["oodle_ok"] and env["res_ok"]
            if env_ok:
                gpu_tag = f" · OpenCL GPU 就绪" if env.get("opencl_ok") else " · CPU 多核"
                col_top.label(text=f"核心环境就绪（{env['deps_mode']}{gpu_tag}）", icon="CHECKMARK")
                if not env.get("optuna_ok"):
                    col_top.label(text="提示：未装 Optuna（可去设置一键安装，不装也能用内置 NumPy 炼丹）", icon="INFO")
            else:
                missing = []
                if not env["exe_ok"]:
                    missing.append("求解器exe")
                if not env["dotnet_ok"]:
                    missing.append(".NET 10运行时")
                if not env["deps_ok"] or not env["res_ok"]:
                    missing.append("Smithbox目录")
                if not env["oodle_ok"]:
                    missing.append("游戏目录(oo2core_9)")
                if not env["anim_ok"]:
                    missing.append("动作库c0000")
                col_top.label(text=f"待配置：{', '.join(missing)}", icon="ERROR")
                if _EXT_PACKAGE:
                    col_top.operator("cloth_qa.open_prefs", text="点此打开插件设置（含一键引导）", icon="PREFERENCES")

            # Quick Single-Pack Launch
            qbox = layout.box()
            qbox.label(text="快速试播皮肤包", icon="PLAY")
            qbox.prop(scene, "qa_source_parts", text="A版包")
            pa = _clean_path(getattr(scene, "qa_source_parts", ""))
            if pa:
                qbox.label(text=f"A：{_short_parts_label(str(pa))}", icon="FILE_3D")
            qbox.prop(scene, "qa_dict_preset", text="动作套")
            qbox.prop(scene, "qa_dict_run_radar", text="计算穿模红三角")
            row_q = qbox.row()
            row_q.scale_y = 1.25
            row_q.operator("cloth_qa.quick_launch", text="一键试播此皮肤包", icon="PLAY")

            # Quick Dual-Pack A/B Compare
            abq = layout.box()
            abq.label(text="双版本直接 A/B 对比", icon="MOD_MIRROR")
            abq.prop(wm, "qa_source_parts_b", text="B版包")
            pb = _clean_path(getattr(wm, "qa_source_parts_b", ""))
            if pb:
                abq.label(text=f"B：{_short_parts_label(str(pb))}", icon="FILE_3D")
            abq.operator("cloth_qa.quick_dual_ab", text="一键生成双版本 A/B 对比", icon="OVERLAY")

            # Open existing cache or preferences
            ubox = layout.box()
            row_u = ubox.row(align=True)
            row_u.operator("cloth_qa.open_cache_dir", text="打开已有缓存目录", icon="FILE_FOLDER")
            if _EXT_PACKAGE:
                row_u.operator("cloth_qa.open_prefs", text="插件设置", icon="PREFERENCES")
            return

        ro = state.get("readout", {})
        cur_fr = ro.get("frame", int(scene.frame_current))
        tot_fr = state["totalFrames"]
        clip_name = ro.get("active_clip", "")
        clip_disp = _clip_cn_label(clip_name) if clip_name else ""
        hdr = scene.name + (f" · {clip_disp}" if clip_disp else "")
        col_top.label(text=hdr, icon="OUTLINER_OB_ARMATURE")

        # Compact 1-2 line readout right in the always-visible header
        line1 = f"#{cur_fr}/{tot_fr - 1} · 拉扯 {ro.get('peak_stretch_pct', 0.0):.0f}% · 限位 {ro.get('lr_hits', 0)} · 碰撞 {ro.get('col_hits', 0)}"
        col_top.label(text=line1)
        extras = [f"微抖 {ro.get('peak_jitter_mm', 0.0):.2f}mm"]
        if state.get("ab"):
            extras.append(f"A/B差 {ro.get('ab_max_diff_mm', 0.0):.1f}mm")
        if state.get("hits") and getattr(scene, "qa_show_hits", True):
            hb = ro.get("hit_body", 0)
            hc = ro.get("hit_cloth", 0)
            extras.append(f"穿身 {hb}面 · 互穿 {hc}面")
        col_top.label(text=" · ".join(extras))
        if ro.get("vis_has"):
            vs_cur = state.get("vis_scan") or {}
            stale_mark = " (已过期)" if vs_cur.get("stale") else ""
            vsc = float(ro.get("vis_score", 0.0))
            if vsc > 0.0:
                cam_lbl = ro.get("vis_cam_label", "")
                wp = ro.get("vis_worst_pair", "")
                wp_s = f" · {_pair_label(wp)}" if wp else ""
                col_top.label(text=f"14机位显眼度：{vsc:.0f}分（{cam_lbl}{wp_s}）{stale_mark}", icon="VIEW_CAMERA")
            else:
                col_top.label(text=f"14机位显眼度：0分（本帧 14 角度均不可见）{stale_mark}", icon="CHECKMARK")
        cur_src = (getattr(scene, "qa_source_parts", "") or "").strip() or state.get("source_parts", "")
        if cur_src:
            ov_a_txt = _format_meta_overrides(state.get("overrides"))
            ver_line = f"当前版：{_short_parts_label(cur_src)}" + (f" [{ov_a_txt}]" if ov_a_txt else "")
            col_top.label(text=ver_line, icon="FILE_3D")
        row_src = top.row(align=True)
        row_src.prop(scene, "qa_source_parts", text="A版包")
        row_src.operator("cloth_qa.open_cache_dir", text="", icon="FILE_FOLDER")
        if _EXT_PACKAGE:
            row_src.operator("cloth_qa.open_prefs", text="", icon="PREFERENCES")

        # 2. Playback, Clip Step & Speed Controls
        pbox = layout.box()
        playing = bool(context.screen.is_animation_playing)
        has_multi_clips = len(state.get("clips", [])) > 1
        row_play = pbox.row(align=True)
        sub_prev_c = row_play.row(align=True)
        sub_prev_c.enabled = has_multi_clips
        sub_prev_c.operator("cloth_qa.step_clip", text="", icon="REW").direction = -1
        row_play.operator("cloth_qa.step_frame", text="", icon="PREV_KEYFRAME").delta = -1
        row_play.operator(
            "cloth_qa.toggle_play",
            text="暂停" if playing else "播放",
            icon="PAUSE" if playing else "PLAY",
            depress=playing,
        )
        row_play.operator("cloth_qa.step_frame", text="", icon="NEXT_KEYFRAME").delta = 1
        sub_next_c = row_play.row(align=True)
        sub_next_c.enabled = has_multi_clips
        sub_next_c.operator("cloth_qa.step_clip", text="", icon="FF").direction = 1

        pbox.prop(scene, "qa_play_speed", text="倍速", slider=True)
        row_spd = pbox.row(align=True)
        cur_spd = float(getattr(scene, "qa_play_speed", 1.0))
        for sp_val, sp_txt in [(0.1, "0.1×"), (0.25, "0.25×"), (0.5, "0.5×"), (1.0, "1×"), (2.0, "2×")]:
            op = row_spd.operator("cloth_qa.set_speed", text=sp_txt, depress=(abs(cur_spd - sp_val) < 0.015))
            op.speed = sp_val

        # 3. Viewport Quick Bar (Solid / Material / GameCam) + Color Mode
        focus = state.get("focus_cloth", "")
        vbox = layout.box()
        sh_type = _get_viewport_shading_type(context)
        in_cam = _is_in_camera_view(context)
        row_vp = vbox.row(align=True)
        row_vp.operator("cloth_qa.set_shading", text="60fps实体", depress=(sh_type == "SOLID")).mode = "SOLID"
        row_vp.operator("cloth_qa.set_shading", text="材质透明", depress=(sh_type == "MATERIAL")).mode = "MATERIAL"
        row_vp.operator(
            "cloth_qa.toggle_game_cam",
            text="退出视角" if in_cam else "游戏视角",
            icon="VIEW_CAMERA",
            depress=in_cam,
        )
        vbox.prop(scene, "qa_color_mode", text="着色")
        if scene.qa_color_mode == "AB_DIFF":
            ab_cur = state.get("ab")
            if not ab_cur:
                vbox.label(text="当前无 B 版（已显示中性灰，请先点下方生成 A/B）", icon="INFO")
            elif focus and focus not in ab_cur.get("by_cloth", {}):
                vbox.label(text="当前聚焦部位未含在 B 版中，点下方可重算该部位 A/B", icon="INFO")
            else:
                leg = _COLOR_LEGENDS.get(scene.qa_color_mode, "")
                if leg:
                    vbox.label(text=leg)
        elif scene.qa_color_mode != "PART_COLOR":
            leg = _COLOR_LEGENDS.get(scene.qa_color_mode, "")
            if leg:
                vbox.label(text=leg)

        # 4. Eyedropper Part Focus + Single-Domain Fast Compute Toggle
        fbox = layout.box()
        row_f = fbox.row(align=True)
        row_f.prop(scene, "qa_focus_object", text="聚焦")
        sub_cf = row_f.row(align=True)
        sub_cf.enabled = bool(focus)
        sub_cf.operator("cloth_qa.clear_focus", text="取消聚焦", icon="X")
        if focus:
            fbox.label(text=f"当前：{_cloth_label(focus)}（其余已淡化）", icon="VIS_SEL_11")
            fbox.prop(wm, "qa_tune_focus_only", text=f"仅重算聚焦部位（{focus} · ~1秒）")
        elif state.get("focus_notice"):
            fbox.label(text=state["focus_notice"], icon="ERROR")
        else:
            fbox.label(text="点吸管直接戳 3D 模型里的裙子/披风/袖子")

        if state.get("history_notice"):
            hbox = layout.box()
            hbox.label(text=state["history_notice"], icon="ERROR")

        # 5. Unified A/B Compare (Version Identity + Dual-Pack Picker + Pending Mismatch Hint + Overlay Mode + Param Diff)
        abox = layout.box()
        row_abh = abox.row(align=True)
        row_abh.label(text="A/B 同屏对比", icon="MOD_MIRROR")
        if state.get("ab"):
            row_abh.operator("cloth_qa.clear_ab", text="退出 A/B", icon="X")
        abox.prop(wm, "qa_tune_ab_preset", text="对比项")
        if wm.qa_tune_ab_preset == "DUAL_PARTS":
            abox.prop(wm, "qa_source_parts_b", text="B版包")
            b_src_sel = (getattr(wm, "qa_source_parts_b", "") or "").strip()
            if b_src_sel:
                abox.label(text=f"待比 B：{_short_parts_label(b_src_sel)}", icon="FILE_3D")
        ab_mismatch = _get_ab_pending_mismatch(scene, state, wm=wm)
        if ab_mismatch:
            abox.label(text=ab_mismatch, icon="INFO")
        row_ab = abox.row()
        row_ab.scale_y = 1.15
        row_ab.alert = bool(ab_mismatch)
        ab_btn_txt = "更新 A/B 对比" if state.get("ab") else "生成 A/B 对比"
        row_ab.operator("cloth_qa.tune_make_ab", text=ab_btn_txt, icon="OVERLAY")

        if state.get("ab"):
            ab = state["ab"]
            col_ab = abox.column(align=True)
            cur_preset = str(ab.get("preset") or "")
            if cur_preset:
                col_ab.label(text=f"当前显示：{_AB_PRESET_SHORT_LABELS.get(cur_preset, cur_preset)}", icon="CHECKMARK")
            ver_a = ab.get("ver_a") or ab.get("label_a", "A")
            ver_b = ab.get("ver_b") or ab.get("label_b", "B")
            tag_a = ab.get("ov_tag_a") or (ab.get("label_a", "") if ab.get("label_a") not in ("", "A", ver_a) else "")
            tag_b = ab.get("ov_tag_b") or (ab.get("label_b", "") if ab.get("label_b") not in ("", "B", ver_b) else "")
            ab_mode_cur = getattr(scene, "qa_ab_mode", "WIRE_OVERLAY")
            role_a = "蓝标" if ab_mode_cur == "SIDE_BY_SIDE" else "实体"
            role_b = {"WIRE_OVERLAY": "青线", "GHOST_ALPHA": "青影", "SIDE_BY_SIDE": "橙标", "HIDDEN": "隐藏"}.get(ab_mode_cur, "对照")
            col_ab.label(text=f"A({role_a})：{ver_a}" + (f" [{tag_a}]" if tag_a else ""), icon="SHADING_SOLID")
            col_ab.label(text=f"B({role_b})：{ver_b}" + (f" [{tag_b}]" if tag_b else ""), icon="SHADING_WIRE")
            col_ab.prop(scene, "qa_ab_mode", text="显示")
            if scene.qa_ab_mode == "SIDE_BY_SIDE":
                col_ab.prop(scene, "qa_ab_offset", text="并排间距(m)", slider=True)
                col_ab.prop(scene, "qa_ab_show_badges", text="头顶显示 A / B 标识")
            if scene.qa_ab_mode != "HIDDEN":
                col_ab.prop(scene, "qa_ab_sync_overlays", text="B 版同步透视层（碰撞体/热力/穿模）")
            if ab.get("warning"):
                col_ab.label(text=ab["warning"], icon="ERROR")

            # Parameter diff checklist (automatically follows eyedropper focus)
            pdiff = ab.get("param_diff_by_cloth", {})
            odiff = ab.get("override_diff_lines", [])
            dbox = abox.box()
            dcol = dbox.column(align=True)
            if focus:
                c_lines = pdiff.get(focus, [])
                all_lines = list(odiff) + list(c_lines)
                if all_lines:
                    dcol.label(text=f"{_cloth_label(focus)} 参数变化 ({len(all_lines)}项)", icon="FILE_TEXT")
                    for ln in all_lines[:8]:
                        dcol.label(text=f"• {ln}")
                    if len(all_lines) > 8:
                        dcol.label(text=f"…其余 {len(all_lines) - 8} 项已省略")
                else:
                    dcol.label(text=f"{_cloth_label(focus)}：A 与 B 物理参数完全一致", icon="CHECKMARK")
            else:
                if odiff:
                    dcol.label(text=f"覆写参数差异 ({len(odiff)}项)", icon="FILE_TEXT")
                    for ln in odiff[:5]:
                        dcol.label(text=f"• {ln}")
                if pdiff:
                    changed_names = [_CLOTH_CN_NAMES.get(cn, cn) for cn in pdiff.keys()]
                    dcol.label(text=f"配置有改动 ({len(pdiff)} 域)：{', '.join(changed_names)}", icon="FILE_TEXT")
                    shown = 0
                    for cn, lns in pdiff.items():
                        short_cn = _CLOTH_CN_NAMES.get(cn, cn)
                        for ln in lns:
                            if shown >= 5:
                                break
                            dcol.label(text=f"• [{short_cn}] {ln}")
                            shown += 1
                        if shown >= 5:
                            break
                    tot_lines = sum(len(v) for v in pdiff.values())
                    if tot_lines > shown:
                        dcol.label(text=f"…共 {tot_lines} 项，用吸管戳部位看明细")
                elif not odiff:
                    dcol.label(text="全部布料物理参数一致（无配置差异）", icon="CHECKMARK")


class VIEW3D_PT_ClothQaObserve(bpy.types.Panel):
    bl_label = "透视观察"
    bl_idname = "VIEW3D_PT_ClothQaObserve"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Cloth QA"
    bl_order = 1

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        state = _QA_CACHE.get(scene.name)
        if not state:
            layout.label(text="请先加载 QA 场景")
            return

        # 1. Heatmap fine controls (color mode dropdown is pinned in header)
        if scene.qa_color_mode != "PART_COLOR":
            box = layout.box()
            box.label(text="热力图细调", icon="SHADING_RENDERED")
            box.prop(scene, "qa_heatmap_target", text="显示层")
            if scene.qa_color_mode == "STRAIN":
                box.prop(scene, "qa_strain_max_pct", text="拉扯红线(%)", slider=True)
            elif scene.qa_color_mode == "JITTER":
                box.prop(scene, "qa_jitter_eps_mm", text="微抖阈值(mm)", slider=True)

        # 2. Colliders & LocalRange Needles
        box2 = layout.box()
        box2.label(text="碰撞体与限位笼", icon="MESH_CAPSULE")
        if state.get("focus_cloth"):
            box2.label(text="（已聚焦：仅显示当前部位专属碰撞体与针）", icon="FILTER")
        box2.prop(scene, "qa_show_colliders", text="显示碰撞体线框")
        if scene.qa_show_colliders:
            box2.prop(scene, "qa_show_pr_shell", text="有效碰撞壳 (+粒子半径)")
            box2.prop(scene, "qa_hide_disabled_colliders", text="隐藏未启用碰撞体")
            box2.prop(scene, "qa_only_active_colliders", text="仅亮正在顶布料的")
        box2.prop(scene, "qa_show_lr_needles", text="LocalRange 限位针")
        if scene.qa_show_lr_needles:
            box2.prop(scene, "qa_lr_needles_all", text="显示全部（不限触顶）")

        # 3. Dual-Track GPU Hardware Depth-Tested Clipping Overlay (v3.1.0)
        vbox = layout.box()
        vbox.label(text="穿模高亮 & GPU 硬件遮挡", icon="HIDE_OFF")
        vbox.prop(scene, "qa_show_hits", text="显示穿模高亮（显卡直绘）")
        if not state.get("hits"):
            vbox.label(text="当前缓存未算穿模（可在「动作词典」勾选附带雷达）", icon="INFO")
        elif scene.qa_show_hits:
            row_tr = vbox.row(align=True)
            row_tr.prop(scene, "qa_show_hits_body", text="布料穿身(深红)", toggle=True)
            row_tr.prop(scene, "qa_show_hits_cloth", text="布料互穿(橙红)", toggle=True)
            vbox.prop(scene, "qa_vis_hidden_mode", text="遮挡方式")

            ro = state.get("readout", {})
            hb = ro.get("hit_body", 0)
            hc = ro.get("hit_cloth", 0)
            rmeta = state.get("radar_meta") or {}
            ex_tag = "根部豁免:开" if rmeta.get("root_exempt") else "根部豁免:关"
            stat = vbox.column(align=True)
            stat.label(text=f"本帧双面：穿身 {hb} 面 · 互穿 {hc} 面", icon="CHECKMARK" if (hb + hc) == 0 else "ERROR")
            if ro.get("hit_b_has"):
                bhb = ro.get("hit_b_body", 0)
                bhc = ro.get("hit_b_cloth", 0)
                stat.label(text=f"对比 B 版：穿身 {bhb} 面 · 互穿 {bhc} 面", icon="CHECKMARK" if (bhb + bhc) == 0 else "INFO")
            stat.label(text=f"GPU 硬件深度遮挡（随当前镜头实时生效 · {ex_tag}）")
            for pname, trk, na, nb in ro.get("hit_pairs", [])[:8]:
                tag = "[穿身]" if trk == 0 else "[互穿]"
                stat.label(text=f"  {tag} {_pair_label(pname)}: {na}+{nb} 面")
            n_pairs_all = len(ro.get("hit_pairs", []))
            if n_pairs_all > 8:
                stat.label(text=f"  …共 {n_pairs_all} 组命中（用吸管聚焦部位看明细）")

        # 3b. RTX 14-Camera Dual-Ring Visibility Scan & Top 5 Leaderboard (v3.2.0)
        sbox = layout.box()
        sbox.label(text="14 机位显眼度体检 & Top 5", icon="VIEW_CAMERA")
        if not state.get("hits"):
            sbox.label(text="需先开启穿模雷达数据才能做 14 机位体检", icon="INFO")
        else:
            sbox.prop(scene, "qa_vis_scan_preset", text="权重")
            sbox.prop(scene, "qa_vis_scan_auto_aim", text="点榜单自动对准最穿帮角度")
            vs = state.get("vis_scan")
            focus_cur = state.get("focus_cloth", "")
            scope_hint = f"仅扫聚焦部位：{_cloth_label(focus_cur)}" if focus_cur else "全角色双轨全景扫描"
            row_sc = sbox.row()
            row_sc.scale_y = 1.2
            is_stale = bool(vs and vs.get("stale"))
            scope_diff = bool(vs and (vs.get("focus_cloth", "") != focus_cur or vs.get("preset") != getattr(scene, "qa_vis_scan_preset", "RELEASE_FULL")))
            row_sc.alert = is_stale
            btn_lbl = "重新扫描 14 机位（参数已变）" if is_stale else ("重新扫描 14 机位体检" if vs else "开始 14 机位显眼度体检")
            row_sc.operator("cloth_qa.run_vis_scan", text=btn_lbl, icon="RENDER_STILL")
            sbox.label(text=f"本次范围：{scope_hint}", icon="FILTER" if focus_cur else "WORLD")

            if vs is not None:
                if is_stale:
                    sbox.label(text="布料参数已变动，下方榜单为旧数据，请点上方重扫", icon="ERROR")
                elif scope_diff:
                    sbox.label(text="当前聚焦部位或权重已切换，点上方可按新条件重扫", icon="INFO")
                dt_s = float(vs.get("elapsed_ms", 0.0)) / 1000.0
                vf = int(vs.get("visible_frames", 0))
                tf = int(vs.get("total_frames", 0))
                bvf = int(vs.get("body_visible_frames", 0))
                cvf = int(vs.get("cloth_visible_frames", 0))
                sc_scope = _cloth_label(vs["focus_cloth"]) if vs.get("focus_cloth") else "全角色"
                s_col = sbox.column(align=True)
                s_col.label(text=f"已扫 {sc_scope} · 耗时 {dt_s:.2f}s · 显眼 {vf}/{tf}帧", icon="CHECKMARK" if vf == 0 else "INFO")
                s_col.label(text=f"穿身可见 {bvf}帧 · 互穿可见 {cvf}帧 · 共 {vs.get('total_events', 0)} 处")

                top5 = vs.get("top5_events", [])
                cur_fr_now = int(scene.frame_current)
                if not top5:
                    sbox.label(text="恭喜！14 个角度均未发现玩家肉眼可见穿模", icon="CHECKMARK")
                else:
                    for ev in top5:
                        in_span = int(ev["start_frame"]) <= cur_fr_now <= int(ev["end_frame"])
                        trk_tag = "穿身" if int(ev["track"]) == 0 else "互穿"
                        p_cn = _pair_label(ev["pair_name"])
                        ev_box = sbox.box()
                        ev_col = ev_box.column(align=True)
                        row_ev = ev_col.row(align=True)
                        op_j = row_ev.operator(
                            "cloth_qa.jump_vis_event",
                            text=f"#{ev['rank']} [{trk_tag}] {p_cn} · 帧{ev['peak_frame']}",
                            icon="PLAY" if in_span else "MARKER_HLT",
                            depress=in_span,
                        )
                        op_j.frame = int(ev["peak_frame"])
                        op_j.cam_idx = int(ev["worst_cam_idx"])
                        op_j.force_aim = False

                        op_cam = row_ev.operator("cloth_qa.jump_vis_event", text="", icon="VIEW_CAMERA")
                        op_cam.frame = int(ev["peak_frame"])
                        op_cam.cam_idx = int(ev["worst_cam_idx"])
                        op_cam.force_aim = True

                        dur_f = int(ev["duration_frames"])
                        span_txt = f"{ev['start_frame']}~{ev['end_frame']}({dur_f}帧)" if dur_f > 1 else "单帧"
                        ev_col.label(text=f"  {ev['worst_cam_label']} · {span_txt} · {ev['peak_score']:.0f}分 ({ev['peak_px']}px)")

        # 4. Full Live Numeric Readout
        ro = state.get("readout", {})
        box3 = layout.box()
        box3.label(text=f"当前帧 #{ro.get('frame', 0)} 详细读数", icon="INFO")
        col = box3.column(align=True)
        col.label(text=f"最大拉扯 : {ro.get('peak_stretch_pct', 0.0):.1f} %")
        col.label(text=f"限位触顶 : {ro.get('lr_hits', 0)} 个")
        col.label(text=f"碰撞接触 : {ro.get('col_hits', 0)} 个")
        col.label(text=f"微抖峰值 : {ro.get('peak_jitter_mm', 0.0):.2f} mm")
        if state.get("ab"):
            col.label(text=f"A/B 最大差: {ro.get('ab_max_diff_mm', 0.0):.1f} mm")


class VIEW3D_PT_ClothQaAnims(bpy.types.Panel):
    bl_label = "动作词典"
    bl_idname = "VIEW3D_PT_ClothQaAnims"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Cloth QA"
    bl_order = 2
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        state = _QA_CACHE.get(scene.name)
        if not _ANIM_DB["categories"]:
            _reload_anim_dicts()

        # 1. Quick-jump inside currently loaded cache
        if state:
            ro = state.get("readout", {})
            cur_clip = ro.get("active_clip", "")
            box = layout.box()
            box.label(text="当前动作段跳转", icon="ACTION")
            col = box.column(align=True)
            for c in state.get("clips", []):
                sf = int(c["startFrame"])
                ef = int(c["endFrame"])
                lbl = f"{_clip_cn_label(c['name'])}  ({sf}~{ef}帧)"
                op = col.operator("cloth_qa.jump_clip", text=lbl, depress=(c["name"] == cur_clip))
                op.start_frame = sf

        # 2. Dictionary picker + Manual Run via ClothQaRunner.exe (source parts is pinned in header)
        dbox = layout.box()
        dbox.label(text="游戏 & 外部动作词典试播", icon="BOOKMARKS")

        row_m = dbox.row(align=True)
        row_m.prop(scene, "qa_dict_mode", expand=True)

        if scene.qa_dict_mode == "PRESET":
            dbox.prop(scene, "qa_dict_preset", text="组合套")
            prec = _ANIM_DB["presets_by_key"].get(getattr(scene, "qa_dict_preset", ""))
            if prec and prec.get("note"):
                dbox.label(text=prec["note"], icon="INFO")
        else:
            dbox.prop(scene, "qa_dict_category", text="分类")
            dbox.prop(scene, "qa_dict_clip", text="动作")
            crec = _ANIM_DB["clips_by_key"].get(getattr(scene, "qa_dict_clip", ""))
            if crec:
                if crec.get("note"):
                    dbox.label(text=crec["note"], icon="INFO")
                row_lp = dbox.row(align=True)
                row_lp.prop(scene, "qa_dict_loops", text="循环次数", slider=True)
                if crec.get("skeleton_archive"):
                    dbox.label(text=f"骨架：{Path(crec['skeleton_archive']).name}", icon="ARMATURE_DATA")

        dbox.prop(scene, "qa_dict_run_radar", text="计算穿模红三角（多花几秒）")

        row_go = dbox.row()
        row_go.scale_y = 1.25
        has_ab = bool(state and state.get("ab"))
        base_txt = "运行并预览此组合" if scene.qa_dict_mode == "PRESET" else "运行并预览此动作"
        btn_txt = f"{base_txt}（同步保留 A/B）" if has_ab else base_txt
        row_go.operator("cloth_qa.run_dict_action", text=btn_txt, icon="PLAY")

        if _DICT_LAST_STATUS:
            dbox.label(text=_DICT_LAST_STATUS, icon="CHECKMARK")

        # 3. External Dictionary Import / Auto-Scan / Management
        ebox = layout.box()
        ebox.label(text="外部动作包 / Mod 词典扩展", icon="FILE_FOLDER")
        row_e1 = ebox.row(align=True)
        row_e1.operator("cloth_qa.import_anim_dict", text="导入词典 (.json)", icon="IMPORT")
        row_e1.operator("cloth_qa.reload_dicts", text="", icon="FILE_REFRESH")
        ebox.operator("cloth_qa.scan_anibnd", text="从 .anibnd / .hkx 扫描生成词典", icon="VIEWZOOM")

        col_s = ebox.column(align=True)
        for src in _ANIM_DB["sources"]:
            tag = "内置" if src["kind"] == "builtin" else ("目录" if src["kind"] == "custom_dir" else "导入")
            row_s = col_s.row(align=True)
            row_s.label(text=f"[{tag}] {src['name']} ({src['clips']}条)")
            if src["kind"] == "imported":
                op_u = row_s.operator("cloth_qa.unload_anim_dict", text="", icon="X")
                op_u.dict_path = src["path"]


class VIEW3D_PT_ClothQaTuning(bpy.types.Panel):
    bl_label = "实时调参"
    bl_idname = "VIEW3D_PT_ClothQaTuning"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Cloth QA"
    bl_order = 3
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        state = _QA_CACHE.get(scene.name)
        if not state:
            layout.label(text="请先加载 QA 场景")
            return

        focus = state.get("focus_cloth", "")
        authored_map = state.get("authored_by_cloth", {})

        # 0. Authored baseline reference readout
        rbox = layout.box()
        if focus and focus in authored_map:
            ai = authored_map[focus]
            if ai["tm_enabled"]:
                b0 = ai.get("tm_min_blend", ai["tm_blend"])
                b1 = ai["tm_blend"]
                if abs(b1 - b0) > 0.005:
                    tm_txt = f"分级({b0:.2f}→{b1:.2f})"
                else:
                    tm_txt = f"开({b1:.2f})"
                if ai.get("tm_rot_enabled"):
                    tm_txt += f"+旋({ai.get('tm_rot_max_blend', 0.0):.2f})"
            else:
                tm_txt = "关"
            row_r = rbox.row(align=True)
            row_r.label(text=f"文件原值 [{_cloth_label(focus)}]", icon="MOD_PHYSICS")
            row_r.operator("cloth_qa.tune_read_authored", text="填入滑条", icon="PASTEDOWN")
            rbox.label(text=f"TM={tm_txt} · 阻尼={ai['damping']:.3f} · 重力={ai['gravity_y']:.1f} · 子步={ai['substeps']}")
        elif focus:
            rbox.label(text=f"当前聚焦：{_cloth_label(focus)}（刷新后读取文件原值）", icon="MOD_PHYSICS")
        else:
            rbox.label(text="未锁定单部位（在顶部吸管戳部位可开启 1 秒单域快算）", icon="INFO")

        # 1. Three troubleshooting switches + TransferMotion advanced curve & rotational follow
        wm = context.window_manager
        sbox = layout.box()
        sbox.label(text="物理总开关", icon="PREFERENCES")
        col_tm = sbox.column(align=True)
        col_tm.label(text="TransferMotion")
        row_tm = col_tm.row(align=True)
        row_tm.prop(wm, "qa_tune_tm_mode", expand=True)
        if wm.qa_tune_tm_mode == "ON":
            tm_box = sbox.box()
            row_tp = tm_box.row(align=True)
            row_tp.operator("cloth_qa.tune_tm_preset", text="恒定随动").preset = "CONST"
            row_tp.operator("cloth_qa.tune_tm_preset", text="走轻跑强").preset = "GRADED"
            row_tp.operator("cloth_qa.tune_tm_preset", text="急转防甩").preset = "ANTI_WHIP"

            tm_box.prop(wm, "qa_tune_tm_graded", text="按移速分级（走轻跑强）")
            if wm.qa_tune_tm_graded:
                row_ts = tm_box.row(align=True)
                row_ts.prop(wm, "qa_tune_tm_min_speed", text="起步 m/s")
                row_ts.prop(wm, "qa_tune_tm_max_speed", text="满速 m/s")
                row_tb = tm_box.row(align=True)
                row_tb.prop(wm, "qa_tune_tm_min_blend", text="低速随动", slider=True)
                row_tb.prop(wm, "qa_tune_tm_max_blend", text="高速随动", slider=True)
            else:
                tm_box.prop(wm, "qa_tune_tm_blend", text="恒定随动强度", slider=True)

            tm_box.prop(wm, "qa_tune_tm_rot_enable", text="启用旋转随动（急转防甩）")
            if wm.qa_tune_tm_rot_enable:
                row_rs = tm_box.row(align=True)
                row_rs.prop(wm, "qa_tune_tm_rot_min_speed", text="起转 °/s")
                row_rs.prop(wm, "qa_tune_tm_rot_max_speed", text="满转 °/s")
                row_rb = tm_box.row(align=True)
                row_rb.prop(wm, "qa_tune_tm_rot_min_blend", text="慢转随动", slider=True)
                row_rb.prop(wm, "qa_tune_tm_rot_max_blend", text="急转随动", slider=True)
        row_sw = sbox.row(align=True)
        row_sw.prop(wm, "qa_tune_col_enable", text="碰撞体：开" if wm.qa_tune_col_enable else "碰撞体：关", toggle=True)
        row_sw.prop(wm, "qa_tune_lr_enable", text="LocalRange：开" if wm.qa_tune_lr_enable else "LocalRange：关", toggle=True)

        # 2. Feel & stiffness sliders (column align=False prevents accidental linked dragging)
        fbox = layout.box()
        fbox.label(text="物理手感与刚度微调", icon="SETTINGS")
        col_f = fbox.column(align=False)
        col_f.prop(wm, "qa_tune_gravity_scale", text="重力倍率", slider=True)
        col_f.prop(wm, "qa_tune_stretch_scale", text="拉伸刚度倍率", slider=True)
        col_f.prop(wm, "qa_tune_bend_scale", text="弯曲刚度倍率", slider=True)
        col_f.prop(wm, "qa_tune_lr_scale", text="限位距离倍率", slider=True)
        col_f.prop(wm, "qa_tune_air_drag", text="空气阻力", slider=True)

        row_d = fbox.row(align=True)
        row_d.prop(wm, "qa_tune_damping_override", text="自定义阻尼")
        sub_d = row_d.row(align=True)
        sub_d.enabled = bool(wm.qa_tune_damping_override)
        sub_d.prop(wm, "qa_tune_damping", text="", slider=True)

        row_ss = fbox.row(align=True)
        row_ss.prop(wm, "qa_tune_substeps_override", text="自定义子步数")
        sub_ss = row_ss.row(align=True)
        sub_ss.enabled = bool(wm.qa_tune_substeps_override)
        sub_ss.prop(wm, "qa_tune_substeps", text="")

        # 3. Strict manual Refresh Preview + Reset / Copy (A/B compare is pinned in header)
        abox = layout.box()
        if state.get("tune_dirty"):
            abox.label(text="调参已改动，请点「应用调参并刷新」生效", icon="ERROR")

        row_go = abox.row()
        row_go.scale_y = 1.3
        row_go.alert = bool(state.get("tune_dirty"))
        row_go.operator("cloth_qa.tune_refresh", text="应用调参并刷新", icon="FILE_REFRESH")

        row_u = abox.row(align=True)
        row_u.operator("cloth_qa.tune_reset", text="重置全部调参", icon="LOOP_BACK")
        row_u.operator("cloth_qa.tune_copy_params", text="复制当前参数", icon="COPYDOWN")

        if _TUNE_LAST_STATUS:
            abox.label(text=_TUNE_LAST_STATUS, icon="CHECKMARK")


class VIEW3D_PT_ClothQaCameraAB(bpy.types.Panel):
    bl_label = "游戏摄像机"
    bl_idname = "VIEW3D_PT_ClothQaCameraAB"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Cloth QA"
    bl_order = 4
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        state = _QA_CACHE.get(scene.name)
        if not state:
            layout.label(text="请先加载 QA 场景")
            return

        # Pure Third-Person Game Camera rig controls (Toggle GameCam is pinned in header)
        cbox = layout.box()
        cbox.label(text="游戏视角预设（点按切入/退出）", icon="CAMERA_DATA")
        active_pid = _match_gamecam_preset(scene) if _is_in_camera_view(context) else ""
        row_g = cbox.row(align=True)
        for pid, ptxt in [("BACK", "真机默认"), ("SPRINT", "疾跑"), ("WARDROBE", "衣柜")]:
            row_g.operator("cloth_qa.set_gamecam_preset", text=ptxt, depress=(active_pid == pid)).preset = pid
        row_p = cbox.row(align=True)
        for pid, ptxt in [("FRONT", "正前"), ("LEFT", "左"), ("RIGHT", "右"), ("TOP", "俯")]:
            row_p.operator("cloth_qa.set_gamecam_preset", text=ptxt, depress=(active_pid == pid)).preset = pid

        col_c = cbox.column(align=False)
        col_c.prop(scene, "qa_gamecam_dist", text="距离(m)", slider=True)
        col_c.prop(scene, "qa_gamecam_pitch", text="俯仰角(°)", slider=True)
        col_c.prop(scene, "qa_gamecam_yaw", text="环绕角(°)", slider=True)
        col_c.prop(scene, "qa_gamecam_target_z", text="瞄准高度(m)", slider=True)
        col_c.prop(scene, "qa_gamecam_fov", text="垂直视野 FOV(°)", slider=True)
        cbox.prop(scene, "qa_gamecam_follow_char", text="跟随角色移动")


# ===================== Panel 5: Auto-Evolution Result Shelf (v3.3.0 M5) =====================

_OPT_RUNS_CACHE: list[dict] = []
_OPT_RUNS_BY_KEY: dict[str, dict] = {}
_OPT_LAST_STATUS: str = ""
_OPT_LAST_EXPORT_DIR: str = ""
_OPT_BG_PROC = None
_OPT_BG_PROGRESS_FILE: Path | None = None
_OPT_BG_OUT_DIR: Path | None = None
_OPT_BG_STATUS: str = ""
_OPT_ENUM_ITEMS_REF: list[tuple[str, str, str]] = []
_OPT_EXAM_ITEMS_REF: list[tuple[str, str, str]] = []
_OPT_PROF_ITEMS_REF: list[tuple[str, str, str]] = []


def _get_opt_search_dirs() -> list[Path]:
    dirs: list[Path] = []
    seen: set[str] = set()
    cands: list[Path] = []
    if _USER_DATA_DIR is not None:
        cands.append(_USER_DATA_DIR / "opt_runs")
    cands.append(_TOOL_DIR / "_qa_opt_runs")
    env_runs = os.environ.get("CLOTH_QA_OPT_RUNS_DIR", "").strip().strip('"')
    if env_runs:
        cands.append(Path(env_runs))
    for d in cands:
        try:
            key = str(d.resolve()).lower()
        except Exception:
            key = str(d).lower()
        if key not in seen:
            seen.add(key)
            dirs.append(d)
    return dirs


def _get_default_opt_out_root() -> Path:
    env_runs = os.environ.get("CLOTH_QA_OPT_RUNS_DIR", "").strip().strip('"')
    if env_runs:
        p = Path(env_runs)
        p.mkdir(parents=True, exist_ok=True)
        return p
    if _USER_DATA_DIR is not None:
        p = _USER_DATA_DIR / "opt_runs"
        p.mkdir(parents=True, exist_ok=True)
        return p
    p = _TOOL_DIR / "_qa_opt_runs"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _scan_opt_runs() -> list[dict]:
    global _OPT_RUNS_CACHE, _OPT_RUNS_BY_KEY
    found: list[dict] = []
    seen_files: set[str] = set()
    for base in _get_opt_search_dirs():
        if not base.is_dir():
            continue
        for jf in base.glob("*/candidates.json"):
            try:
                rkey = str(jf.resolve()).lower()
            except Exception:
                rkey = str(jf).lower()
            if rkey in seen_files:
                continue
            seen_files.add(rkey)
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
                meta = data.get("meta") or {}
                champs = data.get("champions") or []
                if not meta or not champs:
                    continue
                found.append({
                    "key": str(jf.resolve()),
                    "dir": str(jf.parent.resolve()),
                    "run_name": jf.parent.name,
                    "created_at": str(meta.get("created_at", "")),
                    "cloth": str(meta.get("cloth", "")),
                    "parts": str(meta.get("parts", "")),
                    "exam_name": str(meta.get("exam_name", "")),
                    "profile_name": str(meta.get("profile_name", "")),
                    "used_gpu": bool(meta.get("used_gpu_finals", False)),
                    "total_s": float((meta.get("timings") or {}).get("total_s", 0.0)),
                    "data": data,
                })
            except Exception:
                continue
    found.sort(key=lambda x: (x["created_at"], x["run_name"]), reverse=True)
    _OPT_RUNS_CACHE = found
    _OPT_RUNS_BY_KEY = {it["key"]: it for it in found}
    return found


def _opt_run_enum_items(self, context):
    global _OPT_ENUM_ITEMS_REF
    if not _OPT_RUNS_CACHE:
        _scan_opt_runs()
    items: list[tuple[str, str, str]] = []
    for it in _OPT_RUNS_CACHE[:24]:
        lbl = f"{it['cloth']} · {it['run_name']}"
        desc = f"{it['exam_name']} | 评分卡:{it['profile_name']} | 耗时 {it['total_s']:.1f}s"
        items.append((it["key"], lbl, desc))
    if not items:
        items.append(("__NONE__", "（暂无炼丹记录，点右侧刷新或下方发起炼丹）", "尚未发现 _qa_opt_runs 下的 candidates.json"))
    _OPT_ENUM_ITEMS_REF = items
    return items


def _opt_exam_enum_items(self, context):
    global _OPT_EXAM_ITEMS_REF
    items: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    verified_paths: list[str] = []
    verified_roles: list[str] = []
    exam_bases = [_TOOL_DIR / "exam_suites"]
    if _USER_DATA_DIR is not None:
        exam_bases.append(_USER_DATA_DIR / "exam_suites")
    for base in exam_bases:
        if not base.is_dir():
            continue
        for jf in sorted(base.glob("*.json")):
            try:
                d = json.loads(jf.read_text(encoding="utf-8"))
                if not d.get("verified", False):
                    continue
                sid = str(d.get("suite_id", jf.stem))
                if sid in seen:
                    continue
                seen.add(sid)
                rpath = str(jf.resolve())
                role_s = str(d.get("target_role", sid))
                verified_paths.append(rpath)
                verified_roles.append(role_s.split("(")[0].strip())
                items.append((rpath, f"{role_s}（已签字）", str(d.get("name", sid))))
            except Exception:
                continue
    if len(verified_paths) >= 2:
        items.insert(
            0,
            (
                ",".join(verified_paths),
                f"联合考卷：{' + '.join(verified_roles)}",
                "去重合并所有已签字角色考卷同考，防止顾此失彼",
            ),
        )
    if not items:
        items.append(("duchess_exam", "女爵考卷 (默认)", "默认女爵考卷"))
    _OPT_EXAM_ITEMS_REF = items
    return items


def _opt_profile_enum_items(self, context):
    global _OPT_PROF_ITEMS_REF
    items: list[tuple[str, str, str]] = [
        ("AUTO", "自动按部位推荐", "根据布料名自动选用轻薄飘纱 / 常规布裙 / 厚重披风评分卡")
    ]
    seen: set[str] = set()
    dirs = [_TOOL_DIR / "score_profiles"]
    if _USER_DATA_DIR is not None:
        dirs.append(_USER_DATA_DIR / "score_profiles")
    for base in dirs:
        if not base.is_dir():
            continue
        for jf in sorted(base.glob("*.json")):
            try:
                d = json.loads(jf.read_text(encoding="utf-8"))
                pid = str(d.get("id", "")).strip()
                if not pid or "dimension_weights" not in d or pid in seen:
                    continue
                seen.add(pid)
                items.append((pid, str(d.get("name", pid)), str(d.get("description", pid))))
            except Exception:
                continue
    _OPT_PROF_ITEMS_REF = items
    return items


def _opt_overrides_to_cli_dict(ov: dict | None) -> dict[str, str]:
    """Convert M3 JSON overrides dict into ClothQaRunner CLI flag dict."""
    if not ov:
        return {}
    out: dict[str, str] = {}
    if ov.get("damping") is not None:
        out["--damping"] = f"{float(ov['damping']):.5f}"
    if ov.get("stretch_scale") is not None and abs(float(ov["stretch_scale"]) - 1.0) > 1e-4:
        out["--stretch-scale"] = f"{float(ov['stretch_scale']):.4f}"
    if ov.get("bend_scale") is not None and abs(float(ov["bend_scale"]) - 1.0) > 1e-4:
        out["--bend-scale"] = f"{float(ov['bend_scale']):.4f}"
    if ov.get("lr_scale") is not None and abs(float(ov["lr_scale"]) - 1.0) > 1e-4:
        out["--lr-scale"] = f"{float(ov['lr_scale']):.4f}"
    if ov.get("gravity_scale") is not None and abs(float(ov["gravity_scale"]) - 1.0) > 1e-4:
        out["--gravity-scale"] = f"{float(ov['gravity_scale']):.4f}"
    if ov.get("substeps") is not None:
        out["--substeps"] = str(int(ov["substeps"]))
    if ov.get("tm_enable") is not None:
        tm_on = bool(ov["tm_enable"])
        out["--tm-enable"] = "1" if tm_on else "0"
        if tm_on:
            if ov.get("tm_min_speed") is not None:
                out["--tm-min-speed"] = f"{float(ov['tm_min_speed']):.2f}"
            if ov.get("tm_max_speed") is not None:
                out["--tm-max-speed"] = f"{float(ov['tm_max_speed']):.2f}"
            if ov.get("tm_min_blend") is not None:
                out["--tm-min-blend"] = f"{float(ov['tm_min_blend']):.4f}"
            if ov.get("tm_max_blend") is not None:
                out["--tm-max-blend"] = f"{float(ov['tm_max_blend']):.4f}"
            rot_on = bool(ov.get("tm_rot_enable", False))
            out["--tm-rot-enable"] = "1" if rot_on else "0"
            if rot_on:
                if ov.get("tm_rot_min_speed") is not None:
                    out["--tm-rot-min-speed"] = f"{float(ov['tm_rot_min_speed']):.1f}"
                if ov.get("tm_rot_max_speed") is not None:
                    out["--tm-rot-max-speed"] = f"{float(ov['tm_rot_max_speed']):.1f}"
                if ov.get("tm_rot_min_blend") is not None:
                    out["--tm-rot-min-blend"] = f"{float(ov['tm_rot_min_blend']):.4f}"
                if ov.get("tm_rot_max_blend") is not None:
                    out["--tm-rot-max-blend"] = f"{float(ov['tm_rot_max_blend']):.4f}"
    c_patches = ov.get("collider_patches")
    if isinstance(c_patches, list) and len(c_patches) > 0:
        cp_path = _get_tune_cache_dir() / "_opt_collider_patches.json"
        cp_path.parent.mkdir(parents=True, exist_ok=True)
        cp_path.write_text(json.dumps(c_patches, ensure_ascii=False), encoding="utf-8")
        out["--collider-patches"] = str(cp_path)
    return out


def _apply_champion_to_wm_sliders(wm, ov: dict | None):
    """Fill Panel 3 sliders with a champion's 6D golden-knob values without triggering dirty spam."""
    global _SYNCING_TUNE
    if wm is None or not ov:
        return
    _SYNCING_TUNE = True
    try:
        tm_on = bool(ov.get("tm_enable", False))
        wm.qa_tune_tm_mode = "ON" if tm_on else "OFF"
        if tm_on:
            wm.qa_tune_tm_graded = True
            wm.qa_tune_tm_min_speed = float(ov.get("tm_min_speed", 1.5))
            wm.qa_tune_tm_max_speed = float(ov.get("tm_max_speed", 5.5))
            wm.qa_tune_tm_min_blend = float(ov.get("tm_min_blend", 0.0))
            wm.qa_tune_tm_max_blend = float(ov.get("tm_max_blend", 0.0))
            wm.qa_tune_tm_blend = float(ov.get("tm_max_blend", 0.0))
            rot_on = bool(ov.get("tm_rot_enable", False))
            wm.qa_tune_tm_rot_enable = rot_on
            if rot_on:
                wm.qa_tune_tm_rot_min_speed = float(ov.get("tm_rot_min_speed", 240.0))
                wm.qa_tune_tm_rot_max_speed = float(ov.get("tm_rot_max_speed", 720.0))
                wm.qa_tune_tm_rot_min_blend = float(ov.get("tm_rot_min_blend", 0.0))
                wm.qa_tune_tm_rot_max_blend = float(ov.get("tm_rot_max_blend", 0.0))
        else:
            wm.qa_tune_tm_graded = False
            wm.qa_tune_tm_rot_enable = False
        wm.qa_tune_col_enable = True
        wm.qa_tune_lr_enable = True
        wm.qa_tune_gravity_scale = float(ov.get("gravity_scale", 1.0))
        wm.qa_tune_stretch_scale = float(ov.get("stretch_scale", 1.0))
        wm.qa_tune_bend_scale = float(ov.get("bend_scale", 1.0))
        wm.qa_tune_lr_scale = float(ov.get("lr_scale", 1.0))
        wm.qa_tune_air_drag = 0.0
        if ov.get("damping") is not None:
            wm.qa_tune_damping_override = True
            wm.qa_tune_damping = max(0.0, min(0.999, float(ov["damping"])))
        if ov.get("substeps") is not None:
            wm.qa_tune_substeps_override = True
            wm.qa_tune_substeps = max(1, min(4, int(ov["substeps"])))
    finally:
        _SYNCING_TUNE = False


def _get_selected_opt_run_and_champ(wm, rank: int) -> tuple[dict | None, dict | None, str]:
    key = getattr(wm, "qa_opt_run_select", "__NONE__")
    if not _OPT_RUNS_BY_KEY:
        _scan_opt_runs()
    run = _OPT_RUNS_BY_KEY.get(key)
    if run is None and _OPT_RUNS_CACHE:
        run = _OPT_RUNS_CACHE[0]
    if run is None:
        return None, None, "未找到可用的炼丹结果（请先刷新列表或跑一次炼丹）"
    champs = run["data"].get("champions") or []
    ch = next((c for c in champs if int(c.get("champion_rank", 0)) == int(rank)), None)
    if ch is None:
        return run, None, f"该次炼丹结果中不存在冠军 #{rank}"
    return run, ch, ""


def _opt_bg_timer():
    global _OPT_BG_PROC, _OPT_BG_STATUS, _OPT_LAST_STATUS
    proc = _OPT_BG_PROC
    if proc is None:
        return None
    if _OPT_BG_PROGRESS_FILE and _OPT_BG_PROGRESS_FILE.is_file():
        try:
            pg = json.loads(_OPT_BG_PROGRESS_FILE.read_text(encoding="utf-8"))
            _OPT_BG_STATUS = f"{pg.get('pct', 0):.0f}% · {pg.get('message', '')}"
        except Exception:
            pass
    rc = proc.poll()
    if rc is None:
        return 1.5
    # Finished!
    _OPT_BG_PROC = None
    _scan_opt_runs()
    if rc == 0:
        _OPT_BG_STATUS = ""
        _OPT_LAST_STATUS = "后台炼丹完成！冠军卡已自动刷新，可直接点 A/B 对比"
        wm = _get_wm()
        if wm is not None and _OPT_BG_OUT_DIR is not None:
            cand_key = str((_OPT_BG_OUT_DIR / "candidates.json").resolve())
            if cand_key in _OPT_RUNS_BY_KEY:
                try:
                    wm.qa_opt_run_select = cand_key
                except Exception:
                    pass
    else:
        _OPT_BG_STATUS = ""
        _OPT_LAST_STATUS = f"后台炼丹退出异常 (rc={rc})，请查看输出目录日志"
    return None


class VIEW3D_OT_ClothQaOptRefreshRuns(bpy.types.Operator):
    bl_idname = "cloth_qa.opt_refresh_runs"
    bl_label = "刷新炼丹列表"
    bl_description = "重新扫描本地 _qa_opt_runs 与用户持久化目录，立刻发现 AI 或本机刚炼完的冠军方案"
    bl_options = set()

    def execute(self, context):
        global _OPT_LAST_STATUS
        runs = _scan_opt_runs()
        if runs:
            try:
                context.window_manager.qa_opt_run_select = runs[0]["key"]
            except Exception:
                pass
            _OPT_LAST_STATUS = f"已发现 {len(runs)} 份炼丹记录，当前显示最新：{runs[0]['cloth']}"
        else:
            _OPT_LAST_STATUS = "暂未找到炼丹记录"
        self.report({"INFO"}, _OPT_LAST_STATUS)
        return {"FINISHED"}


class VIEW3D_OT_ClothQaOptOpenReport(bpy.types.Operator):
    bl_idname = "cloth_qa.opt_open_report"
    bl_label = "打开复查报告"
    bl_description = "打开本次炼丹生成的 review_summary.md 复查报告所在文件夹"
    bl_options = set()

    def execute(self, context):
        run, _, err = _get_selected_opt_run_and_champ(context.window_manager, 1)
        if not run:
            self.report({"WARNING"}, err)
            return {"CANCELLED"}
        rdir = Path(run["dir"])
        md = rdir / "review_summary.md"
        target = md if md.is_file() else rdir
        try:
            os.startfile(str(target))
        except Exception:
            subprocess.Popen(["explorer", str(rdir)])
        return {"FINISHED"}


class VIEW3D_OT_ClothQaOptFillChampion(bpy.types.Operator):
    bl_idname = "cloth_qa.opt_fill_champion"
    bl_label = "填入滑条"
    bl_description = "将该冠军的 6 维黄金旋钮（阻尼/拉伸/弯曲/限位/TM 走轻跑强+急转护航）填入面板 3 滑条，方便继续微调"
    bl_options = set()

    champion_rank: IntProperty(default=2, min=1, max=3)

    def execute(self, context):
        global _OPT_LAST_STATUS, _TUNE_LAST_STATUS
        wm = context.window_manager
        run, ch, err = _get_selected_opt_run_and_champ(wm, self.champion_rank)
        if err or not ch:
            self.report({"ERROR"}, err or "无冠军数据")
            return {"CANCELLED"}
        _apply_champion_to_wm_sliders(wm, ch.get("overrides"))
        state = _QA_CACHE.get(context.scene.name)
        if state:
            state["tune_dirty"] = True
        msg = f"已将 #{self.champion_rank} {ch.get('role_title', '')} ({ch.get('id', '')}) 参数填入面板 3 滑条"
        _OPT_LAST_STATUS = msg
        _TUNE_LAST_STATUS = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class VIEW3D_OT_ClothQaOptCompareChampion(bpy.types.Operator):
    bl_idname = "cloth_qa.opt_compare_champion"
    bl_label = "原文件 vs 冠军 A/B"
    bl_description = "一键生成「冠军 #N (A) vs 原文件默认 (B)」同屏青色线框/残影 A/B 对比，自动填入滑条并接入 10 步撤销快照池（1 下 Ctrl+Z 即可还原）"
    bl_options = {"REGISTER", "UNDO"}

    champion_rank: IntProperty(default=2, min=1, max=3)

    def execute(self, context):
        global _OPT_LAST_STATUS, _TUNE_LAST_STATUS, _OPT_ACTIVE_AB_RANK, _OPT_ACTIVE_AB_RUN_KEY, _SYNCING_TUNE
        scene = context.scene
        wm = context.window_manager
        run, ch, err = _get_selected_opt_run_and_champ(wm, self.champion_rank)
        if err or not ch or not run:
            self.report({"ERROR"}, err or "无冠军数据")
            return {"CANCELLED"}

        state, parts_path, clips_spec, skel_path, terr = _resolve_tune_context(scene)
        if terr:
            self.report({"ERROR"}, f"请先在顶部主控或动作词典载入该角色的 QA 场景后再点 A/B 对比（{terr}）")
            return {"CANCELLED"}

        target_cloth = run["cloth"]
        scene_cloths = {m["clothName"] for m in state.get("meshes", []) if m.get("isCloth")}
        if target_cloth and target_cloth not in scene_cloths:
            self.report({"ERROR"}, f"当前场景不包含布料域 '{target_cloth}'（请先载入对应角色皮肤包：{Path(run['parts']).name}）")
            return {"CANCELLED"}

        ov_cli = _opt_overrides_to_cli_dict(ch.get("overrides"))
        _apply_champion_to_wm_sliders(wm, ch.get("overrides"))

        dir_a = _get_tune_cache_dir() / "opt_ab_a"
        dir_b = _get_tune_cache_dir() / "opt_ab_b"
        base_dir = Path(state["qa_dir"]) if state.get("qa_dir") else None
        want_radar = bool(state.get("hits")) or bool(getattr(scene, "qa_dict_run_radar", True))
        static_ref = base_dir if (base_dir and base_dir.is_dir() and base_dir.resolve() != dir_a.resolve()) else None
        t0 = time.time()

        (ok_a, msg_a, _), (ok_b, msg_b, _) = _run_cloth_qa_exe_pair(
            dict(
                parts_path=parts_path,
                out_dir=dir_a,
                clips_spec=clips_spec,
                skel_path=skel_path,
                cloth_filter=target_cloth,
                skip_static=True,
                overrides=ov_cli,
                run_radar=want_radar and (static_ref is not None),
                static_cache_dir=static_ref,
            ),
            dict(
                parts_path=parts_path,
                out_dir=dir_b,
                clips_spec=clips_spec,
                skel_path=skel_path,
                cloth_filter=target_cloth,
                skip_static=True,
                overrides=None,
                run_radar=want_radar and (static_ref is not None),
                static_cache_dir=static_ref,
            ),
        )
        if not ok_a:
            self.report({"ERROR"}, f"冠军 #{self.champion_rank} 计算失败：{msg_a}")
            return {"CANCELLED"}
        if not ok_b:
            self.report({"ERROR"}, f"原文件对照计算失败：{msg_b}")
            return {"CANCELLED"}

        ok_pa, msg_pa, _ = _hot_patch_cloths_from_dir(scene, state, dir_a)
        if not ok_pa:
            self.report({"ERROR"}, f"热更新失败：{msg_pa}")
            return {"CANCELLED"}

        label_a = f"冠军#{self.champion_rank} {ch.get('role_title', '')} ({ch.get('id', '')})"
        label_b = "原文件默认"
        cur_ab_mode = getattr(scene, "qa_ab_mode", "WIRE_OVERLAY")
        target_ab_mode = cur_ab_mode if cur_ab_mode in ("WIRE_OVERLAY", "GHOST_ALPHA", "SIDE_BY_SIDE") else "WIRE_OVERLAY"
        ok_pb, msg_pb, peak_mm = _attach_ab_from_dir(
            scene,
            state,
            dir_b,
            label_a,
            label_b,
            ab_mode=target_ab_mode,
            preset_id="OPT_CHAMPION",
            cli_ov_a=ov_cli,
            cli_ov_b={},
        )
        if not ok_pb:
            self.report({"ERROR"}, f"A/B 叠加失败：{msg_pb}")
            return {"CANCELLED"}

        _OPT_ACTIVE_AB_RANK = int(self.champion_rank)
        _OPT_ACTIVE_AB_RUN_KEY = str(run.get("key") or "")
        if state.get("ab"):
            state["ab"]["opt_run_key"] = _OPT_ACTIVE_AB_RUN_KEY
            state["ab"]["opt_rank"] = _OPT_ACTIVE_AB_RANK
            state["ab"]["opt_cloth"] = target_cloth
        _SYNCING_TUNE = True
        try:
            wm.qa_tune_ab_preset = "OPT_CHAMPION"
        finally:
            _SYNCING_TUNE = False
        state["active_cli_overrides"] = dict(ov_cli)
        state["tune_dirty"] = False
        elapsed = time.time() - t0
        _record_qa_snapshot(scene, state, wm=wm, bump_rev=True)
        msg = f"已生成 [{label_a} vs 原文件] · {target_cloth} · 最大差 {peak_mm:.1f}mm（{elapsed:.2f}s，Ctrl+Z 可撤销）"
        _OPT_LAST_STATUS = msg
        _TUNE_LAST_STATUS = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class VIEW3D_OT_ClothQaOptExportMe3Copy(bpy.types.Operator):
    bl_idname = "cloth_qa.opt_export_me3_copy"
    bl_label = "存 ME3 副本"
    bl_description = "绝不改动原皮肤包！克隆独立 ME3 测试副本 (.partsbnd.dcx + 同步 _l 远景 + 离线 .me3 配置) 并自动执行 <0.1mm 仿真对账"
    bl_options = set()

    champion_rank: IntProperty(default=2, min=1, max=3)

    def execute(self, context):
        global _OPT_LAST_STATUS, _OPT_LAST_EXPORT_DIR
        wm = context.window_manager
        run, ch, err = _get_selected_opt_run_and_champ(wm, self.champion_rank)
        if err or not ch or not run:
            self.report({"ERROR"}, err or "无冠军数据")
            return {"CANCELLED"}

        src_parts = Path(run["parts"])
        if not src_parts.is_file():
            self.report({"ERROR"}, f"原皮肤包不存在：{src_parts}")
            return {"CANCELLED"}

        cid = str(ch.get("id", f"c{self.champion_rank}"))
        out_root = Path(run["dir"]) / f"me3_test_champ{self.champion_rank}_{cid}"
        out_parts = out_root / "parts" / src_parts.name
        report_json = out_root / "writeback_report.json"

        env = check_runtime_env()
        cmd = [
            str(_RUNNER_EXE),
            "--apply-params", str(run["key"]),
            "--champion", str(self.champion_rank),
            "--sync-lo",
            "--parts", str(src_parts),
            "--out-parts", str(out_parts),
            "--anim-dir", str(env["anim_dir"]),
            "--out-json", str(report_json),
        ] + _get_extra_runner_args()

        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            err_txt = (r.stderr or r.stdout or "unknown error").strip().splitlines()[-1]
            _OPT_LAST_STATUS = f"写回失败：{err_txt}"
            self.report({"ERROR"}, _OPT_LAST_STATUS)
            return {"CANCELLED"}

        # Write ready-to-use offline ME3 profile (start_online = false)
        me3_text = (
            'profileVersion = "v1"\n'
            'start_online = false\n\n'
            '[[supports]]\n'
            'game = "nightreign"\n\n'
            '[[packages]]\n'
            f'id = "cloth-qa-opt-champ{self.champion_rank}-{cid}"\n'
            'path = "."\n'
            'enabled = true\n'
        )
        (out_root / f"me3_test_champ{self.champion_rank}.me3").write_text(me3_text, encoding="utf-8")

        parity_str = "对账通过"
        if report_json.is_file():
            try:
                rep = json.loads(report_json.read_text(encoding="utf-8"))
                pr = rep.get("parity") or {}
                if pr.get("checked"):
                    parity_str = f"对账误差 {pr.get('maxDispErrMm', 0.0):.4f}mm"
            except Exception:
                pass

        _OPT_LAST_EXPORT_DIR = str(out_root)
        _OPT_LAST_STATUS = f"ME3 副本已导出（{parity_str} · 原档 SHA256 零变动）-> {out_root.name}"
        self.report({"INFO"}, _OPT_LAST_STATUS)
        return {"FINISHED"}


class VIEW3D_OT_ClothQaOptOpenExportDir(bpy.types.Operator):
    bl_idname = "cloth_qa.opt_open_export_dir"
    bl_label = "打开副本目录"
    bl_description = "在资源管理器中打开刚刚导出的独立 ME3 测试副本文件夹"
    bl_options = set()

    def execute(self, context):
        if not _OPT_LAST_EXPORT_DIR or not Path(_OPT_LAST_EXPORT_DIR).is_dir():
            self.report({"WARNING"}, "尚未导出 ME3 测试副本")
            return {"CANCELLED"}
        try:
            os.startfile(_OPT_LAST_EXPORT_DIR)
        except Exception:
            subprocess.Popen(["explorer", _OPT_LAST_EXPORT_DIR])
        return {"FINISHED"}


class VIEW3D_OT_ClothQaOptSetTrials(bpy.types.Operator):
    bl_idname = "cloth_qa.opt_set_trials"
    bl_label = "快捷设置初试组数"
    bl_description = "一键切换初试海选组数档位（150组适合 CPU 快扫，300/480组适合 OpenCL GPU 深度海选）"
    bl_options = set()

    trials: IntProperty(default=300, min=32, max=600)

    def execute(self, context):
        context.window_manager.qa_opt_trials = int(self.trials)
        return {"FINISHED"}


class VIEW3D_OT_ClothQaOptStartRun(bpy.types.Operator):
    bl_idname = "cloth_qa.opt_start_run"
    bl_label = "启动后台炼丹"
    bl_description = "在后台非阻塞启动 cloth_opt_engine.py（OpenCL GPU / 多核 CPU 初试 + Optuna 多目标 + GPU 14 机位复试），期间 Blender 视口照常 60FPS 操作不卡死"
    bl_options = set()

    def execute(self, context):
        global _OPT_BG_PROC, _OPT_BG_PROGRESS_FILE, _OPT_BG_OUT_DIR, _OPT_BG_STATUS, _OPT_LAST_STATUS
        if _OPT_BG_PROC is not None and _OPT_BG_PROC.poll() is None:
            self.report({"WARNING"}, "后台炼丹正在运行中，请先等待完成或点「停止炼丹」")
            return {"CANCELLED"}

        scene = context.scene
        wm = context.window_manager
        state = _QA_CACHE.get(scene.name)
        focus = state.get("focus_cloth", "") if state else ""
        if not focus and state:
            cloths = [m["clothName"] for m in state.get("meshes", []) if m.get("isCloth")]
            if len(cloths) == 1:
                focus = cloths[0]
        if not focus:
            self.report({"ERROR"}, "请先用顶部吸管在 3D 视口戳选要炼丹的单个布料部位")
            return {"CANCELLED"}

        parts_p = _clean_path(getattr(scene, "qa_source_parts", ""))
        if (parts_p is None or not parts_p.is_file()) and state and state.get("source_parts"):
            parts_p = Path(state["source_parts"])
        if parts_p is None or not parts_p.is_file():
            self.report({"ERROR"}, "未找到当前皮肤包 .partsbnd.dcx 路径")
            return {"CANCELLED"}

        opt_py = _TOOL_DIR / "cloth_opt_engine.py"
        if not opt_py.is_file():
            self.report({"ERROR"}, f"未找到炼丹引擎脚本：{opt_py}")
            return {"CANCELLED"}

        env = check_runtime_env()
        if not env.get("dotnet_ok"):
            self.report({"ERROR"}, "未检测到 .NET 10 运行时，请先打开插件设置安装 .NET 10 Runtime")
            return {"CANCELLED"}
        if not (env.get("deps_ok") and env.get("res_ok")):
            self.report({"ERROR"}, "未配置 Smithbox 根目录，请先在插件设置指定本机 Smithbox 路径")
            return {"CANCELLED"}

        import datetime as _dt
        stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_c = "".join(c if (c.isalnum() or c in "_-") else "_" for c in focus)
        out_dir = _get_default_opt_out_root() / f"{stamp}_{safe_c}"
        out_dir.mkdir(parents=True, exist_ok=True)
        prog_json = out_dir / "_progress.json"

        exam_ref = getattr(wm, "qa_opt_exam_select", "duchess_exam")
        prof_ref = getattr(wm, "qa_opt_profile_select", "AUTO")
        trials = int(getattr(wm, "qa_opt_trials", 300))
        stage1_be = str(getattr(wm, "qa_opt_stage1_backend", "auto") or "auto")
        use_gpu = bool(getattr(wm, "qa_opt_use_gpu", True))
        opt_cols = bool(getattr(wm, "qa_opt_colliders", True))

        cmd = [
            sys.executable,
            str(opt_py),
            "--parts", str(parts_p),
            "--cloth", focus,
            "--exam", str(exam_ref),
            "--anim-dir", str(env["anim_dir"]),
            "--trials", str(trials),
            "--stage1-backend", stage1_be,
            "--out-dir", str(out_dir),
            "--progress-json", str(prog_json),
            "--blender-exe", str(bpy.app.binary_path),
            "--opt-colliders", "auto" if opt_cols else "off",
        ] + _get_extra_runner_args()
        if prof_ref and prof_ref != "AUTO":
            cmd.extend(["--profile", prof_ref])
        if not use_gpu:
            cmd.append("--no-gpu")

        log_f = open(out_dir / "opt_run.log", "w", encoding="utf-8")
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        _OPT_BG_PROC = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, creationflags=creationflags)
        _OPT_BG_PROGRESS_FILE = prog_json
        _OPT_BG_OUT_DIR = out_dir
        be_lbl = "OpenCL GPU" if stage1_be in ("auto", "gpu") and env.get("opencl_ok") else "多核 CPU"
        _OPT_BG_STATUS = f"0% · 已启动后台 {be_lbl} 炼丹进程..."
        _OPT_LAST_STATUS = f"后台炼丹已启动：{_cloth_label(focus)}（{trials}组 · {be_lbl}）"
        bpy.app.timers.register(_opt_bg_timer, first_interval=1.2)
        self.report({"INFO"}, _OPT_LAST_STATUS)
        return {"FINISHED"}


class VIEW3D_OT_ClothQaOptStopRun(bpy.types.Operator):
    bl_idname = "cloth_qa.opt_stop_run"
    bl_label = "停止炼丹"
    bl_description = "立即中止当前正在后台运行的自动进化炼丹进程"
    bl_options = set()

    def execute(self, context):
        global _OPT_BG_PROC, _OPT_BG_STATUS, _OPT_LAST_STATUS
        if _OPT_BG_PROC is not None and _OPT_BG_PROC.poll() is None:
            try:
                _OPT_BG_PROC.terminate()
            except Exception:
                pass
            _OPT_BG_PROC = None
            _OPT_BG_STATUS = ""
            _OPT_LAST_STATUS = "已手动停止后台炼丹"
            self.report({"INFO"}, _OPT_LAST_STATUS)
        return {"FINISHED"}


class VIEW3D_PT_ClothQaAutoOpt(bpy.types.Panel):
    bl_label = "自动进化炼丹"
    bl_idname = "VIEW3D_PT_ClothQaAutoOpt"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Cloth QA"
    bl_order = 5
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        wm = context.window_manager
        scene = context.scene
        state = _QA_CACHE.get(scene.name)

        # 1. Result shelf selector (AI-first workflow)
        rbox = layout.box()
        row_h = rbox.row(align=True)
        row_h.label(text="炼丹结果展架 (Top 3)", icon="SHADERFX")
        row_h.operator("cloth_qa.opt_refresh_runs", text="", icon="FILE_REFRESH")
        row_h.operator("cloth_qa.opt_open_report", text="报告", icon="TEXT")
        rbox.prop(wm, "qa_opt_run_select", text="")

        run, _, _ = _get_selected_opt_run_and_champ(wm, 1)
        if run is not None:
            data = run["data"]
            meta = data.get("meta") or {}
            auth = data.get("authored_baseline") or {}
            auth_sc = (auth.get("full_score") or {}).get("total_score", 0.0)
            auth_gpu = auth.get("gpu_visibility") or {}
            g_str = f" · GPU={auth_gpu.get('mean_vis_score', 0):.1f}/{auth_gpu.get('peak_vis_score', 0):.0f}" if auth_gpu else ""
            rbox.label(
                text=f"原文件基线：{auth_sc:.1f}分{g_str}（{meta.get('profile_name', '')}）",
                icon="BOOKMARKS",
            )

            for ch in (data.get("champions") or [])[:3]:
                rank = int(ch.get("champion_rank", 1))
                fsc = ch.get("full_score") or {}
                dims = fsc.get("dimensions") or {}
                ov = ch.get("overrides") or {}
                cgpu = ch.get("gpu_visibility") or {}
                cbox = rbox.box()
                cbox.label(
                    text=f"#{rank} {ch.get('role_title', '')} · {fsc.get('total_score', 0):.2f}分 ({fsc.get('grade', '')})",
                    icon="SOLO_ON" if rank == 2 else "OUTLINER_OB_LIGHT",
                )
                g_txt = f" | GPU:{cgpu.get('mean_vis_score', 0):.1f}/{cgpu.get('peak_vis_score', 0):.0f}" if cgpu else ""
                cbox.label(
                    text=f"穿:{dims.get('anti_clip', 0):.0f} 飘:{dims.get('liveliness', 0):.0f} 稳:{dims.get('stability', 0):.0f} 形:{dims.get('silhouette', 0):.0f}{g_txt}"
                )
                cbox.label(
                    text=f"阻尼{ov.get('damping', 0):.4f} 拉{ov.get('stretch_scale', 1):.2f} 弯{ov.get('bend_scale', 1):.2f} 限{ov.get('lr_scale', 1):.2f} 重{ov.get('gravity_scale', 1):.2f}"
                )
                tm_min_b = float(ov.get("tm_min_blend", 0.0))
                tm_max_b = float(ov.get("tm_max_blend", 0.0))
                rot_b = float(ov.get("tm_rot_max_blend", 0.0)) if ov.get("tm_rot_enable") else 0.0
                cbox.label(
                    text=f"TM平移:{tm_min_b:.2f}→{tm_max_b:.2f} | 急转护航:0→{rot_b:.2f}"
                )
                c_patches = ov.get("collider_patches") or []
                if c_patches:
                    cbox.label(text=f"碰撞体：已镜像微调 {len(c_patches)} 个胶囊（开碰撞线框可见）", icon="MESH_CAPSULE")
                row_btn = cbox.row(align=True)
                op_ab = row_btn.operator("cloth_qa.opt_compare_champion", text="A/B对比", icon="MOD_MIRROR")
                op_ab.champion_rank = rank
                op_fill = row_btn.operator("cloth_qa.opt_fill_champion", text="填滑条", icon="PASTEDOWN")
                op_fill.champion_rank = rank
                op_me3 = row_btn.operator("cloth_qa.opt_export_me3_copy", text="存ME3副本", icon="EXPORT")
                op_me3.champion_rank = rank
                evs = (cgpu.get("top5_events") or [])[:3]
                if evs and state is not None:
                    row_ev = cbox.row(align=True)
                    row_ev.label(text="看穿帮:")
                    for ev in evs:
                        pk_f = int(ev.get("peak_frame", 0))
                        cam_i = int(ev.get("worst_cam_idx", -1))
                        op_ev = row_ev.operator("cloth_qa.jump_vis_event", text=f"f{pk_f}", icon="VIEW_CAMERA")
                        op_ev.frame = pk_f
                        op_ev.cam_idx = cam_i
                        op_ev.force_aim = True
        else:
            rbox.label(text="暂无炼丹结果，可由 AI 命令行跑完后点刷新", icon="INFO")

        if _OPT_LAST_STATUS:
            srow = rbox.row(align=True)
            srow.label(text=_OPT_LAST_STATUS, icon="CHECKMARK")
            if _OPT_LAST_EXPORT_DIR:
                srow.operator("cloth_qa.opt_open_export_dir", text="", icon="FILE_FOLDER")

        # 2. Compact manual launch entry (non-blocking background process)
        lbox = layout.box()
        lbox.label(text="手动发起后台炼丹（v3.5.0 OpenCL GPU 加速）", icon="PLAY")
        env = check_runtime_env()
        focus = state.get("focus_cloth", "") if state else ""
        lbox.label(text=f"当前目标：{_cloth_label(focus) if focus else '请先在顶部吸管戳选单部位'}")
        if env.get("opencl_ok"):
            lbox.label(text=f"初试加速显卡：{env['opencl_device']}", icon="CHECKMARK")
        else:
            lbox.label(text="未检测到 OpenCL GPU，初试将自动使用多核 CPU", icon="INFO")
        if not env.get("optuna_ok"):
            orow = lbox.row(align=True)
            orow.label(text="未装 Optuna（将用 NumPy 兜底）", icon="INFO")
            if _EXT_PACKAGE:
                orow.operator("cloth_qa.install_optuna", text="一键安装", icon="IMPORT")

        col_l = lbox.column(align=False)
        col_l.prop(wm, "qa_opt_exam_select", text="考卷")
        col_l.prop(wm, "qa_opt_profile_select", text="评分卡")
        col_l.prop(wm, "qa_opt_stage1_backend", text="初试引擎")
        row_t = col_l.row(align=True)
        row_t.prop(wm, "qa_opt_trials", text="初试组数")
        row_t.prop(wm, "qa_opt_use_gpu", text="GPU 14机位复试", toggle=True)
        row_p = col_l.row(align=True)
        cur_tr = int(getattr(wm, "qa_opt_trials", 300))
        for tr_v, tr_lbl in ((150, "150组(快扫)"), (300, "300组(GPU推荐)"), (480, "480组(GPU深炼)")):
            op_tr = row_p.operator("cloth_qa.opt_set_trials", text=tr_lbl, depress=(cur_tr == tr_v))
            op_tr.trials = tr_v
        col_l.prop(wm, "qa_opt_colliders", text="同时联合优化碰撞体（左右镜像+防鼓包）")

        running = (_OPT_BG_PROC is not None and _OPT_BG_PROC.poll() is None)
        if running:
            lbox.label(text=_OPT_BG_STATUS or "后台炼丹运行中...", icon="TIME")
            lbox.operator("cloth_qa.opt_stop_run", text="停止后台炼丹", icon="CANCEL")
        else:
            row_run = lbox.row()
            row_run.enabled = bool(focus)
            row_run.operator("cloth_qa.opt_start_run", text="启动后台炼丹（不卡视口）", icon="PLAY")


_ALL_CLASSES = [
    VIEW3D_OT_ClothQaSetShading,
    VIEW3D_OT_ClothQaTogglePlay,
    VIEW3D_OT_ClothQaStepFrame,
    VIEW3D_OT_ClothQaSetSpeed,
    VIEW3D_OT_ClothQaClearFocus,
    VIEW3D_OT_ClothQaJumpClip,
    VIEW3D_OT_ClothQaStepClip,
    VIEW3D_OT_ClothQaToggleGameCam,
    VIEW3D_OT_ClothQaSetGameCamPreset,
    VIEW3D_OT_ClothQaRefreshVis,
    VIEW3D_OT_ClothQaRunVisScan,
    VIEW3D_OT_ClothQaJumpVisEvent,
    VIEW3D_OT_ClothQaRunDictAction,
    VIEW3D_OT_ClothQaReloadDicts,
    VIEW3D_OT_ClothQaImportDict,
    VIEW3D_OT_ClothQaUnloadDict,
    VIEW3D_OT_ClothQaScanAnibnd,
    VIEW3D_OT_ClothQaTuneRefresh,
    VIEW3D_OT_ClothQaTuneMakeAB,
    VIEW3D_OT_ClothQaClearAB,
    VIEW3D_OT_ClothQaTuneReset,
    VIEW3D_OT_ClothQaTuneReadAuthored,
    VIEW3D_OT_ClothQaTuneTmPreset,
    VIEW3D_OT_ClothQaTuneCopyParams,
    VIEW3D_OT_ClothQaQuickLaunch,
    VIEW3D_OT_ClothQaQuickDualAB,
    VIEW3D_OT_ClothQaOpenCacheDir,
    VIEW3D_OT_ClothQaOpenPrefs,
    VIEW3D_OT_ClothQaOptRefreshRuns,
    VIEW3D_OT_ClothQaOptOpenReport,
    VIEW3D_OT_ClothQaOptFillChampion,
    VIEW3D_OT_ClothQaOptCompareChampion,
    VIEW3D_OT_ClothQaOptExportMe3Copy,
    VIEW3D_OT_ClothQaOptOpenExportDir,
    VIEW3D_OT_ClothQaOptSetTrials,
    VIEW3D_OT_ClothQaOptStartRun,
    VIEW3D_OT_ClothQaOptStopRun,
    VIEW3D_PT_ClothQaHeader,
    VIEW3D_PT_ClothQaObserve,
    VIEW3D_PT_ClothQaAnims,
    VIEW3D_PT_ClothQaTuning,
    VIEW3D_PT_ClothQaCameraAB,
    VIEW3D_PT_ClothQaAutoOpt,
]


def _unregister_qa_ui():
    _remove_qa_handlers()
    _QA_CACHE.clear()
    for cls in reversed(_REGISTERED_CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
    _REGISTERED_CLASSES.clear()
    # Also unregister by name in case module was reloaded
    for cls in reversed(_ALL_CLASSES):
        old = getattr(bpy.types, cls.__name__, None)
        if old is not None:
            try:
                bpy.utils.unregister_class(old)
            except Exception:
                pass
    for pname in list(_REGISTERED_PROPS) + list(_WM_TUNE_KEYS):
        if hasattr(bpy.types.Scene, pname):
            try:
                delattr(bpy.types.Scene, pname)
            except Exception:
                pass
    _REGISTERED_PROPS.clear()
    for pname in list(_REGISTERED_WM_PROPS) + list(_WM_TUNE_KEYS):
        if hasattr(bpy.types.WindowManager, pname):
            try:
                delattr(bpy.types.WindowManager, pname)
            except Exception:
                pass
    _REGISTERED_WM_PROPS.clear()


def unregister_qa_ui():
    """Public cleanup entry called by Blender Extension unregister()."""
    _unregister_qa_ui()


def register_qa_ui(force: bool = False):
    if _REGISTERED_CLASSES and not force:
        if not _ANIM_DB["categories"]:
            _reload_anim_dicts()
        return
    _unregister_qa_ui()

    props = {
        "qa_play_speed": FloatProperty(
            name="播放倍速",
            description="调节动画回放快慢（0.05× 极慢逐帧检查 ~ 2.0× 快进浏览），不会改动动画本身帧数",
            default=1.0, min=0.05, max=2.0, step=5, precision=2,
            update=_on_speed_change,
        ),
        "qa_focus_object": PointerProperty(
            name="吸管选部位",
            description="点右侧吸管图标，直接在 3D 视口戳裙子/披风/袖子即可单独聚焦该部位（自动淡化其他部位并只亮它自己的碰撞体和限位针）",
            type=bpy.types.Object,
            poll=_poll_focus_obj,
            update=_on_focus_obj_change,
        ),
        "qa_color_mode": EnumProperty(
            name="着色模式",
            description="切换布料的诊断配色：可以看分件原色，也可以把拉扯、限位触顶、碰撞接触、微抖或 A/B 差异直接涂成热力图",
            items=COLOR_MODES, default="PART_COLOR", update=_on_ui_prop_change,
        ),
        "qa_heatmap_target": EnumProperty(
            name="热力图目标",
            description="决定热力图涂在哪一层：展示布面是玩家看到的高模，模拟网是真正参与物理计算的粒子低模",
            items=HEATMAP_TARGETS, default="BOTH", update=_on_ui_prop_change,
        ),
        "qa_strain_max_pct": FloatProperty(
            name="拉扯红线(%)",
            description="设定拉伸热力图的爆红上限：调小会更敏感（小拉扯也变红），调大只标出真正扯得最狠的地方",
            default=15.0, min=2.0, max=100.0, step=100, precision=1, update=_on_ui_prop_change,
        ),
        "qa_jitter_eps_mm": FloatProperty(
            name="微抖阈值(mm)",
            description="判定“微抖”的最小折返位移：调小连细微高频颤动都标出来，调大只抓肉眼明显晃的抖动",
            default=0.30, min=0.05, max=5.0, step=5, precision=2, update=_on_ui_prop_change,
        ),
        "qa_show_colliders": BoolProperty(
            name="显示碰撞体线框",
            description="显示用来顶住布料、防止穿腿穿手的胶囊体线框（绿=启用未撞，亮橙红=本帧正在顶开布料）",
            default=True, update=_on_ui_prop_change,
        ),
        "qa_show_pr_shell": BoolProperty(
            name="有效碰撞壳(+粒子半径)",
            description="额外画出加上布料粒子半径（pR）后的青色外壳，这才是物理引擎真正起挡板作用的边界位置",
            default=False, update=_on_ui_prop_change,
        ),
        "qa_hide_disabled_colliders": BoolProperty(
            name="隐藏未启用碰撞体",
            description="勾选后自动收起没挂进约束求解、不起实际作用的灰色占位胶囊体，减少画面杂乱",
            default=True, update=_on_ui_prop_change,
        ),
        "qa_only_active_colliders": BoolProperty(
            name="仅亮接触碰撞体",
            description="只显示本帧正把布料粒子顶开的碰撞胶囊，方便一眼抓出到底是谁把布料顶翘或顶瘪了",
            default=False, update=_on_ui_prop_change,
        ),
        "qa_show_lr_needles": BoolProperty(
            name="LocalRange 限位针",
            description="画出每个粒子的法向限位小针，看出 Havok 限位笼允许它往里贴和往外飘多少距离",
            default=False, update=_on_ui_prop_change,
        ),
        "qa_lr_needles_all": BoolProperty(
            name="显示全部限位针",
            description="关闭时只画本帧已经撞到限位边界的针；勾选后会把所有可动粒子的限位针全画出来",
            default=False, update=_on_ui_prop_change,
        ),
        "qa_show_hits": BoolProperty(
            name="穿模高亮",
            description="用显卡原生深度缓冲直接画出双面穿模高亮（布料穿身=深红，布料互穿=橙红），0 毫秒实时跟随镜头，60fps 不掉帧",
            default=True, update=_on_ui_prop_change,
        ),
        "qa_show_hits_body": BoolProperty(
            name="布料穿身(深红)",
            description="高危轨道：显示布料和身体/腿/手臂之间的双面穿模（包含扎出来的身体面，避免被反向挡住）",
            default=True, update=_on_ui_prop_change,
        ),
        "qa_show_hits_cloth": BoolProperty(
            name="布料互穿(橙红)",
            description="层级轨道：显示不同布料之间（如外裙和内裙、披风和袖子）的互相穿透",
            default=True, update=_on_ui_prop_change,
        ),
        "qa_ab_mode": EnumProperty(
            name="A/B 模式",
            description="控制 B 版对照模型怎么和 A 版同屏摆放：半透明残影最直观，线框叠影最流畅，左右并排方便对比剪影",
            items=AB_MODES, default="GHOST_ALPHA", update=_on_ui_prop_change,
        ),
        "qa_ab_offset": FloatProperty(
            name="并排间距(m)",
            description="「左右并排」模式下把 B 版往旁边挪开多少米：调大拉宽间距，调小贴近方便逐像素比对",
            default=1.15, min=0.4, max=3.0, step=5, precision=2, update=_on_ui_prop_change,
        ),
        "qa_ab_sync_overlays": BoolProperty(
            name="B 版同步透视层",
            description="勾选后 B 版会根据你开启的透视选项，用 B 自己的数据同步显示碰撞体（含 +粒子半径壳）；在「左右并排」模式下还会同步显示 B 自己的热力图、模拟网、限位针和穿模高亮（叠影模式下 B 碰撞体改用青蓝/金黄区分色）",
            default=True, update=_on_ui_prop_change,
        ),
        "qa_ab_show_badges": BoolProperty(
            name="头顶显示 A / B 标识",
            description="在「左右并排」模式下，在两个角色头顶画始终面向你当前视角的 A（蓝标）/ B（橙标），无论转正面还是背面都不会看反",
            default=True, update=_on_ui_prop_change,
        ),
        "qa_gamecam_dist": FloatProperty(
            name="相机距离(m)",
            description="游戏第三人称相机离角色多远：默认 3.80m（对齐 LockCamParam ID=0），疾跑 4.50m，圆桌衣柜 5.10m",
            default=3.80, min=0.6, max=8.0, step=10, precision=2, update=_on_gamecam_change,
        ),
        "qa_gamecam_pitch": FloatProperty(
            name="相机俯仰角(°)",
            description="相机俯视/仰视角度：0° 平视，正数抬高俯看角色（常规实战约 12°，圆桌衣柜 11.55°），负数贴地仰看裙底",
            default=12.0, min=-40.0, max=75.0, step=100, precision=1, update=_on_gamecam_change,
        ),
        "qa_gamecam_yaw": FloatProperty(
            name="环绕角(°)",
            description="围绕角色旋转一圈：0°=正背后（实战视角），90°=角色左侧，-90°=角色右侧，180°=正脸前视图（衣柜约 161.3°）",
            default=0.0, min=-180.0, max=180.0, step=200, precision=1, update=_on_gamecam_change,
        ),
        "qa_gamecam_target_z": FloatProperty(
            name="瞄准高度(m)",
            description="相机盯住角色多高的位置：默认 1.45m（对齐 LockCamParam ID=0 胸肩高度），衣柜 1.07m，调低可特写脚踝与裙摆",
            default=1.45, min=0.2, max=2.0, step=5, precision=2, update=_on_gamecam_change,
        ),
        "qa_gamecam_fov": FloatProperty(
            name="纵画角 FOV(°)",
            description="严格按垂直画角（camFovY / sensor_fit=VERTICAL）设置：对齐游戏默认/疾跑 48.0°、圆桌衣柜长焦 25.0°、选人界面 20.0°",
            default=48.0, min=15.0, max=95.0, step=100, precision=1, update=_on_gamecam_change,
        ),
        "qa_gamecam_follow_char": BoolProperty(
            name="跟随角色移动",
            description="勾选后相机跟着角色水平位置（X/Y）平移，冲刺和翻滚时角色不会跑出画面",
            default=True, update=_on_gamecam_change,
        ),
        "qa_vis_filter_enabled": BoolProperty(
            name="启用 GPU 硬件遮挡",
            description="使用显卡深度缓冲自动挡住被外层衣服/身体盖住的穿模（保留旧属性兼容）",
            default=True, update=_on_ui_prop_change,
        ),
        "qa_vis_hidden_mode": EnumProperty(
            name="穿模遮挡方式",
            description="决定被外层衣服或身体挡住看不见的穿模怎么画：硬件遮挡隐藏最清爽、被挡半透明暗灰方便复盘、透视全显可查内部穿插",
            items=VIS_HIDDEN_MODES, default="HIDE", update=_on_ui_prop_change,
        ),
        "qa_vis_use_gamecam": BoolProperty(
            name="固定用游戏视角算遮挡",
            description="保留旧属性兼容（v3.1.0 起已由显卡硬件深度缓冲自动随当前镜头实时遮挡）",
            default=True, update=_on_ui_prop_change,
        ),
        "qa_vis_scan_preset": EnumProperty(
            name="14 机位权重方案",
            description="选择 14 个机位的打分侧重：发布级全检同时严查正面特写与实战后背；纯实战后背优先更贴近日常跑图打架视角",
            items=_vis_scan_mod.SCAN_PRESETS,
            default="RELEASE_FULL",
        ),
        "qa_vis_scan_auto_aim": BoolProperty(
            name="点榜单自动转视角",
            description="勾选后点击 Top 5 排行榜里的任意穿模条目，除了跳到峰值帧，还会自动把镜头转到最穿帮的那个机位方便一眼看清",
            default=True,
        ),
        "qa_source_parts": StringProperty(
            name="A 版皮肤包 (.partsbnd.dcx)",
            description="作为基准 A 版的目标皮肤包（运行动作词典、实时调参与双版本对比时使用，点右侧文件夹图标可切换版本）",
            subtype="FILE_PATH",
            default="",
        ),
        "qa_dict_mode": EnumProperty(
            name="试播方式",
            description="选择运行单个精选动作，或直接运行一整套多动作回归组合",
            items=DICT_MODES,
            default="CLIP",
        ),
        "qa_dict_category": EnumProperty(
            name="动作分类",
            description="按通用移动、翻滚攻击、法术施法、女爵/隐士/其他夜行者或导入的外部词典筛选动作",
            items=_enum_dict_categories,
            update=_on_dict_category_change,
        ),
        "qa_dict_clip": EnumProperty(
            name="选择动作",
            description="选择要试播的具体动作（悬停可看动作说明；选好后需手动点下方「运行并预览」才开始计算）",
            items=_enum_dict_clips,
            update=_on_dict_clip_change,
        ),
        "qa_dict_preset": EnumProperty(
            name="选择动作组合套",
            description="一键连跑多段经典动作组合（如女爵跑闪一套、隐士施法一套、高危极限一套）",
            items=_enum_dict_presets,
        ),
        "qa_dict_loops": IntProperty(
            name="循环次数",
            description="该动作连续循环播放几遍（短跑步建议 2~3 遍看稳态飘动，技能绝招 1 遍即可）",
            default=1, min=1, max=10,
        ),
        "qa_dict_run_radar": BoolProperty(
            name="附带穿模雷达（16核快算 <1秒）",
            description="勾选后仿真结束会在内存里直接顺手算出「布料穿身 + 布料互穿」双轨穿模（500 帧不到 1 秒），在视口里直接用显卡高亮标出来",
            default=True,
        ),
        "qa_state_session_id": IntProperty(
            name="QA Session ID",
            default=0,
            options={"HIDDEN"},
        ),
        "qa_state_rev_id": IntProperty(
            name="QA Snapshot Revision ID",
            default=0,
            options={"HIDDEN"},
        ),
    }

    # Pending tuning & A/B selection controls live on WindowManager so tweaking sliders/dropdowns
    # NEVER pollutes Blender's Undo stack; only "Refresh / Make A/B / Reset" push 1 atomic undo step.
    wm_props = {
        "qa_source_parts_b": StringProperty(
            name="B 版皮肤包 (.partsbnd.dcx)",
            description="在「双版本皮肤包（A vs B）」模式下用来和 A 版同屏对比的另一个版本皮肤包（如 v27.1）",
            subtype="FILE_PATH",
            default="",
        ),
        "qa_tune_tm_mode": EnumProperty(
            name="TransferMotion",
            description="Havok 随动抗风特性（让布料按比例跟随骨盆平移/旋转）：默认=按当前 _c.hkx 文件设定，强制开=手动调随动比例，强制关=关闭随动排查迎风贴腿凹坑（改后点「应用调参并刷新」生效）",
            items=TUNE_TM_MODES,
            default="AUTHORED",
            update=_on_tune_prop_change,
        ),
        "qa_tune_tm_blend": FloatProperty(
            name="TM 恒定随动强度",
            description="防迎风恒定随动比例（0=完全不跟着骨盆走，1=100% 跟着骨盆平移消掉一切迎风感；改后点刷新预览生效）",
            default=0.50, min=0.0, max=1.0, step=5, precision=2,
            update=_on_tune_prop_change,
        ),
        "qa_tune_tm_graded": BoolProperty(
            name="按移速分级（走轻跑强）",
            description="勾选后按骨盆移动速度（m/s）线性过渡随动强度：低速慢走保留自然微风与脚步晃动，高速冲刺自动加强防迎风凹坑",
            default=False,
            update=_on_tune_prop_change,
        ),
        "qa_tune_tm_min_speed": FloatProperty(
            name="平移起步速度(m/s)",
            description="低于此移速时固定使用「低速随动」比例（游戏步行约 1.5~2.0 m/s；改后点刷新预览生效）",
            default=1.5, min=0.0, max=20.0, step=10, precision=1,
            update=_on_tune_prop_change,
        ),
        "qa_tune_tm_max_speed": FloatProperty(
            name="平移满速阈值(m/s)",
            description="达到或超过此移速时用满「高速随动」比例（夜环疾跑约 6.5~8.0 m/s；改后点刷新预览生效）",
            default=7.0, min=0.1, max=25.0, step=10, precision=1,
            update=_on_tune_prop_change,
        ),
        "qa_tune_tm_min_blend": FloatProperty(
            name="低速随动比例",
            description="慢走或低于起步速度时的防迎风随动比例（设 0.00~0.15 可保留自然垂感与脚步弹跳；改后点刷新预览生效）",
            default=0.10, min=0.0, max=1.0, step=5, precision=2,
            update=_on_tune_prop_change,
        ),
        "qa_tune_tm_max_blend": FloatProperty(
            name="高速随动比例",
            description="疾跑冲刺时的防迎风随动比例（设 0.50~0.75 可压平迎风贴腿凹坑；改后点刷新预览生效）",
            default=0.65, min=0.0, max=1.0, step=5, precision=2,
            update=_on_tune_prop_change,
        ),
        "qa_tune_tm_rot_enable": BoolProperty(
            name="启用旋转随动（急转防甩）",
            description="开启 Havok 原生旋转随动（transferRotationMotion）：建议把起转角速度设在 180°/s 以上，走跑时不干扰扭胯，仅在 180° 急转时稳住布料防止甩飞打结",
            default=False,
            update=_on_tune_prop_change,
        ),
        "qa_tune_tm_rot_min_speed": FloatProperty(
            name="起转角速度(°/s)",
            description="低于此角速度时固定使用「慢转随动」（推荐 180~360°/s，避开走路扭胯；单位与 Havok 源码一致为度/秒）",
            default=180.0, min=0.0, max=1080.0, step=1000, precision=0,
            update=_on_tune_prop_change,
        ),
        "qa_tune_tm_rot_max_speed": FloatProperty(
            name="满转角速度(°/s)",
            description="达到或超过此急转角速度时用满「急转随动」（180° 疾跑急转峰值约 600~1000°/s）",
            default=720.0, min=10.0, max=1440.0, step=1000, precision=0,
            update=_on_tune_prop_change,
        ),
        "qa_tune_tm_rot_min_blend": FloatProperty(
            name="慢转随动比例",
            description="低角速度时的旋转随动比例（通常保持 0.00，避免把日常扭胯带进裙摆）",
            default=0.00, min=0.0, max=1.0, step=5, precision=2,
            update=_on_tune_prop_change,
        ),
        "qa_tune_tm_rot_max_blend": FloatProperty(
            name="急转随动比例",
            description="高速急转时的旋转随动比例（0.50~0.80 可明显减轻后纱与披风绕身甩飞或卡中线）",
            default=0.65, min=0.0, max=1.0, step=5, precision=2,
            update=_on_tune_prop_change,
        ),
        "qa_tune_col_enable": BoolProperty(
            name="启用身体碰撞体",
            description="开启或关闭腿/躯干/手臂胶囊碰撞体；关闭后可看清布料自然垂落位置，排查是不是粗胶囊把布料顶翘（改后点刷新预览生效）",
            default=True,
            update=_on_tune_prop_change,
        ),
        "qa_tune_lr_enable": BoolProperty(
            name="启用 LocalRange 限位",
            description="开启或关闭 Havok 限位笼；关闭后布料完全自由垂甩，一眼判断是不是限位太紧把布料锁成木板（改后点刷新预览生效）",
            default=True,
            update=_on_tune_prop_change,
        ),
        "qa_tune_gravity_scale": FloatProperty(
            name="重力倍率",
            description="缩放布料所受重力：1.00=按文件默认不缩放，调小（如 0.4）更轻盈飘逸，调大（如 1.8）更沉重下垂（改后点「应用调参并刷新」生效）",
            default=1.0, min=0.0, max=3.0, step=5, precision=2,
            update=_on_tune_prop_change,
        ),
        "qa_tune_stretch_scale": FloatProperty(
            name="拉伸刚度倍率",
            description="缩放链接/防拉刚度（自动夹紧在 PBD 稳定上限内）：1.00=按文件原值，调大更抗拉扯不易变橡皮筋，调小更松弛柔软（100% 真机 _c.hkx 可写回）",
            default=1.0, min=0.25, max=3.0, step=5, precision=2,
            update=_on_tune_prop_change,
        ),
        "qa_tune_bend_scale": FloatProperty(
            name="弯曲刚度倍率",
            description="缩放抗弯刚度（自动夹紧在 PBD 稳定上限内）：1.00=按文件原值，调大挺括少折痕，调小更柔软顺滑（100% 真机 _c.hkx 可写回）",
            default=1.0, min=0.20, max=3.5, step=5, precision=2,
            update=_on_tune_prop_change,
        ),
        "qa_tune_lr_scale": FloatProperty(
            name="限位距离倍率",
            description="等比缩放有限 LocalRange 限位距离（自动保护固定点与无上限放开点）：1.00=按文件原值，调小更贴身防穿模，调大更舒展飘逸（100% 真机 _c.hkx 可写回）",
            default=1.0, min=0.40, max=2.5, step=5, precision=2,
            update=_on_tune_prop_change,
        ),
        "qa_tune_air_drag": FloatProperty(
            name="空气阻力",
            description="额外空气阻力系数（0.00=按文件默认；调大可增强慢动作阻力感、压住猛甩，改后点「应用调参并刷新」生效）",
            default=0.0, min=0.0, max=5.0, step=5, precision=2,
            update=_on_tune_prop_change,
        ),
        "qa_tune_damping_override": BoolProperty(
            name="自定义阻尼",
            description="仅勾选后才用右侧滑条替代文件里的阻尼；不勾选时保留每块布料各自的文件原值，防止误改其他部位（改后点「应用调参并刷新」生效）",
            default=False,
            update=_on_tune_prop_change,
        ),
        "qa_tune_damping": FloatProperty(
            name="全局阻尼值",
            description="每秒速度衰减比例（0.98~0.999 非常沉稳收敛快，0.5~0.85 更活泛飘荡；勾选左侧「自定义阻尼」后点刷新生效）",
            default=0.950, min=0.0, max=0.999, step=1, precision=3,
            update=_on_tune_prop_change,
        ),
        "qa_tune_substeps_override": BoolProperty(
            name="自定义子步数",
            description="仅勾选后才替代文件里的每帧物理子步数；提高到 2~4 可测试能否缓解高速运动时的穿模或切弦（改后点「应用调参并刷新」生效）",
            default=False,
            update=_on_tune_prop_change,
        ),
        "qa_tune_substeps": IntProperty(
            name="求解子步数",
            description="每帧内部细分求解次数（1~4，越高越稳也更耗算力；勾选左侧「自定义子步数」后点刷新生效）",
            default=1, min=1, max=4,
            update=_on_tune_prop_change,
        ),
        "qa_tune_focus_only": BoolProperty(
            name="仅重算聚焦部位（更快）",
            description="当吸管锁定了某部位时，勾选只重算这一块布料（约 1 秒原地更新）；取消勾选则同时重算全部布料域",
            default=True,
        ),
        "qa_tune_ab_preset": EnumProperty(
            name="一键 A/B 对比方案",
            description="选择一键生成哪组同屏对比（修改下拉框不占撤销点，点击生成后按 1 下 Ctrl+Z 即可同步撤回布料和选项）",
            items=TUNE_AB_PRESETS,
            default="TUNE_VS_BASE",
        ),
        "qa_opt_run_select": EnumProperty(
            name="炼丹结果记录",
            description="选择最近一次自动进化炼丹生成的 candidates.json 结果包，下方立刻展示 #1/#2/#3 冠军卡",
            items=_opt_run_enum_items,
        ),
        "qa_opt_exam_select": EnumProperty(
            name="炼丹考卷",
            description="仅列出已通过 5 项体检并人工签字转正（verified=true）的角色专属考卷",
            items=_opt_exam_enum_items,
        ),
        "qa_opt_profile_select": EnumProperty(
            name="评分卡模板",
            description="选择内置或用户自定义的 JSON 评分卡（默认按部位名自动推荐轻薄飘纱/常规布裙/厚重披风）",
            items=_opt_profile_enum_items,
        ),
        "qa_opt_stage1_backend": EnumProperty(
            name="初试引擎",
            description="选择初试海选阶段使用的计算后端（推荐「自动」：优先使用 OpenCL GPU 秒级加速，超密网格或无兼容显卡时无缝自动回退多核 CPU）",
            items=[
                ("auto", "自动（优先 OpenCL GPU，自动兜底 CPU）", "自动探测 OpenCL GPU 秒级批量求解与穿模雷达；若粒子数超限或无 OpenCL 显卡则自动切回多核 CPU"),
                ("gpu", "仅 OpenCL GPU", "强制使用 OpenCL GPU 初试加速（若超限仍会安全回退 CPU）"),
                ("cpu", "纯 CPU 多核", "全程使用多线程 CPU 求解（适合核显或需要逐帧严格 CPU 复现时）"),
            ],
            default="auto",
        ),
        "qa_opt_trials": IntProperty(
            name="初试组数",
            description="初试短卷海选的参数组数（CPU 推荐 150 组，OpenCL GPU 推荐 300 组，精炼可拉到 480 组）",
            default=300, min=32, max=600,
        ),
        "qa_opt_use_gpu": BoolProperty(
            name="启用 GPU 14 机位复试",
            description="开启后对复试晋级方案跑无头 Blender 14 机位显眼度扫描，精准过滤玩家看不见的隐形穿模",
            default=True,
        ),
        "qa_opt_colliders": BoolProperty(
            name="联合优化碰撞体",
            description="开启后自动把启用的胶囊/球碰撞体按人体部位镜像分组，与物理参数一起联合进化，并用站立防鼓包红线防止吹成气球",
            default=True,
        ),
    }

    _reload_anim_dicts()
    for pname, pdef in props.items():
        setattr(bpy.types.Scene, pname, pdef)
        _REGISTERED_PROPS.append(pname)
    for pname, pdef in wm_props.items():
        setattr(bpy.types.WindowManager, pname, pdef)
        _REGISTERED_WM_PROPS.append(pname)

    for cls in _ALL_CLASSES:
        bpy.utils.register_class(cls)
        _REGISTERED_CLASSES.append(cls)
    _install_qa_handlers()


def _clear_scene_gentle(scene):
    """MCP-safe scene reset: remove objects & child collections without wm.read_homefile."""
    _QA_CACHE.pop(scene.name, None)
    _GPU_BATCH_CACHE.pop(scene.name, None)
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    def _remove_col_tree(col):
        for ch in list(col.children):
            _remove_col_tree(ch)
        for o in list(col.objects):
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.collections.remove(col)

    for child in list(scene.collection.children):
        _remove_col_tree(child)

    try:
        bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=False, do_recursive=True)
    except Exception:
        pass


def _infer_pair_cloths(pname: str, a_list: list[int], b_list: list[int], by_idx: dict[int, dict]) -> set[str]:
    names = set()
    for mi in list(a_list) + list(b_list):
        m = by_idx.get(mi)
        if m and m.get("isCloth") and m.get("clothName"):
            names.add(m["clothName"])
    if not names:
        low = pname.lower()
        for cn in _CLOTH_CN_NAMES:
            short = cn.replace("FK_", "").lower()
            if short in low:
                names.add(cn)
    return names


def load_qa_scene(
    qa_dir_str: str,
    scene_name: str = "ClothQA_v6",
    save_blend_path: str = "",
    reset_file: bool = True,
    preserve_ui: bool = False,
):
    global _SYNCING_FOCUS, _NEXT_SESSION_ID
    prev_focus_cloth = ""
    prev_speed = 1.0
    prev_in_cam = False
    if preserve_ui and bpy.context.scene is not None:
        old_state = _QA_CACHE.get(bpy.context.scene.name)
        if old_state:
            prev_focus_cloth = old_state.get("focus_cloth", "")
        prev_speed = float(getattr(bpy.context.scene, "qa_play_speed", 1.0))
        prev_in_cam = _is_in_camera_view(bpy.context)

    register_qa_ui()
    qa_dir = Path(qa_dir_str).resolve()
    meta = json.loads((qa_dir / "qa_meta.json").read_text(encoding="utf-8"))
    nF = int(meta["totalFrames"])
    base_fps = int(meta.get("fps", 60))

    pelvis_bl = None
    pel_file = str(meta.get("pelvisFile", "") or "pelvis_pos.f32")
    if pel_file and (qa_dir / pel_file).is_file():
        try:
            pel_raw = np.fromfile(qa_dir / pel_file, dtype="<f4")
            if pel_raw.size == nF * 3:
                pelvis_bl = _flver_to_blender_coords(pel_raw.reshape(nF, 3))
        except Exception:
            pelvis_bl = None

    if reset_file:
        scene = bpy.context.scene
        if scene is None:
            scene = bpy.data.scenes[0] if bpy.data.scenes else bpy.data.scenes.new(scene_name)
        _clear_scene_gentle(scene)
        scene.name = scene_name
    else:
        scene = bpy.data.scenes.get(scene_name) or bpy.data.scenes.new(scene_name)
        if getattr(bpy.context, "window", None) is not None:
            bpy.context.window.scene = scene

    scene.frame_start = 0
    scene.frame_end = nF - 1
    scene.frame_current = 0
    scene.qa_play_speed = prev_speed if preserve_ui else 1.0
    _SYNCING_FOCUS = True
    try:
        scene.qa_focus_object = None
    finally:
        _SYNCING_FOCUS = False
    src_parts = str(meta.get("sourceParts", "") or "")
    if src_parts and (not preserve_ui or not getattr(scene, "qa_source_parts", "")):
        scene.qa_source_parts = src_parts
    scene.render.fps = base_fps
    scene.render.fps_base = 1.0

    col_body = _ensure_collection(scene, "01_Body_Static")
    col_cloth = _ensure_collection(scene, "02_Cloth_Display")
    col_sim = _ensure_collection(scene, "03_Sim_Wireframe")
    col_col = _ensure_collection(scene, "04_Colliders")
    col_cam = _ensure_collection(scene, "06_Stage_LightCam")
    col_lr = _ensure_collection(scene, "08_LR_Needles")

    mats = _ensure_qa_materials()
    session_id = _NEXT_SESSION_ID
    _NEXT_SESSION_ID += 1

    state = {
        "session_id": session_id,
        "next_rev_id": 1,
        "active_rev_id": 0,
        "history": {},
        "history_order": [],
        "history_notice": "",
        "qa_dir": str(qa_dir),
        "source_parts": src_parts or str(getattr(scene, "qa_source_parts", "") or ""),
        "clips_spec": str(meta.get("clipsSpec", "") or ""),
        "skeleton_archive": str(meta.get("skeletonArchive", "") or ""),
        "overrides": meta.get("overrides"),
        "active_cli_overrides": {},
        "tune_dirty": False,
        "authored_by_cloth": {},
        "cloth_meta_a": {},
        "totalFrames": nF,
        "base_fps": base_fps,
        "clips": meta.get("clips", []),
        "last_frame": -1,
        "telemetry": int(meta.get("telemetryVersion", 0)),
        "focus_cloth": "",
        "focus_notice": "",
        "game_cam_name": "QA_GameCam",
        "pelvis_bl": pelvis_bl,
        "anchor_mesh": None,
        "bvh_cache": None,
        "mats": mats,
        "meshes": [],
        "sims": [],
        "colliders": [],
        "hits": [],
        "radar_meta": {},
        "vis_scan": None,
        "ab": None,
        "readout": {},
    }
    mesh_data_by_idx = {}

    # 1. Load display meshes
    for m in meta["meshes"]:
        mi = int(m["meshIndex"])
        nv = int(m["numVerts"])
        nt = int(m["numTris"])
        verts = np.fromfile(qa_dir / m["vertsFile"], dtype="<f4").reshape(nF, nv, 3)
        verts_bl = _flver_to_blender_coords(verts)
        tris = np.fromfile(qa_dir / m["trisFile"], dtype="<i4").reshape(nt, 3)
        is_cloth = bool(m["isCloth"])
        cname = m.get("clothName", "")
        tag = cname if is_cloth else f"M{mi:02d}_{m['material']}"
        obj_name = f"Cloth_{tag}" if is_cloth else tag
        col = col_cloth if is_cloth else col_body
        mat_name = _pick_material(m, mats)
        init_rgba = (0.36, 0.38, 0.42, 1.0) if not is_cloth else (0.50, 0.52, 0.56, 1.0)
        obj = _create_mesh_obj(obj_name, verts_bl[0], tris, col, mat_name, init_rgba=init_rgba)
        rec = {
            "meshIndex": mi,
            "obj_name": obj.name,
            "isCloth": is_cloth,
            "clothName": cname,
            "numVerts": nv,
            "verts_bl": verts_bl,
            "tris": tris,
            "orig_mat_name": mat_name,
            "init_rgba": init_rgba,
            "dim_attr_applied": False,
            "was_dimmed": False,
        }
        state["meshes"].append(rec)
        if not is_cloth and "body_op" in m.get("material", "").lower():
            state["anchor_mesh"] = rec
        mesh_data_by_idx[mi] = (verts_bl, tris)

    # Precompute per-frame character head-top position (X, Y, max Z) for crisp overhead A/B badges
    static_recs = [r for r in state["meshes"] if not r["isCloth"]] or state["meshes"]
    if static_recs:
        top_pos = np.zeros((nF, 3), dtype=np.float32)
        top_z = np.full((nF,), -1e9, dtype=np.float32)
        f_idx = np.arange(nF)
        for r in static_recs:
            if r["numVerts"] <= 0:
                continue
            vb = r["verts_bl"]
            z_all = vb[..., 2]
            amax = np.argmax(z_all, axis=1)
            mz = z_all[f_idx, amax]
            better = mz > top_z
            if np.any(better):
                top_z[better] = mz[better]
                top_pos[better] = vb[f_idx[better], amax[better]]
        state["char_top_pos"] = top_pos
    else:
        state["char_top_pos"] = None

    # 2. Load sim wireframes, telemetry, colliders (+pR shells), LR needles
    all_cnames = [cl["name"] for cl in meta["cloths"]]
    pref_cols = {"FK_Skirt", "FK_ShoulderCape"}
    if any(cn in pref_cols for cn in all_cnames):
        focus_col_cloths = pref_cols
    else:
        focus_col_cloths = set(all_cnames[:2])
    for cl in meta["cloths"]:
        cname = cl["name"]
        state["cloth_meta_a"][cname] = cl
        ai = _extract_authored_cloth_info(cl)
        if ai is not None:
            state["authored_by_cloth"][cname] = ai
        np_cnt = int(cl["numParticles"])
        nt_sim = int(cl["numSimTris"])
        sv = np.fromfile(qa_dir / cl["simVertsFile"], dtype="<f4").reshape(nF, np_cnt, 3)
        sv_bl = _flver_to_blender_coords(sv)
        st = np.fromfile(qa_dir / cl["simTrisFile"], dtype="<i4").reshape(nt_sim, 3)
        sim_obj = _create_mesh_obj(f"Sim_{cname}", sv_bl[0], st, col_sim, mats["simwire"], init_rgba=(0.75, 0.75, 0.78, 1.0))
        sim_obj.display_type = "WIRE"
        sim_obj.color = (0.92, 0.92, 0.95, 1.0)
        sim_obj.hide_viewport = True
        sim_obj.hide_render = True

        fixed_list = [int(x) for x in cl.get("fixedParticles", [])]
        fixed_mask = np.zeros(np_cnt, dtype=bool)
        if fixed_list:
            fixed_mask[fixed_list] = True

        strain = flags = depth = ref_bl = col_hits = dispmap = lr_limits = None
        if cl.get("strainFile") and (qa_dir / cl["strainFile"]).is_file():
            strain = np.fromfile(qa_dir / cl["strainFile"], dtype="<f4").reshape(nF, np_cnt, 2)
        if cl.get("flagsFile") and (qa_dir / cl["flagsFile"]).is_file():
            flags = np.fromfile(qa_dir / cl["flagsFile"], dtype="u1").reshape(nF, np_cnt)
        if cl.get("depthFile") and (qa_dir / cl["depthFile"]).is_file():
            depth = np.fromfile(qa_dir / cl["depthFile"], dtype="<f4").reshape(nF, np_cnt, 2)
        if cl.get("refFile") and (qa_dir / cl["refFile"]).is_file():
            ref_raw = np.fromfile(qa_dir / cl["refFile"], dtype="<f4").reshape(nF, np_cnt, 6)
            ref_bl = np.empty_like(ref_raw)
            ref_bl[..., 0:3] = _flver_to_blender_coords(ref_raw[..., 0:3])
            ref_bl[..., 3:6] = _flver_to_blender_coords(ref_raw[..., 3:6])
        if cl.get("colHitFile") and (qa_dir / cl["colHitFile"]).is_file():
            col_hits = np.fromfile(qa_dir / cl["colHitFile"], dtype="u1").reshape(nF, int(cl["numColliders"]))
        if cl.get("dispMapFile"):
            dispmap = _load_dispmap(qa_dir / cl["dispMapFile"])
        if cl.get("lrLimitsFile") and (qa_dir / cl["lrLimitsFile"]).is_file():
            lr_limits = np.fromfile(qa_dir / cl["lrLimitsFile"], dtype="<f4").reshape(np_cnt, 3)

        jitter = _precompute_jitter(sv_bl, fixed_list)

        n_me = bpy.data.meshes.new(f"LRNeedle_{cname}")
        n_obj = bpy.data.objects.new(f"LRNeedle_{cname}", n_me)
        _set_mat_slot0(n_obj, "lr_needle")
        n_obj.display_type = "WIRE"
        n_obj.color = (1.00, 0.18, 0.92, 1.0)
        n_obj.show_in_front = True
        n_obj.hide_viewport = True
        n_obj.hide_render = True
        col_lr.objects.link(n_obj)

        state["sims"].append({
            "name": cname,
            "obj_name": sim_obj.name,
            "needle_obj_name": n_obj.name,
            "verts_bl": sv_bl,
            "sim_tris": st,
            "fixed_mask": fixed_mask,
            "strain": strain,
            "flags": flags,
            "depth": depth,
            "ref": ref_bl,
            "lr_limits": lr_limits,
            "dispmap": dispmap,
            "jitter": jitter,
        })

        n_col = int(cl["numColliders"])
        c_raw = np.fromfile(qa_dir / cl["collidersFile"], dtype="<f4").reshape(nF, n_col, 8)
        sub_col = _ensure_collection(scene, f"04_Col_{cname}", parent=col_col)
        sub_pr = _ensure_collection(scene, f"04_ColPR_{cname}", parent=col_col)

        radii = [float(r) for i, r in enumerate(cl.get("particleRadii", [])) if not fixed_mask[i] and r > 0]
        med_pr = float(np.median(radii)) if radii else 0.0

        enabled_list = [bool(x) for x in cl.get("colliderEnabled", [True] * n_col)]
        default_vis = (cname in focus_col_cloths)
        col_grp_a = _create_collider_group_objs(
            cname=cname,
            c_raw=c_raw,
            col_hits=col_hits,
            enabled_list=enabled_list,
            med_pr=med_pr,
            default_vis=default_vis,
            raw_col_names=list(cl.get("colliderNames", [f"{cname}_Col{ci}" for ci in range(n_col)])),
            sub_col=sub_col,
            sub_pr=sub_pr,
            name_prefix="",
            is_bg_clone=False,
        )
        state["colliders"].append(col_grp_a)

    # 3. Dual-track clipping hits (QAH2 binary preferred, legacy qa_hit_vis.json fallback; rendered via RTX GPU depth shader)
    hits_loaded, radar_meta = _load_qa_hits(qa_dir, meta, mesh_data_by_idx)
    state["hits"] = hits_loaded
    state["radar_meta"] = radar_meta

    # 4. Ground grid + 3-point lighting + QA_GameCam
    bm_g = bmesh.new()
    bmesh.ops.create_grid(bm_g, x_segments=4, y_segments=4, size=1.2)
    g_me = bpy.data.meshes.new("QA_Ground")
    bm_g.to_mesh(g_me)
    bm_g.free()
    g_obj = bpy.data.objects.new("QA_Ground", g_me)
    g_obj.display_type = "WIRE"
    g_obj.color = (0.35, 0.36, 0.38, 1.0)
    col_cam.objects.link(g_obj)

    for lname, loc, energy in [
        ("QA_KeyLight",  (2.0, -2.5, 2.8), 180.0),
        ("QA_BackLight", (-1.8, 2.6, 2.5), 140.0),
        ("QA_FillLight", (-2.2, -1.8, 1.4), 90.0),
    ]:
        ldata = bpy.data.lights.new(lname, type="POINT")
        ldata.energy = energy
        lobj = bpy.data.objects.new(lname, ldata)
        lobj.location = loc
        col_cam.objects.link(lobj)

    cam_data = bpy.data.cameras.new("QA_GameCam")
    cam_data.sensor_fit = "VERTICAL"
    cam_data.lens_unit = "FOV"
    cam_data.angle = math.radians(float(scene.qa_gamecam_fov))
    cam_obj = bpy.data.objects.new("QA_GameCam", cam_data)
    col_cam.objects.link(cam_obj)
    scene.camera = cam_obj

    scene.timeline_markers.clear()
    for c in meta["clips"]:
        scene.timeline_markers.new(c["name"], frame=int(c["startFrame"]))

    _QA_CACHE[scene.name] = state
    _install_qa_handlers()

    if preserve_ui and prev_focus_cloth:
        for item in state["meshes"]:
            if item["isCloth"] and item["clothName"] == prev_focus_cloth:
                fobj = bpy.data.objects.get(item["obj_name"])
                if fobj is not None:
                    state["focus_cloth"] = prev_focus_cloth
                    _SYNCING_FOCUS = True
                    try:
                        scene.qa_focus_object = fobj
                    finally:
                        _SYNCING_FOCUS = False
                break

    for win in bpy.context.window_manager.windows:
        scr = win.screen
        if scr is None:
            continue
        for area in scr.areas:
            if area.type == "VIEW_3D":
                for space in area.spaces:
                    if space.type == "VIEW_3D":
                        if not preserve_ui:
                            space.shading.type = "SOLID"
                            space.shading.color_type = "MATERIAL"
                        if hasattr(space.shading, "wireframe_color_type"):
                            space.shading.wireframe_color_type = "OBJECT"
                        space.shading.light = "STUDIO"
                        space.shading.show_backface_culling = False
                        space.clip_start = 0.01
                        if preserve_ui and prev_in_cam and space.region_3d is not None:
                            space.region_3d.view_perspective = "CAMERA"

    if not preserve_ui and getattr(scene, "qa_color_mode", "PART_COLOR") == "AB_DIFF":
        scene.qa_color_mode = "PART_COLOR"
    scene.qa_state_session_id = session_id
    _apply_play_speed(scene)
    _refresh_qa_scene(scene, force=True)
    _record_qa_snapshot(scene, state, bump_rev=True)
    _tag_view3d_redraw()
    if save_blend_path:
        Path(save_blend_path).parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(save_blend_path))

    return {
        "scene": scene.name,
        "frames": nF,
        "telemetry": state["telemetry"],
        "meshes": len(state["meshes"]),
        "cloths": len(state["sims"]),
        "hits": len(state["hits"]),
        "saved": save_blend_path,
    }


def load_qa_ab(
    qa_dir_a: str,
    qa_dir_b: str,
    label_a: str = "A",
    label_b: str = "B",
    scene_name: str = "ClothQA_AB",
    ab_mode: str = "WIRE_OVERLAY",
    save_blend_path: str = "",
    reset_file: bool = True,
    preset_id: str = "DUAL_PARTS",
):
    """Load two QA directories into one synchronized Blender scene for A/B comparison."""
    res_a = load_qa_scene(qa_dir_a, scene_name=scene_name, save_blend_path="", reset_file=reset_file)
    scene = bpy.data.scenes[scene_name]
    state = _QA_CACHE[scene.name]

    dir_b = Path(qa_dir_b).resolve()
    ok, msg, peak_mm = _attach_ab_from_dir(scene, state, dir_b, label_a, label_b, ab_mode=ab_mode, preset_id=preset_id)
    if not ok:
        raise RuntimeError(msg)
    _record_qa_snapshot(scene, state, bump_rev=False)

    ab = state["ab"]
    matched_diff = sum(1 for r in ab["by_cloth"].values() if r.get("ab_diff") is not None)

    if save_blend_path:
        Path(save_blend_path).parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(save_blend_path))

    res_a.update({
        "ab_label_a": ab["label_a"],
        "ab_label_b": ab["label_b"],
        "ab_ver_a": ab["ver_a"],
        "ab_ver_b": ab["ver_b"],
        "ab_meshes_b": len(ab["meshes"]),
        "ab_matched_diff_cloths": matched_diff,
        "ab_peak_diff_mm": round(peak_mm, 1),
        "ab_param_diff_cloths": list(ab["param_diff_by_cloth"].keys()),
        "ab_warning": ab["warning"],
        "saved": save_blend_path,
    })
    return res_a


def aim_camera_and_render(scene, cam_loc, target_loc, out_png: str, res=(720, 900)):
    cam = scene.camera
    cam.location = Vector(cam_loc)
    direction = Vector(target_loc) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    mode = getattr(scene, "qa_color_mode", "PART_COLOR")
    scene.display.shading.color_type = "VERTEX" if mode != "PART_COLOR" else "MATERIAL"
    scene.display.shading.show_backface_culling = False
    scene.render.resolution_x = res[0]
    scene.render.resolution_y = res[1]
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = out_png
    bpy.ops.render.render(write_still=True)
# [Gemini-Web]
# [Antigravity]
