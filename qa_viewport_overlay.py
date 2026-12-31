# -*- coding: utf-8 -*-
"""Singleton SpaceView3D draw_handler lifecycle & 2D overhead badge renderer.

Split out of load_qa_blender.py (v3.8.1) to keep viewport overlay lifecycle
strictly singleton across script reloads / extension re-enables, eliminating
ghosted overlapping A/B or multi-compare labels.
"""
from __future__ import annotations

import sys
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple


_REGISTRY_KEY = "_CLOTH_QA_DRAW_REGISTRY_V1"
_SHADER_2D = None

# Distinct colorblind-friendly badge palettes (bg_rgba, border_rgba) for slots 1..6
MULTI_BADGE_PALETTE: Tuple[Tuple[Tuple[float, float, float, float], Tuple[float, float, float, float]], ...] = (
    ((0.12, 0.46, 0.94, 0.92), (0.65, 0.85, 1.00, 0.96)),  # 1: Blue
    ((0.92, 0.46, 0.08, 0.92), (1.00, 0.84, 0.58, 0.96)),  # 2: Orange
    ((0.12, 0.68, 0.42, 0.92), (0.64, 0.96, 0.80, 0.96)),  # 3: Emerald
    ((0.68, 0.24, 0.84, 0.92), (0.90, 0.72, 1.00, 0.96)),  # 4: Violet
    ((0.86, 0.20, 0.36, 0.92), (1.00, 0.72, 0.78, 0.96)),  # 5: Crimson
    ((0.12, 0.66, 0.74, 0.92), (0.68, 0.94, 0.98, 0.96)),  # 6: Teal
)


def _get_registry(bpy_mod: Any = None) -> Dict[str, Any]:
    """Return a process-level singleton registry anchored on `sys` (survives File -> New/Open & reload)."""
    reg = getattr(sys, _REGISTRY_KEY, None)
    if not isinstance(reg, dict) or not isinstance(reg.get("handles"), list):
        reg = {"handles": [], "owner_token": ""}
        setattr(sys, _REGISTRY_KEY, reg)
    return reg


def remove_all_handlers(bpy_mod: Any = None) -> int:
    """Remove every tracked SpaceView3D draw handler across reloads and return removed count."""
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore
    reg = _get_registry(bpy_mod)
    space_cls = getattr(getattr(bpy_mod, "types", None), "SpaceView3D", None)
    removed = 0
    for entry in list(reg.get("handles") or []):
        if isinstance(entry, tuple) and len(entry) >= 2:
            handle = entry[0]
            region_type = entry[1] or "WINDOW"
        else:
            handle = entry
            region_type = "WINDOW"
        if handle is not None and space_cls is not None:
            try:
                space_cls.draw_handler_remove(handle, region_type)
                removed += 1
            except Exception:
                pass
    reg["handles"] = []
    reg["owner_token"] = ""
    return removed


def install_handlers(
    draw_view_cb: Optional[Callable[[], None]],
    draw_pixel_cb: Optional[Callable[[], None]],
    bpy_mod: Any = None,
) -> Tuple[Any, Any]:
    """Guarantee at most ONE POST_VIEW and ONE POST_PIXEL handler exist globally."""
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore
    remove_all_handlers(bpy_mod=bpy_mod)
    reg = _get_registry(bpy_mod)
    space_cls = bpy_mod.types.SpaceView3D
    token = uuid.uuid4().hex[:12]
    reg["owner_token"] = token
    view_h = None
    pixel_h = None

    if draw_view_cb is not None:
        try:
            view_h = space_cls.draw_handler_add(draw_view_cb, (), "WINDOW", "POST_VIEW")
            reg["handles"].append((view_h, "WINDOW", "POST_VIEW", token))
        except Exception as ex:
            view_h = None
            print(f"[ClothQA Overlay] POST_VIEW draw_handler_add failed: {ex}")

    if draw_pixel_cb is not None:
        try:
            pixel_h = space_cls.draw_handler_add(draw_pixel_cb, (), "WINDOW", "POST_PIXEL")
            reg["handles"].append((pixel_h, "WINDOW", "POST_PIXEL", token))
        except Exception as ex:
            pixel_h = None
            print(f"[ClothQA Overlay] POST_PIXEL draw_handler_add failed: {ex}")

    return view_h, pixel_h


def get_active_handler_counts(bpy_mod: Any = None) -> Dict[str, int]:
    """Introspection helper for tests & diagnostics: count registered POST_VIEW / POST_PIXEL handles."""
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore
    reg = _get_registry(bpy_mod)
    counts = {"POST_VIEW": 0, "POST_PIXEL": 0, "total": 0}
    for entry in (reg.get("handles") or []):
        counts["total"] += 1
        if isinstance(entry, tuple) and len(entry) >= 3 and entry[2] in counts:
            counts[entry[2]] += 1
    return counts


def _get_gpu_2d_shader():
    global _SHADER_2D
    if _SHADER_2D is None:
        import gpu  # type: ignore
        _SHADER_2D = gpu.shader.from_builtin("UNIFORM_COLOR")
    return _SHADER_2D


def reset_shader_cache() -> None:
    global _SHADER_2D
    _SHADER_2D = None


def draw_overhead_badges_2d(host: Any) -> None:
    """POST_PIXEL callback: camera-facing crisp overhead badges for A/B SIDE_BY_SIDE or Multi-Compare."""
    try:
        import blf  # type: ignore
        import bpy  # type: ignore
        import gpu  # type: ignore
        from bpy_extras.view3d_utils import location_3d_to_region_2d  # type: ignore
        from gpu_extras.batch import batch_for_shader  # type: ignore
        from mathutils import Vector  # type: ignore

        ctx = bpy.context
        scene = getattr(ctx, "scene", None)
        if scene is None:
            return
        state = host._QA_CACHE.get(scene.name)
        if not state:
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
            ax, ay = host._get_gamecam_anchor_xy(state, fr)
            az = 1.88

        items: List[Tuple[str, Any, Tuple[float, float, float, float], Tuple[float, float, float, float]]] = []

        # Priority 1: Multi-Compare full-model side-by-side badges (slots 0..N-1)
        mc = state.get("multi_compare")
        if isinstance(mc, dict) and mc.get("slots") and bool(getattr(scene, "qa_multi_show_badges", True)):
            step_x = float(getattr(scene, "qa_multi_offset", 1.25))
            base_lbl = str(mc.get("base_label") or "1:基线")
            bg0, bd0 = MULTI_BADGE_PALETTE[0]
            items.append((base_lbl, Vector((ax, ay, az)), bg0, bd0))
            for idx_s, slot in enumerate(mc["slots"], start=1):
                sx_off = step_x * idx_s
                s_top = slot.get("char_top_pos")
                if s_top is not None and fr < len(s_top):
                    px = float(s_top[fr, 0]) + sx_off
                    py = float(s_top[fr, 1])
                    pz = float(s_top[fr, 2]) + 0.18
                else:
                    px, py, pz = ax + sx_off, ay, az
                bg, bd = MULTI_BADGE_PALETTE[idx_s % len(MULTI_BADGE_PALETTE)]
                lbl = str(slot.get("label") or f"{idx_s + 1}")
                items.append((lbl, Vector((px, py, pz)), bg, bd))
        # Priority 2: Classic A/B SIDE_BY_SIDE badges
        elif state.get("ab") and getattr(scene, "qa_ab_mode", "GHOST_ALPHA") == "SIDE_BY_SIDE" and bool(getattr(scene, "qa_ab_show_badges", True)):
            offset_x = float(getattr(scene, "qa_ab_offset", 1.15))
            bg_a, bd_a = MULTI_BADGE_PALETTE[0]
            bg_b, bd_b = MULTI_BADGE_PALETTE[1]
            items = [
                ("A", Vector((ax, ay, az)), bg_a, bd_a),
                ("B", Vector((ax + offset_x, ay, az)), bg_b, bd_b),
            ]
        else:
            return

        ui_scale = float(getattr(getattr(ctx.preferences, "system", None), "ui_scale", 1.0) or 1.0)
        pad_x = max(8.0, 9.0 * ui_scale)
        pad_y = max(5.0, 6.0 * ui_scale)
        min_half = max(12.0, 14.0 * ui_scale)
        font_px = max(13.0, 16.0 * ui_scale)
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
                if cx < -120 or cy < -50 or cx > region.width + 120 or cy > region.height + 50:
                    continue
                tw, th = blf.dimensions(0, label)
                half_w = max(min_half, tw * 0.5 + pad_x)
                half_h = max(min_half, th * 0.5 + pad_y)
                x0, x1 = cx - half_w, cx + half_w
                y0, y1 = cy - half_h, cy + half_h
                tris_bg = [(x0, y0), (x1, y0), (x1, y1), (x0, y0), (x1, y1), (x0, y1)]
                shader2d.bind()
                shader2d.uniform_float("color", bg_rgba)
                batch_for_shader(shader2d, "TRIS", {"pos": tris_bg}).draw(shader2d)
                lines_bd = [(x0, y0), (x1, y0), (x1, y0), (x1, y1), (x1, y1), (x0, y1), (x0, y1), (x0, y0)]
                shader2d.uniform_float("color", border_rgba)
                batch_for_shader(shader2d, "LINES", {"pos": lines_bd}).draw(shader2d)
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
# [Antigravity]
