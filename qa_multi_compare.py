# -*- coding: utf-8 -*-
"""Full-domain side-by-side multi-variant comparison manager for Blender Cloth QA (v3.8.2).

Split out of load_qa_blender.py under the Boy-Scout rule: manages 2..4 complete
character variants side-by-side with ALL cloth domains simulated independently
(no single-cloth mirroring), concurrent ClothQaRunner execution, synchronized frame
playback, tiered lazy overlay sync (GPU hits / heatmaps / colliders / LR needles),
and clean teardown. [Antigravity / Gemini-Web]
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


MULTI_COLLECTION_NAME = "08_MultiCompare"
MAX_EXTRA_SLOTS = 3  # Base slot (1) + up to 3 extra slots = 4 full models side-by-side


def _short_variant_label(path_str: str, fallback: str) -> str:
    p = Path(path_str) if path_str else None
    if p is None:
        return fallback
    parent_name = p.parent.name
    if parent_name.lower() == "parts" and p.parent.parent.name:
        return p.parent.parent.name[:22]
    if parent_name and parent_name not in (".", "/", "\\"):
        return parent_name[:22]
    stem = p.name
    for suf in (".partsbnd.dcx", ".dcx"):
        if stem.lower().endswith(suf):
            stem = stem[:-len(suf)]
            break
    return (stem or fallback)[:22]


def clear_multi_compare(host: Any, scene: Any, state: Optional[Dict[str, Any]] = None) -> None:
    """Remove all objects and sub-collections under 08_MultiCompare and reset state['multi_compare']."""
    import bpy  # type: ignore

    col = bpy.data.collections.get(MULTI_COLLECTION_NAME)
    if col is not None:
        def _purge_col(c):
            for ch in list(c.children):
                _purge_col(ch)
                c.children.unlink(ch)
                try:
                    bpy.data.collections.remove(ch)
                except Exception:
                    pass
            for obj in list(c.objects):
                me = obj.data if obj.type == "MESH" else None
                bpy.data.objects.remove(obj, do_unlink=True)
                if me is not None and me.users == 0:
                    try:
                        bpy.data.meshes.remove(me)
                    except Exception:
                        pass

        _purge_col(col)
        if col.name in scene.collection.children:
            scene.collection.children.unlink(col)
        try:
            bpy.data.collections.remove(col)
        except Exception:
            pass

    if state is not None:
        state["multi_compare"] = None
    gpu_cache = getattr(host, "_GPU_BATCH_CACHE", None) if host is not None else None
    if isinstance(gpu_cache, dict) and scene is not None:
        gpu_cache.pop(scene.name, None)


def _compute_char_top_pos(meshes: List[Dict[str, Any]], nF: int) -> Optional[np.ndarray]:
    static_recs = [r for r in meshes if not r["isCloth"]] or meshes
    if not static_recs or nF <= 0:
        return None
    top_pos = np.zeros((nF, 3), dtype=np.float32)
    top_z = np.full((nF,), -1e9, dtype=np.float32)
    f_idx = np.arange(nF)
    for r in static_recs:
        if r["numVerts"] <= 0:
            continue
        vb = r["verts_bl"]
        if len(vb) < nF:
            continue
        z_all = vb[:nF, :, 2]
        amax = np.argmax(z_all, axis=1)
        mz = z_all[f_idx, amax]
        better = mz > top_z
        if np.any(better):
            top_z[better] = mz[better]
            top_pos[better] = vb[f_idx[better], amax[better]]
    return top_pos


def _ensure_slot_telemetry(host: Any, slot: Dict[str, Any]) -> None:
    """Lazily load per-cloth telemetry arrays (strain/flags/depth/ref/dispmap/jitter) only when overlays need them."""
    if slot.get("telemetry_loaded"):
        return
    slot["telemetry_loaded"] = True
    if host is None:
        return
    meta_s = slot.get("meta") or {}
    dpath = Path(slot["qa_dir"])
    nFs = max(1, int(slot.get("totalFrames", 1)))
    load_dm = getattr(host, "_load_dispmap", None)
    pre_jit = getattr(host, "_precompute_jitter", None)
    flver_to_bl = getattr(host, "_flver_to_blender_coords", None)
    if not callable(flver_to_bl):
        return

    sims: List[Dict[str, Any]] = []
    for cl in meta_s.get("cloths", []):
        cname = str(cl.get("name", ""))
        np_cnt = int(cl.get("numParticles", 0))
        nt_sim = int(cl.get("numSimTris", 0))
        sv_path = dpath / str(cl.get("simVertsFile", ""))
        st_path = dpath / str(cl.get("simTrisFile", ""))
        if not cname or np_cnt <= 0 or not sv_path.is_file() or not st_path.is_file():
            continue
        sv = np.fromfile(sv_path, dtype="<f4").reshape(nFs, np_cnt, 3)
        sv_bl = flver_to_bl(sv)
        st = np.fromfile(st_path, dtype="<i4").reshape(nt_sim, 3)
        fixed_list = [int(x) for x in cl.get("fixedParticles", [])]
        fixed_mask = np.zeros(np_cnt, dtype=bool)
        if fixed_list:
            fixed_mask[fixed_list] = True

        strain = flags = depth = ref_bl = dispmap = lr_limits = None
        if cl.get("strainFile") and (dpath / cl["strainFile"]).is_file():
            strain = np.fromfile(dpath / cl["strainFile"], dtype="<f4").reshape(nFs, np_cnt, 2)
        if cl.get("flagsFile") and (dpath / cl["flagsFile"]).is_file():
            flags = np.fromfile(dpath / cl["flagsFile"], dtype="u1").reshape(nFs, np_cnt)
        if cl.get("depthFile") and (dpath / cl["depthFile"]).is_file():
            depth = np.fromfile(dpath / cl["depthFile"], dtype="<f4").reshape(nFs, np_cnt, 2)
        if cl.get("refFile") and (dpath / cl["refFile"]).is_file():
            ref_raw = np.fromfile(dpath / cl["refFile"], dtype="<f4").reshape(nFs, np_cnt, 6)
            ref_bl = np.empty_like(ref_raw)
            ref_bl[..., 0:3] = flver_to_bl(ref_raw[..., 0:3])
            ref_bl[..., 3:6] = flver_to_bl(ref_raw[..., 3:6])
        if cl.get("dispMapFile") and callable(load_dm):
            dispmap = load_dm(dpath / cl["dispMapFile"])
        if cl.get("lrLimitsFile") and (dpath / cl["lrLimitsFile"]).is_file():
            lr_limits = np.fromfile(dpath / cl["lrLimitsFile"], dtype="<f4").reshape(np_cnt, 3)
        jitter = pre_jit(sv_bl, fixed_list) if callable(pre_jit) else None

        sims.append({
            "name": cname,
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
            "needle_obj_name": "",
        })
    slot["sims"] = sims


def _ensure_slot_needles(host: Any, scene: Any, slot: Dict[str, Any]) -> None:
    if slot.get("needles_created"):
        return
    _ensure_slot_telemetry(host, slot)
    slot["needles_created"] = True
    if host is None:
        return
    import bpy  # type: ignore

    slot_col = bpy.data.collections.get(slot.get("slot_col_name", ""))
    if slot_col is None:
        return
    sub_lr = host._ensure_collection(scene, f"{slot['slot_col_name']}_LR", parent=slot_col)
    set_mat0 = getattr(host, "_set_mat_slot0", None)
    idx_s = int(slot.get("slot_idx", 1))
    for sim in slot.get("sims", []):
        cname = sim["name"]
        n_me = bpy.data.meshes.new(f"MC{idx_s + 1}_LRNeedle_{cname}")
        n_obj = bpy.data.objects.new(f"MC{idx_s + 1}_LRNeedle_{cname}", n_me)
        if callable(set_mat0):
            set_mat0(n_obj, "lr_needle")
        n_obj.display_type = "WIRE"
        n_obj.color = (1.00, 0.18, 0.92, 1.0)
        n_obj.show_in_front = True
        n_obj.hide_viewport = True
        n_obj.hide_render = True
        sub_lr.objects.link(n_obj)
        sim["needle_obj_name"] = n_obj.name


def _ensure_slot_colliders(host: Any, scene: Any, slot: Dict[str, Any], state: Dict[str, Any]) -> None:
    """Lazily create 3D collider & +pR shell objects ONLY when the user toggles colliders on."""
    if slot.get("colliders_loaded"):
        return
    slot["colliders_loaded"] = True
    if host is None:
        return
    create_col_fn = getattr(host, "_create_collider_group_objs", None)
    if not callable(create_col_fn):
        return
    import bpy  # type: ignore

    slot_col = bpy.data.collections.get(slot.get("slot_col_name", ""))
    if slot_col is None:
        return
    sub_col = host._ensure_collection(scene, f"{slot['slot_col_name']}_Col", parent=slot_col)
    sub_pr = host._ensure_collection(scene, f"{slot['slot_col_name']}_ColPR", parent=slot_col)
    meta_s = slot.get("meta") or {}
    dpath = Path(slot["qa_dir"])
    nFs = max(1, int(slot.get("totalFrames", 1)))
    idx_s = int(slot.get("slot_idx", 1))
    a_col_by_cloth = {c["name"]: c for c in state.get("colliders", [])}

    slot_cols: List[Dict[str, Any]] = []
    for cl in meta_s.get("cloths", []):
        cname = str(cl.get("name", ""))
        n_col = int(cl.get("numColliders", 0))
        col_file = str(cl.get("collidersFile", "") or "")
        if n_col <= 0 or not col_file or not (dpath / col_file).is_file():
            continue
        c_raw = np.fromfile(dpath / col_file, dtype="<f4").reshape(nFs, n_col, 8)
        col_hits = None
        if cl.get("colHitFile") and (dpath / cl["colHitFile"]).is_file():
            col_hits = np.fromfile(dpath / cl["colHitFile"], dtype="u1").reshape(nFs, n_col)
        fixed_set = set(int(x) for x in cl.get("fixedParticles", []))
        radii = [float(r) for i, r in enumerate(cl.get("particleRadii", [])) if i not in fixed_set and r > 0]
        med_pr = float(np.median(radii)) if radii else 0.0
        enabled_list = [bool(x) for x in cl.get("colliderEnabled", [True] * n_col)]
        default_vis = a_col_by_cloth[cname]["default_vis"] if cname in a_col_by_cloth else (len(slot_cols) < 2)
        raw_col_names = list(cl.get("colliderNames", [f"{cname}_Col{ci}" for ci in range(n_col)]))
        col_grp = create_col_fn(
            cname=cname,
            c_raw=c_raw,
            col_hits=col_hits,
            enabled_list=enabled_list,
            med_pr=med_pr,
            default_vis=default_vis,
            raw_col_names=raw_col_names,
            sub_col=sub_col,
            sub_pr=sub_pr,
            name_prefix=f"MC{idx_s + 1}_",
            is_bg_clone=False,
        )
        slot_cols.append(col_grp)
    slot["colliders"] = slot_cols


def attach_multi_compare_dirs(
    host: Any,
    scene: Any,
    state: Dict[str, Any],
    extra_dirs: Sequence[Path],
    extra_labels: Optional[Sequence[str]] = None,
    base_label: str = "",
    offset_x: Optional[float] = None,
) -> Tuple[bool, str]:
    """Attach 1..3 full-domain QA export directories alongside the base loaded scene."""
    import bpy  # type: ignore

    if not extra_dirs:
        return False, "请至少提供 1 个额外方案缓存目录"

    # Keep Multi-Compare mutually exclusive with classic A/B overlay to avoid overlapping meshes
    if state.get("ab"):
        host._clear_ab_collection(scene, recreate=False)
        state["ab"] = None

    clear_multi_compare(host, scene, state)

    if offset_x is not None and offset_x > 0.2:
        scene.qa_multi_offset = float(offset_x)
    step_x = float(getattr(scene, "qa_multi_offset", 1.25))

    root_col = host._ensure_collection(scene, MULTI_COLLECTION_NAME)
    mats = state["mats"]
    nFa = int(state["totalFrames"])
    load_hits_fn = getattr(host, "_load_qa_hits", None)

    slots: List[Dict[str, Any]] = []
    warnings: List[str] = []

    for idx_s, raw_dir in enumerate(list(extra_dirs)[:MAX_EXTRA_SLOTS], start=1):
        dpath = Path(raw_dir).resolve()
        meta_p = dpath / "qa_meta.json"
        if not meta_p.is_file():
            warnings.append(f"槽位{idx_s + 1}缺少 qa_meta.json")
            continue
        meta_s = json.loads(meta_p.read_text(encoding="utf-8"))
        nFs = int(meta_s.get("totalFrames", 0))
        if nFs <= 0:
            warnings.append(f"槽位{idx_s + 1}帧数为 0")
            continue
        if nFs != nFa:
            warnings.append(f"槽位{idx_s + 1}帧数不一致({nFs} vs {nFa})")

        slot_col_name = f"MC_Slot_{idx_s + 1:02d}"
        slot_col = host._ensure_collection(scene, slot_col_name, parent=root_col)
        slot_meshes: List[Dict[str, Any]] = []
        slot_mesh_data_by_idx: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        cloth_count = 0
        x_shift = step_x * idx_s

        for m in meta_s.get("meshes", []):
            mi = int(m["meshIndex"])
            nv = int(m["numVerts"])
            nt = int(m["numTris"])
            vpath = dpath / m["vertsFile"]
            tpath = dpath / m["trisFile"]
            if not vpath.is_file() or not tpath.is_file():
                continue
            verts = np.fromfile(vpath, dtype="<f4").reshape(nFs, nv, 3)
            verts_bl = host._flver_to_blender_coords(verts)
            tris = np.fromfile(tpath, dtype="<i4").reshape(nt, 3)
            is_cloth = bool(m["isCloth"])
            cname = str(m.get("clothName", ""))
            if is_cloth:
                cloth_count += 1
            tag = cname if is_cloth else f"M{mi:02d}_{m.get('material', 'mesh')}"
            obj_name = f"MC{idx_s + 1}_{tag}"
            mat_name = host._pick_material(m, mats)
            get_rgba_fn = getattr(host, "_get_part_rgba", None)
            if callable(get_rgba_fn):
                init_rgba = get_rgba_fn(m, mat_name)
            else:
                init_rgba = (0.36, 0.38, 0.42, 1.0) if not is_cloth else (0.50, 0.52, 0.56, 1.0)
            obj = host._create_mesh_obj(obj_name, verts_bl[0], tris, slot_col, mat_name, init_rgba=init_rgba)
            obj.location.x = x_shift
            slot_meshes.append({
                "meshIndex": mi,
                "obj_name": obj.name,
                "isCloth": is_cloth,
                "clothName": cname,
                "numVerts": nv,
                "verts_bl": verts_bl,
                "tris": tris,
                "orig_mat_name": mat_name,
                "init_rgba": init_rgba,
                "hm_cleared": True,
            })
            slot_mesh_data_by_idx[mi] = (verts_bl, tris)

        slot_hits: List[Dict[str, Any]] = []
        if callable(load_hits_fn):
            try:
                slot_hits, _ = load_hits_fn(dpath, meta_s, slot_mesh_data_by_idx)
            except Exception:
                slot_hits = []

        src_s = str(meta_s.get("sourceParts", "") or "")
        raw_lbl = (extra_labels[idx_s - 1] if (extra_labels and idx_s - 1 < len(extra_labels)) else "").strip()
        lbl = raw_lbl or f"{idx_s + 1}:{_short_variant_label(src_s or dpath.name, f'S{idx_s + 1}')}"
        slots.append({
            "slot_idx": idx_s,
            "qa_dir": str(dpath),
            "slot_col_name": slot_col_name,
            "meta": meta_s,
            "source_parts": src_s,
            "label": lbl,
            "totalFrames": nFs,
            "last_frame": -1,
            "cloth_count": cloth_count,
            "meshes": slot_meshes,
            "hits": slot_hits,
            "telemetry_loaded": False,
            "needles_created": False,
            "colliders_loaded": False,
            "sims": [],
            "colliders": [],
            "char_top_pos": _compute_char_top_pos(slot_meshes, nFs),
        })

    if not slots:
        clear_multi_compare(host, scene, state)
        return False, "未能载入任何有效并排方案：" + "；".join(warnings)

    base_src = str(state.get("source_parts", "") or getattr(scene, "qa_source_parts", "") or "")
    eff_base_lbl = (base_label or "").strip() or f"1:{_short_variant_label(base_src, '基线')}"
    state["multi_compare"] = {
        "base_label": eff_base_lbl,
        "slots": slots,
        "warnings": warnings,
    }
    refresh_multi_slots(scene, state, int(scene.frame_current), force=True, host=host)
    rebuild_gpu = getattr(host, "_rebuild_gpu_hit_batches", None)
    if callable(rebuild_gpu):
        fr_now = max(0, min(max(1, nFa) - 1, int(scene.frame_current)))
        rebuild_gpu(scene, state, fr_now)
    host._tag_view3d_redraw()
    tot_variants = 1 + len(slots)
    min_cloths = min(s["cloth_count"] for s in slots)
    hits_slots = sum(1 for s in slots if s.get("hits"))
    hit_note = f"，已同步 {hits_slots} 槽穿模数据" if hits_slots > 0 else ""
    warn_str = f"（提示：{'；'.join(warnings)}）" if warnings else ""
    return True, f"已同屏并排 {tot_variants} 套全模型（每套独立 {min_cloths}+ 布料域{hit_note}）{warn_str}"


def _fallback_set_mesh_positions_fast(me: Any, v_fr: np.ndarray) -> bool:
    if me is None or len(me.vertices) != len(v_fr):
        return False
    attrs = getattr(me, "attributes", None)
    pos_attr = attrs.get("position") if attrs is not None else None
    if pos_attr is not None:
        pos_attr.data.foreach_set("vector", v_fr.ravel())
    else:
        me.vertices.foreach_set("co", v_fr.ravel())
    return True


def _refresh_slot_overlays(
    host: Any,
    scene: Any,
    state: Dict[str, Any],
    slot: Dict[str, Any],
    fr_s: int,
    x_shift: float,
    sync_ov: bool,
) -> None:
    """Tiered lazy overlay sync per slot: heatmaps, colliders (+pR), and LR needles."""
    if host is None:
        return
    import bpy  # type: ignore

    focus = str(state.get("focus_cloth", "") or "")
    mode = str(getattr(scene, "qa_color_mode", "PART_COLOR") or "PART_COLOR")
    hm_target = str(getattr(scene, "qa_heatmap_target", "DISPLAY") or "DISPLAY")
    max_stretch = float(getattr(scene, "qa_strain_max_pct", 15.0)) / 100.0
    jit_eps_m = float(getattr(scene, "qa_jitter_eps_mm", 1.5)) / 1000.0
    show_col = bool(getattr(scene, "qa_show_colliders", False))
    show_pr = bool(getattr(scene, "qa_show_pr_shell", False))
    hide_dis_col = bool(getattr(scene, "qa_hide_disabled_colliders", True))
    only_active_col = bool(getattr(scene, "qa_only_active_colliders", False))
    show_lr = bool(getattr(scene, "qa_show_lr_needles", False))
    lr_needles_all = bool(getattr(scene, "qa_lr_needles_all", False))

    set_hide_lazy = getattr(host, "_set_hide_lazy", None)
    set_solid_rgba = getattr(host, "_set_solid_mesh_rgba", None)
    ensure_color_attr = getattr(host, "_ensure_color_attr", None)
    proj_colors = getattr(host, "_project_sim_colors_to_disp", None)

    # 1. Display cloth heatmaps (only when mode is an active per-slot telemetry heatmap)
    want_hm = sync_ov and (mode in ("STRAIN", "LOCAL_RANGE", "COLLISION", "JITTER")) and (hm_target in ("DISPLAY", "BOTH"))
    if want_hm and callable(ensure_color_attr) and callable(proj_colors):
        _ensure_slot_telemetry(host, slot)
        sim_by_cloth = {s["name"]: s for s in slot.get("sims", [])}
        c_strain = getattr(host, "_colorize_strain", None)
        c_lr = getattr(host, "_colorize_local_range", None)
        c_col = getattr(host, "_colorize_collision", None)
        c_jit = getattr(host, "_colorize_jitter", None)
        for rec in slot.get("meshes", []):
            if not rec.get("isCloth"):
                continue
            obj = bpy.data.objects.get(rec["obj_name"])
            if obj is None or obj.type != "MESH" or obj.data is None:
                continue
            cname = rec.get("clothName", "")
            in_focus = (not focus) or (cname == focus)
            sim = sim_by_cloth.get(cname)
            if (not in_focus) or sim is None or sim.get("dispmap") is None:
                if not rec.get("hm_cleared", True) and callable(set_solid_rgba):
                    set_solid_rgba(obj, rec["init_rgba"])
                    obj.data.update()
                    rec["hm_cleared"] = True
                continue
            fmask = sim["fixed_mask"]
            sim_rgba = None
            if mode == "STRAIN" and sim["strain"] is not None and fr_s < len(sim["strain"]) and callable(c_strain):
                sim_rgba = c_strain(sim["strain"][fr_s], fmask, max_stretch)
            elif mode == "LOCAL_RANGE" and sim["flags"] is not None and sim["depth"] is not None and fr_s < len(sim["flags"]) and callable(c_lr):
                sim_rgba = c_lr(sim["flags"][fr_s], sim["depth"][fr_s, :, 0], fmask)
            elif mode == "COLLISION" and sim["flags"] is not None and sim["depth"] is not None and fr_s < len(sim["flags"]) and callable(c_col):
                sim_rgba = c_col(sim["flags"][fr_s], sim["depth"][fr_s, :, 1], fmask)
            elif mode == "JITTER" and sim["jitter"] is not None and fr_s < len(sim["jitter"]) and callable(c_jit):
                sim_rgba = c_jit(sim["jitter"][fr_s], jit_eps_m, fmask)
            if sim_rgba is not None:
                disp_rgba = proj_colors(sim_rgba, sim["sim_tris"], sim["dispmap"], rec["numVerts"])
                attr = ensure_color_attr(obj.data, "QA_Heatmap")
                if len(attr.data) == len(disp_rgba):
                    attr.data.foreach_set("color", disp_rgba.ravel())
                    obj.data.update()
                    rec["hm_cleared"] = False
            elif not rec.get("hm_cleared", True) and callable(set_solid_rgba):
                set_solid_rgba(obj, rec["init_rgba"])
                obj.data.update()
                rec["hm_cleared"] = True
    elif callable(set_solid_rgba):
        for rec in slot.get("meshes", []):
            if rec.get("isCloth") and not rec.get("hm_cleared", True):
                obj = bpy.data.objects.get(rec["obj_name"])
                if obj is not None and obj.type == "MESH" and obj.data is not None:
                    set_solid_rgba(obj, rec["init_rgba"])
                    obj.data.update()
                rec["hm_cleared"] = True

    # 2. Lazy 3D colliders & +pR shell (short-circuit completely when disabled)
    if sync_ov and show_col:
        _ensure_slot_colliders(host, scene, slot, state)
    if slot.get("colliders_loaded") and callable(set_hide_lazy):
        col_allowed = sync_ov and show_col
        cap_mat_fn = getattr(host, "_capsule_matrix", None)
        set_mat0 = getattr(host, "_set_mat_slot0", None)
        get_mat = getattr(host, "_get_mat_safe", None)
        col_idle_mat = get_mat("col_idle") if (col_allowed and callable(get_mat)) else None
        col_active_mat = get_mat("col_active") if (col_allowed and callable(get_mat)) else None
        col_disabled_mat = get_mat("col_disabled") if (col_allowed and callable(get_mat)) else None
        col_pr_mat = get_mat("col_pr") if (col_allowed and show_pr and callable(get_mat)) else None
        from mathutils import Vector  # type: ignore

        shift_v = Vector((x_shift, 0.0, 0.0))
        for col_grp in slot.get("colliders", []):
            cname = col_grp["name"]
            base_vis = (cname == focus) if focus else bool(col_grp.get("default_vis", False))
            c_data = col_grp.get("data")
            grp_vis = col_allowed and base_vis and (c_data is not None) and (fr_s < len(c_data)) and callable(cap_mat_fn)
            c_arr = c_data[fr_s] if grp_vis else None
            ch_arr = col_grp.get("col_hits") if grp_vis else None
            ch_fr = ch_arr[fr_s] if (ch_arr is not None and fr_s < len(ch_arr)) else None
            enabled_list = col_grp.get("enabled", [])
            for ci, obj_name in enumerate(col_grp.get("obj_names", [])):
                obj = bpy.data.objects.get(obj_name)
                pr_nm = col_grp["pr_obj_names"][ci] if ci < len(col_grp.get("pr_obj_names", [])) else ""
                pr_obj = bpy.data.objects.get(pr_nm) if pr_nm else None
                if not grp_vis:
                    if obj is not None:
                        set_hide_lazy(obj, True)
                    if pr_obj is not None:
                        set_hide_lazy(pr_obj, True)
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
                        set_hide_lazy(obj, True)
                    if pr_obj is not None:
                        set_hide_lazy(pr_obj, True)
                    continue
                row = c_arr[ci]
                a_bl = Vector((float(row[1]), float(row[3]), float(row[2]))) + shift_v
                b_bl = Vector((float(row[4]), float(row[6]), float(row[5]))) + shift_v
                mat_w = cap_mat_fn(a_bl, b_bl)
                if obj is not None:
                    set_hide_lazy(obj, False)
                    obj.matrix_world = mat_w
                    if not is_en:
                        obj.color = (0.45, 0.45, 0.48, 1.0)
                        if callable(set_mat0):
                            set_mat0(obj, col_disabled_mat)
                    elif is_hit:
                        obj.color = (1.00, 0.26, 0.04, 1.0)
                        if callable(set_mat0):
                            set_mat0(obj, col_active_mat)
                    else:
                        obj.color = (0.10, 0.92, 0.30, 1.0)
                        if callable(set_mat0):
                            set_mat0(obj, col_idle_mat)
                if pr_obj is not None:
                    set_hide_lazy(pr_obj, not show_pr)
                    if show_pr:
                        pr_obj.matrix_world = mat_w
                        pr_obj.color = (0.12, 0.85, 1.00, 1.0)
                        if callable(set_mat0):
                            set_mat0(pr_obj, col_pr_mat)

    # 3. Lazy LocalRange needles
    if sync_ov and show_lr:
        _ensure_slot_needles(host, scene, slot)
    if slot.get("needles_created") and callable(set_hide_lazy):
        for sim in slot.get("sims", []):
            needle_obj = bpy.data.objects.get(sim.get("needle_obj_name", ""))
            if needle_obj is None or needle_obj.type != "MESH":
                continue
            in_focus = (not focus) or (sim["name"] == focus)
            n_vis = sync_ov and show_lr and in_focus
            set_hide_lazy(needle_obj, not n_vis)
            if n_vis:
                needle_obj.location.x = x_shift
                n_sig = (fr_s, lr_needles_all)
                if sim.get("needle_last_sig") != n_sig and sim["ref"] is not None and sim["lr_limits"] is not None and fr_s < len(sim["ref"]):
                    ref_fr = sim["ref"][fr_s]
                    lims = sim["lr_limits"]
                    fmask = sim["fixed_mask"]
                    fl_fr = sim["flags"][fr_s] if (sim["flags"] is not None and fr_s < len(sim["flags"])) else None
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
                    sim["needle_last_sig"] = n_sig


def refresh_multi_slots(
    scene: Any,
    state: Dict[str, Any],
    frame_idx: int,
    force: bool = False,
    host: Any = None,
) -> None:
    """Update vertex positions, X spacing, and tiered lazy overlays for all multi-compare slots."""
    mc = state.get("multi_compare")
    if not isinstance(mc, dict) or not mc.get("slots"):
        return
    import bpy  # type: ignore

    set_pos_fast = getattr(host, "_set_mesh_positions_fast", None) if host is not None else None
    if not callable(set_pos_fast):
        set_pos_fast = _fallback_set_mesh_positions_fast

    step_x = float(getattr(scene, "qa_multi_offset", 1.25))
    sync_ov = bool(getattr(scene, "qa_multi_sync_overlays", True))
    for slot in mc["slots"]:
        idx_s = int(slot.get("slot_idx", 1))
        nFs = max(1, int(slot.get("totalFrames", 1)))
        fr_s = max(0, min(nFs - 1, int(frame_idx)))
        x_shift = step_x * idx_s
        same_frame = (slot.get("last_frame") == fr_s)
        need_verts = not same_frame
        for rec in slot.get("meshes", []):
            obj = bpy.data.objects.get(rec["obj_name"])
            if obj is None or obj.type != "MESH":
                continue
            if abs(float(obj.location.x) - x_shift) > 1e-5:
                obj.location.x = x_shift
            if need_verts:
                v_arr = rec["verts_bl"][fr_s]
                if set_pos_fast(obj.data, v_arr):
                    obj.data.update()
        _refresh_slot_overlays(host, scene, state, slot, fr_s, x_shift, sync_ov)
        slot["last_frame"] = fr_s


def run_multi_compare_from_parts(
    host: Any,
    scene: Any,
    parts_paths: Sequence[Path],
    clips_spec: str,
    labels: Optional[Sequence[str]] = None,
    run_radar: bool = False,
    skel_path: str = "",
) -> Tuple[bool, str]:
    """Run ClothQaRunner concurrently on 2..4 .partsbnd.dcx files (ALL domains + optional --radar) and load side-by-side."""
    valid_parts = [Path(p).resolve() for p in parts_paths if p and Path(p).is_file()]
    if len(valid_parts) < 2:
        return False, "多方案并排至少需要 2 个有效的 .partsbnd.dcx 皮肤包"
    valid_parts = valid_parts[: 1 + MAX_EXTRA_SLOTS]

    env = host.check_runtime_env()
    if not env.get("exe_ok") or not env.get("anim_ok"):
        return False, "请先在插件设置中确认求解器与动作库已就绪"

    skel_str = str(skel_path or "").strip()
    cache_root = host._get_tune_cache_dir() / "multi_compare"
    cache_root.mkdir(parents=True, exist_ok=True)
    extra_args = list(host._get_extra_runner_args())
    out_dirs: List[Path] = []
    auto_labels: List[str] = []
    jobs: List[Tuple[int, Path, Path, bool, bool]] = []  # (idx, pp, out_dir, need_sim, need_radar_only)

    for i, pp in enumerate(valid_parts):
        stat = pp.stat()
        key_raw = f"{pp}|{stat.st_size}|{int(stat.st_mtime)}|{clips_spec}|{skel_str}|full_all_domains"
        key_h = hashlib.sha1(key_raw.encode("utf-8", errors="ignore")).hexdigest()[:12]
        out_dir = cache_root / f"mc_{i + 1}_{key_h}"
        meta_p = out_dir / "qa_meta.json"
        need_sim = not meta_p.is_file()
        need_radar_only = (not need_sim) and bool(run_radar) and (not (out_dir / "qa_hits_v2.bin").is_file())
        if need_sim or need_radar_only:
            jobs.append((i, pp, out_dir, need_sim, need_radar_only))
        out_dirs.append(out_dir)
        lbl = (labels[i] if (labels and i < len(labels) and labels[i].strip()) else f"{i + 1}:{_short_variant_label(str(pp), f'S{i + 1}')}")
        auto_labels.append(lbl)

    if jobs:
        n_workers = min(len(jobs), 4)
        per_threads = max(2, (os.cpu_count() or 8) // n_workers)

        def _exec_slot(job: Tuple[int, Path, Path, bool, bool]) -> Tuple[int, bool, str]:
            idx_j, pp_j, out_j, do_sim, do_radar_only = job
            out_j.mkdir(parents=True, exist_ok=True)
            if do_sim:
                cmd = [
                    str(host._RUNNER_EXE),
                    "--parts", str(pp_j),
                    "--out", str(out_j),
                    "--anim-dir", str(env["anim_dir"]),
                    "--clips", clips_spec,
                    "--threads", str(per_threads),
                ]
                if skel_str:
                    cmd += ["--skel", skel_str]
                if run_radar:
                    cmd.append("--radar")
                cmd += extra_args
                r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
                if r.returncode != 0 or not (out_j / "qa_meta.json").is_file():
                    tail = ((r.stderr or r.stdout or "").strip().splitlines() or ["unknown error"])[-1]
                    return idx_j, False, f"方案 {idx_j + 1} ({pp_j.name}) 求解失败：{tail}"
            elif do_radar_only:
                rcmd = [
                    str(host._RUNNER_EXE),
                    "--radar",
                    "--radar-dir", str(out_j),
                    "--threads", str(per_threads),
                ] + extra_args
                r = subprocess.run(rcmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
                if r.returncode != 0 or not (out_j / "qa_hits_v2.bin").is_file():
                    tail = ((r.stderr or r.stdout or "").strip().splitlines() or ["unknown error"])[-1]
                    return idx_j, False, f"方案 {idx_j + 1} ({pp_j.name}) 雷达计算失败：{tail}"
            return idx_j, True, ""

        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            results = list(ex.map(_exec_slot, jobs))
        for _, ok_j, err_j in sorted(results, key=lambda x: x[0]):
            if not ok_j:
                return False, err_j

    # Load slot 0 as base scene (all domains) with clean gentle scene reset, then attach slots 1..N-1 alongside
    host.load_qa_scene(str(out_dirs[0]), scene_name=scene.name, reset_file=True, preserve_ui=True)
    state = host._QA_CACHE.get(scene.name)
    if not state:
        return False, "基准方案场景加载失败"
    return attach_multi_compare_dirs(
        host=host,
        scene=scene,
        state=state,
        extra_dirs=out_dirs[1:],
        extra_labels=auto_labels[1:],
        base_label=auto_labels[0],
    )


def load_qa_multi_compare(
    host: Any,
    qa_dirs: Sequence[str],
    labels: Optional[Sequence[str]] = None,
    scene_name: str = "ClothQA_Multi",
    offset_x: float = 1.25,
    save_blend_path: str = "",
    reset_file: bool = True,
) -> Dict[str, Any]:
    """Headless/scriptable entry: load 2..4 full-domain QA directories side-by-side in one Blender scene."""
    import bpy  # type: ignore

    dir_list = [Path(d).resolve() for d in qa_dirs if d]
    if len(dir_list) < 2:
        raise ValueError("load_qa_multi_compare requires at least 2 QA export directories")

    res = host.load_qa_scene(str(dir_list[0]), scene_name=scene_name, save_blend_path="", reset_file=reset_file)
    scene = bpy.data.scenes[scene_name]
    state = host._QA_CACHE[scene.name]
    lbl_list = list(labels) if labels else []
    base_lbl = lbl_list[0] if lbl_list else ""
    extra_lbls = lbl_list[1:] if len(lbl_list) > 1 else None

    ok, msg = attach_multi_compare_dirs(
        host=host,
        scene=scene,
        state=state,
        extra_dirs=dir_list[1:],
        extra_labels=extra_lbls,
        base_label=base_lbl,
        offset_x=offset_x,
    )
    if not ok:
        raise RuntimeError(msg)

    if save_blend_path:
        Path(save_blend_path).parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(save_blend_path))

    mc = state.get("multi_compare") or {}
    res.update({
        "multi_variants": 1 + len(mc.get("slots") or []),
        "multi_labels": [mc.get("base_label", "")] + [s.get("label", "") for s in (mc.get("slots") or [])],
        "multi_message": msg,
        "saved": save_blend_path,
    })
    return res
# [Antigravity / Gemini-Web]
