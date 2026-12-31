# -*- coding: utf-8 -*-
"""Full-domain side-by-side multi-variant comparison manager for Blender Cloth QA (v3.8.1).

Split out of load_qa_blender.py under the Boy-Scout rule: manages 2..4 complete
character variants side-by-side with ALL cloth domains simulated independently
(no single-cloth mirroring), synchronized frame playback, and clean teardown.
"""
from __future__ import annotations

import hashlib
import json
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

        slot_col = host._ensure_collection(scene, f"MC_Slot_{idx_s + 1:02d}", parent=root_col)
        slot_meshes: List[Dict[str, Any]] = []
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
            })

        src_s = str(meta_s.get("sourceParts", "") or "")
        raw_lbl = (extra_labels[idx_s - 1] if (extra_labels and idx_s - 1 < len(extra_labels)) else "").strip()
        lbl = raw_lbl or f"{idx_s + 1}:{_short_variant_label(src_s or dpath.name, f'S{idx_s + 1}')}"
        slots.append({
            "slot_idx": idx_s,
            "qa_dir": str(dpath),
            "source_parts": src_s,
            "label": lbl,
            "totalFrames": nFs,
            "last_frame": -1,
            "cloth_count": cloth_count,
            "meshes": slot_meshes,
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
    host._tag_view3d_redraw()
    tot_variants = 1 + len(slots)
    min_cloths = min(s["cloth_count"] for s in slots)
    warn_str = f"（提示：{'；'.join(warnings)}）" if warnings else ""
    return True, f"已同屏并排 {tot_variants} 套全模型（每套独立 {min_cloths}+ 布料域）{warn_str}"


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


def refresh_multi_slots(
    scene: Any,
    state: Dict[str, Any],
    frame_idx: int,
    force: bool = False,
    host: Any = None,
) -> None:
    """Update vertex positions & X spacing for all multi-compare side-by-side slots on frame change."""
    mc = state.get("multi_compare")
    if not isinstance(mc, dict) or not mc.get("slots"):
        return
    import bpy  # type: ignore

    set_pos_fast = getattr(host, "_set_mesh_positions_fast", None) if host is not None else None
    if not callable(set_pos_fast):
        set_pos_fast = _fallback_set_mesh_positions_fast

    step_x = float(getattr(scene, "qa_multi_offset", 1.25))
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
    """Run ClothQaRunner on 2..4 .partsbnd.dcx files (ALL domains, no --cloth filter) and load side-by-side."""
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
    extra_args = host._get_extra_runner_args()
    out_dirs: List[Path] = []
    auto_labels: List[str] = []

    for i, pp in enumerate(valid_parts):
        stat = pp.stat()
        key_raw = f"{pp}|{stat.st_size}|{int(stat.st_mtime)}|{clips_spec}|{skel_str}|full_all_domains"
        key_h = hashlib.sha1(key_raw.encode("utf-8", errors="ignore")).hexdigest()[:12]
        out_dir = cache_root / f"mc_{i + 1}_{key_h}"
        meta_p = out_dir / "qa_meta.json"
        if not meta_p.is_file():
            out_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                str(host._RUNNER_EXE),
                "--parts", str(pp),
                "--out", str(out_dir),
                "--anim-dir", str(env["anim_dir"]),
                "--clips", clips_spec,
            ]
            if skel_str:
                cmd += ["--skel", skel_str]
            cmd += extra_args
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if r.returncode != 0 or not meta_p.is_file():
                tail = (r.stderr or r.stdout or "unknown error").strip().splitlines()[-1]
                return False, f"方案 {i + 1} ({pp.name}) 求解失败：{tail}"
        if run_radar and i == 0 and not (out_dir / "qa_hits_v2.bin").is_file():
            rcmd = [str(host._RUNNER_EXE), "--radar", "--radar-dir", str(out_dir)] + extra_args
            subprocess.run(rcmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        out_dirs.append(out_dir)
        lbl = (labels[i] if (labels and i < len(labels) and labels[i].strip()) else f"{i + 1}:{_short_variant_label(str(pp), f'S{i + 1}')}")
        auto_labels.append(lbl)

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
# [Antigravity]
