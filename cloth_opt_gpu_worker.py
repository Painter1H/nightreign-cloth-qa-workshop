# -*- coding: utf-8 -*-
"""
Headless Blender GPU 14-camera batch visibility worker for M3 finals.

Usage:
  blender.exe --background --factory-startup --python cloth_opt_gpu_worker.py -- <manifest.json>

Loads static body meshes + background cloth meshes from `base_dir` ONCE into RAM,
then iterates over each finalist candidate directory (exported zero-copy from
`ClothQaRunner.exe --batch-eval`), swaps the target cloth buffer in-place, and
runs `gpu_visibility_scan.run_14cam_visibility_scan` on the local GPU.
"""

from __future__ import annotations

import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def _flver_to_blender_coords(arr_f32: np.ndarray) -> np.ndarray:
    out = np.empty_like(arr_f32)
    out[..., 0] = arr_f32[..., 0]
    out[..., 1] = arr_f32[..., 2]
    out[..., 2] = arr_f32[..., 1]
    return out


def _compute_cvar05(arr: np.ndarray) -> float:
    """Conditional Value-at-Risk (mean of worst 5% frames) for tail-risk visibility scoring (v3.8). [Antigravity]"""
    if arr.size == 0:
        return 0.0
    k = max(1, int(np.ceil(0.05 * arr.size)))
    if k >= arr.size:
        return float(arr.mean())
    part = np.partition(arr, arr.size - k)[arr.size - k :]
    return float(part.mean())


def _compute_streak_event_stats(
    arr: np.ndarray,
    frame_stride: int,
    idle_floor: float = 0.0,
) -> Tuple[float, float, int]:
    """Compute sustained visible-clipping event score (runs >= ~67ms / 4 frames at 60Hz),
    ignoring isolated 1-frame flickers so scoring aligns with human perception (v3.8). [Antigravity]"""
    n = int(arr.size)
    if n == 0:
        return 0.0, 0.0, 0
    min_run = max(2, int(round(4.0 / max(1, int(frame_stride)))))
    thresh = max(8.0, float(idle_floor) * 1.6)
    mask = arr >= thresh
    sustained_sum = 0.0
    sustained_cnt = 0
    event_cnt = 0
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i + 1
        while j < n and mask[j]:
            j += 1
        run_len = j - i
        if run_len >= min_run:
            sustained_sum += float(arr[i:j].sum())
            sustained_cnt += run_len
            event_cnt += 1
        i = j
    return sustained_sum / n, sustained_cnt / n, event_cnt


def _load_qah2_hits(
    bin_path: Path,
    valid_mesh_ids: set[int],
    frame_stride: int = 1,
) -> List[Dict[str, Any]]:
    hits_out: List[Dict[str, Any]] = []
    if not bin_path.is_file():
        return hits_out
    data = bin_path.read_bytes()
    if len(data) < 20 or data[0:4] != b"QAH2":
        return hits_out
    off = 4
    _ver, _nF, n_pairs, _flags = struct.unpack_from("<IIII", data, off)
    off += 16
    stride = max(1, int(frame_stride))
    for _ in range(n_pairs):
        track, mesh_a, mesh_b = struct.unpack_from("<Bii", data, off)
        off += 9

        def _rstr() -> str:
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
        frames: Dict[int, Tuple[int, np.ndarray, np.ndarray]] = {}
        for _ in range(n_hf):
            fr, cp, na = struct.unpack_from("<iII", data, off)
            off += 12
            if stride == 1 or (fr % stride) == 0:
                tris_a = np.frombuffer(data, dtype="<i4", count=na, offset=off).copy()
                off += na * 4
                nb = struct.unpack_from("<I", data, off)[0]
                off += 4
                pairs_b = np.frombuffer(data, dtype="<i4", count=nb * 2, offset=off).reshape(nb, 2).copy()
                off += nb * 8
                frames[int(fr)] = (int(cp), tris_a, pairs_b)
            else:
                off += na * 4
                nb = struct.unpack_from("<I", data, off)[0]
                off += 4 + nb * 8
        if mesh_a not in valid_mesh_ids:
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
    return hits_out


def _load_base_state(base_dir: Path, target_cloth: str) -> Tuple[Dict[str, Any], int, Dict[str, Any]]:
    meta = json.loads((base_dir / "qa_meta.json").read_text(encoding="utf-8"))
    nF = int(meta["totalFrames"])
    pelvis_bl = None
    pel_file = meta.get("pelvisFile", "pelvis_pos.f32")
    pel_path = base_dir / pel_file
    if pel_path.is_file():
        pel_raw = np.fromfile(str(pel_path), dtype="<f4")
        if pel_raw.size == nF * 3:
            pelvis_bl = _flver_to_blender_coords(pel_raw.reshape(nF, 3))

    meshes: List[Dict[str, Any]] = []
    target_rec: Dict[str, Any] = {}
    target_mesh_idx = -1
    for m in meta.get("meshes", []):
        mi = int(m["meshIndex"])
        nv = int(m["numVerts"])
        is_target = bool(m.get("isCloth", False)) and str(m.get("clothName", "")).lower() == target_cloth.lower()
        t_raw = np.fromfile(str(base_dir / m["trisFile"]), dtype="<i4").reshape(-1, 3)
        v_path = base_dir / m["vertsFile"]
        if is_target and not v_path.is_file():
            verts_bl = np.zeros((nF, nv, 3), dtype=np.float32)
        else:
            v_raw = np.fromfile(str(v_path), dtype="<f4").reshape(nF, nv, 3)
            verts_bl = _flver_to_blender_coords(v_raw)

        rec = {
            "meshIndex": mi,
            "material": m.get("material", ""),
            "node": m.get("node", ""),
            "isCloth": bool(m.get("isCloth", False)),
            "clothName": str(m.get("clothName", "")),
            "numVerts": nv,
            "numTris": len(t_raw),
            "vertsFile": m["vertsFile"],
            "verts_bl": verts_bl,
            "tris": t_raw,
        }
        meshes.append(rec)
        if is_target:
            target_rec = rec
            target_mesh_idx = mi

    if target_mesh_idx < 0:
        raise RuntimeError(f"Target cloth '{target_cloth}' not found in base_dir: {base_dir}")

    state = {
        "totalFrames": nF,
        "clips": meta.get("clips", []),
        "pelvis_bl": pelvis_bl,
        "meshes": meshes,
        "hits": [],
        "active_rev_id": 1,
    }
    return state, target_mesh_idx, target_rec


def main() -> int:
    argv = sys.argv
    if "--" not in argv:
        print("Usage: blender -b --factory-startup --python cloth_opt_gpu_worker.py -- <manifest.json>", file=sys.stderr)
        return 2
    idx = argv.index("--")
    if idx + 1 >= len(argv):
        print("Missing manifest.json path", file=sys.stderr)
        return 2

    manifest_path = Path(argv[idx + 1]).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_dir = Path(manifest["base_dir"])
    target_cloth = str(manifest["target_cloth"])
    preset = str(manifest.get("preset", "RELEASE_FULL"))
    frame_stride = max(1, int(manifest.get("frame_stride", 2)))
    out_json = Path(manifest["out_json"])
    candidates = manifest.get("candidates", [])

    t0 = time.perf_counter()
    import gpu
    gpu.init()
    import gpu_visibility_scan as gvs

    state, target_mi, target_rec = _load_base_state(base_dir, target_cloth)
    nF = int(state["totalFrames"])
    target_nv = int(target_rec["numVerts"])
    target_vfile = str(target_rec["vertsFile"])
    valid_mesh_ids = {int(m["meshIndex"]) for m in state["meshes"]}
    load_ms = (time.perf_counter() - t0) * 1000.0

    sampled_frames_count = max(1, (nF + frame_stride - 1) // frame_stride)
    results_by_id: Dict[str, Any] = {}
    t_scan0 = time.perf_counter()
    for cand in candidates:
        cid = str(cand["id"])
        cdir = Path(cand["dir"])
        vpath = cdir / target_vfile
        if not vpath.is_file():
            results_by_id[cid] = {"ok": False, "error": f"missing {vpath.name}"}
            continue
        v_raw = np.fromfile(str(vpath), dtype="<f4").reshape(nF, target_nv, 3)
        target_rec["verts_bl"] = _flver_to_blender_coords(v_raw)

        state["hits"] = _load_qah2_hits(cdir / "qa_hits_v2.bin", valid_mesh_ids, frame_stride=frame_stride)
        scan = gvs.run_14cam_visibility_scan(
            state,
            preset=preset,
            include_body=True,
            include_cloth=True,
            focus_cloth=target_cloth,
        )
        f_scores = scan["frame_scores"]
        f_body_scores = scan.get("frame_body_scores", f_scores)
        f_cloth_raw_scores = scan.get("frame_cloth_raw_scores", np.zeros_like(f_scores))
        f_body_px = scan["frame_body_px"]
        f_cloth_px = scan["frame_cloth_px"]
        # Normalize mean over actually sampled frames so stride=1 and stride=2 share the exact same scale
        sampled_scores = f_scores[::frame_stride]
        sampled_b_sc = f_body_scores[::frame_stride]
        sampled_c_raw_sc = f_cloth_raw_scores[::frame_stride]
        sampled_bpx = f_body_px[::frame_stride]
        sampled_cpx = f_cloth_px[::frame_stride]
        # Compute idle vs motion visibility split + per-clip GPU visibility breakdown (v3.6) [Antigravity]
        idle_mask = np.zeros(nF, dtype=bool)
        per_clip_gpu: Dict[str, Dict[str, Any]] = {}
        for cl in state.get("clips", []):
            cname = str(cl.get("name", ""))
            s_f = max(0, int(cl.get("startFrame", 0)))
            nf_c = int(cl.get("frames", cl.get("numFrames", 0)))
            e_f = min(nF, s_f + nf_c)
            if cname == "a000_000000" or bool(cl.get("is_idle", False)):
                idle_mask[s_f:e_f] = True
            if e_f > s_f:
                c_sl = f_scores[s_f:e_f:frame_stride]
                c_bsl = f_body_scores[s_f:e_f:frame_stride]
                c_csl = f_cloth_raw_scores[s_f:e_f:frame_stride]
                if len(c_sl) > 0:
                    per_clip_gpu[cname] = {
                        "mean_vis_score": round(float(c_sl.mean()), 3),
                        "peak_vis_score": round(float(c_sl.max()), 2),
                        "mean_body_score": round(float(c_bsl.mean()), 3),
                        "peak_body_score": round(float(c_bsl.max()), 2),
                        "mean_cloth_raw_score": round(float(c_csl.mean()), 3),
                        "peak_cloth_raw_score": round(float(c_csl.max()), 2),
                        "frames": nf_c,
                    }
        s_idle_mask = idle_mask[::frame_stride]
        idle_vis_mean = round(float(sampled_scores[s_idle_mask].mean()), 3) if np.any(s_idle_mask) else 0.0
        motion_vis_mean = round(float(sampled_scores[~s_idle_mask].mean()), 3) if np.any(~s_idle_mask) else round(float(sampled_scores.mean()) if len(sampled_scores) > 0 else 0.0, 3)

        # v3.8 Tail-risk (CVaR_95) & sustained >=67ms streak event stats (per-clip + overall) [Antigravity]
        idle_b_floor = float(sampled_b_sc[s_idle_mask].mean()) if np.any(s_idle_mask) else 0.0
        idle_c_floor = float(sampled_c_raw_sc[s_idle_mask].mean()) if np.any(s_idle_mask) else 0.0
        for cl in state.get("clips", []):
            cname = str(cl.get("name", ""))
            if cname not in per_clip_gpu:
                continue
            s_f = max(0, int(cl.get("startFrame", 0)))
            nf_c = int(cl.get("frames", cl.get("numFrames", 0)))
            e_f = min(nF, s_f + nf_c)
            c_sl = f_scores[s_f:e_f:frame_stride]
            c_bsl = f_body_scores[s_f:e_f:frame_stride]
            c_csl = f_cloth_raw_scores[s_f:e_f:frame_stride]
            st_all, st_r, _ = _compute_streak_event_stats(c_sl, frame_stride, idle_vis_mean)
            st_b, st_br, _ = _compute_streak_event_stats(c_bsl, frame_stride, idle_b_floor)
            st_c, _, _ = _compute_streak_event_stats(c_csl, frame_stride, idle_c_floor)
            per_clip_gpu[cname]["cvar05_vis_score"] = round(_compute_cvar05(c_sl), 3)
            per_clip_gpu[cname]["cvar05_body_score"] = round(_compute_cvar05(c_bsl), 3)
            per_clip_gpu[cname]["cvar05_cloth_raw_score"] = round(_compute_cvar05(c_csl), 3)
            per_clip_gpu[cname]["streak_event_score"] = round(st_all, 3)
            per_clip_gpu[cname]["streak_body_event_score"] = round(st_b, 3)
            per_clip_gpu[cname]["streak_cloth_raw_event_score"] = round(st_c, 3)
            per_clip_gpu[cname]["streak_ge4_ratio"] = round(st_br, 4)

        streak_all_sc, streak_all_ratio, streak_ev_cnt = _compute_streak_event_stats(sampled_scores, frame_stride, idle_vis_mean)
        streak_b_sc, streak_b_ratio, _ = _compute_streak_event_stats(sampled_b_sc, frame_stride, idle_b_floor)
        streak_c_sc, _, _ = _compute_streak_event_stats(sampled_c_raw_sc, frame_stride, idle_c_floor)

        results_by_id[cid] = {
            "ok": True,
            "preset": preset,
            "frame_stride": frame_stride,
            "total_frames": int(scan["total_frames"]),
            "sampled_frames": int(sampled_frames_count),
            "frames_rendered": int(scan["frames_rendered"]),
            "elapsed_ms": float(scan["elapsed_ms"]),
            "visible_frames": int(scan["visible_frames"]) * frame_stride,
            "body_visible_frames": int(scan["body_visible_frames"]) * frame_stride,
            "cloth_visible_frames": int(scan["cloth_visible_frames"]) * frame_stride,
            "mean_vis_score": round(float(sampled_scores.mean()) if len(sampled_scores) > 0 else 0.0, 3),
            "mean_body_score": round(float(sampled_b_sc.mean()) if len(sampled_b_sc) > 0 else 0.0, 3),
            "mean_cloth_raw_score": round(float(sampled_c_raw_sc.mean()) if len(sampled_c_raw_sc) > 0 else 0.0, 3),
            "idle_vis_score": idle_vis_mean,
            "motion_mean_vis_score": motion_vis_mean,
            "p95_vis_score": round(float(np.percentile(sampled_scores, 95)) if len(sampled_scores) > 0 else 0.0, 2),
            "cvar05_vis_score": round(_compute_cvar05(sampled_scores), 3),
            "cvar05_body_score": round(_compute_cvar05(sampled_b_sc), 3),
            "cvar05_cloth_raw_score": round(_compute_cvar05(sampled_c_raw_sc), 3),
            "streak_event_score": round(streak_all_sc, 3),
            "streak_body_event_score": round(streak_b_sc, 3),
            "streak_cloth_raw_event_score": round(streak_c_sc, 3),
            "streak_ge4_ratio": round(streak_b_ratio, 4),
            "streak_event_count": int(streak_ev_cnt),
            "peak_vis_score": round(float(scan["peak_score"]), 2),
            "peak_body_score": round(float(sampled_b_sc.max()) if len(sampled_b_sc) > 0 else 0.0, 2),
            "peak_cloth_raw_score": round(float(sampled_c_raw_sc.max()) if len(sampled_c_raw_sc) > 0 else 0.0, 2),
            "peak_frame": int(scan["peak_frame"]),
            "mean_body_px": round(float(sampled_bpx.mean()) if len(sampled_bpx) > 0 else 0.0, 2),
            "mean_cloth_px": round(float(sampled_cpx.mean()) if len(sampled_cpx) > 0 else 0.0, 2),
            "per_clip": per_clip_gpu,
            "top5_events": scan.get("top5_events", []),
            "total_events": int(scan.get("total_events", 0)),
        }

    scan_ms = (time.perf_counter() - t_scan0) * 1000.0
    renderer = str(gpu.platform.renderer_get())
    out_payload = {
        "ok": True,
        "renderer": renderer,
        "target_cloth": target_cloth,
        "target_mesh_index": target_mi,
        "preset": preset,
        "frame_stride": frame_stride,
        "load_ms": round(load_ms, 1),
        "scan_total_ms": round(scan_ms, 1),
        "count": len(results_by_id),
        "results": results_by_id,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"GPU_WORKER_DONE: count={len(results_by_id)} stride={frame_stride} loadMs={load_ms:.0f} scanMs={scan_ms:.0f} renderer={renderer}")
    sys.stdout.flush()
    sys.stderr.flush()

    # Cleanly bypass Blender 5.2 headless gpu.init() teardown AV in MSVCP140.dll after JSON is safely flushed
    try:
        gvs._SCAN_SHADERS.clear()
    except Exception:
        pass
    os._exit(0)


if __name__ == "__main__":
    main()
# [Antigravity]
