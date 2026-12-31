"""RTX GPU 14-Camera Dual-Ring Clipping Visibility Scanner (v3.2.0).

Uses Blender's native `gpu` module with a 2048x2048 offscreen tile atlas (16x16 tiles of 128x128)
to rasterize all 14 pelvic-anchored cameras in batches, minimizing PCIe readback overhead.

Encoding in RGBA8 (blend=NONE):
- Pass 1 (Occluder depth pre-pass): all scene meshes at bias=0.0 write depth only (color=(0,0,0,0)).
- Pass 2 (Dual-sided hit triangles): Track B (cloth-vs-cloth, bias=0.5mm) then Track A (cloth-vs-body, bias=0.7mm),
  writing R = pair_id (1..254), G = 255 (Track A) or 128 (Track B), B = 255, A = 255.
  Because both cloth face A and poking body/cloth face B are drawn with camera-facing bias,
  poking limbs never reverse-occlude their own red triangles, while hidden under-skirt dead angles
  fail the depth test against outer cloth layers and score exactly 0.
"""
from __future__ import annotations

import math
import time
import numpy as np
import gpu
from gpu.types import GPUVertFormat, GPUVertBuf, GPUIndexBuf, GPUBatch, GPUOffScreen
from mathutils import Matrix, Vector

TILE_SIZE = 128
ATLAS_GRID = 16
ATLAS_SIZE = TILE_SIZE * ATLAS_GRID  # 2048 x 2048
TILES_PER_FLUSH = ATLAS_GRID * ATLAS_GRID  # 256

SCAN_PRESETS = [
    (
        "RELEASE_FULL",
        "发布级全检（正面特写+实战）",
        "兼顾玩家游戏后背视角与发布展示/截图时的正面近景特写（正面/斜前特写权重最高 1.00，推荐发包前使用）",
    ),
    (
        "COMBAT_BACK",
        "纯实战后背优先",
        "重点盯住平时跑图打架最常看到的后背和斜后视角，降低正脸特写权重",
    ),
]

# 14-camera dual-ring definitions (Blender coordinates: -Y = character front, +Y = behind back, +Z = up)
# Each entry: (id, cn_label, ring_label, yaw_deg, pitch_deg, dist_m, fov_deg, w_release, w_combat)
CAMERAS_14 = [
    # Inner Close-Up Ring (4 cameras, 1.7m, double pixel density)
    ("front_cu",     "正面特写", "特写",  180.0,   6.0, 1.70, 48.0, 1.00, 0.50),
    ("front_l35_cu", "左前特写", "特写",  145.0,   6.0, 1.70, 48.0, 1.00, 0.50),
    ("front_r35_cu", "右前特写", "特写", -145.0,   6.0, 1.70, 48.0, 1.00, 0.50),
    ("back_cu",      "背面特写", "特写",    0.0,   8.0, 1.70, 48.0, 1.00, 1.00),
    # Outer 360 Combat Ring (8 cameras, 3.0m, aligned with gameplay distance)
    ("back_mid",     "正后实战", "实战",    0.0,  12.0, 3.00, 48.0, 0.95, 1.00),
    ("back_l45",     "左后实战", "实战",   45.0,  12.0, 3.00, 48.0, 0.95, 0.95),
    ("back_r45",     "右后实战", "实战",  -45.0,  12.0, 3.00, 48.0, 0.95, 0.95),
    ("front_mid",    "正前实战", "实战",  180.0,  10.0, 3.00, 48.0, 0.95, 0.45),
    ("front_l45",    "左前实战", "实战",  135.0,  12.0, 3.00, 48.0, 0.95, 0.55),
    ("front_r45",    "右前实战", "实战", -135.0,  12.0, 3.00, 48.0, 0.95, 0.55),
    ("side_l",       "左侧视角", "实战",   90.0,  12.0, 3.00, 48.0, 0.75, 0.70),
    ("side_r",       "右侧视角", "实战",  -90.0,  12.0, 3.00, 48.0, 0.75, 0.70),
    # High / Low Supplement (2 cameras, 2.8m)
    ("high_back",    "后上俯视", "补角",    0.0,  30.0, 2.80, 48.0, 0.40, 0.50),
    ("low_front",    "前下微仰", "补角",  180.0, -15.0, 2.80, 48.0, 0.40, 0.25),
]

TRACK_WEIGHT = {0: 1.0, 1: 0.35}

_SCAN_SHADERS: dict[str, object] = {}


def _get_scan_shaders():
    if "occ" in _SCAN_SHADERS and "hit" in _SCAN_SHADERS:
        return _SCAN_SHADERS["occ"], _SCAN_SHADERS["hit"]

    # Shader 1: Depth-only occluder pass
    si_occ = gpu.types.GPUShaderCreateInfo()
    si_occ.push_constant("MAT4", "viewProjMat")
    si_occ.vertex_in(0, "VEC3", "pos")
    si_occ.fragment_out(0, "VEC4", "fragColor")
    si_occ.vertex_source(
        """
        void main() {
            gl_Position = viewProjMat * vec4(pos, 1.0);
        }
        """
    )
    si_occ.fragment_source(
        """
        void main() {
            fragColor = vec4(0.0, 0.0, 0.0, 0.0);
        }
        """
    )

    # Shader 2: Flat per-vertex ID-encoded hit pass with camera-facing depth bias
    iface = gpu.types.GPUStageInterfaceInfo("qa_vis_hit_iface")
    iface.flat("VEC4", "vCol")

    si_hit = gpu.types.GPUShaderCreateInfo()
    si_hit.push_constant("MAT4", "viewProjMat")
    si_hit.push_constant("VEC4", "camPosBias")
    si_hit.vertex_in(0, "VEC3", "pos")
    si_hit.vertex_in(1, "VEC4", "col")
    si_hit.vertex_out(iface)
    si_hit.fragment_out(0, "VEC4", "fragColor")
    si_hit.vertex_source(
        """
        void main() {
            vec3 toCam = camPosBias.xyz - pos;
            float len = length(toCam);
            vec3 p = pos + (len > 1e-5 ? toCam * (camPosBias.w / len) : vec3(0.0));
            gl_Position = viewProjMat * vec4(p, 1.0);
            vCol = col;
        }
        """
    )
    si_hit.fragment_source(
        """
        void main() {
            fragColor = vCol;
        }
        """
    )

    sh_occ = gpu.shader.create_from_info(si_occ)
    sh_hit = gpu.shader.create_from_info(si_hit)
    _SCAN_SHADERS["occ"] = sh_occ
    _SCAN_SHADERS["hit"] = sh_hit
    return sh_occ, sh_hit


def _make_perspective_mat(fov_deg: float, aspect: float = 1.0, near: float = 0.05, far: float = 30.0) -> Matrix:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    m = Matrix(((0.0,) * 4,) * 4)
    m[0][0] = f / aspect
    m[1][1] = f
    m[2][2] = (far + near) / (near - far)
    m[2][3] = (2.0 * far * near) / (near - far)
    m[3][2] = -1.0
    m[3][3] = 0.0
    return m


def _make_look_at_view_mat(eye: Vector, target: Vector) -> Matrix:
    fwd = target - eye
    if fwd.length_squared < 1e-10:
        fwd = Vector((0.0, -1.0, 0.0))
    else:
        fwd.normalize()
    up = Vector((0.0, 0.0, 1.0))
    right = fwd.cross(up)
    if right.length_squared < 1e-8:
        right = Vector((1.0, 0.0, 0.0))
    else:
        right.normalize()
    true_up = right.cross(fwd).normalized()
    # Camera world matrix columns: [right, true_up, -fwd, eye]
    cam_w = Matrix((
        (right.x, true_up.x, -fwd.x, eye.x),
        (right.y, true_up.y, -fwd.y, eye.y),
        (right.z, true_up.z, -fwd.z, eye.z),
        (0.0,     0.0,        0.0,   1.0),
    ))
    return cam_w.inverted()


def compute_camera_pose(anchor: Vector, yaw_deg: float, pitch_deg: float, dist_m: float) -> tuple[Vector, Vector]:
    """Return (eye_pos, target_pos) in Blender world coordinates (yaw=0 behind back +Y, yaw=180 front -Y)."""
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    offset = Vector((
        math.sin(yaw) * math.cos(pitch),
        math.cos(yaw) * math.cos(pitch),
        math.sin(pitch),
    )) * dist_m
    eye = anchor + offset
    return eye, anchor.copy()


def _get_frame_anchor_and_scale(state: dict, fr: int, all_verts_fr: np.ndarray) -> tuple[Vector, float]:
    pel = state.get("pelvis_bl")
    if pel is not None and 0 <= fr < len(pel):
        anchor = Vector((float(pel[fr, 0]), float(pel[fr, 1]), float(pel[fr, 2])))
    elif len(all_verts_fr) > 0:
        mn = all_verts_fr.min(axis=0)
        mx = all_verts_fr.max(axis=0)
        c = 0.5 * (mn + mx)
        anchor = Vector((float(c[0]), float(c[1]), float(c[2])))
    else:
        anchor = Vector((0.0, 0.0, 0.90))

    # Adaptive distance scale if character bounding box is unusually wide/spread
    scale = 1.0
    if len(all_verts_fr) > 0:
        mn = all_verts_fr.min(axis=0)
        mx = all_verts_fr.max(axis=0)
        half_ext = 0.5 * float(np.linalg.norm(mx - mn))
        if half_ext > 1.15:
            scale = min(1.8, half_ext / 1.15)
    return anchor, scale


def run_14cam_visibility_scan(
    state: dict,
    preset: str = "RELEASE_FULL",
    include_body: bool = True,
    include_cloth: bool = True,
    focus_cloth: str = "",
) -> dict:
    """Run full-animation 14-camera GPU atlas occlusion scan and return per-frame stats + Top 5 events."""
    t_start = time.perf_counter()
    nF = int(state.get("totalFrames", 0))
    meshes = state.get("meshes", [])
    hits = state.get("hits", [])

    cam_weights = np.array(
        [c[7] if preset == "RELEASE_FULL" else c[8] for c in CAMERAS_14],
        dtype=np.float32,
    )
    n_cams = len(CAMERAS_14)

    empty_res = {
        "preset": preset,
        "focus_cloth": focus_cloth,
        "include_body": include_body,
        "include_cloth": include_cloth,
        "total_frames": nF,
        "frames_rendered": 0,
        "elapsed_ms": 0.0,
        "visible_frames": 0,
        "body_visible_frames": 0,
        "cloth_visible_frames": 0,
        "peak_score": 0.0,
        "peak_frame": 0,
        "frame_scores": np.zeros(nF, dtype=np.float32),
        "frame_body_scores": np.zeros(nF, dtype=np.float32),
        "frame_cloth_raw_scores": np.zeros(nF, dtype=np.float32),
        "frame_body_px": np.zeros(nF, dtype=np.int32),
        "frame_cloth_px": np.zeros(nF, dtype=np.int32),
        "frame_worst_cam": np.full(nF, -1, dtype=np.int16),
        "frame_worst_pair": [""] * nF,
        "top5_events": [],
        "stale": False,
        "rev_id": int(state.get("active_rev_id", 0)),
    }
    if nF <= 0 or not meshes or not hits or (not include_body and not include_cloth):
        empty_res["elapsed_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
        return empty_res

    # Filter active pairs & assign compact 1-based pair_id (1..254)
    active_pairs = []
    for h in hits:
        trk = int(h.get("track", 0))
        if trk == 0 and not include_body:
            continue
        if trk == 1 and not include_cloth:
            continue
        if focus_cloth and focus_cloth not in h.get("cloth_names", set()):
            continue
        if not h.get("frames"):
            continue
        active_pairs.append(h)

    if not active_pairs:
        empty_res["elapsed_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
        return empty_res

    # Sort so Track B (cloth_vs_cloth) gets lower IDs and draws first, Track A (cloth_vs_body) draws on top!
    active_pairs.sort(key=lambda x: (0 if int(x.get("track", 0)) == 1 else 1, x["name"]))
    if len(active_pairs) > 254:
        active_pairs = active_pairs[:254]
    n_pairs = len(active_pairs)
    pair_tracks = np.array([int(p.get("track", 0)) for p in active_pairs], dtype=np.int8)
    pair_names = [str(p["name"]) for p in active_pairs]
    pair_track_weights = np.array([TRACK_WEIGHT[int(t)] for t in pair_tracks], dtype=np.float32)

    # Identify frames that have at least one active hit
    frames_with_hits: dict[int, list[int]] = {}
    for pid0, p in enumerate(active_pairs):
        for fr_k in p["frames"].keys():
            fr_i = int(fr_k)
            if 0 <= fr_i < nF:
                frames_with_hits.setdefault(fr_i, []).append(pid0)

    active_frame_list = sorted(frames_with_hits.keys())
    if not active_frame_list:
        empty_res["elapsed_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
        return empty_res

    # Pre-build static occluder index buffer (one GPUIndexBuf reused across ALL frames)
    mesh_by_idx = {int(m["meshIndex"]): m for m in meshes}
    tris_chunks = []
    total_v = 0
    for m in meshes:
        tris_chunks.append(m["tris"].astype(np.uint32, copy=False) + total_v)
        total_v += int(m["numVerts"])
    all_tris_u32 = np.ascontiguousarray(np.vstack(tris_chunks), dtype=np.uint32)
    occ_ibo = GPUIndexBuf(type="TRIS", seq=all_tris_u32)

    fmt_occ = GPUVertFormat()
    fmt_occ.attr_add(id="pos", comp_type="F32", len=3, fetch_mode="FLOAT")

    fmt_hit = GPUVertFormat()
    fmt_hit.attr_add(id="pos", comp_type="F32", len=3, fetch_mode="FLOAT")
    fmt_hit.attr_add(id="col", comp_type="F32", len=4, fetch_mode="FLOAT")

    sh_occ, sh_hit = _get_scan_shaders()
    proj_mats = [_make_perspective_mat(c[6], aspect=1.0, near=0.05, far=30.0) for c in CAMERAS_14]

    # Per-frame, per-pair, per-camera visible pixel counts (compact uint16: max 16384 fits easily!)
    # Only allocate for active frames -> tiny memory footprint
    frame_to_slot = {fr: i for i, fr in enumerate(active_frame_list)}
    n_act = len(active_frame_list)
    vis_px = np.zeros((n_act, n_cams, n_pairs), dtype=np.uint16)

    verts_buf = np.empty((total_v, 3), dtype=np.float32)

    def _build_frame_hit_batches(fr: int, pid_list: list[int]):
        """Return (batch_track_b, batch_track_a) with flat RGBA pair_id/track encoding."""
        pos_b_chunks = []
        col_b_chunks = []
        pos_a_chunks = []
        col_a_chunks = []

        for pid0 in pid_list:
            p = active_pairs[pid0]
            fh = p["frames"].get(fr)
            if not fh:
                continue
            _, tris_a, pairs_b = fh
            trk = int(p.get("track", 0))
            pair_id = pid0 + 1  # 1..254
            r_val = float(pair_id) / 255.0
            g_val = 1.0 if trk == 0 else (128.0 / 255.0)
            col_vec = np.array([r_val, g_val, 1.0, 1.0], dtype=np.float32)

            p_chunks = pos_a_chunks if trk == 0 else pos_b_chunks
            c_chunks = col_a_chunks if trk == 0 else col_b_chunks

            # Side A triangles (cloth)
            if len(tris_a) > 0:
                rec_a = mesh_by_idx.get(int(p["mesh_idx_a"]))
                if rec_a is not None:
                    v_a = rec_a["verts_bl"][fr]
                    t_a = rec_a["tris"]
                    va_idx = tris_a[(tris_a >= 0) & (tris_a < len(t_a))]
                    if len(va_idx) > 0:
                        pts = v_a[t_a[va_idx]].reshape(-1, 3).astype(np.float32, copy=False)
                        p_chunks.append(pts)
                        c_chunks.append(np.broadcast_to(col_vec, (len(pts), 4)))

            # Side B triangles (poking body or other cloth) grouped by mesh index
            if len(pairs_b) > 0:
                m_ids = pairs_b[:, 0]
                t_ids = pairs_b[:, 1]
                uniq_m = np.unique(m_ids)
                for mi_val in uniq_m:
                    rec_b = mesh_by_idx.get(int(mi_val))
                    if rec_b is None:
                        continue
                    sel_t = t_ids[m_ids == mi_val]
                    t_b = rec_b["tris"]
                    sel_t = sel_t[(sel_t >= 0) & (sel_t < len(t_b))]
                    if len(sel_t) == 0:
                        continue
                    v_b = rec_b["verts_bl"][fr]
                    pts = v_b[t_b[sel_t]].reshape(-1, 3).astype(np.float32, copy=False)
                    p_chunks.append(pts)
                    c_chunks.append(np.broadcast_to(col_vec, (len(pts), 4)))

        def _make_batch(p_list, c_list):
            if not p_list:
                return None
            pos_arr = np.ascontiguousarray(np.vstack(p_list), dtype=np.float32)
            col_arr = np.ascontiguousarray(np.vstack(c_list), dtype=np.float32)
            vbo = GPUVertBuf(fmt_hit, len(pos_arr))
            vbo.attr_fill(id="pos", data=pos_arr)
            vbo.attr_fill(id="col", data=col_arr)
            return GPUBatch(type="TRIS", buf=vbo)

        return _make_batch(pos_b_chunks, col_b_chunks), _make_batch(pos_a_chunks, col_a_chunks)

    def _flush_atlas(fb, pending_tiles: list[tuple[int, int, int]]):
        if not pending_tiles:
            return
        buf = fb.read_color(0, 0, ATLAS_SIZE, ATLAS_SIZE, 4, 0, "UBYTE")
        arr = np.asarray(buf, dtype=np.uint8)
        # Reshape [2048, 2048, 4] -> [16, 128, 16, 128, 4] so [row, :, col, :, 0] is tile (row*16 + col) R-channel
        grid_r = arr[:, :, 0].reshape(ATLAS_GRID, TILE_SIZE, ATLAS_GRID, TILE_SIZE)
        for tile_idx, f_slot, cam_i in pending_tiles:
            row = tile_idx // ATLAS_GRID
            col = tile_idx % ATLAS_GRID
            tile_r = grid_r[row, :, col, :]
            if not np.any(tile_r):
                continue
            nz = tile_r[tile_r > 0]
            counts = np.bincount(nz, minlength=n_pairs + 1)
            vis_px[f_slot, cam_i, :] = counts[1:n_pairs + 1]

    prev_vp = gpu.state.viewport_get()
    prev_sc = gpu.state.scissor_get()
    prev_depth = gpu.state.depth_test_get()
    prev_mask = gpu.state.depth_mask_get()
    prev_blend = gpu.state.blend_get()
    off = GPUOffScreen(ATLAS_SIZE, ATLAS_SIZE, format="RGBA8")
    try:
        with off.bind():
            fb = gpu.state.active_framebuffer_get()
            gpu.state.face_culling_set("NONE")
            gpu.state.blend_set("NONE")
            gpu.state.depth_test_set("LESS_EQUAL")
            gpu.state.depth_mask_set(True)

            pending_tiles: list[tuple[int, int, int]] = []
            fb.clear(color=(0.0, 0.0, 0.0, 0.0), depth=1.0)

            for fr in active_frame_list:
                f_slot = frame_to_slot[fr]
                # 1. Pack all mesh vertices for frame fr -> single occluder GPUBatch
                cur = 0
                for m in meshes:
                    nv = int(m["numVerts"])
                    verts_buf[cur:cur + nv] = m["verts_bl"][fr]
                    cur += nv
                occ_vbo = GPUVertBuf(fmt_occ, total_v)
                occ_vbo.attr_fill(id="pos", data=verts_buf)
                occ_batch = GPUBatch(type="TRIS", buf=occ_vbo, elem=occ_ibo)

                # 2. Build hit batches (Track B then Track A)
                batch_b, batch_a = _build_frame_hit_batches(fr, frames_with_hits[fr])
                if batch_b is None and batch_a is None:
                    continue

                # 3. Pelvis anchor & adaptive scale
                anchor, d_scale = _get_frame_anchor_and_scale(state, fr, verts_buf)

                # 4. Render all 14 cameras into atlas tiles
                for cam_i, cam_def in enumerate(CAMERAS_14):
                    if len(pending_tiles) >= TILES_PER_FLUSH:
                        _flush_atlas(fb, pending_tiles)
                        pending_tiles.clear()
                        fb.clear(color=(0.0, 0.0, 0.0, 0.0), depth=1.0)

                    tile_idx = len(pending_tiles)
                    tx = (tile_idx % ATLAS_GRID) * TILE_SIZE
                    ty = (tile_idx // ATLAS_GRID) * TILE_SIZE
                    fb.viewport_set(tx, ty, TILE_SIZE, TILE_SIZE)

                    eye, tgt = compute_camera_pose(anchor, cam_def[3], cam_def[4], cam_def[5] * d_scale)
                    vp = proj_mats[cam_i] @ _make_look_at_view_mat(eye, tgt)

                    # Pass 1: Occluder depth pre-pass (write depth only, keep color clean black)
                    gpu.state.color_mask_set(False, False, False, False)
                    sh_occ.bind()
                    sh_occ.uniform_float("viewProjMat", vp)
                    occ_batch.draw(sh_occ)

                    # Pass 2: Dual-sided hit triangles with camera-facing bias
                    gpu.state.color_mask_set(True, True, True, True)
                    sh_hit.bind()
                    sh_hit.uniform_float("viewProjMat", vp)
                    if batch_b is not None:
                        sh_hit.uniform_float("camPosBias", (eye.x, eye.y, eye.z, 0.0005))
                        batch_b.draw(sh_hit)
                    if batch_a is not None:
                        sh_hit.uniform_float("camPosBias", (eye.x, eye.y, eye.z, 0.0007))
                        batch_a.draw(sh_hit)

                    pending_tiles.append((tile_idx, f_slot, cam_i))

            if pending_tiles:
                _flush_atlas(fb, pending_tiles)
                pending_tiles.clear()
    finally:
        try:
            gpu.shader.unbind()
        except Exception:
            pass
        gpu.state.color_mask_set(True, True, True, True)
        gpu.state.depth_test_set(prev_depth)
        gpu.state.depth_mask_set(prev_mask)
        gpu.state.blend_set(prev_blend)
        gpu.state.face_culling_set("NONE")
        gpu.state.scissor_test_set(False)
        try:
            gpu.state.viewport_set(*prev_vp)
            gpu.state.scissor_set(*prev_sc)
            cur_fb = gpu.state.active_framebuffer_get()
            if cur_fb is not None:
                cur_fb.viewport_set(*prev_vp)
        except Exception:
            pass
        try:
            off.free()
        except Exception:
            pass

    # Aggregate per-frame & per-pair visibility metrics
    frame_scores = np.zeros(nF, dtype=np.float32)
    frame_body_scores = np.zeros(nF, dtype=np.float32)
    frame_cloth_raw_scores = np.zeros(nF, dtype=np.float32)
    frame_body_px = np.zeros(nF, dtype=np.int32)
    frame_cloth_px = np.zeros(nF, dtype=np.int32)
    frame_worst_cam = np.full(nF, -1, dtype=np.int16)
    frame_worst_pair = [""] * nF

    # Map each frame to clip index so contiguous events never cross clip boundaries
    clips = state.get("clips", [])
    frame_clip_idx = np.full(nF, -1, dtype=np.int32)
    clip_names = []
    for ci, c in enumerate(clips):
        clip_names.append(str(c.get("name", f"clip_{ci}")))
        s0 = max(0, int(c.get("startFrame", 0)))
        e0 = min(nF - 1, int(c.get("endFrame", nF - 1)))
        if s0 <= e0:
            frame_clip_idx[s0:e0 + 1] = ci

    body_mask = (pair_tracks == 0)
    cloth_mask = (pair_tracks == 1)

    # Weighted pixel tensor: [n_act, n_cams, n_pairs]
    raw_cam_px = vis_px.astype(np.float32) * cam_weights[None, :, None]
    w_px = raw_cam_px * pair_track_weights[None, None, :]

    # Per-frame global readout (O(1) lookup during 60fps playback) + Track A/B split (v3.6) [Antigravity]
    cam_tot_w = w_px.sum(axis=2)  # [n_act, n_cams]
    cam_body_w = raw_cam_px[:, :, body_mask].sum(axis=2) if np.any(body_mask) else None
    cam_cloth_raw_w = raw_cam_px[:, :, cloth_mask].sum(axis=2) if np.any(cloth_mask) else None
    pair_tot_w = w_px.sum(axis=1) # [n_act, n_pairs]
    for f_slot, fr in enumerate(active_frame_list):
        if cam_body_w is not None:
            cb_row = cam_body_w[f_slot]
            cb_max = float(cb_row.max())
            if cb_max > 0.0:
                frame_body_scores[fr] = round(cb_max + 0.15 * float(cb_row.sum()), 1)
        if cam_cloth_raw_w is not None:
            cc_row = cam_cloth_raw_w[f_slot]
            cc_max = float(cc_row.max())
            if cc_max > 0.0:
                frame_cloth_raw_scores[fr] = round(cc_max + 0.15 * float(cc_row.sum()), 1)
        c_row = cam_tot_w[f_slot]
        best_c = int(np.argmax(c_row))
        best_c_val = float(c_row[best_c])
        if best_c_val <= 0.0:
            continue
        tot_w = float(c_row.sum())
        frame_scores[fr] = round(best_c_val + 0.15 * tot_w, 1)
        frame_worst_cam[fr] = best_c
        # Report worst camera's raw pixel breakdown for clarity
        px_row = vis_px[f_slot, best_c]
        if np.any(body_mask):
            frame_body_px[fr] = int(px_row[body_mask].sum())
        if np.any(cloth_mask):
            frame_cloth_px[fr] = int(px_row[cloth_mask].sum())
        p_row = pair_tot_w[f_slot]
        best_p = int(np.argmax(p_row))
        if p_row[best_p] > 0.0:
            frame_worst_pair[fr] = pair_names[best_p]

    # Build contiguous per-pair events and rank Top 5
    # For each pair, compute its per-frame score = peak_cam_w + 0.15 * sum_cam_w
    events = []
    for pid0 in range(n_pairs):
        p_w = w_px[:, :, pid0]  # [n_act, n_cams]
        p_max_cam = np.argmax(p_w, axis=1)
        p_max_val = p_w[np.arange(n_act), p_max_cam]
        p_sum_val = p_w.sum(axis=1)
        p_scores_act = p_max_val + 0.15 * p_sum_val
        nz_slots = np.nonzero(p_scores_act >= 1.0)[0]
        if len(nz_slots) == 0:
            continue

        # Merge contiguous frame indices (bridge 1-frame gap, break across clip boundaries)
        run_slots = [int(nz_slots[0])]

        def _flush_run(r_slots: list[int]):
            frames_in_run = [active_frame_list[s] for s in r_slots]
            scores_in_run = [float(p_scores_act[s]) for s in r_slots]
            best_i = int(np.argmax(scores_in_run))
            best_slot = r_slots[best_i]
            peak_fr = frames_in_run[best_i]
            peak_sc = scores_in_run[best_i]
            w_cam_i = int(p_max_cam[best_slot])
            peak_px = int(vis_px[best_slot, w_cam_i, pid0])
            vis_cams = int(np.count_nonzero(vis_px[best_slot, :, pid0] > 0))
            dur_f = frames_in_run[-1] - frames_in_run[0] + 1
            # Slight persistence bonus (up to +15%) so multi-frame errors edge out 1-frame blips of equal size
            rank_score = peak_sc * (1.0 + 0.15 * min(dur_f, 30) / 30.0)
            c_idx = int(frame_clip_idx[peak_fr])
            c_name = clip_names[c_idx] if 0 <= c_idx < len(clip_names) else ""
            cam_def = CAMERAS_14[w_cam_i]
            events.append({
                "pair_name": pair_names[pid0],
                "track": int(pair_tracks[pid0]),
                "clip_name": c_name,
                "start_frame": frames_in_run[0],
                "end_frame": frames_in_run[-1],
                "duration_frames": dur_f,
                "peak_frame": peak_fr,
                "worst_cam_idx": w_cam_i,
                "worst_cam_id": cam_def[0],
                "worst_cam_label": cam_def[1],
                "worst_cam_ring": cam_def[2],
                "worst_cam_yaw": cam_def[3],
                "worst_cam_pitch": cam_def[4],
                "worst_cam_dist": cam_def[5],
                "peak_px": peak_px,
                "visible_cam_count": vis_cams,
                "peak_score": round(peak_sc, 1),
                "rank_score": round(rank_score, 1),
            })

        for k in range(1, len(nz_slots)):
            s_cur = int(nz_slots[k])
            s_prev = run_slots[-1]
            fr_cur = active_frame_list[s_cur]
            fr_prev = active_frame_list[s_prev]
            same_clip = (frame_clip_idx[fr_cur] == frame_clip_idx[fr_prev])
            if same_clip and (fr_cur - fr_prev) <= 2:
                run_slots.append(s_cur)
            else:
                _flush_run(run_slots)
                run_slots = [s_cur]
        _flush_run(run_slots)

    events.sort(key=lambda e: (-e["rank_score"], e["track"], -e["peak_px"]))
    top5 = events[:5]
    for idx_r, ev in enumerate(top5, 1):
        ev["rank"] = idx_r

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    vis_frames = int(np.count_nonzero(frame_scores > 0.0))
    body_vis_frames = int(np.count_nonzero(frame_body_px > 0))
    cloth_vis_frames = int(np.count_nonzero(frame_cloth_px > 0))
    peak_fr_global = int(np.argmax(frame_scores)) if nF > 0 else 0
    peak_sc_global = float(frame_scores[peak_fr_global]) if nF > 0 else 0.0

    return {
        "preset": preset,
        "focus_cloth": focus_cloth,
        "include_body": include_body,
        "include_cloth": include_cloth,
        "total_frames": nF,
        "frames_rendered": n_act,
        "elapsed_ms": round(elapsed_ms, 1),
        "visible_frames": vis_frames,
        "body_visible_frames": body_vis_frames,
        "cloth_visible_frames": cloth_vis_frames,
        "peak_score": round(peak_sc_global, 1),
        "peak_frame": peak_fr_global,
        "frame_scores": frame_scores,
        "frame_body_scores": frame_body_scores,
        "frame_cloth_raw_scores": frame_cloth_raw_scores,
        "frame_body_px": frame_body_px,
        "frame_cloth_px": frame_cloth_px,
        "frame_worst_cam": frame_worst_cam,
        "frame_worst_pair": frame_worst_pair,
        "top5_events": top5,
        "total_events": len(events),
        "stale": False,
        "rev_id": int(state.get("active_rev_id", 0)),
    }
# [Gemini-Web]
