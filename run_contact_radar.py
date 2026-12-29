"""Cloth QA Contact Radar: vectorized NumPy implementation of NRX triangle.py exact strict crossing test."""
import argparse, json
from pathlib import Path
import numpy as np


def _seg_tri_batch(p, q, v0, v1, v2):
    """Vectorized Moller-Trumbore strict interior crossing (same epsilon 1e-7 as NRX triangle.py)."""
    e1 = v1 - v0
    e2 = v2 - v0
    d = q - p
    pv = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, pv)
    valid = np.abs(det) >= 1e-13
    safe_det = np.where(valid, det, 1.0)
    s = p - v0
    u = np.einsum("ij,ij->i", s, pv) / safe_det
    valid &= (u > 1e-7) & (u < 1.0 - 1e-7)
    qv = np.cross(s, e1)
    v = np.einsum("ij,ij->i", d, qv) / safe_det
    valid &= (v > 1e-7) & (u + v < 1.0 - 1e-7)
    t = np.einsum("ij,ij->i", e2, qv) / safe_det
    return valid & (t > 1e-7) & (t < 1.0 - 1e-7)


def intersect_fast(A: np.ndarray, B: np.ndarray):
    """Exact strict triangle-triangle intersection between A[na,3,3] and B[nb,3,3] via vectorized AABB broad-phase."""
    na, nb = len(A), len(B)
    hit = np.zeros(na, dtype=bool)
    if na == 0 or nb == 0:
        return hit, 0

    a_min = A.min(axis=1)
    a_max = A.max(axis=1)
    b_min = B.min(axis=1)
    b_max = B.max(axis=1)

    # Global AABB filter first
    g_min = np.maximum(a_min.min(axis=0), b_min.min(axis=0))
    g_max = np.minimum(a_max.max(axis=0), b_max.max(axis=0))
    if np.any(g_min > g_max):
        return hit, 0

    a_cand = np.nonzero(np.all((a_max >= g_min) & (a_min <= g_max), axis=1))[0]
    b_cand = np.nonzero(np.all((b_max >= g_min) & (b_min <= g_max), axis=1))[0]
    if len(a_cand) == 0 or len(b_cand) == 0:
        return hit, 0

    # Pairwise AABB overlap in chunks of 256 A-triangles
    pairs_a = []
    pairs_b = []
    bm_min = b_min[b_cand]
    bm_max = b_max[b_cand]
    for s in range(0, len(a_cand), 256):
        chunk = a_cand[s:s + 256]
        am_min = a_min[chunk][:, None, :]
        am_max = a_max[chunk][:, None, :]
        ov = (
            (am_min[:, :, 0] <= bm_max[None, :, 0]) & (am_max[:, :, 0] >= bm_min[None, :, 0]) &
            (am_min[:, :, 1] <= bm_max[None, :, 1]) & (am_max[:, :, 1] >= bm_min[None, :, 1]) &
            (am_min[:, :, 2] <= bm_max[None, :, 2]) & (am_max[:, :, 2] >= bm_min[None, :, 2])
        )
        ia, ib = np.nonzero(ov)
        if len(ia):
            pairs_a.append(chunk[ia])
            pairs_b.append(b_cand[ib])

    if not pairs_a:
        return hit, 0

    ia = np.concatenate(pairs_a)
    ib = np.concatenate(pairs_b)
    ta = A[ia]
    tb = B[ib]

    cross = (
        _seg_tri_batch(ta[:, 0], ta[:, 1], tb[:, 0], tb[:, 1], tb[:, 2]) |
        _seg_tri_batch(ta[:, 1], ta[:, 2], tb[:, 0], tb[:, 1], tb[:, 2]) |
        _seg_tri_batch(ta[:, 2], ta[:, 0], tb[:, 0], tb[:, 1], tb[:, 2]) |
        _seg_tri_batch(tb[:, 0], tb[:, 1], ta[:, 0], ta[:, 1], ta[:, 2]) |
        _seg_tri_batch(tb[:, 1], tb[:, 2], ta[:, 0], ta[:, 1], ta[:, 2]) |
        _seg_tri_batch(tb[:, 2], tb[:, 0], ta[:, 0], ta[:, 1], ta[:, 2])
    )
    n_pairs = int(cross.sum())
    if n_pairs > 0:
        hit[ia[cross]] = True
    return hit, n_pairs


def load_mesh_frames(qa_dir: Path, meta_entry: dict, total_frames: int):
    nv = meta_entry["numVerts"]
    nt = meta_entry["numTris"]
    verts = np.fromfile(qa_dir / meta_entry["vertsFile"], dtype="<f4").reshape(total_frames, nv, 3)
    tris = np.fromfile(qa_dir / meta_entry["trisFile"], dtype="<i4").reshape(nt, 3)
    return verts, tris


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("qa_dir", type=Path)
    ap.add_argument("--pairs", type=str, default="")
    args = ap.parse_args()

    qa_dir = args.qa_dir.resolve()
    meta = json.loads((qa_dir / "qa_meta.json").read_text(encoding="utf-8"))
    nF = meta["totalFrames"]
    by_idx = {m["meshIndex"]: m for m in meta["meshes"]}
    by_cloth = {m["clothName"]: m["meshIndex"] for m in meta["meshes"] if m["isCloth"]}

    if args.pairs:
        pairs_cfg = json.loads(Path(args.pairs).read_text(encoding="utf-8"))
    else:
        leg_ids = [m["meshIndex"] for m in meta["meshes"] if not m["isCloth"] and ("skin" in m["material"] or "leg_op" in m["material"])]
        arm_ids = [m["meshIndex"] for m in meta["meshes"] if not m["isCloth"] and ("arm" in m["material"] or "body_op" in m["material"] or "body_cut" in m["material"])]
        pairs_cfg = []
        if "FK_Skirt" in by_cloth and leg_ids:
            pairs_cfg.append({"name": "Skirt_vs_LegsShoes", "a": [by_cloth["FK_Skirt"]], "b": leg_ids})
        if "FK_Skirt" in by_cloth and "FK_RearCape" in by_cloth:
            pairs_cfg.append({"name": "Skirt_vs_RearCape", "a": [by_cloth["FK_Skirt"]], "b": [by_cloth["FK_RearCape"]]})
        if "FK_ShoulderCape" in by_cloth and arm_ids:
            pairs_cfg.append({"name": "ShoulderCape_vs_ArmsBody", "a": [by_cloth["FK_ShoulderCape"]], "b": arm_ids})
        if "FK_MidSkirt" in by_cloth and leg_ids:
            pairs_cfg.append({"name": "MidSkirt_vs_Legs", "a": [by_cloth["FK_MidSkirt"]], "b": leg_ids})

    cache = {}
    def get_tris_frames(mesh_ids):
        parts = []
        for mi in mesh_ids:
            if mi not in cache:
                cache[mi] = load_mesh_frames(qa_dir, by_idx[mi], nF)
            v, t = cache[mi]
            parts.append(v[:, t, :])
        return np.concatenate(parts, axis=1)

    clips = meta["clips"]
    def clip_of(fr):
        for c in clips:
            if c["startFrame"] <= fr <= c["endFrame"]:
                return c["name"]
        return "unknown"

    report = {"totalFrames": nF, "clips": clips, "pairs": []}
    hit_vis = {}

    for p in pairs_cfg:
        pname = p["name"]
        A = get_tris_frames(p["a"])
        B = get_tris_frames(p["b"])
        rows = []
        vis_frames = {}
        for f in range(nF):
            aa = A[f].astype(np.float64, copy=False)
            bb = B[f].astype(np.float64, copy=False)
            hit, n_pairs = intersect_fast(aa, bb)
            n_faces = int(hit.sum())
            if n_faces > 0:
                area = float((np.linalg.norm(np.cross(aa[hit, 1] - aa[hit, 0], aa[hit, 2] - aa[hit, 0]), axis=1) * 0.5).sum())
                cen = aa[hit].mean(axis=(0, 1)).tolist()
                vis_frames[str(f)] = np.nonzero(hit)[0].tolist()
            else:
                area = 0.0
                cen = None
            rows.append({
                "frame": f, "clip": clip_of(f),
                "hitFacesA": n_faces, "crossingPairs": int(n_pairs),
                "areaCm2": round(area * 10000.0, 2),
                "centroid": [round(x, 3) for x in cen] if cen else None,
            })

        per_clip = []
        for c in clips:
            sub = [r for r in rows if c["startFrame"] <= r["frame"] <= c["endFrame"]]
            pen_frames = sum(1 for r in sub if r["crossingPairs"] > 0)
            worst = max(sub, key=lambda r: (r["crossingPairs"], r["areaCm2"]))
            per_clip.append({
                "clip": c["name"], "penFrames": pen_frames, "totalFrames": len(sub),
                "maxPairs": worst["crossingPairs"], "maxFacesA": worst["hitFacesA"],
                "maxAreaCm2": worst["areaCm2"], "worstFrame": worst["frame"], "worstCentroid": worst["centroid"],
            })

        top5 = sorted([r for r in rows if r["crossingPairs"] > 0], key=lambda r: (r["crossingPairs"], r["areaCm2"]), reverse=True)[:5]
        report["pairs"].append({
            "name": pname, "a": p["a"], "b": p["b"],
            "totalPenFrames": sum(1 for r in rows if r["crossingPairs"] > 0),
            "perClip": per_clip, "top5Worst": top5,
        })
        hit_vis[pname] = {"a": p["a"], "frames": vis_frames}

        print(f"\n=== RADAR [{pname}] penFrames={report['pairs'][-1]['totalPenFrames']}/{nF} ===")
        for pc in per_clip:
            print(f"  {pc['clip']:<12}: pen={pc['penFrames']:3d}/{pc['totalFrames']:3d} | maxPairs={pc['maxPairs']:4d} faces={pc['maxFacesA']:3d} area={pc['maxAreaCm2']:6.1f}cm2 @ frame {pc['worstFrame']} cen={pc['worstCentroid']}")

    (qa_dir / "qa_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (qa_dir / "qa_hit_vis.json").write_text(json.dumps(hit_vis), encoding="utf-8")
    print(f"\nWROTE_QA_REPORT: {qa_dir / 'qa_report.json'}")


if __name__ == "__main__":
    main()
# [Gemini-Web]
