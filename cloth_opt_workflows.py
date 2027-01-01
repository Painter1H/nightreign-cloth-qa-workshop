# -*- coding: utf-8 -*-
"""
Cloth QA v3.8.0 Practical Workflows Module:
  1. Top 5 Root-Cause Diagnosis Cards (build_top5_diagnosis_cards)
  2. Model Calibration & Custom Profile Generator (run_calibrate_profile)
  3. Multi-Parts Blind Comparison (run_compare_parts)
  4. Seed Params Loader for Local Refinement (load_seed_params)
  5. Multi-Domain Auto-Chained Optimization with Anti-Regression Gate (run_chain_domains)
"""

from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cloth_scorer as scorer


def _enrich_static_measure(auth_meta: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Attach num_disp_verts / num_particles from authored_meta onto a shallow copy of staticMeasure. [Antigravity]"""
    if not isinstance(auth_meta, dict):
        return None
    sm_raw = auth_meta.get("staticMeasure")
    sm = dict(sm_raw) if isinstance(sm_raw, dict) else {}
    if "numDispVerts" in auth_meta and "num_disp_verts" not in sm:
        sm["num_disp_verts"] = int(auth_meta.get("numDispVerts") or 0)
    if "numParticles" in auth_meta and "num_particles" not in sm:
        sm["num_particles"] = int(auth_meta.get("numParticles") or 0)
    return sm or None


def _map_collider_blame_to_groups(
    collider_blame: List[Dict[str, Any]],
    colliders_meta: List[Dict[str, Any]],
    semantic_bucket_fn: Callable[[str, str, str], Tuple[int, str, str]],
    cloth_name: str,
) -> List[Dict[str, Any]]:
    """Aggregate per-collider clip & limb blame into anatomical groups sorted worst-first."""
    meta_by_idx = {int(c.get("index", -1)): c for c in (colliders_meta or [])}
    agg: Dict[str, Dict[str, Any]] = {}
    for b in (collider_blame or []):
        ci = int(b.get("index", -1))
        m = meta_by_idx.get(ci) or {}
        cname = str(b.get("name") or m.get("name") or f"col_{ci}")
        bone = str(m.get("bone", ""))
        prio, gid, glabel = semantic_bucket_fn(cname, bone, cloth_name)
        ent = agg.setdefault(gid, {
            "group_id": gid,
            "label": glabel,
            "priority": prio,
            "contact_hits": 0,
            "body_clip_blame_cm2": 0.0,
            "limb_blame_mm": 0.0,
            "members": [],
        })
        ent["contact_hits"] += int(b.get("contact_hits", 0))
        ent["body_clip_blame_cm2"] += float(b.get("body_clip_blame_cm2", 0.0))
        ent["limb_blame_mm"] += float(b.get("limb_blame_mm", 0.0))
        ent["members"].append(cname)
    for ent in agg.values():
        ent["body_clip_blame_cm2"] = round(ent["body_clip_blame_cm2"], 1)
        ent["limb_blame_mm"] = round(ent["limb_blame_mm"], 1)
        ent["blame_score"] = round(ent["body_clip_blame_cm2"] + ent["limb_blame_mm"] * 0.12, 2)
    return sorted(agg.values(), key=lambda x: (-x["blame_score"], x["priority"], x["group_id"]))


def build_top5_diagnosis_cards(
    cand_record: Dict[str, Any],
    authored_meta: Dict[str, Any],
    semantic_bucket_fn: Callable[[str, str, str], Tuple[int, str, str]],
    cloth_name: str,
) -> List[Dict[str, Any]]:
    """Build Top 5 actionable root-cause diagnosis cards combining GPU 14-cam events + C# per-clip peaks + collider blame."""
    tel = cand_record.get("full_telemetry") or cand_record.get("short_telemetry") or {}
    ov = tel.get("overall") or {}
    per_clip = tel.get("per_clip") or []
    gpu = cand_record.get("gpu_visibility") or {}
    cols_meta = (authored_meta or {}).get("colliders") or []
    blame_groups = _map_collider_blame_to_groups(
        ov.get("collider_blame") or [], cols_meta, semantic_bucket_fn, cloth_name
    )
    top_group_lbl = blame_groups[0]["label"] if blame_groups else "无明显碰撞体热点"
    top_two_lbl = " / ".join(g["label"] for g in blame_groups[:2] if g["blame_score"] > 0) or top_group_lbl

    events: List[Dict[str, Any]] = []

    # 1. GPU 14-camera worst clipping events (exact global peak frame & camera angle)
    if isinstance(gpu, dict) and gpu.get("ok"):
        for ev in (gpu.get("top5_events") or [])[:3]:
            trk = "穿身" if int(ev.get("track", 0)) == 0 else "布料互穿"
            sev = float(ev.get("peak_score", 0.0)) * (1.2 if trk == "穿身" else 0.8)
            events.append({
                "severity": round(sev, 2),
                "cause": trk,
                "clip": str(ev.get("clip_name", "")),
                "frame": int(ev.get("peak_frame", 0)),
                "frame_scope": "global",
                "summary": (
                    f"{ev.get('pair_name', '')} | 最显眼机位 {ev.get('worst_cam_label', '')} "
                    f"({ev.get('peak_px', 0)} px, 显眼分 {ev.get('peak_score', 0)}, 持续 {ev.get('duration_frames', 1)} 帧)"
                ),
                "hotspot_colliders": top_two_lbl if trk == "穿身" else "背景互穿布料层",
                "hint": "优先微调热点碰撞体半径/延伸或适度加硬横向拉伸与 TM" if trk == "穿身" else "适度收紧后向 LocalRange 或微调阻尼与弯曲刚度",
            })

    # 2. C# per-clip v3.7 physical lesion peaks (limb exposure, dynamic balloon, ring tear, pop, body coarse peak)
    limb_active = bool((cand_record.get("full_score") or {}).get("breakdown", {}).get("limb_exposure_active", False))
    disp_scale, sim_scale = scorer.compute_crease_mesh_scale(
        static_measure=(authored_meta or {}).get("staticMeasure") if isinstance(authored_meta, dict) else None,
        cand_report=tel,
        authored_meta=authored_meta if isinstance(authored_meta, dict) else None,
    )
    disp_cp_thr = max(12, int(round(55.0 * disp_scale)))
    sim_cp_thr = max(6, int(round(22.0 * sim_scale)))
    disp_cp_inv_thr = max(10, int(round(35.0 * disp_scale)))
    global_off = 0
    for c in per_clip:
        nf = int(c.get("frames", 0))
        cname = str(c.get("name", ""))
        if bool(c.get("is_idle", False)):
            global_off += nf
            continue

        # Exposed limb
        if limb_active:
            lr = float(c.get("limb_exposure_ratio", 0.0))
            lmax = float(c.get("limb_exposure_max_mm", 0.0))
            lf = int(c.get("limb_peak_frame", -1))
            if lr > 0.05 or lmax > 110.0:
                events.append({
                    "severity": round(lr * 450.0 + lmax * 0.45, 2),
                    "cause": "肢体外露",
                    "clip": cname,
                    "frame": (global_off + lf) if lf >= 0 else global_off,
                    "frame_scope": "global",
                    "summary": f"动作内露肢率 {lr * 100:.1f}%，峰值外露 {lmax:.1f} mm（片段第 {lf} 帧）",
                    "hotspot_colliders": top_two_lbl,
                    "hint": "优先延伸脚/小腿接缝(len_prox/len_dist)、适度放松下摆 LocalRange 或提高横向/防拉刚度",
                })

        # Dynamic area balloon
        da = float(c.get("dyn_area_max_ratio", 1.0))
        daf = int(c.get("dyn_area_peak_frame", -1))
        if da > 1.85:
            events.append({
                "severity": round((da - 1.50) * 180.0, 2),
                "cause": "动态气球",
                "clip": cname,
                "frame": (global_off + daf) if daf >= 0 else global_off,
                "frame_scope": "global",
                "summary": f"动态面积峰值暴涨至 {da:.2f}×（单区峰值 {float(c.get('dyn_zone_max_ratio', 1.0)):.2f}×，片段第 {daf} 帧）",
                "hotspot_colliders": "全局外鼓 / 下摆区",
                "hint": "收紧横向刚度(ring_stiff)、压低外鼓封顶(lr_maxn_delta_mm)或降低阻尼粘滞",
            })

        # Horizontal ring tear
        rs = float(c.get("ring_stretch_max", 1.0))
        rsf = int(c.get("ring_peak_frame", -1))
        if rs > 4.2:
            events.append({
                "severity": round((rs - 3.0) * 28.0, 2),
                "cause": "横向撕裂",
                "clip": cname,
                "frame": (global_off + rsf) if rsf >= 0 else global_off,
                "frame_scope": "global",
                "summary": f"下摆横边峰值拉长 {rs:.2f}×（片段第 {rsf} 帧）",
                "hotspot_colliders": top_two_lbl,
                "hint": "调高 ring_stiff_scale / tether_stiff_scale，避免单侧碰撞体过度外推",
            })

        # Transient pop
        pm = float(c.get("pop_max_mm", 0.0))
        pf = int(c.get("pop_peak_frame", -1))
        if pm > 240.0:
            events.append({
                "severity": round((pm - 180.0) * 0.40, 2),
                "cause": "偶发瞬跳",
                "clip": cname,
                "frame": (global_off + pf) if pf >= 0 else global_off,
                "frame_scope": "global",
                "summary": f"单帧相对位移峰值 {pm:.1f} mm（超过80mm瞬跳 {int(c.get('pop_frames', 0))} 帧，片段第 {pf} 帧）",
                "hotspot_colliders": top_group_lbl,
                "hint": "检查碰撞体夹挤或适度微调阻尼与旋转随动(tm_rot_max_blend)",
            })

        # v3.8 Track C: Same-domain cloth self-intersection (twist/fold-over) [Antigravity]
        sh_f = int(c.get("self_hit_frames", 0))
        sh_r = float(c.get("self_hit_ratio", 0.0))
        sh_area = float(c.get("self_hit_area_cm2", 0.0))
        sh_pk = float(c.get("self_hit_area_peak_cm2", 0.0))
        sh_tris = int(c.get("self_hit_max_tris", 0))
        sh_pf = int(c.get("self_peak_frame", -1))
        if sh_f > 0 and (sh_r >= 0.03 or sh_pk >= 40.0 or sh_area >= 5.0):
            events.append({
                "severity": round(sh_area * 1.4 + sh_pk * 0.12 + sh_r * 120.0, 2),
                "cause": "同域自穿模",
                "clip": cname,
                "frame": (global_off + sh_pf) if sh_pf >= 0 else global_off,
                "frame_scope": "global",
                "summary": f"同域自穿 {sh_f}/{nf} 帧 ({sh_r * 100:.1f}%)，帧均 {sh_area:.1f} cm²，峰值 {sh_pk:.1f} cm² / {sh_tris} 三角面（片段第 {sh_pf} 帧）",
                "hotspot_colliders": "布料自身折叠/拧麻花区",
                "hint": "适度提高弯曲刚度(bend_horiz/bend_vert)、旋转随动(tm_rot_max_blend)或收紧下摆 LocalRange 防止翻转对折",
            })

        # v3.8.1 Anti-Dilution: Per-clip localized sharp crease / fold spike (mesh-density scaled & soft-capped) [Antigravity]
        disp_cp = int(c.get("disp_crease_peak_edges", 0) or 0)
        sim_cp = int(c.get("sim_crease_peak_edges", 0) or 0)
        hem_inv_mm = float(c.get("hem_invert_max_mm", 0.0) or 0.0)
        if disp_cp >= disp_cp_thr or sim_cp >= sim_cp_thr or (disp_cp >= disp_cp_inv_thr and hem_inv_mm >= 120.0):
            f_end = global_off + max(0, nf - 1)
            cp_sev_raw = (
                (disp_cp / max(0.35, disp_scale)) * 0.28
                + (sim_cp / max(0.35, sim_scale)) * 0.85
                + max(0.0, hem_inv_mm - 80.0) * 0.12
            )
            cp_sev = min(75.0, cp_sev_raw)
            inv_tag = f"，下摆反卷峰值 {hem_inv_mm:.0f} mm" if hem_inv_mm >= 60.0 else ""
            events.append({
                "severity": round(cp_sev, 2),
                "cause": "尖峰折痕",
                "clip": cname,
                "frame": global_off,
                "frame_end": f_end,
                "frame_scope": "global",
                "summary": f"局部锐折尖峰：渲染网 {disp_cp} 条 / 模拟网 {sim_cp} 条 (>100°对折边{inv_tag}，片段区间 f{global_off}~f{f_end})",
                "hotspot_colliders": top_two_lbl,
                "hint": "排查相邻碰撞体半径断崖、适度提高横向/弯曲刚度(ring_stiff/bend_horiz)或收紧局部 LocalRange 防对折",
            })

        # Fallback C# coarse body clip when GPU scan is disabled
        if not (isinstance(gpu, dict) and gpu.get("ok")):
            bp = float(c.get("body_coarse_vis_peak", 0.0))
            bpf = int(c.get("body_peak_frame", -1))
            if bp > 40.0:
                events.append({
                    "severity": round(bp * 0.25, 2),
                    "cause": "穿身",
                    "clip": cname,
                    "frame": (global_off + bpf) if bpf >= 0 else global_off,
                    "frame_scope": "global",
                    "summary": f"C# 粗显眼峰值 {bp:.1f} cm²（片段第 {bpf} 帧）",
                    "hotspot_colliders": top_two_lbl,
                    "hint": "优先调整热点碰撞体与粒子缓冲垫(particle_radius_delta_mm)",
                })

        global_off += nf

    # Deduplicate by (cause, clip) keeping worst severity, then return Top 5 with anti-monopoly cap on '尖峰折痕'
    dedup: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for ev in events:
        k = (ev["cause"], ev["clip"])
        if k not in dedup or ev["severity"] > dedup[k]["severity"]:
            dedup[k] = ev
    all_ranked = sorted(dedup.values(), key=lambda x: x["severity"], reverse=True)
    high_risk_causes = {"穿身", "肢体外露", "布料互穿", "同域自穿模"}
    high_risk_cnt = sum(1 for ev in all_ranked if ev.get("cause") in high_risk_causes)
    max_crease_slots = 1 if high_risk_cnt >= 3 else 2
    ranked: List[Dict[str, Any]] = []
    crease_used = 0
    for ev in all_ranked:
        if len(ranked) >= 5:
            break
        if ev.get("cause") == "尖峰折痕":
            if crease_used >= max_crease_slots:
                continue
            crease_used += 1
        ranked.append(ev)
    return ranked


def load_seed_params(seed_path: Path, champion_rank: int = 2) -> Dict[str, Any]:
    """Load seed overrides from either a flat overrides JSON (e.g. params_seed.json)
    or a historical candidates.json (picking champion #1/#2/#3). [Antigravity]"""
    raw = json.loads(seed_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "champions" in raw and isinstance(raw["champions"], list):
        champs = raw["champions"]
        picked = None
        for ch in champs:
            if int(ch.get("champion_rank", 0)) == int(champion_rank):
                picked = ch
                break
        if picked is None and champs:
            picked = champs[0]
        if picked is None:
            raise ValueError(f"No champions found in {seed_path}")
        return {
            "source": str(seed_path),
            "label": f"{seed_path.name} (#{picked.get('champion_rank', 1)} {picked.get('id', '')})",
            "knobs": dict(picked.get("knobs") or {}),
            "overrides": dict(picked.get("overrides") or {}),
        }
    if isinstance(raw, dict) and "overrides" in raw and isinstance(raw["overrides"], dict):
        return {
            "source": str(seed_path),
            "label": seed_path.name,
            "knobs": dict(raw.get("knobs") or {}),
            "overrides": dict(raw["overrides"]),
        }
    if isinstance(raw, dict):
        # Support flat key styles like damping, bend_scale, tm_max_blend, etc.
        norm: Dict[str, Any] = {}
        alias = {
            "damp": "damping",
            "bend": "bend_scale",
            "stretch": "stretch_scale",
            "lr": "lr_scale",
            "grav": "gravity_scale",
            "tm_rot": "tm_rot_max_blend",
        }
        for k, v in raw.items():
            kl = k.strip().lower()
            norm[alias.get(kl, kl)] = v
        return {
            "source": str(seed_path),
            "label": seed_path.name,
            "knobs": {},
            "overrides": norm,
        }
    raise ValueError(f"Unsupported seed params JSON structure: {seed_path}")


def run_calibrate_profile(
    runner_exe: Path,
    parts_path: Path,
    cloth_name: str,
    clips_spec: str,
    exam_name: str,
    anim_dir: Path,
    skel_path: Optional[Path],
    base_profile: Dict[str, Any],
    out_dir: Path,
    threads: int,
    extra_runner_args: List[str],
    batch_server_cls: Any,
    semantic_bucket_fn: Callable[[str, str, str], Tuple[int, str, str]],
    resolve_active_knobs_fn: Callable[[Dict[str, Any]], List[str]],
) -> Dict[str, Any]:
    """One-click model measurement & dynamic score profile calibration (--calibrate-profile).
    Runs A-Pose static fine measure + 3 dynamic probes (authored, stiff, loose) in ~5-10s
    and outputs `calibrated_profile_<cloth>.json` + human-readable `model_calibration_report.md`. [Antigravity]"""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    with batch_server_cls(
        runner_exe=runner_exe,
        parts_path=parts_path,
        cloth_name=cloth_name,
        clips_spec=clips_spec,
        anim_dir=anim_dir,
        skel_path=skel_path,
        radar_stride=1,
        threads=threads,
        use_gpu=False,
        extra_runner_args=extra_runner_args,
    ) as srv:
        ready = srv.ready_info
        auth_meta = ready.get("authored") or {}
        a_damp = float(auth_meta.get("authoredDamping", 0.990))
        stiff_ov = {
            "damping": min(0.996, a_damp + 0.005),
            "stretch_scale": 1.45,
            "bend_scale": 1.50,
            "lr_scale": 0.80,
            "gravity_scale": 1.15,
            "tm_enable": True,
            "tm_min_speed": 1.5,
            "tm_max_speed": 5.5,
            "tm_min_blend": 0.35,
            "tm_max_blend": 0.65,
            "tm_rot_enable": True,
            "tm_rot_min_speed": 240.0,
            "tm_rot_max_speed": 720.0,
            "tm_rot_min_blend": 0.0,
            "tm_rot_max_blend": 0.40,
        }
        loose_ov = {
            "damping": max(0.950, a_damp - 0.015),
            "stretch_scale": 0.80,
            "bend_scale": 0.55,
            "lr_scale": 1.35,
            "gravity_scale": 0.85,
            "tm_enable": False,
            "tm_min_blend": 0.0,
            "tm_max_blend": 0.0,
            "tm_rot_enable": False,
            "tm_rot_min_blend": 0.0,
            "tm_rot_max_blend": 0.0,
        }
        results, batch_ms = srv.eval_batch([
            {"id": "authored", "overrides": None},
            {"id": "probe_stiff", "overrides": stiff_ov},
            {"id": "probe_loose", "overrides": loose_ov},
        ])

    r_auth, r_stiff, r_loose = results[0], results[1], results[2]
    sm = _enrich_static_measure(auth_meta) or {}
    caps = auth_meta.get("capabilities") or {}
    active_knobs = resolve_active_knobs_fn(caps)
    blame_groups = _map_collider_blame_to_groups(
        (r_auth.get("overall") or {}).get("collider_blame") or [],
        auth_meta.get("colliders") or [],
        semantic_bucket_fn,
        cloth_name,
    )

    calibrated = scorer.resolve_profile_with_baseline(
        base_profile,
        authored_report=r_auth,
        static_measure=sm,
        stiff_probe=r_stiff,
        loose_probe=r_loose,
    )
    # Clean internal runtime flags before persisting editable profile JSON
    safe_cloth = "".join(c if (c.isalnum() or c in "_-") else "_" for c in cloth_name)
    cal_out = {k: v for k, v in calibrated.items() if not str(k).startswith("_")}
    cal_out["id"] = f"{base_profile['id']}_{safe_cloth}"
    cal_out["name"] = f"{base_profile['name']} · {cloth_name}专属校准"
    cal_out["calibrated_on"] = (
        f"自动量体校准 ({_dt.datetime.now().strftime('%Y-%m-%d %H:%M')}) | "
        f"{parts_path.name} :: {cloth_name} | 考卷: {exam_name}"
    )

    sc_auth = scorer.score_candidate(r_auth, calibrated, authored_overall=r_auth, static_measure=sm)
    sc_stiff = scorer.score_candidate(r_stiff, calibrated, authored_overall=r_auth, static_measure=sm)
    sc_loose = scorer.score_candidate(r_loose, calibrated, authored_overall=r_auth, static_measure=sm)

    prof_json_path = out_dir / f"calibrated_profile_{safe_cloth}.json"
    prof_json_path.write_text(json.dumps(cal_out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Render human- & AI-friendly calibration report
    elapsed = round(time.perf_counter() - t0, 2)
    bc = sm.get("bandClearance") or {}
    lines: List[str] = [
        f"# 模型量体体检与专属评分卡校准报告 · `{cloth_name}`",
        "",
        f"- **生成时间**：{_dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}（耗时 `{elapsed:.1f} s`）",
        f"- **目标资产**：`{parts_path}`（纯只读未改动）",
        f"- **基础骨架**：`{base_profile['name']}` (`{base_profile['id']}`)",
        f"- **校准考卷**：{exam_name}（{ready.get('total_frames', 0)} 帧）",
        f"- **专属评分卡已落盘**：`{prof_json_path}`（可直接修改其中红线/权重/搜索边界后传 `--profile` 开炼）",
        "",
        "## 1. A-Pose 静态几何与贴身间隙细测",
        "",
        f"- **形态与围裹**：`shapeMode={caps.get('shapeMode', 'unknown')}` | 水平覆盖率 `{float(caps.get('azimuthCoverage', 0))*100:.1f}%` | 闭环底摆=`{'是' if sm.get('isClosedHem') else '否'}` | 垂长 `{auth_meta.get('clothHeightSpanMm', 0):.0f} mm`",
        f"- **底摆周长与步幅预算**：底摆周长 `{sm.get('hemCircumferenceCm', 0)} cm` | 离地净空 `{sm.get('hemGroundClearanceMm', 0)} mm` | 考卷最大步幅 `{sm.get('examMaxFootStrideCm', 0)} cm`（建议展开周长 `≥{sm.get('recommendedMinHemCm', 0)} cm`，覆盖比 **`{sm.get('hemCoverageBudgetRatio', 0)}`**）",
    ]
    if sm.get("isClosedHem") and 0 < float(sm.get("hemCoverageBudgetRatio", 1.0)) < 0.85:
        lines.append(
            f"  > **⚠️ 几何极限预警**：当前闭环底摆周长覆盖比 `{sm['hemCoverageBudgetRatio']}` < `0.85`，大跨步姿态下纯调参存在物理天花板，建议搭配腿/脚碰撞体延伸与合理容忍度。"
        )
    if bc:
        lines.extend([
            "",
            "| 高度段 | 粒子数 | 到身体皮肤最小/P10/均值 (mm) | 到最近胶囊表面最小/均值 (mm) | 提示 |",
            "| :--- | :---: | :---: | :---: | :--- |",
        ])
        for bk, blbl in (("upper", "上段(根部)"), ("mid", "中段"), ("lower", "下段(下摆)")):
            b = bc.get(bk) or {}
            cmn = float(b.get("colMinMm", 0.0))
            tip = "已贴紧胶囊，慎加粗防顶胖" if cmn < 5.0 else ("贴身适中" if cmn < 25.0 else "空间宽裕")
            lines.append(
                f"| {blbl} | {b.get('count', 0)} | `{b.get('bodyMinMm', 0):.1f} / {b.get('bodyP10Mm', 0):.1f} / {b.get('bodyMeanMm', 0):.1f}` | "
                f"`{cmn:.1f} / {b.get('colMeanMm', 0):.1f}` | {tip} |"
            )

    lines.extend([
        "",
        "## 2. 物理能力体检（Capability-Aware 有效旋钮）",
        "",
        f"- **约束家底**：`CmpLink={caps.get('numCmpLinks', 0)}` | `StdLink={caps.get('numStdLinks', 0)}` | `StrLink={caps.get('numStrLinks', 0)}` | `Bend={caps.get('numBendLinks', 0)}`（非零静止弧度 `{caps.get('bendNonZeroRestCurvCount', 0)}`）| `LR集={caps.get('lrSetCount', 0)}`（法向开启 `{caps.get('lrApplyNormalCount', 0)}`，有限 maxN `{caps.get('lrFiniteMaxNCount', 0)}`）",
        f"- **粒子缓冲与摩擦**：原粒子半径 `{caps.get('authoredParticleRadiusMinMm', 0):.1f}~{caps.get('authoredParticleRadiusMaxMm', 0):.1f} mm`（`m_max={caps.get('authoredMaxParticleRadiusMm', 0):.1f} mm`）| 非零摩擦=`{caps.get('hasNonZeroFriction', False)}`",
        f"- **自动启用的 Phase 2 精细旋钮（{len(active_knobs)} 维）**：`{', '.join(active_knobs) if active_knobs else '无'}`",
        "",
        "## 3. 动态三探针实测刻度（原档 vs 偏硬 vs 偏松）",
        "",
        "| 探针 | 总分 | 摆幅(mm) | 相对速度(m/s) | 瞬跳率/峰值 | 动态面积P95/Max | 横向P99/撕裂 | 露肢率/P95(mm) | 穿身/互穿(cm²/f) | 红线 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ])
    for tag, rep, sc in (("原档 authored", r_auth, sc_auth), ("偏硬 probe_stiff", r_stiff, sc_stiff), ("偏松 probe_loose", r_loose, sc_loose)):
        o = rep["overall"]
        tf = max(1, int(o.get("total_frames", 1)))
        gf = "；".join(sc["gate_failures"]) if sc["gate_failures"] else "通过"
        lines.append(
            f"| **{tag}** | `{sc['total_score']:.1f}` | `{o['lag_swing_mean_mm']:.1f}` | `{o['rel_vel_mean_mps']:.2f}` | "
            f"`{o['pop_frame_ratio']*100:.1f}%/{o['pop_max_mm']:.0f}` | `{o['dyn_area_p95_ratio']:.2f}/{o['dyn_area_max_ratio']:.2f}` | "
            f"`{o['ring_stretch_p99']:.2f}/{o['ring_tear_ratio']*100:.1f}%` | "
            f"`{o['limb_exposure_ratio']*100:.1f}%/{o['limb_exposure_p95_mm']:.1f}` | "
            f"`{o['body_coarse_vis_sum']/tf:.1f}/{o['cloth_coarse_vis_sum']/tf:.1f}` | {gf} |"
        )

    lines.extend([
        "",
        "## 4. 碰撞体真实肇事热点排行（Phase 3 将自动按此点名）",
        "",
        "| 排名 | 解剖分组 | 穿身归因(cm²) | 露肢归因(mm) | 接触频次 | 包含碰撞体 |",
        "| :---: | :--- | :---: | :---: | :---: | :--- |",
    ])
    for idx, g in enumerate(blame_groups[:5], 1):
        lines.append(
            f"| #{idx} | **{g['label']}** (`{g['group_id']}`) | `{g['body_clip_blame_cm2']:.1f}` | `{g['limb_blame_mm']:.1f}` | "
            f"`{g['contact_hits']}` | `{', '.join(g['members'])}` |"
        )

    lines.extend([
        "",
        "## 5. 下一步建议（AI / 人工微调入口）",
        "",
    ])
    cal_deadlock = diagnose_calibration_deadlock(sc_auth, sc_stiff, sc_loose, structure_audit=auth_meta.get("structureAudit"))
    if cal_deadlock.get("alert") == "STOP_PURE_SIM_DEADLOCK":
        lines.extend([
            "> **🛑 物理可解性预警 (`STOP_PURE_SIM_DEADLOCK`)**：" + str(cal_deadlock.get("summary_cn", "")),
        ])
        for step_s in cal_deadlock.get("next_steps_cn") or []:
            lines.append(f"> - {step_s}")
        lines.append("")
    lines.extend([
        f"1. 如果你对默认校准满意，可直接开炼：`--profile \"{prof_json_path}\"`。",
        "2. 如果你有明确审美偏好（如想压死露脚、放宽或收紧气球上限、限制某组碰撞体范围），直接把本报告和你的偏好发给 AI 微调上述 JSON 后再开炼。",
        "",
        "*—— by Antigravity*",
    ])
    report_path = out_dir / f"model_calibration_report_{safe_cloth}.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[CALIBRATE DONE] {elapsed:.1f}s -> profile={prof_json_path} | report={report_path}")
    return {
        "profile_path": str(prof_json_path),
        "report_path": str(report_path),
        "calibrated_profile": cal_out,
        "authored_score": sc_auth,
        "stiff_score": sc_stiff,
        "loose_score": sc_loose,
        "blame_groups": blame_groups,
        "static_measure": sm,
        "feasibility_alert": cal_deadlock.get("alert", "NONE"),
        "deadlock_report": cal_deadlock,
    }


# =============================================================================
# 2.5 Pareto Deadlock & Feasibility Stop-Loss Detector (v3.8.2) [Gemini-Web]
# =============================================================================

_STIFF_CONFLICT_KWS = (
    "铁板", "摆幅", "气球", "鼓包", "吹爆", "爆吹",
    "撕裂", "折痕", "揉团", "揉成一团", "内塌", "限位死锁", "限位锁死",
)
_LOOSE_CONFLICT_KWS = (
    "穿身", "穿模", "自穿", "肢体", "外露", "露肢", "露脚",
    "回退", "抖动", "狂抖", "微抖", "抽搐", "发散", "瞬跳",
    "反卷", "翻卷", "越线", "卡中线", "爆炸", "NaN",
)


def _extract_structural_suspects(structure_audit: Optional[Dict[str, Any]]) -> List[str]:
    if not isinstance(structure_audit, dict):
        return []
    suspects: List[str] = []
    if str(structure_audit.get("LegMaxNSeverity", "PASS")) != "PASS":
        suspects.append(
            f"遮腿布料有限 maxN 红线({structure_audit.get('LegTightMaxNCount', 0)} 粒 <35mm, 建议改 maxN=+∞)"
        )
    if int(structure_audit.get("SuspectPinCount", 0) or 0) > 0:
        suspects.append(f"疑似误钉 OP[5] 暗桩 {structure_audit.get('SuspectPinCount')} 点")
    if int(structure_audit.get("ColliderGapCritCount", 0) or 0) > 0:
        suspects.append(f"关节碰撞体严重断层 {structure_audit.get('ColliderGapCritCount')} 处")
    if int(structure_audit.get("ColliderCliffCritCount", 0) or 0) > 0:
        suspects.append(f"关节碰撞体半径严重断崖 {structure_audit.get('ColliderCliffCritCount')} 处")
    hb = structure_audit.get("HemCoverageBudget") or {}
    if isinstance(hb, dict) and str(hb.get("Severity", "PASS")) == "CRITICAL":
        suspects.append(f"闭环底摆周长严重不足(覆盖率 {float(hb.get('CoverageRatio', 0.0))*100:.0f}%)")
    return suspects


def _classify_conflict_tags(fail_list: Sequence[str]) -> List[str]:
    joined = " ".join(str(x) for x in fail_list)
    tags: List[str] = []
    has_clip = any(k in joined for k in ("穿身", "穿模", "自穿", "肢体", "外露", "露肢", "露脚", "回退"))
    has_balloon = any(k in joined for k in ("气球", "鼓包", "吹爆", "爆吹"))
    has_iron = any(k in joined for k in ("铁板", "摆幅", "限位死锁", "限位锁死"))
    has_tear = any(k in joined for k in ("撕裂", "折痕", "揉团", "揉成一团", "内塌"))
    has_instab = any(k in joined for k in ("抖动", "狂抖", "微抖", "抽搐", "发散", "瞬跳", "反卷", "翻卷", "越线", "卡中线", "爆炸", "NaN"))
    if has_clip and has_balloon:
        tags.append("clip_vs_balloon")
    if has_clip and has_iron:
        tags.append("clip_vs_iron_plate")
    if has_clip and has_tear:
        tags.append("clip_vs_tear_or_crease")
    if has_clip and has_instab:
        tags.append("clip_vs_instability")
    if not tags and fail_list:
        tags.append("hard_gate_locked")
    return tags


def diagnose_calibration_deadlock(
    sc_auth: Dict[str, Any],
    sc_stiff: Dict[str, Any],
    sc_loose: Dict[str, Any],
    structure_audit: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Detect Pareto empty-front deadlock directly from the 3 calibration probes (authored / stiff / loose)."""
    a_disq = bool((sc_auth or {}).get("disqualified"))
    s_disq = bool((sc_stiff or {}).get("disqualified"))
    l_disq = bool((sc_loose or {}).get("disqualified"))
    a_fails = list((sc_auth or {}).get("gate_failures") or [])
    s_fails = list((sc_stiff or {}).get("gate_failures") or [])
    l_fails = list((sc_loose or {}).get("gate_failures") or [])

    signals: List[str] = []
    if a_disq and s_disq and l_disq:
        signals.append("CALIB_ALL_PROBES_DISQUALIFIED")
    s_hit_stiff = s_disq and any(any(k in str(f) for k in _STIFF_CONFLICT_KWS) for f in s_fails)
    l_hit_loose = l_disq and any(any(k in str(f) for k in _LOOSE_CONFLICT_KWS) for f in l_fails)
    if s_hit_stiff and l_hit_loose:
        signals.append("CALIB_STIFF_VS_LOOSE_MUTUAL_EXCLUSION")

    suspects = _extract_structural_suspects(structure_audit)
    all_fails = a_fails + s_fails + l_fails
    conflicts = _classify_conflict_tags(all_fails)
    triggered = len(signals) > 0
    if not triggered:
        return {
            "alert": "NONE",
            "signals": [],
            "deadlock_conflicts": [],
            "structural_suspects": suspects,
            "recommend_cancel_auto_writeback": False,
            "summary_cn": "三探针存在可行解空间，可正常进入自动炼丹。",
            "next_steps_cn": [],
        }

    next_steps = [
        "先排查结构硬伤（有限 maxN 死锁、碰撞体断层/断崖、OP[5] 暗桩或底摆周长不足），不要盲目加试次硬顶。",
        "若结构体检已干净仍触发互斥死锁，请暂停纯物理调参：评估先手动修型静息轮廓（并重算 BoundingBox），或改用「上段/紧身区骨骼蒙皮（伪物理）+ 自由下摆 MeshSim 真物理」混合方案。",
    ]
    return {
        "alert": "STOP_PURE_SIM_DEADLOCK",
        "signals": signals,
        "deadlock_conflicts": conflicts,
        "structural_suspects": suspects,
        "top_gate_failures": list(dict.fromkeys(str(f) for f in all_fails))[:6],
        "recommend_cancel_auto_writeback": True,
        "summary_cn": (
            f"校准三探针触发纯物理死锁（信号：{', '.join(signals)}；冲突：{', '.join(conflicts) or '硬红线锁死'}）"
            + (f"；疑似结构根因：{'；'.join(suspects)}" if suspects else "")
        ),
        "next_steps_cn": next_steps,
    }


def diagnose_optimization_deadlock(
    authored_final: Dict[str, Any],
    finalists_ranked: Sequence[Dict[str, Any]],
    structure_audit: Optional[Dict[str, Any]] = None,
    low_score_threshold: float = 60.0,
    min_gain_threshold: float = 2.0,
) -> Dict[str, Any]:
    """Detect pure-physics optimization deadlock from full-exam finals results (zero guesswork heuristics)."""
    a_sc = (authored_final or {}).get("full_score") or {}
    a_tot = float(a_sc.get("total_score", 0.0))
    fin_list = list(finalists_ranked or [])
    valid_fins = [r for r in fin_list if not bool(((r.get("full_score") or {}).get("disqualified")))]
    best_valid = max((float((r.get("full_score") or {}).get("total_score", 0.0)) for r in valid_fins), default=-1.0)
    best_any = max((float((r.get("full_score") or {}).get("total_score", 0.0)) for r in fin_list), default=a_tot)

    signals: List[str] = []
    if fin_list and len(valid_fins) == 0:
        signals.append("ALL_FINALISTS_DISQUALIFIED")
    elif valid_fins and best_valid < float(low_score_threshold) and (best_valid - a_tot) < float(min_gain_threshold):
        signals.append("LOW_SCORE_ZERO_GAIN_CEILING")

    fail_counts: Dict[str, int] = {}
    for rec in [authored_final] + fin_list:
        sc = (rec or {}).get("full_score") or {}
        for gf in (sc.get("gate_failures") or []):
            s = str(gf).strip()
            if s:
                fail_counts[s] = fail_counts.get(s, 0) + 1
    top_fails = [k for k, _ in sorted(fail_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:6]]
    conflicts = _classify_conflict_tags(top_fails)
    suspects = _extract_structural_suspects(structure_audit)

    if not signals:
        return {
            "alert": "NONE",
            "signals": [],
            "deadlock_conflicts": [],
            "structural_suspects": suspects,
            "top_gate_failures": top_fails,
            "authored_score": round(a_tot, 2),
            "best_valid_score": round(best_valid, 2) if valid_fins else None,
            "valid_finalists": len(valid_fins),
            "total_finalists": len(fin_list),
            "recommend_cancel_auto_writeback": False,
            "summary_cn": "复试存在有效可行解，可正常对比帕累托 Top 3 决定是否写回。",
            "next_steps_cn": [],
        }

    next_steps = [
        "【禁止自动写回 #2】当前参数空间已撞墙，请先停止追加试次或盲目放宽碰撞体护栏。",
        "优先检查结构硬伤：" + ("；".join(suspects) if suspects else "核查是否存在有限 maxN 与腿胶囊冲突、碰撞体断层、OP[5] 误钉暗桩或底摆周长不足。"),
        "若结构已干净但纯物理仍无解，请向用户汇报切换方案：① 静息态轮廓手动修型 + 重算 BoundingBox；② 紧身/贴甲区改骨骼蒙皮（伪物理）+ 自由下摆保留真物理。",
    ]
    summary_cn = (
        f"纯物理炼丹触发死锁止损（信号：{', '.join(signals)}；合法复试 {len(valid_fins)}/{len(fin_list)}，"
        f"原档 {a_tot:.2f} → 最优 {best_any:.2f}；主要冲突：{', '.join(conflicts) or '红线全灭'}）"
    )
    return {
        "alert": "STOP_PURE_SIM_DEADLOCK",
        "signals": signals,
        "deadlock_conflicts": conflicts,
        "structural_suspects": suspects,
        "top_gate_failures": top_fails,
        "authored_score": round(a_tot, 2),
        "best_valid_score": round(best_valid, 2) if valid_fins else None,
        "valid_finalists": len(valid_fins),
        "total_finalists": len(fin_list),
        "recommend_cancel_auto_writeback": True,
        "summary_cn": summary_cn,
        "next_steps_cn": next_steps,
    }


def run_compare_parts(
    parts_list: List[Path],
    cloth_name: str,
    clips_spec: str,
    exam_name: str,
    anim_dir: Path,
    skel_path: Optional[Path],
    profile: Dict[str, Any],
    clip_weights: Optional[Dict[str, float]],
    core_clips: Optional[List[str]],
    runner_exe: Path,
    blender_exe: Optional[Path],
    use_gpu: bool,
    gpu_preset: str,
    gpu_frame_stride: int,
    threads: int,
    extra_runner_args: List[str],
    out_dir: Path,
    batch_server_cls: Any,
    gpu_worker_fn: Callable[..., Tuple[Dict[str, Any], float]],
    semantic_bucket_fn: Callable[[str, str, str], Tuple[int, str, str]],
    anchor_idx: int = 0,
    vis_backend_req: str = "auto",
    gpu_max_particles: int = 1300,
) -> Dict[str, Any]:
    """Blind multi-version .partsbnd.dcx comparison under unified 60Hz (+ optional 14-cam OpenCL/Blender GPU) scoring (--compare-parts). [Antigravity]"""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_entries: List[Dict[str, Any]] = []
    vis_req = str(vis_backend_req or "auto").strip().lower()
    want_opencl = use_gpu and (vis_req in ("auto", "opencl"))
    used_vis_backends: List[str] = []

    with tempfile.TemporaryDirectory(prefix="cloth_compare_parts_") as tmp_s:
        tmp_root = Path(tmp_s)
        for idx, pp in enumerate(parts_list):
            if not pp.is_file():
                raise FileNotFoundError(f"Parts archive not found: {pp}")
            label = f"{idx+1}_{pp.parent.parent.name}_{pp.parent.name}_{pp.stem}" if pp.parent.name.lower() == "parts" else f"{idx+1}_{pp.parent.name}_{pp.stem}"
            tel: Optional[Dict[str, Any]] = None
            auth_meta: Dict[str, Any] = {}
            gvis_arg: Optional[Dict[str, Any]] = None

            if want_opencl:
                try:
                    with batch_server_cls(
                        runner_exe=runner_exe,
                        parts_path=pp,
                        cloth_name=cloth_name,
                        clips_spec=clips_spec,
                        anim_dir=anim_dir,
                        skel_path=skel_path,
                        radar_stride=1,
                        threads=threads,
                        use_gpu=True,
                        gpu_chunk=1,
                        gpu_max_particles=gpu_max_particles,
                        vis_enable=True,
                        vis_preset=gpu_preset,
                        vis_frame_stride=gpu_frame_stride,
                        extra_runner_args=extra_runner_args,
                    ) as srv_ocl:
                        vis_ready = (str(srv_ocl.ready_info.get("backend", "")) == "gpu_opencl") and bool(srv_ocl.ready_info.get("vis_opencl", False))
                        if vis_ready:
                            res_list, _ = srv_ocl.eval_batch(
                                [{"id": label, "overrides": None}],
                                strict_order=True,
                                emit_hits=True,
                                vis_cams=14,
                                vis_preset=gpu_preset,
                                vis_frame_stride=gpu_frame_stride,
                            )
                            tel = res_list[0]
                            auth_meta = srv_ocl.ready_info.get("authored") or {}
                            gv = tel.get("gpu_visibility")
                            if isinstance(gv, dict) and gv.get("ok"):
                                gvis_arg = gv
                                used_vis_backends.append("opencl_in_vram")
                except Exception as ex:
                    print(f"  [COMPARE WARN] OpenCL 14-cam unavailable for {label} ({ex}); falling back.", file=sys.stderr)
                    tel = None

            if tel is None:
                need_bl = use_gpu and (vis_req in ("auto", "blender")) and (blender_exe is not None)
                bdir = (tmp_root / f"base_{idx}") if need_bl else None
                cdir = (tmp_root / f"cand_{idx}") if need_bl else None
                with batch_server_cls(
                    runner_exe=runner_exe,
                    parts_path=pp,
                    cloth_name=cloth_name,
                    clips_spec=clips_spec,
                    anim_dir=anim_dir,
                    skel_path=skel_path,
                    radar_stride=1,
                    threads=threads,
                    export_base_dir=bdir,
                    use_gpu=False,
                    extra_runner_args=extra_runner_args,
                ) as srv:
                    spec: Dict[str, Any] = {"id": label, "overrides": None}
                    if cdir is not None:
                        spec["export_dir"] = str(cdir)
                    res_list, _ = srv.eval_batch([spec])
                    tel = res_list[0]
                    auth_meta = srv.ready_info.get("authored") or {}

                if need_bl and blender_exe is not None and bdir is not None and cdir is not None:
                    g_payload, _ = gpu_worker_fn(
                        blender_exe=blender_exe,
                        base_dir=bdir,
                        target_cloth=cloth_name,
                        manifest_cands=[{"id": label, "dir": str(cdir)}],
                        gpu_preset=gpu_preset,
                        gpu_frame_stride=gpu_frame_stride,
                        tmp_root=tmp_root / f"gpu_{idx}",
                    )
                    g_res = (g_payload.get("results") or {}).get(label)
                    if isinstance(g_res, dict) and g_res.get("ok"):
                        gvis_arg = g_res
                        used_vis_backends.append("blender_atlas")

            raw_entries.append({
                "index": idx,
                "label": label,
                "parts": str(pp),
                "telemetry": tel,
                "authored_meta": auth_meta,
                "gpu_visibility": gvis_arg,
            })

    anc_i = max(0, min(len(raw_entries) - 1, int(anchor_idx)))
    anchor_tel = raw_entries[anc_i]["telemetry"]
    anchor_gpu = raw_entries[anc_i]["gpu_visibility"]
    anchor_sm = _enrich_static_measure(raw_entries[anc_i]["authored_meta"])
    resolved_prof = scorer.resolve_profile_with_baseline(profile, authored_report=anchor_tel, static_measure=anchor_sm)

    scored_entries: List[Dict[str, Any]] = []
    for ent in raw_entries:
        tel_copy = dict(ent["telemetry"])
        if ent["index"] == anc_i:
            tel_copy["id"] = "authored"
        sc = scorer.score_candidate(
            tel_copy,
            resolved_prof,
            gpu_visibility=ent["gpu_visibility"],
            authored_overall=anchor_tel,
            authored_gpu=anchor_gpu,
            clip_weights=clip_weights,
            core_clips=core_clips,
            static_measure=_enrich_static_measure(ent["authored_meta"]) or anchor_sm,
        )
        rec = {
            "index": ent["index"],
            "label": ent["label"],
            "is_anchor": ent["index"] == anc_i,
            "parts": ent["parts"],
            "score": sc,
            "full_score": sc,
            "full_telemetry": ent["telemetry"],
            "gpu_visibility": ent["gpu_visibility"],
        }
        rec["diagnosis_top5"] = build_top5_diagnosis_cards(rec, ent["authored_meta"], semantic_bucket_fn, cloth_name)
        scored_entries.append(rec)

    ranked = sorted(scored_entries, key=lambda x: (not x["score"]["disqualified"], x["score"]["total_score"]), reverse=True)
    elapsed = round(time.perf_counter() - t0, 2)

    vis_label = (
        "/".join(sorted(set(used_vis_backends))) if used_vis_backends else "关闭"
    )
    # Print & save report
    lines = [
        f"# 多版本盲审横向对照报告 · `{cloth_name}`",
        "",
        f"- **生成时间**：{_dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}（耗时 `{elapsed:.1f} s`）",
        f"- **考卷**：{exam_name} | **评分卡**：{profile['name']} (`{profile['id']}`) | **14机位GPU**：`{vis_label}`",
        f"- **锚点基准**：`{raw_entries[anc_i]['label']}`",
        "",
        "| 排名 | 样本 | 总分 | 评级 | 防穿 | 飘逸 | 稳定 | 廓形 | 露肢率/P95(mm) | 动态面积P95/Max | 横向P99/撕裂 | 瞬跳Max | GPU均/峰 | 红线状态 |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    print(f"\n=== 多版本盲审结果 ({cloth_name} | {exam_name} | {elapsed:.1f}s) ===")
    for rank, rec in enumerate(ranked, 1):
        sc = rec["score"]
        d = sc["dimensions"]
        o = rec["full_telemetry"]["overall"]
        g = rec.get("gpu_visibility")
        g_s = f"{g['mean_vis_score']:.1f}/{g['peak_vis_score']:.0f}" if g else "-"
        gf = "；".join(sc["gate_failures"]) if sc["gate_failures"] else "通过"
        anc_mark = " (锚点)" if rec["is_anchor"] else ""
        lines.append(
            f"| **#{rank}** | `{rec['label']}`{anc_mark} | **{sc['total_score']:.2f}** | {sc['grade']} | "
            f"{d['anti_clip']:.1f} | {d['liveliness']:.1f} | {d['stability']:.1f} | {d['silhouette']:.1f} | "
            f"`{o.get('limb_exposure_ratio',0)*100:.1f}%/{o.get('limb_exposure_p95_mm',0):.1f}` | "
            f"`{o.get('dyn_area_p95_ratio',1):.2f}/{o.get('dyn_area_max_ratio',1):.2f}` | "
            f"`{o.get('ring_stretch_p99',1):.2f}/{o.get('ring_tear_ratio',0)*100:.1f}%` | "
            f"`{o.get('pop_max_mm',0):.0f}mm` | `{g_s}` | {gf} |"
        )
        print(
            f"  #{rank} {rec['label']:<28} total={sc['total_score']:6.2f} ({sc['grade']}) "
            f"[clip={d['anti_clip']:4.1f} live={d['liveliness']:4.1f} stab={d['stability']:4.1f} shape={d['silhouette']:4.1f}] "
            f"limb={o.get('limb_exposure_ratio',0)*100:4.1f}%/{o.get('limb_exposure_p95_mm',0):5.1f}mm "
            f"dynA={o.get('dyn_area_p95_ratio',1):.2f}/{o.get('dyn_area_max_ratio',1):.2f} GPU={g_s} | {gf}"
        )

    lines.extend(["", "## 各版本 Top 5 病灶归因卡", ""])
    for rec in ranked:
        lines.append(f"### `{rec['label']}`（总分 `{rec['score']['total_score']:.2f}`）")
        cards = rec.get("diagnosis_top5") or []
        if not cards:
            lines.append("- 未检出显著高危病灶。")
        else:
            for ci, card in enumerate(cards, 1):
                lines.append(
                    f"- **{ci}. [{card['cause']}]** `{card['clip']}` 第 **{card['frame']}** 帧 — {card['summary']} "
                    f"| 关联热点：`{card['hotspot_colliders']}`"
                )
        lines.append("")
    lines.append("*—— by Antigravity*")

    rep_path = out_dir / "compare_report.md"
    json_path = out_dir / "compare_results.json"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    json_path.write_text(
        json.dumps({"cloth": cloth_name, "exam": exam_name, "elapsed_s": elapsed, "ranked": ranked}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"  Report saved: {rep_path}")
    return {"report_path": str(rep_path), "json_path": str(json_path), "ranked": ranked}


# =============================================================================
# v3.8.0 M4: Multi-Domain Auto-Chained Optimization (--chain-domains) [Antigravity]
# =============================================================================

def _sha256_file_short(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:16]


def _sibling_lo_parts(parts_path: Path) -> Optional[Path]:
    name = parts_path.name
    if name.lower().endswith(".partsbnd.dcx") and not name.lower().endswith("_l.partsbnd.dcx"):
        lo = parts_path.with_name(name[:-len(".partsbnd.dcx")] + "_l.partsbnd.dcx")
        if lo.is_file():
            return lo
    return None


def probe_structure_domains(
    runner_exe: Path,
    parts_path: Path,
    extra_runner_args: List[str],
) -> Dict[str, Any]:
    """Run <1s ClothQaRunner --audit-structure to list all MeshSim cloth domains & geometry metrics."""
    cmd = [
        str(runner_exe),
        "--audit-structure",
        "--parts", str(parts_path),
    ] + list(extra_runner_args or [])
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        err = (r.stderr or r.stdout or "unknown error").strip()
        raise RuntimeError(f"--audit-structure failed (exit={r.returncode}): {err[-500:]}")
    raw = (r.stdout or "").strip()
    idx = raw.find("{")
    if idx < 0:
        raise RuntimeError(f"Unexpected --audit-structure output: {raw[:240]}")
    return json.loads(raw[idx:])


def _classify_chain_layer(dom: Dict[str, Any]) -> Tuple[int, str]:
    """Heuristic inner-to-outer layer tier (1=innermost .. 6=outermost/extremity)."""
    name = str(dom.get("ClothName", ""))
    nl = name.lower()
    span_mm = float(dom.get("ClothHeightSpanMm", 0.0))
    n_p = int(dom.get("NumParticles", 0))
    hem = dom.get("HemCoverageBudget") or {}
    is_closed = bool(hem.get("IsClosedHem", False))
    az = float(hem.get("AzimuthCoverage", 0.0))

    # Tier 6: Hair / ponytail / plumes (outermost extremities)
    if any(k in nl for k in ("ponytail", "hair", "braid", "plume", "feather", "tail")):
        return (6, "发辫/末梢饰物（最外层）")

    # Tier 5: Sleeves / belts / ribbons / straps
    if any(k in nl for k in ("sleeve", "cuff", "belt", "sash", "ribbon", "strap", "cord", "tassel")):
        return (5, "垂袖/腰带/飘带（附属外层）")

    # Tier 4: Shoulder cape / shawl / collar / scarf / hood
    if any(k in nl for k in ("shoulder", "shawl", "collar", "scarf", "neck", "stole", "hood")):
        return (4, "肩披/领巾（上身外层）")

    # Tier 1: Inner / under skirt or primary closed full-wrap skirt
    if any(k in nl for k in ("inner", "under", "lining", "underskirt")):
        return (1, "里层/内衬（贴身最内层）")
    if any(k in nl for k in ("midskirt", "mid_skirt", "overskirt", "apron", "tabard", "tasset", "loin")):
        return (2, "中层叠裙/围摆（中层）")
    if any(k in nl for k in ("skirt", "dress", "robe", "hakama")):
        if any(k in nl for k in ("outer", "over", "upper", "mid", "front", "side", "rear", "back")):
            return (2, "外/中层裙摆（中层）")
        if is_closed or az >= 0.65:
            return (1, "贴身闭环主长裙（核心里层）")
        return (2, "开放式裙摆（中层）")

    # Tier 3: Rear cape / cloak / mantle / long veil
    if any(k in nl for k in ("rearcape", "rear_cape", "backcape", "cape", "cloak", "mantle", "mant", "veil", "train")):
        return (3, "长披风/后纱（大外层）")

    # Fallback pure geometry classification for arbitrary custom names
    if is_closed and az >= 0.70:
        return (1 if span_mm >= 550.0 else 2, "几何闭环大围裹（推断里/中层）")
    if span_mm >= 600.0:
        return (3, "几何长垂片（推断外层披挂）")
    if span_mm >= 350.0 and n_p >= 60:
        return (4, "几何中短片（推断肩/中段外层）")
    return (5, "几何小件/条带（推断末梢外层）")


def order_chain_domains_auto(audit_domains: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Sort all MeshSim domains from innermost/body-hugging to outermost layers."""
    enriched: List[Dict[str, Any]] = []
    for d in audit_domains:
        tier, reason = _classify_chain_layer(d)
        hem = d.get("HemCoverageBudget") or {}
        enriched.append({
            "cloth_name": str(d.get("ClothName", "")),
            "layer_tier": tier,
            "layer_reason": reason,
            "is_closed_hem": bool(hem.get("IsClosedHem", False)),
            "azimuth_coverage": float(hem.get("AzimuthCoverage", 0.0)),
            "height_span_mm": float(d.get("ClothHeightSpanMm", 0.0)),
            "num_particles": int(d.get("NumParticles", 0)),
            "audit_status": str(d.get("Status", "PASS")),
            "audit_summary": str(d.get("SummaryCn", "")),
        })
    enriched.sort(
        key=lambda x: (
            x["layer_tier"],
            0 if x["is_closed_hem"] else 1,
            -round(x["azimuth_coverage"], 3),
            -round(x["height_span_mm"], 1),
            -x["num_particles"],
            x["cloth_name"].lower(),
        )
    )
    return enriched


def resolve_chain_domain_order(
    chain_spec: str,
    runner_exe: Path,
    parts_path: Path,
    extra_runner_args: List[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Resolve --chain-domains ('auto' or comma-separated domain names) against actual partsbnd domains."""
    audit_payload = probe_structure_domains(runner_exe, parts_path, extra_runner_args)
    raw_domains = audit_payload.get("domains") or []
    if not raw_domains:
        raise ValueError(f"No MeshSim cloth domains found in {parts_path}")

    auto_ordered = order_chain_domains_auto(raw_domains)
    by_lower = {d["cloth_name"].lower(): d for d in auto_ordered}
    spec = (chain_spec or "").strip()
    if not spec or spec.lower() == "auto":
        return auto_ordered, audit_payload

    chosen: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for tok in spec.split(","):
        t = tok.strip()
        if not t:
            continue
        key = t.lower()
        if key not in by_lower:
            avail = ", ".join(d["cloth_name"] for d in auto_ordered)
            raise ValueError(f"Domain '{t}' not found in {parts_path.name}. Available domains: {avail}")
        if key in seen:
            continue
        seen.add(key)
        item = dict(by_lower[key])
        item["layer_reason"] = f"显式指定顺序（参考层级: T{item['layer_tier']} {item['layer_reason']}）"
        chosen.append(item)
    if not chosen:
        raise ValueError("--chain-domains resolved to an empty domain list.")
    return chosen, audit_payload


def _apply_champion_and_verify(
    runner_exe: Path,
    candidates_json: Path,
    champion_rank: int,
    src_parts: Path,
    out_parts: Path,
    anim_dir: Path,
    skel_path: Optional[Path],
    verify_clips: str,
    sync_lo: bool,
    extra_runner_args: List[str],
    report_json: Path,
) -> Dict[str, Any]:
    """Safely write selected champion to an isolated copy via ClothQaRunner --apply-params and assert 0.0000mm parity."""
    if src_parts.resolve() == out_parts.resolve():
        raise ValueError("Refusing in-place overwrite of source .partsbnd.dcx!")
    src_sha_before = _sha256_file_short(src_parts)
    out_parts.parent.mkdir(parents=True, exist_ok=True)
    report_json.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(runner_exe),
        "--apply-params", str(candidates_json),
        "--champion", str(int(champion_rank)),
        "--parts", str(src_parts),
        "--out-parts", str(out_parts),
        "--anim-dir", str(anim_dir),
        "--verify-clips", str(verify_clips),
        "--out-json", str(report_json),
    ] + list(extra_runner_args or [])
    if sync_lo:
        cmd.append("--sync-lo")
    if skel_path is not None and skel_path.is_file():
        cmd.extend(["--skel", str(skel_path)])

    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    src_sha_after = _sha256_file_short(src_parts)
    if src_sha_before != src_sha_after:
        raise RuntimeError(f"CRITICAL: Source partsbnd SHA256 drifted during writeback ({src_sha_before} -> {src_sha_after})!")
    if r.returncode != 0:
        tail = (r.stderr or r.stdout or "unknown error").strip()[-600:]
        raise RuntimeError(f"--apply-params failed (exit={r.returncode}): {tail}")
    if not out_parts.is_file():
        raise RuntimeError(f"--apply-params succeeded but output file missing: {out_parts}")

    rep: Dict[str, Any] = {}
    if report_json.is_file():
        rep = json.loads(report_json.read_text(encoding="utf-8"))
    parity = rep.get("parity") or {}
    if not parity.get("checked"):
        raise RuntimeError(f"60Hz simulation parity check was not executed for {out_parts.name}")
    max_sim = float(parity.get("maxSimErrMm", 999.0))
    max_disp = float(parity.get("maxDispErrMm", 999.0))
    if max_sim >= 0.1 or max_disp >= 0.1:
        raise RuntimeError(f"Parity check out of tolerance: maxSim={max_sim:.4f}mm, maxDisp={max_disp:.4f}mm")

    lo_summary = rep.get("lo")
    lo_tex_audit = rep.get("lo_texture_audit")
    if isinstance(lo_tex_audit, dict) and str(lo_tex_audit.get("Status", "PASS")) != "PASS":
        print(f"  [LO_TEXTURE_AUDIT {lo_tex_audit.get('Status')}] {lo_tex_audit.get('SummaryCn', '')}")
    return {
        "ok": True,
        "champion_rank": int(champion_rank),
        "picked_label": str(rep.get("pickedLabel", f"#{champion_rank}")),
        "out_parts": str(out_parts),
        "out_sha16": _sha256_file_short(out_parts),
        "lo_synced": bool(lo_summary is not None),
        "lo_out_sha16": str((lo_summary or {}).get("outSha256", ""))[:16],
        "lo_texture_audit": lo_tex_audit,
        "max_sim_err_mm": max_sim,
        "max_disp_err_mm": max_disp,
        "verify_frames": int(parity.get("totalFrames", 0)),
        "elapsed_ms": int(rep.get("elapsedMs", 0)),
        "report_json": str(report_json),
    }


def _eval_domain_on_parts(
    runner_exe: Path,
    parts_path: Path,
    cloth_name: str,
    full_clips: str,
    anim_dir: Path,
    skel_path: Optional[Path],
    profile: Dict[str, Any],
    anchor_tel: Dict[str, Any],
    anchor_gpu: Optional[Dict[str, Any]],
    anchor_sm: Optional[Dict[str, Any]],
    clip_weights: Optional[Dict[str, float]],
    core_clips: Optional[List[str]],
    use_gpu_vis: bool,
    vis_backend_req: str,
    finals_backend_req: str,
    gpu_preset: str,
    gpu_frame_stride: int,
    gpu_max_particles: int,
    threads: int,
    extra_runner_args: List[str],
    blender_exe: Optional[Path],
    batch_server_cls: Any,
    gpu_worker_fn: Callable[..., Tuple[Dict[str, Any], float]],
) -> Dict[str, Any]:
    """Evaluate one domain's persisted state in `parts_path` under the exact finals scoring ruler. [Antigravity]"""
    fb_req = str(finals_backend_req or "auto").strip().lower()
    vb_req = str(vis_backend_req or "auto").strip().lower()
    want_gpu_phys = fb_req in ("auto", "gpu")
    want_opencl = use_gpu_vis and (vb_req in ("auto", "opencl")) and want_gpu_phys
    want_blender_only = use_gpu_vis and (vb_req == "blender")
    tel: Optional[Dict[str, Any]] = None
    gvis: Optional[Dict[str, Any]] = None
    backend_used = "cpu_16t"

    if want_gpu_phys and (not want_blender_only):
        try:
            with batch_server_cls(
                runner_exe=runner_exe,
                parts_path=parts_path,
                cloth_name=cloth_name,
                clips_spec=full_clips,
                anim_dir=anim_dir,
                skel_path=skel_path,
                radar_stride=1,
                threads=threads,
                use_gpu=True,
                gpu_chunk=1,
                gpu_max_particles=gpu_max_particles,
                vis_enable=want_opencl,
                vis_preset=gpu_preset,
                vis_frame_stride=gpu_frame_stride,
                extra_runner_args=extra_runner_args,
            ) as srv:
                vis_ready = (str(srv.ready_info.get("backend", "")) == "gpu_opencl") and bool(srv.ready_info.get("vis_opencl", False))
                if want_opencl and vis_ready:
                    res_list, _ = srv.eval_batch(
                        [{"id": "recheck", "overrides": None}],
                        strict_order=True,
                        emit_hits=True,
                        vis_cams=14,
                        vis_preset=gpu_preset,
                        vis_frame_stride=gpu_frame_stride,
                    )
                    tel = res_list[0]
                    gv = tel.get("gpu_visibility")
                    gvis = gv if (isinstance(gv, dict) and gv.get("ok")) else None
                    backend_used = "opencl_in_vram"
                elif not use_gpu_vis:
                    res_list, _ = srv.eval_batch(
                        [{"id": "recheck", "overrides": None}],
                        strict_order=True,
                    )
                    tel = res_list[0]
                    backend_used = str(srv.ready_info.get("backend", "gpu_no_vis"))
        except Exception as ex:
            print(f"    [RECHECK WARN] OpenCL GPU recheck unavailable for {cloth_name} ({ex}); falling back.", file=sys.stderr)
            tel = None

    # Fallback or explicit CPU / Blender-atlas path (respects --finals-backend & --vis-backend)
    if tel is None:
        with tempfile.TemporaryDirectory(prefix="cloth_chain_recheck_") as tmp_s:
            tmp_root = Path(tmp_s)
            need_bl = use_gpu_vis and (vb_req in ("auto", "blender")) and (blender_exe is not None)
            bdir = (tmp_root / "base") if need_bl else None
            cdir = (tmp_root / "cand") if need_bl else None
            use_gpu_export = want_gpu_phys and want_blender_only
            if use_gpu_export:
                try:
                    with batch_server_cls(
                        runner_exe=runner_exe,
                        parts_path=parts_path,
                        cloth_name=cloth_name,
                        clips_spec=full_clips,
                        anim_dir=anim_dir,
                        skel_path=skel_path,
                        radar_stride=1,
                        threads=threads,
                        export_base_dir=bdir,
                        use_gpu=True,
                        gpu_chunk=1,
                        gpu_max_particles=gpu_max_particles,
                        vis_enable=False,
                        extra_runner_args=extra_runner_args,
                    ) as srv_gexp:
                        spec_g: Dict[str, Any] = {"id": "recheck", "overrides": None}
                        if cdir is not None:
                            spec_g["export_dir"] = str(cdir)
                        res_list, _ = srv_gexp.eval_batch(
                            [spec_g],
                            strict_order=True,
                            emit_hits=need_bl,
                        )
                        tel = res_list[0]
                        backend_used = str(srv_gexp.ready_info.get("backend", "gpu_strict"))
                except Exception as ex:
                    print(f"    [RECHECK WARN] GPU export recheck failed for {cloth_name} ({ex}); using CPU 16T.", file=sys.stderr)
                    tel = None
            if tel is None:
                with batch_server_cls(
                    runner_exe=runner_exe,
                    parts_path=parts_path,
                    cloth_name=cloth_name,
                    clips_spec=full_clips,
                    anim_dir=anim_dir,
                    skel_path=skel_path,
                    radar_stride=1,
                    threads=threads,
                    export_base_dir=bdir,
                    use_gpu=False,
                    extra_runner_args=extra_runner_args,
                ) as srv_cpu:
                    spec: Dict[str, Any] = {"id": "recheck", "overrides": None}
                    if cdir is not None:
                        spec["export_dir"] = str(cdir)
                    res_list, _ = srv_cpu.eval_batch([spec])
                    tel = res_list[0]
                backend_used = "cpu_16t"
            if need_bl and blender_exe is not None and bdir is not None and cdir is not None:
                g_payload, _ = gpu_worker_fn(
                    blender_exe=blender_exe,
                    base_dir=bdir,
                    target_cloth=cloth_name,
                    manifest_cands=[{"id": "recheck", "dir": str(cdir)}],
                    gpu_preset=gpu_preset,
                    gpu_frame_stride=gpu_frame_stride,
                    tmp_root=tmp_root / "gpu",
                )
                g_res = (g_payload.get("results") or {}).get("recheck")
                if isinstance(g_res, dict) and g_res.get("ok"):
                    gvis = g_res
                    backend_used = f"{backend_used}+blender_atlas"

    resolved_prof = scorer.resolve_profile_with_baseline(
        profile, authored_report=anchor_tel, static_measure=anchor_sm
    )
    sc = scorer.score_candidate(
        tel,
        resolved_prof,
        gpu_visibility=gvis,
        authored_overall=anchor_tel,
        authored_gpu=anchor_gpu,
        clip_weights=clip_weights,
        core_clips=core_clips,
        static_measure=anchor_sm,
    )
    ov = tel.get("overall") or {}
    return {
        "cloth": cloth_name,
        "backend": backend_used,
        "total_score": float(sc["total_score"]),
        "grade": str(sc["grade"]),
        "disqualified": bool(sc["disqualified"]),
        "gate_failures": list(sc.get("gate_failures") or []),
        "dimensions": dict(sc.get("dimensions") or {}),
        "gpu_mean": round(float(gvis["mean_vis_score"]), 2) if gvis else None,
        "gpu_peak": round(float(gvis["peak_vis_score"]), 1) if gvis else None,
        "self_hit_frames": int(ov.get("self_hit_frames", 0)),
        "self_hit_area_cm2": round(float(ov.get("self_hit_area_cm2", 0.0)), 2),
        "telemetry": tel,
        "gpu_visibility": gvis,
        "score": sc,
    }


def _write_chain_progress(path: Optional[Path], stage: str, done: int, total: int, message: str) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "stage": stage,
                    "done": int(done),
                    "total": max(1, int(total)),
                    "pct": round(100.0 * min(done, max(1, total)) / max(1, total), 1),
                    "message": message,
                    "updated_at": _dt.datetime.now().strftime("%H:%M:%S"),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    except Exception:
        pass


def render_chain_summary_markdown(summary: Dict[str, Any]) -> str:
    """Render human- and AI-readable multi-domain chained optimization report (`chain_summary.md`)."""
    meta = summary["meta"]
    steps = summary.get("steps") or []
    st_cn = {
        "completed": "全部棒次完成",
        "stopped_on_regression": "触发防回退门禁 · 已安全停机保留上一棒干净副本",
        "stopped_on_deadlock": "触发纯物理死锁止损 · 已禁止自动写回并保留上一棒干净副本",
        "failed": "运行中断",
    }.get(summary.get("status", ""), str(summary.get("status", "")))

    lines: List[str] = [
        f"# 多层布料自动串联接力汇总报告 (`v3.8.0 --chain-domains`)",
        "",
        f"- **最终状态**：**{st_cn}**（总耗时 `{meta['elapsed_s']:.1f} s`）",
        f"- **生成时间**：{meta['created_at']}",
        f"- **原始源包（全程只读）**：`{meta['source_parts']}`（前/后 SHA16: `{meta['source_hi_sha16_before']}` → `{meta['source_hi_sha16_after']}`，**{'零变动 ✓' if meta['source_unchanged'] else '异常变动!'}**）",
    ]
    if meta.get("source_lo_sha16_before"):
        lines.append(
            f"- **原始远景 LO 包（全程只读）**：前/后 SHA16 `{meta['source_lo_sha16_before']}` → `{meta['source_lo_sha16_after']}`（**{'零变动 ✓' if meta['source_lo_unchanged'] else '异常变动!'}**）"
        )
    lines.extend([
        f"- **考卷与引擎**：{meta['exam_name']} | 主选冠军 `#{meta['primary_champion']}` | 防回退阈值 `-{meta['max_drop']:.2f}` 分 | 回退策略 `{meta['on_regress']}` | 棒前校准 `{'开' if meta['calibrate_each'] else '关'}`",
        f"- **执行顺序（{len(meta['domain_plan'])} 域 · `{meta['chain_spec']}`）**：`{' -> '.join(d['cloth_name'] for d in meta['domain_plan'])}`",
    ])
    if summary.get("final_me3_dir"):
        lines.append(
            f"- **独立 ME3 最终产物目录**：`{summary['final_me3_dir']}`"
            f"（HI `{summary.get('final_hi_sha16', '-')}` / LO `{'已同步 ' + summary.get('final_lo_sha16', '') if summary.get('final_lo_synced') else '无LO档'}`）"
        )

    lines.extend([
        "",
        "## 1. 棒次排序与层级规划",
        "",
        "| 棒次 | 布料域 | 层级 | 垂长(mm) | 粒子数 | 闭环/覆盖 | 排序依据 |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :--- |",
    ])
    for idx, d in enumerate(meta["domain_plan"], 1):
        cl = f"{'闭环' if d['is_closed_hem'] else '开放'} ({d['azimuth_coverage']*100:.0f}%)"
        lines.append(
            f"| 第 {idx} 棒 | `{d['cloth_name']}` | T{d['layer_tier']} | `{d['height_span_mm']:.0f}` | `{d['num_particles']}` | {cl} | {d['layer_reason']} |"
        )

    lines.extend([
        "",
        "## 2. 各棒炼丹、60Hz 对账与防回退结果总表",
        "",
        "| 棒次 | 布料域 | 状态 | 锁定冠军 | 开炼前→锁定总分 | GPU均/峰 | 自穿模(帧/cm²) | 60Hz对账(Sim/Disp) | LO同步 | 耗时 |",
        "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for st in steps:
        st_tag = {
            "locked": "✅ 锁定",
            "locked_fallback_c1": "⚠️ 切#1锁定",
            "locked_with_regress_warn": "⚠️ 告警保留",
            "stopped_on_regression": "🛑 回退停机",
            "stopped_on_deadlock": "🛑 死锁止损",
        }.get(st["status"], st["status"])
        wb = st.get("accepted_writeback") or {}
        parity_s = f"`{wb.get('max_sim_err_mm', 0):.4f}/{wb.get('max_disp_err_mm', 0):.4f}mm`" if wb else "-"
        lo_s = "✓" if wb.get("lo_synced") else "-"
        ch_s = f"#{st['accepted_champion_rank']} (`{st.get('accepted_cand_id', '')}`)" if st.get("accepted_champion_rank") else "-"
        g_s = f"{st['locked_gpu_mean']:.1f}/{st['locked_gpu_peak']:.0f}" if st.get("locked_gpu_mean") is not None else "-"
        sh_s = f"{st.get('locked_self_hit_frames', 0)}f / {st.get('locked_self_hit_area_cm2', 0.0):.1f}"
        sc_s = f"`{st['before_score']:.2f}` → **`{st['locked_score']:.2f}`** ({st.get('locked_grade', '-')})" if st.get("locked_score") is not None else f"`{st['before_score']:.2f}` → -"
        lines.append(
            f"| 第 {st['step_index']} 棒 | `{st['cloth']}` | {st_tag} | {ch_s} | {sc_s} | `{g_s}` | `{sh_s}` | {parity_s} | {lo_s} | `{st['elapsed_s']:.1f}s` |"
        )

    lines.extend(["", "## 3. 前序已锁定域防回退复查明细", ""])
    any_rc = False
    for st in steps:
        atts = st.get("attempts") or []
        for att in atts:
            rcs = att.get("rechecks") or []
            if not rcs:
                continue
            any_rc = True
            verdict = "🛑 触发回退" if att.get("regressed") else "✅ 全部通过"
            lines.append(f"### 第 {st['step_index']} 棒 `{st['cloth']}` · 试写冠军 `#{att['champion_rank']}` (`{att['cand_id']}`) — {verdict}")
            lines.append("")
            lines.append("| 前序已锁定域 | 锁定时基线分 | 复查得分 | 变化量 | 红线状态 | 结论 |")
            lines.append("| :--- | :---: | :---: | :---: | :--- | :---: |")
            for rc in rcs:
                gf = "；".join(rc.get("gate_failures") or []) or "通过"
                ok_tag = "🛑 回退" if rc.get("regressed") else "✅ 稳定"
                lines.append(
                    f"| `{rc['cloth']}` | `{rc['locked_score']:.2f}` | `{rc['recheck_score']:.2f}` | `{rc['delta']:+.2f}` | {gf} | {ok_tag} |"
                )
            lines.append("")
    if not any_rc:
        lines.append("- 仅执行 1 棒或尚无前序已锁定域需要复查。")
        lines.append("")

    if summary.get("stop_reason"):
        stop_label = "纯物理死锁止损原因" if summary.get("status") == "stopped_on_deadlock" else "防回退停机原因"
        lines.extend([
            "## 4. 停机保护说明",
            "",
            f"> **{stop_label}**：{summary['stop_reason']}",
            "> 最终 ME3 目录已保留停机前上一棒通过全部复查的干净副本，请优先核查对应棒次的 `review_summary.md`。",
            "",
        ])

    lines.append("*—— by Antigravity*")
    return "\n".join(lines) + "\n"


def run_chain_domains(
    args: Any,
    runner_exe: Path,
    anim_dir: Path,
    skel_path: Optional[Path],
    exam_name: str,
    short_clips: str,
    full_clips: str,
    clip_weights: Optional[Dict[str, float]],
    core_clips: Optional[List[str]],
    blender_exe: Optional[Path],
    use_gpu: bool,
    extra_runner_args: List[str],
    out_dir: Path,
    prog_path: Optional[Path],
    run_opt_fn: Callable[[Any], Dict[str, Any]],
    batch_server_cls: Any,
    gpu_worker_fn: Callable[..., Tuple[Dict[str, Any], float]],
    semantic_bucket_fn: Callable[[str, str, str], Tuple[int, str, str]],
    resolve_active_knobs_fn: Callable[[Dict[str, Any]], List[str]],
) -> Dict[str, Any]:
    """Run multi-domain inner-to-outer chained optimization with 0.0000mm writeback & anti-regression gating."""
    t_all = time.perf_counter()
    src_parts = Path(args.parts).resolve()
    if not src_parts.is_file():
        raise FileNotFoundError(f"Parts archive not found: {src_parts}")
    src_lo = _sibling_lo_parts(src_parts)
    src_hi_sha_before = _sha256_file_short(src_parts)
    src_lo_sha_before = _sha256_file_short(src_lo) if src_lo else ""

    out_dir.mkdir(parents=True, exist_ok=True)
    chain_spec = str(getattr(args, "chain_domains", "auto") or "auto").strip()
    primary_rank = max(1, min(3, int(getattr(args, "chain_champion", 2))))
    max_drop = float(getattr(args, "chain_max_drop", 1.5))
    on_regress = str(getattr(args, "chain_on_regress", "try1_then_stop") or "try1_then_stop").strip().lower()
    calibrate_each = bool(getattr(args, "chain_calibrate", False))
    sync_lo = not bool(getattr(args, "chain_no_sync_lo", False))
    verify_clips = str(getattr(args, "chain_verify_clips", "a000_020300:1,a000_026260:1") or "a000_020300:1,a000_026260:1")
    vis_backend_req = str(getattr(args, "vis_backend", "auto") or "auto").strip().lower()
    finals_backend_req = str(getattr(args, "finals_backend", "auto") or "auto").strip().lower()

    _write_chain_progress(prog_path, "chain_init", 0, 1, "正在执行 <1s 结构探测并规划多域接力顺序...")
    domain_plan, _audit_payload = resolve_chain_domain_order(chain_spec, runner_exe, src_parts, extra_runner_args)
    n_steps = len(domain_plan)
    print(f"\n[v3.8 CHAIN] domains={n_steps} ({chain_spec}) -> {' -> '.join(d['cloth_name'] for d in domain_plan)}")
    print(f"  policy: primary=#{primary_rank} | max_drop=-{max_drop:.2f} | on_regress={on_regress} | sync_lo={sync_lo} | calibrate={calibrate_each}")

    current_parts = src_parts
    locked_domains: List[Dict[str, Any]] = []
    step_records: List[Dict[str, Any]] = []
    overall_status = "completed"
    stop_reason = ""
    user_pdir = Path(args.user_profiles_dir) if getattr(args, "user_profiles_dir", "") else None

    for step_idx, dom in enumerate(domain_plan, 1):
        t_step = time.perf_counter()
        cloth_name = dom["cloth_name"]
        safe_c = "".join(c if (c.isalnum() or c in "_-") else "_" for c in cloth_name)
        step_dir = out_dir / f"step_{step_idx:02d}_{safe_c}"
        step_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n========== [CHAIN {step_idx}/{n_steps}] {cloth_name} (T{dom['layer_tier']} · {dom['layer_reason']}) ==========")
        _write_chain_progress(prog_path, "chain_opt", step_idx - 1, n_steps, f"第 {step_idx}/{n_steps} 棒 · {cloth_name}：正在自动炼丹...")

        # Resolve profile (explicit global profile only if 1-domain; multi-domain auto-recommends per cloth)
        explicit_prof = str(getattr(args, "profile", "") or "").strip()
        if explicit_prof and n_steps > 1 and step_idx == 1:
            print(f"  [CHAIN INFO] Multi-domain mode ({n_steps} domains): ignoring global --profile '{explicit_prof}' and auto-recommending per domain.")
        prof_id = explicit_prof if (explicit_prof and n_steps == 1) else scorer.recommend_profile_id(cloth_name)
        step_profile = scorer.load_profile(prof_id, user_dir=user_pdir)
        step_profile_arg = prof_id

        # Optional pre-step model calibration
        cal_info: Optional[Dict[str, Any]] = None
        if calibrate_each:
            _write_chain_progress(prog_path, "chain_calibrate", step_idx - 1, n_steps, f"第 {step_idx}/{n_steps} 棒 · {cloth_name}：正在量体校准评分卡...")
            cal_dir = step_dir / "calibration"
            cal_info = run_calibrate_profile(
                runner_exe=runner_exe,
                parts_path=current_parts,
                cloth_name=cloth_name,
                clips_spec=short_clips,
                exam_name=exam_name,
                anim_dir=anim_dir,
                skel_path=skel_path,
                base_profile=step_profile,
                out_dir=cal_dir,
                threads=args.threads,
                extra_runner_args=extra_runner_args,
                batch_server_cls=batch_server_cls,
                semantic_bucket_fn=semantic_bucket_fn,
                resolve_active_knobs_fn=resolve_active_knobs_fn,
            )
            step_profile_arg = str(cal_info["profile_path"])
            step_profile = scorer.load_profile(step_profile_arg, user_dir=user_pdir)
            if cal_info.get("feasibility_alert") == "STOP_PURE_SIM_DEADLOCK":
                dl_cal = cal_info.get("deadlock_report") or {}
                step_status = "stopped_on_deadlock"
                overall_status = "stopped_on_deadlock"
                stop_reason = (
                    f"第 {step_idx} 棒 `{cloth_name}` 棒前校准触发纯物理死锁止损（{dl_cal.get('summary_cn', '')}），"
                    f"已跳过炼丹与自动写回并保留前 {step_idx - 1} 棒干净副本。"
                )
                print(f"  [DEADLOCK STOP] {stop_reason}")
                step_records.append({
                    "step_index": step_idx,
                    "cloth": cloth_name,
                    "layer_tier": dom["layer_tier"],
                    "status": step_status,
                    "step_dir": str(step_dir),
                    "candidates_json": None,
                    "calibration_profile": cal_info["profile_path"],
                    "feasibility_alert": "STOP_PURE_SIM_DEADLOCK",
                    "deadlock_report": dl_cal,
                    "before_score": round(float((cal_info.get("authored_score") or {}).get("total_score", 0.0)), 2),
                    "locked_score": None,
                    "locked_grade": None,
                    "locked_gpu_mean": None,
                    "locked_gpu_peak": None,
                    "locked_self_hit_frames": 0,
                    "locked_self_hit_area_cm2": 0.0,
                    "accepted_champion_rank": None,
                    "accepted_cand_id": None,
                    "accepted_writeback": None,
                    "attempts": [],
                    "elapsed_s": round(time.perf_counter() - t_step, 2),
                })
                break

        # Build isolated args for this single-domain optimization step
        step_args = copy.copy(args)
        step_args.parts = str(current_parts)
        step_args.cloth = cloth_name
        step_args.profile = step_profile_arg
        step_args.out_dir = str(step_dir)
        step_args.progress_json = str(step_dir / "_progress.json")
        step_args.chain_domains = ""
        step_args.compare_parts = ""
        step_args.calibrate_profile = False

        opt_payload = run_opt_fn(step_args)
        cand_json_path = step_dir / "candidates.json"
        champions = opt_payload.get("champions") or []
        auth_base = opt_payload.get("authored_baseline") or {}
        before_score = float((auth_base.get("full_score") or {}).get("total_score", 0.0))
        anchor_tel = auth_base.get("full_telemetry") or {}
        anchor_gpu = auth_base.get("gpu_visibility")
        anchor_sm = _enrich_static_measure((opt_payload.get("meta") or {}).get("authored_meta"))

        if opt_payload.get("feasibility_alert") == "STOP_PURE_SIM_DEADLOCK":
            dl_opt = opt_payload.get("deadlock_report") or {}
            step_status = "stopped_on_deadlock"
            overall_status = "stopped_on_deadlock"
            stop_reason = (
                f"第 {step_idx} 棒 `{cloth_name}` 炼丹复试触发纯物理死锁止损（{dl_opt.get('summary_cn', '')}），"
                f"已禁止自动写回 #{primary_rank} 并保留前 {step_idx - 1} 棒干净副本。"
            )
            print(f"  [DEADLOCK STOP] {stop_reason}")
            step_records.append({
                "step_index": step_idx,
                "cloth": cloth_name,
                "layer_tier": dom["layer_tier"],
                "status": step_status,
                "step_dir": str(step_dir),
                "candidates_json": str(cand_json_path),
                "calibration_profile": cal_info["profile_path"] if cal_info else None,
                "feasibility_alert": "STOP_PURE_SIM_DEADLOCK",
                "deadlock_report": dl_opt,
                "before_score": round(before_score, 2),
                "locked_score": None,
                "locked_grade": None,
                "locked_gpu_mean": None,
                "locked_gpu_peak": None,
                "locked_self_hit_frames": 0,
                "locked_self_hit_area_cm2": 0.0,
                "accepted_champion_rank": None,
                "accepted_cand_id": None,
                "accepted_writeback": None,
                "attempts": [],
                "elapsed_s": round(time.perf_counter() - t_step, 2),
            })
            break

        # Determine champion ranks to try (primary, then #1 safe fallback if distinct)
        champ_by_rank = {int(c.get("champion_rank", 0)): c for c in champions}
        primary_ch = champ_by_rank.get(primary_rank) or (champions[0] if champions else None)
        if primary_ch is None:
            raise RuntimeError(f"Step {step_idx} ({cloth_name}) produced no champions.")
        ranks_to_try: List[int] = [int(primary_ch.get("champion_rank", primary_rank))]
        if on_regress != "stop" and 1 in champ_by_rank and ranks_to_try[0] != 1:
            if str(champ_by_rank[1].get("id", "")) != str(primary_ch.get("id", "")):
                ranks_to_try.append(1)

        attempts: List[Dict[str, Any]] = []
        accepted_attempt: Optional[Dict[str, Any]] = None
        step_status = "locked"

        for att_i, rank_try in enumerate(ranks_to_try):
            ch_obj = champ_by_rank[rank_try]
            cand_id = str(ch_obj.get("id", f"c{rank_try}"))
            wb_sub = step_dir / ("parts" if att_i == 0 else f"fallback_c{rank_try}_parts")
            out_parts_try = wb_sub / src_parts.name
            wb_rep_json = step_dir / f"writeback_c{rank_try}.json"

            _write_chain_progress(
                prog_path, "chain_writeback", step_idx - 1, n_steps,
                f"第 {step_idx}/{n_steps} 棒 · {cloth_name}：写回冠军 #{rank_try} ({cand_id}) 并执行 60Hz 对账..."
            )
            wb_res = _apply_champion_and_verify(
                runner_exe=runner_exe,
                candidates_json=cand_json_path,
                champion_rank=rank_try,
                src_parts=current_parts,
                out_parts=out_parts_try,
                anim_dir=anim_dir,
                skel_path=skel_path,
                verify_clips=verify_clips,
                sync_lo=sync_lo,
                extra_runner_args=extra_runner_args,
                report_json=wb_rep_json,
            )
            print(
                f"  [WRITEBACK #{rank_try} {cand_id}] parity=PASS "
                f"(sim={wb_res['max_sim_err_mm']:.4f}mm, disp={wb_res['max_disp_err_mm']:.4f}mm, lo={wb_res['lo_synced']})"
            )

            # Anti-regression recheck on all previously locked domains
            rechecks: List[Dict[str, Any]] = []
            regress_reasons: List[str] = []
            if locked_domains:
                _write_chain_progress(
                    prog_path, "chain_recheck", step_idx - 1, n_steps,
                    f"第 {step_idx}/{n_steps} 棒 · {cloth_name}：正在复查前序 {len(locked_domains)} 个已锁定域防回退..."
                )
            for ld in locked_domains:
                rc_eval = _eval_domain_on_parts(
                    runner_exe=runner_exe,
                    parts_path=out_parts_try,
                    cloth_name=ld["cloth"],
                    full_clips=full_clips,
                    anim_dir=anim_dir,
                    skel_path=skel_path,
                    profile=ld["profile"],
                    anchor_tel=ld["anchor_tel"],
                    anchor_gpu=ld["anchor_gpu"],
                    anchor_sm=ld["anchor_sm"],
                    clip_weights=clip_weights,
                    core_clips=core_clips,
                    use_gpu_vis=use_gpu,
                    vis_backend_req=vis_backend_req,
                    finals_backend_req=finals_backend_req,
                    gpu_preset=args.gpu_preset,
                    gpu_frame_stride=args.gpu_frame_stride,
                    gpu_max_particles=int(getattr(args, "gpu_max_particles", 1300)),
                    threads=args.threads,
                    extra_runner_args=extra_runner_args,
                    blender_exe=blender_exe,
                    batch_server_cls=batch_server_cls,
                    gpu_worker_fn=gpu_worker_fn,
                )
                delta = round(rc_eval["total_score"] - ld["locked_score"], 2)
                new_disq = bool(rc_eval["disqualified"]) and (not bool(ld["locked_disqualified"]))
                is_reg = (delta < -max_drop) or new_disq
                rc_entry = {
                    "cloth": ld["cloth"],
                    "locked_score": round(ld["locked_score"], 2),
                    "recheck_score": round(rc_eval["total_score"], 2),
                    "delta": delta,
                    "disqualified": bool(rc_eval["disqualified"]),
                    "gate_failures": rc_eval["gate_failures"],
                    "gpu_mean": rc_eval["gpu_mean"],
                    "gpu_peak": rc_eval["gpu_peak"],
                    "regressed": is_reg,
                }
                rechecks.append(rc_entry)
                if is_reg:
                    reason_s = f"{ld['cloth']}: {ld['locked_score']:.2f} -> {rc_eval['total_score']:.2f} ({delta:+.2f})"
                    if new_disq:
                        reason_s += f" [新增失格: {'; '.join(rc_eval['gate_failures'])}]"
                    regress_reasons.append(reason_s)
                print(
                    f"    [RECHECK {ld['cloth']}] {ld['locked_score']:.2f} -> {rc_eval['total_score']:.2f} "
                    f"({delta:+.2f}) | {'REGRESSED!' if is_reg else 'OK'}"
                )

            att_rec = {
                "champion_rank": rank_try,
                "cand_id": cand_id,
                "writeback": wb_res,
                "rechecks": rechecks,
                "regressed": bool(regress_reasons),
                "regress_reasons": regress_reasons,
            }
            attempts.append(att_rec)
            if not regress_reasons:
                accepted_attempt = att_rec
                step_status = "locked" if att_i == 0 else "locked_fallback_c1"
                break
            if att_i + 1 < len(ranks_to_try):
                print(f"  [ANTI-REGRESS] #{rank_try} triggered regression ({'; '.join(regress_reasons)}) -> switching to #1 safe champion...")

        if accepted_attempt is None:
            if on_regress == "try1_then_keep":
                # Keep the attempt with smallest worst drop
                accepted_attempt = max(
                    attempts,
                    key=lambda a: min((r["delta"] for r in a["rechecks"]), default=0.0),
                )
                step_status = "locked_with_regress_warn"
                print(f"  [ANTI-REGRESS WARN] All candidates regressed; keeping #{accepted_attempt['champion_rank']} per try1_then_keep.")
            else:
                step_status = "stopped_on_regression"
                overall_status = "stopped_on_regression"
                last_reasons = "; ".join(attempts[-1]["regress_reasons"])
                stop_reason = f"第 {step_idx} 棒 `{cloth_name}` 试写 {', '.join('#' + str(a['champion_rank']) for a in attempts)} 均导致前序已锁定域回退（{last_reasons}），已按 `{on_regress}` 策略安全停机并保留前 {step_idx - 1} 棒干净副本。"
                print(f"  [ANTI-REGRESS STOP] {stop_reason}")
                step_records.append({
                    "step_index": step_idx,
                    "cloth": cloth_name,
                    "layer_tier": dom["layer_tier"],
                    "status": step_status,
                    "step_dir": str(step_dir),
                    "candidates_json": str(cand_json_path),
                    "calibration_profile": cal_info["profile_path"] if cal_info else None,
                    "before_score": round(before_score, 2),
                    "locked_score": None,
                    "locked_grade": None,
                    "locked_gpu_mean": None,
                    "locked_gpu_peak": None,
                    "locked_self_hit_frames": 0,
                    "locked_self_hit_area_cm2": 0.0,
                    "accepted_champion_rank": None,
                    "accepted_cand_id": None,
                    "accepted_writeback": None,
                    "attempts": attempts,
                    "elapsed_s": round(time.perf_counter() - t_step, 2),
                })
                break

        # Accepted! Measure locked score on the persisted output parts under the exact recheck ruler
        accepted_parts = Path(accepted_attempt["writeback"]["out_parts"])
        locked_eval = _eval_domain_on_parts(
            runner_exe=runner_exe,
            parts_path=accepted_parts,
            cloth_name=cloth_name,
            full_clips=full_clips,
            anim_dir=anim_dir,
            skel_path=skel_path,
            profile=step_profile,
            anchor_tel=anchor_tel,
            anchor_gpu=anchor_gpu,
            anchor_sm=anchor_sm,
            clip_weights=clip_weights,
            core_clips=core_clips,
            use_gpu_vis=use_gpu,
            vis_backend_req=vis_backend_req,
            gpu_preset=args.gpu_preset,
            gpu_frame_stride=args.gpu_frame_stride,
            gpu_max_particles=int(getattr(args, "gpu_max_particles", 1300)),
            threads=args.threads,
            extra_runner_args=extra_runner_args,
            blender_exe=blender_exe,
            batch_server_cls=batch_server_cls,
            gpu_worker_fn=gpu_worker_fn,
        )
        locked_domains.append({
            "cloth": cloth_name,
            "step_index": step_idx,
            "profile": step_profile,
            "anchor_tel": anchor_tel,
            "anchor_gpu": anchor_gpu,
            "anchor_sm": anchor_sm,
            "locked_score": locked_eval["total_score"],
            "locked_grade": locked_eval["grade"],
            "locked_disqualified": locked_eval["disqualified"],
            "locked_gpu_mean": locked_eval["gpu_mean"],
            "locked_gpu_peak": locked_eval["gpu_peak"],
        })
        current_parts = accepted_parts
        step_records.append({
            "step_index": step_idx,
            "cloth": cloth_name,
            "layer_tier": dom["layer_tier"],
            "status": step_status,
            "step_dir": str(step_dir),
            "candidates_json": str(cand_json_path),
            "calibration_profile": cal_info["profile_path"] if cal_info else None,
            "before_score": round(before_score, 2),
            "locked_score": round(locked_eval["total_score"], 2),
            "locked_grade": locked_eval["grade"],
            "locked_gpu_mean": locked_eval["gpu_mean"],
            "locked_gpu_peak": locked_eval["gpu_peak"],
            "locked_self_hit_frames": locked_eval["self_hit_frames"],
            "locked_self_hit_area_cm2": locked_eval["self_hit_area_cm2"],
            "accepted_champion_rank": accepted_attempt["champion_rank"],
            "accepted_cand_id": accepted_attempt["cand_id"],
            "accepted_writeback": accepted_attempt["writeback"],
            "attempts": attempts,
            "elapsed_s": round(time.perf_counter() - t_step, 2),
        })
        _write_chain_progress(
            prog_path, "chain_step_done", step_idx, n_steps,
            f"第 {step_idx}/{n_steps} 棒 · {cloth_name} 已锁定 (#{accepted_attempt['champion_rank']} · {locked_eval['total_score']:.2f}分)"
        )

    # Assemble final isolated ME3 test directory from last accepted clean state
    final_me3_dir: Optional[Path] = None
    final_hi_path: Optional[Path] = None
    final_hi_sha16 = ""
    final_lo_synced = False
    final_lo_sha16 = ""
    if locked_domains and current_parts.resolve() != src_parts.resolve():
        final_me3_dir = out_dir / "me3_final"
        final_parts_dir = final_me3_dir / "parts"
        final_parts_dir.mkdir(parents=True, exist_ok=True)
        final_hi_path = final_parts_dir / src_parts.name
        shutil.copy2(current_parts, final_hi_path)
        final_hi_sha16 = _sha256_file_short(final_hi_path)
        cur_lo = _sibling_lo_parts(current_parts)
        if cur_lo is not None and cur_lo.is_file():
            final_lo_path = final_parts_dir / cur_lo.name
            shutil.copy2(cur_lo, final_lo_path)
            final_lo_synced = True
            final_lo_sha16 = _sha256_file_short(final_lo_path)
        me3_text = (
            'profileVersion = "v1"\n'
            'start_online = false\n\n'
            '[[supports]]\n'
            'game = "nightreign"\n\n'
            '[[packages]]\n'
            f'id = "cloth-qa-chain-{out_dir.name}"\n'
            'path = "."\n'
            'enabled = true\n'
        )
        (final_me3_dir / "me3_chain_final.me3").write_text(me3_text, encoding="utf-8")

    # Verify original source parts SHA256 never drifted
    src_hi_sha_after = _sha256_file_short(src_parts)
    src_lo_sha_after = _sha256_file_short(src_lo) if src_lo else ""
    src_unchanged = (src_hi_sha_before == src_hi_sha_after)
    src_lo_unchanged = (src_lo_sha_before == src_lo_sha_after)
    if not src_unchanged or not src_lo_unchanged:
        raise RuntimeError("CRITICAL: Source .partsbnd.dcx SHA256 changed during --chain-domains!")

    elapsed_all = round(time.perf_counter() - t_all, 2)
    summary: Dict[str, Any] = {
        "schema_version": 1,
        "kind": "cloth_qa_chain_run",
        "status": overall_status,
        "stop_reason": stop_reason,
        "meta": {
            "created_at": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "source_parts": str(src_parts),
            "source_hi_sha16_before": src_hi_sha_before,
            "source_hi_sha16_after": src_hi_sha_after,
            "source_unchanged": src_unchanged,
            "source_lo_sha16_before": src_lo_sha_before,
            "source_lo_sha16_after": src_lo_sha_after,
            "source_lo_unchanged": src_lo_unchanged,
            "chain_spec": chain_spec,
            "domain_plan": domain_plan,
            "exam_name": exam_name,
            "primary_champion": primary_rank,
            "max_drop": max_drop,
            "on_regress": on_regress,
            "calibrate_each": calibrate_each,
            "sync_lo": sync_lo,
            "elapsed_s": elapsed_all,
            "out_dir": str(out_dir),
        },
        "steps": step_records,
        "locked_count": len(locked_domains),
        "total_planned": n_steps,
        "final_me3_dir": str(final_me3_dir) if final_me3_dir else "",
        "final_parts": str(final_hi_path) if final_hi_path else "",
        "final_hi_sha16": final_hi_sha16,
        "final_lo_synced": final_lo_synced,
        "final_lo_sha16": final_lo_sha16,
    }

    sum_json_path = out_dir / "chain_summary.json"
    sum_md_path = out_dir / "chain_summary.md"
    sum_json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    sum_md_path.write_text(render_chain_summary_markdown(summary), encoding="utf-8")
    _write_chain_progress(
        prog_path, "done", n_steps, n_steps,
        f"多域接力{('完成' if overall_status == 'completed' else '已安全停机')}（锁定 {len(locked_domains)}/{n_steps} 域 · {elapsed_all:.1f} s）"
    )
    print(f"\n[v3.8 CHAIN DONE] status={overall_status} | locked={len(locked_domains)}/{n_steps} | total={elapsed_all:.1f}s -> {sum_md_path}")
    return summary
# [Antigravity]
