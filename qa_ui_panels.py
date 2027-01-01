"""Simplified Blender 5.2 N-Panel UI for Nightreign Cloth QA Workshop.

Splits all bpy.types.Panel definitions out of load_qa_blender.py into a clean
4-panel + 4-collapsed-subpanel layout without modifying any physics, OpenCL,
or CLI optimization logic.
"""
from __future__ import annotations

from pathlib import Path
import bpy


_HOST = None


def bind_host(host_module) -> None:
    """Inject load_qa_blender module reference to avoid circular imports."""
    global _HOST
    _HOST = host_module


def _h():
    if _HOST is None:
        raise RuntimeError("qa_ui_panels.bind_host() must be called before drawing panels")
    return _HOST


# ===================== Panel 1: Main Control =====================

class QA_PT_main_control(bpy.types.Panel):
    bl_label = "看片主控"
    bl_idname = "QA_PT_main_control"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Cloth QA"
    bl_order = 0

    def draw(self, context):
        h = _h()
        layout = self.layout
        scene = context.scene
        wm = context.window_manager
        state = h._QA_CACHE.get(scene.name)

        # Disk vs memory version mismatch warning
        disk_warn = h._check_disk_version_mismatch()
        if disk_warn:
            wbox = layout.box()
            wbox.alert = True
            wbox.label(text=disk_warn, icon="ERROR")

        # Prominent Optuna missing banner (zero footprint once installed)
        env = h.check_runtime_env()
        if not env.get("optuna_ok"):
            obox = layout.box()
            orow = obox.row(align=True)
            orow.alert = True
            orow.label(text="未安装 Optuna 炼丹大脑（当前为 NumPy 兜底）", icon="ERROR")
            if h._EXT_PACKAGE:
                orow.operator("cloth_qa.install_optuna", text="一键安装", icon="IMPORT")

        # Cold-start state (no QA scene loaded yet)
        if not state:
            if not h._ANIM_DB["categories"]:
                h._reload_anim_dicts()
            top = layout.box()
            col_top = top.column(align=True)
            col_top.label(text=f"布料工坊 v{h._LOADED_VERSION}", icon="OUTLINER_OB_ARMATURE")
            env_ok = (
                env["exe_ok"] and env["dotnet_ok"] and env["anim_ok"]
                and env["deps_ok"] and env["oodle_ok"] and env["res_ok"]
            )
            if env_ok:
                gpu_tag = "OpenCL GPU 就绪" if env.get("opencl_ok") else "CPU 多核"
                col_top.label(text=f"环境就绪（{gpu_tag}）", icon="CHECKMARK")
            else:
                missing = []
                if not env["exe_ok"]:
                    missing.append("求解器exe")
                if not env["dotnet_ok"]:
                    missing.append(".NET 10")
                if not env["deps_ok"] or not env["res_ok"]:
                    missing.append("Smithbox")
                if not env["oodle_ok"]:
                    missing.append("游戏目录")
                if not env["anim_ok"]:
                    missing.append("动作库")
                col_top.label(text=f"待配置：{', '.join(missing)}", icon="ERROR")
                if h._EXT_PACKAGE:
                    col_top.operator("cloth_qa.open_prefs", text="打开插件设置", icon="PREFERENCES")

            qbox = layout.box()
            qbox.prop(scene, "qa_source_parts", text="模型包")
            pa = h._clean_path(getattr(scene, "qa_source_parts", ""))
            if pa:
                qbox.label(text=f"A：{h._short_parts_label(str(pa))}", icon="FILE_3D")
            qbox.prop(scene, "qa_dict_preset", text="动作套")
            qbox.prop(scene, "qa_dict_run_radar", text="附带穿模检查")
            row_q = qbox.row()
            row_q.scale_y = 1.25
            row_q.operator("cloth_qa.quick_launch", text="快速试播", icon="PLAY")

            abq = layout.box()
            abq.prop(wm, "qa_source_parts_b", text="B版包")
            pb = h._clean_path(getattr(wm, "qa_source_parts_b", ""))
            if pb:
                abq.label(text=f"B：{h._short_parts_label(str(pb))}", icon="FILE_3D")
            abq.operator("cloth_qa.quick_dual_ab", text="双版本直接 A/B 对比", icon="MOD_MIRROR")

            ubox = layout.box()
            row_u = ubox.row(align=True)
            row_u.operator("cloth_qa.open_cache_dir", text="载入历史回放", icon="FILE_FOLDER")
            if h._EXT_PACKAGE:
                row_u.operator("cloth_qa.open_prefs", text="插件设置", icon="PREFERENCES")
            return

        # Loaded state: compact status + file + A/B entry
        ro = state.get("readout", {})
        cur_fr = ro.get("frame", int(scene.frame_current))
        tot_fr = state["totalFrames"]
        clip_name = ro.get("active_clip", "")
        clip_disp = h._clip_cn_label(clip_name) if clip_name else ""

        top = layout.box()
        col_top = top.column(align=True)
        hdr = f"#{cur_fr}/{tot_fr - 1}" + (f" · {clip_disp}" if clip_disp else "")
        col_top.label(text=hdr, icon="OUTLINER_OB_ARMATURE")

        stat_parts = []
        if state.get("hits") and getattr(scene, "qa_show_hits", True):
            stat_parts.append(f"穿身 {ro.get('hit_body', 0)} · 互穿 {ro.get('hit_cloth', 0)}")
        if ro.get("vis_has"):
            vs_cur = state.get("vis_scan") or {}
            stale_mark = "(过期)" if vs_cur.get("stale") else ""
            stat_parts.append(f"显眼度 {float(ro.get('vis_score', 0.0)):.0f}分{stale_mark}")
        if state.get("ab"):
            stat_parts.append(f"A/B差 {ro.get('ab_max_diff_mm', 0.0):.1f}mm")
        if stat_parts:
            col_top.label(text=" | ".join(stat_parts))

        top.prop(scene, "qa_source_parts", text="模型包")

        # Unified A/B compare bar: preset & mismatch hint always accessible before/after enabling A/B
        ab_active = bool(state.get("ab"))
        ab_mismatch = h._get_ab_pending_mismatch(scene, state, wm=wm)
        top.prop(wm, "qa_tune_ab_preset", text="对比项")
        if (getattr(wm, "qa_tune_ab_preset", "") or "DUAL_PARTS") == "DUAL_PARTS":
            top.prop(wm, "qa_source_parts_b", text="B版包")
        if ab_mismatch:
            m_row = top.row()
            m_row.alert = True
            m_row.label(text=ab_mismatch, icon="INFO")

        row_act = top.row(align=True)
        row_act.scale_y = 1.15
        row_act.operator("cloth_qa.quick_launch", text="快速试播", icon="PLAY")
        sub_ab = row_act.row(align=True)
        sub_ab.alert = bool(ab_mismatch)
        ab_btn = "更新 A/B" if ab_active else "开启 A/B 对比"
        sub_ab.operator("cloth_qa.tune_make_ab", text=ab_btn, icon="MOD_MIRROR", depress=ab_active)
        if ab_active:
            row_act.operator("cloth_qa.clear_ab", text="", icon="X")

        if ab_active:
            ab = state["ab"]
            ab_box = top.box()
            ab_col = ab_box.column(align=True)
            ver_a = ab.get("ver_a") or ab.get("label_a", "A")
            ver_b = ab.get("ver_b") or ab.get("label_b", "B")
            ab_mode_cur = getattr(scene, "qa_ab_mode", "WIRE_OVERLAY")
            role_a = "蓝标" if ab_mode_cur == "SIDE_BY_SIDE" else "实体"
            role_b = {"WIRE_OVERLAY": "青线", "GHOST_ALPHA": "青影", "SIDE_BY_SIDE": "橙标", "HIDDEN": "隐藏"}.get(ab_mode_cur, "对照")
            ab_col.label(text=f"A({role_a})：{ver_a}", icon="SHADING_SOLID")
            ab_col.label(text=f"B({role_b})：{ver_b}", icon="SHADING_WIRE")
            ab_col.prop(scene, "qa_ab_mode", text="模式")
            if scene.qa_ab_mode == "SIDE_BY_SIDE":
                row_sp = ab_col.row(align=True)
                row_sp.prop(scene, "qa_ab_offset", text="间距(m)", slider=True)
                row_sp.prop(scene, "qa_ab_show_badges", text="头顶标", toggle=True)
            if scene.qa_ab_mode != "HIDDEN":
                ab_col.prop(scene, "qa_ab_sync_overlays", text="B 版同步透视（穿模/着色/碰撞体）")
            if ab.get("warning"):
                ab_col.label(text=ab["warning"], icon="ERROR")

        # Playback controls (continuous slider + quick preset buttons)
        pbox = layout.box()
        playing = bool(context.screen.is_animation_playing)
        has_multi_clips = len(state.get("clips", [])) > 1
        row_play = pbox.row(align=True)
        sub_prev = row_play.row(align=True)
        sub_prev.enabled = has_multi_clips
        sub_prev.operator("cloth_qa.step_clip", text="", icon="REW").direction = -1
        row_play.operator("cloth_qa.step_frame", text="", icon="PREV_KEYFRAME").delta = -1
        row_play.operator(
            "cloth_qa.toggle_play",
            text="暂停" if playing else "播放",
            icon="PAUSE" if playing else "PLAY",
            depress=playing,
        )
        row_play.operator("cloth_qa.step_frame", text="", icon="NEXT_KEYFRAME").delta = 1
        sub_next = row_play.row(align=True)
        sub_next.enabled = has_multi_clips
        sub_next.operator("cloth_qa.step_clip", text="", icon="FF").direction = 1

        pbox.prop(scene, "qa_play_speed", text="倍速", slider=True)
        row_spd = pbox.row(align=True)
        cur_spd = float(getattr(scene, "qa_play_speed", 1.0))
        for sp_val, sp_txt in [(0.1, "0.1×"), (0.25, "0.25×"), (0.5, "0.5×"), (1.0, "1×"), (2.0, "2×")]:
            op = row_spd.operator("cloth_qa.set_speed", text=sp_txt, depress=(abs(cur_spd - sp_val) < 0.015))
            op.speed = sp_val

        # Shading + Color Mode + Contextual Heatmap Layer + Part Focus
        focus = state.get("focus_cloth", "")
        vbox = layout.box()
        sh_type = h._get_viewport_shading_type(context)
        row_vp = vbox.row(align=True)
        row_vp.operator("cloth_qa.set_shading", text="实体", depress=(sh_type == "SOLID")).mode = "SOLID"
        row_vp.operator("cloth_qa.set_shading", text="材质透明", depress=(sh_type == "MATERIAL")).mode = "MATERIAL"
        vbox.prop(scene, "qa_color_mode", text="着色")

        if scene.qa_color_mode == "AB_DIFF":
            ab_cur = state.get("ab")
            if not ab_cur:
                vbox.label(text="当前无 B 版（请先点上方「开启 A/B 对比」）", icon="INFO")
            elif focus and focus not in ab_cur.get("by_cloth", {}):
                vbox.label(text="当前聚焦部位未含在 B 版中，点「更新 A/B」可重算", icon="INFO")
            else:
                leg = h._COLOR_LEGENDS.get(scene.qa_color_mode, "")
                if leg:
                    vbox.label(text=leg)
        elif scene.qa_color_mode != "PART_COLOR":
            leg = h._COLOR_LEGENDS.get(scene.qa_color_mode, "")
            if leg:
                vbox.label(text=leg)

        if scene.qa_color_mode != "PART_COLOR" and (scene.qa_color_mode != "AB_DIFF" or state.get("ab")):
            vbox.prop(scene, "qa_heatmap_target", text="热力图层")
            if scene.qa_color_mode == "STRAIN":
                vbox.prop(scene, "qa_strain_max_pct", text="拉扯红线(%)", slider=True)
            elif scene.qa_color_mode == "JITTER":
                vbox.prop(scene, "qa_jitter_eps_mm", text="微抖阈值(mm)", slider=True)

        row_f = vbox.row(align=True)
        row_f.prop(scene, "qa_focus_object", text="聚焦部位")
        sub_cf = row_f.row(align=True)
        sub_cf.enabled = bool(focus)
        sub_cf.operator("cloth_qa.clear_focus", text="", icon="X")
        if focus:
            vbox.label(text=f"已聚焦：{h._cloth_label(focus)}", icon="VIS_SEL_11")


class QA_PT_env_and_cache(bpy.types.Panel):
    bl_label = "环境与历史缓存"
    bl_idname = "QA_PT_env_and_cache"
    bl_parent_id = "QA_PT_main_control"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Cloth QA"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        h = _h()
        layout = self.layout
        wm = context.window_manager
        scene = context.scene
        state = h._QA_CACHE.get(scene.name)

        row_u = layout.row(align=True)
        row_u.operator("cloth_qa.open_cache_dir", text="载入历史回放", icon="FILE_FOLDER")
        if h._EXT_PACKAGE:
            row_u.operator("cloth_qa.open_prefs", text="插件路径设置", icon="PREFERENCES")

        if state:
            layout.prop(wm, "qa_tune_focus_only", text="仅重算聚焦部位 (~1秒)")
            b_box = layout.box()
            b_box.prop(wm, "qa_source_parts_b", text="B版包")
            b_box.operator("cloth_qa.quick_dual_ab", text="双包直接 A/B 对比", icon="OVERLAY")


class QA_PT_multi_compare(bpy.types.Panel):
    bl_label = "多方案全模型并排"
    bl_idname = "QA_PT_multi_compare"
    bl_parent_id = "QA_PT_main_control"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Cloth QA"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        h = _h()
        layout = self.layout
        wm = context.window_manager
        scene = context.scene
        state = h._QA_CACHE.get(scene.name)

        p1 = h._clean_path(getattr(scene, "qa_source_parts", ""))
        layout.label(
            text=f"方案 1(基线)：{h._short_parts_label(str(p1)) if p1 else '请先在主控选模型包'}",
            icon="FILE_3D",
        )
        col = layout.column(align=True)
        col.prop(wm, "qa_multi_parts_2", text="方案 2")
        col.prop(wm, "qa_multi_parts_3", text="方案 3")
        col.prop(wm, "qa_multi_parts_4", text="方案 4")

        row_opt = layout.row(align=True)
        row_opt.prop(scene, "qa_multi_offset", text="间距(m)", slider=True)
        row_opt.prop(scene, "qa_multi_show_badges", text="头顶标", toggle=True)
        row_opt.prop(scene, "qa_multi_sync_overlays", text="同步透视", toggle=True)

        mc = state.get("multi_compare") if state else None
        row_go = layout.row(align=True)
        row_go.scale_y = 1.15
        row_go.operator("cloth_qa.run_multi_compare", text="全模型并排开播", icon="MOD_ARRAY")
        if isinstance(mc, dict) and mc.get("slots"):
            row_go.operator("cloth_qa.clear_multi_compare", text="", icon="X")
            labels = [str(mc.get("base_label", "1"))] + [str(s.get("label", "")) for s in mc["slots"]]
            layout.label(text=f"已并排 {len(labels)} 套：{' | '.join(labels)}", icon="CHECKMARK")


# ===================== Panel 2: Action Library (Most Frequent) =====================

class QA_PT_action_library(bpy.types.Panel):
    bl_label = "动作试播"
    bl_idname = "QA_PT_action_library"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Cloth QA"
    bl_order = 1

    def draw(self, context):
        h = _h()
        layout = self.layout
        scene = context.scene
        state = h._QA_CACHE.get(scene.name)
        if not h._ANIM_DB["categories"]:
            h._reload_anim_dicts()

        # Quick jump inside currently loaded clips
        if state and state.get("clips"):
            ro = state.get("readout", {})
            cur_clip = ro.get("active_clip", "")
            cbox = layout.box()
            cbox.label(text="当前缓存动作段", icon="ACTION")
            col_c = cbox.column(align=True)
            for c in state.get("clips", []):
                sf = int(c["startFrame"])
                ef = int(c["endFrame"])
                lbl = f"{h._clip_cn_label(c['name'])} ({sf}~{ef}帧)"
                op = col_c.operator("cloth_qa.jump_clip", text=lbl, depress=(c["name"] == cur_clip))
                op.start_frame = sf

        # Mode switch (Single Clip vs Preset Pack) + 62-action dictionary
        dbox = layout.box()
        row_m = dbox.row(align=True)
        row_m.prop(scene, "qa_dict_mode", expand=True)

        if scene.qa_dict_mode == "PRESET":
            dbox.prop(scene, "qa_dict_preset", text="组合套")
            prec = h._ANIM_DB["presets_by_key"].get(getattr(scene, "qa_dict_preset", ""))
            if prec and prec.get("note"):
                dbox.label(text=prec["note"], icon="INFO")
        else:
            dbox.prop(scene, "qa_dict_category", text="分类")
            dbox.prop(scene, "qa_dict_clip", text="动作")
            crec = h._ANIM_DB["clips_by_key"].get(getattr(scene, "qa_dict_clip", ""))
            if crec and crec.get("note"):
                dbox.label(text=crec["note"], icon="INFO")
            dbox.prop(scene, "qa_dict_loops", text="循环次数", slider=True)

        dbox.prop(scene, "qa_dict_run_radar", text="附带穿模检查（多花几秒）")

        row_go = dbox.row()
        row_go.scale_y = 1.25
        has_ab = bool(state and state.get("ab"))
        base_txt = "试播所选组合" if scene.qa_dict_mode == "PRESET" else "试播所选动作"
        btn_txt = f"{base_txt}（同步保留 A/B）" if has_ab else base_txt
        row_go.operator("cloth_qa.run_dict_action", text=btn_txt, icon="PLAY")

        if h._DICT_LAST_STATUS:
            dbox.label(text=h._DICT_LAST_STATUS, icon="CHECKMARK")


class QA_PT_action_manage(bpy.types.Panel):
    bl_label = "词典管理"
    bl_idname = "QA_PT_action_manage"
    bl_parent_id = "QA_PT_action_library"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Cloth QA"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        h = _h()
        layout = self.layout
        row_e1 = layout.row(align=True)
        row_e1.operator("cloth_qa.reload_dicts", text="刷新词典", icon="FILE_REFRESH")
        row_e1.operator("cloth_qa.import_anim_dict", text="导入(.json)", icon="IMPORT")
        layout.operator("cloth_qa.scan_anibnd", text="从 .anibnd / .hkx 扫描生成词典", icon="VIEWZOOM")

        col_s = layout.column(align=True)
        for src in h._ANIM_DB["sources"]:
            tag = "内置" if src["kind"] == "builtin" else ("目录" if src["kind"] == "custom_dir" else "导入")
            row_s = col_s.row(align=True)
            row_s.label(text=f"[{tag}] {src['name']} ({src['clips']}条)")
            if src["kind"] == "imported":
                op_u = row_s.operator("cloth_qa.unload_anim_dict", text="", icon="X")
                op_u.dict_path = src["path"]


# ===================== Panel 3: Camera & Clipping Diagnostics =====================

class QA_PT_camera_and_clipping(bpy.types.Panel):
    bl_label = "视角与穿模排错"
    bl_idname = "QA_PT_camera_and_clipping"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Cloth QA"
    bl_order = 2

    def draw(self, context):
        h = _h()
        layout = self.layout
        scene = context.scene
        wm = context.window_manager
        state = h._QA_CACHE.get(scene.name)
        if not state:
            layout.label(text="请先加载模型并试播", icon="INFO")
            return

        # 1. Real Game Camera presets (click to enter, click again to exit; exit button appears only while in camera)
        cbox = layout.box()
        in_cam = h._is_in_camera_view(context)
        row_ch = cbox.row(align=True)
        row_ch.label(text="游戏视角预设（点按切入/退出）", icon="CAMERA_DATA")
        if in_cam:
            row_ch.operator("cloth_qa.toggle_game_cam", text="退出视角", icon="X", depress=True)
        active_pid = h._match_gamecam_preset(scene) if in_cam else ""
        row_g1 = cbox.row(align=True)
        for pid, ptxt in [("BACK", "真机默认"), ("SPRINT", "疾跑"), ("WARDROBE", "衣柜")]:
            row_g1.operator("cloth_qa.set_gamecam_preset", text=ptxt, depress=(active_pid == pid)).preset = pid
        row_g2 = cbox.row(align=True)
        for pid, ptxt in [("FRONT", "正前"), ("LEFT", "左"), ("RIGHT", "右"), ("TOP", "俯")]:
            row_g2.operator("cloth_qa.set_gamecam_preset", text=ptxt, depress=(active_pid == pid)).preset = pid

        # 2. Clipping overlay, occlusion mode, scan preset & collider toggles
        vbox = layout.box()
        row_sw = vbox.row(align=True)
        row_sw.prop(scene, "qa_show_hits", text="穿模高亮", toggle=True)
        row_sw.prop(scene, "qa_show_colliders", text="碰撞体", toggle=True)
        if scene.qa_show_colliders:
            vbox.prop(scene, "qa_hide_disabled_colliders", text="隐藏未启用碰撞体")
        if state.get("hits") and scene.qa_show_hits:
            vbox.prop(scene, "qa_vis_hidden_mode", text="遮挡方式")
        if state.get("hits"):
            vbox.prop(scene, "qa_vis_scan_preset", text="体检权重")

        # 3. 14-Cam Visibility Scan & Top 5 Leaderboard
        sbox = layout.box()
        if not state.get("hits"):
            sbox.label(text="需先勾选「附带穿模检查」并试播后才能做体检", icon="INFO")
        else:
            vs = state.get("vis_scan")
            is_stale = bool(vs and vs.get("stale"))
            row_sc = sbox.row()
            row_sc.scale_y = 1.15
            row_sc.alert = is_stale
            btn_lbl = "重新扫描 14 机位（参数已变）" if is_stale else ("重新扫描穿模体检" if vs else "全视角穿模体检 (14机位)")
            row_sc.operator("cloth_qa.run_vis_scan", text=btn_lbl, icon="RENDER_STILL")

            if vs is not None:
                vf = int(vs.get("visible_frames", 0))
                tf = int(vs.get("total_frames", 0))
                sbox.label(
                    text=f"肉眼可见穿模：{vf}/{tf} 帧（共 {vs.get('total_events', 0)} 处）",
                    icon="CHECKMARK" if vf == 0 else "INFO",
                )
                top5 = vs.get("top5_events", [])
                cur_fr_now = int(scene.frame_current)
                if not top5:
                    sbox.label(text="14 个角度均未发现明显穿模", icon="CHECKMARK")
                else:
                    for ev in top5:
                        in_span = int(ev["start_frame"]) <= cur_fr_now <= int(ev["end_frame"])
                        trk_tag = "穿身" if int(ev["track"]) == 0 else "互穿"
                        p_cn = h._pair_label(ev["pair_name"])
                        row_ev = sbox.row(align=True)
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

        # 4. Compact expandable advanced display & camera fine-tuning
        adv_open = bool(getattr(wm, "qa_ui_show_observe_adv", False))
        abox = layout.box()
        abox.prop(
            wm,
            "qa_ui_show_observe_adv",
            text="更多相机与透视细调",
            icon="TRIA_DOWN" if adv_open else "TRIA_RIGHT",
            emboss=False,
        )
        if adv_open:
            col_c = abox.column(align=True)
            col_c.prop(scene, "qa_gamecam_dist", text="相机距离(m)", slider=True)
            col_c.prop(scene, "qa_gamecam_pitch", text="俯仰角(°)", slider=True)
            col_c.prop(scene, "qa_gamecam_yaw", text="环绕角(°)", slider=True)
            col_c.prop(scene, "qa_gamecam_target_z", text="瞄准高度(m)", slider=True)
            col_c.prop(scene, "qa_gamecam_fov", text="纵画角 FOV(°)", slider=True)
            col_c.prop(scene, "qa_gamecam_follow_char", text="跟随角色移动")

            col_o = abox.column(align=True)
            if scene.qa_show_hits and state.get("hits"):
                row_tr = col_o.row(align=True)
                row_tr.prop(scene, "qa_show_hits_body", text="布料穿身", toggle=True)
                row_tr.prop(scene, "qa_show_hits_cloth", text="布料互穿", toggle=True)
            if scene.qa_show_colliders:
                col_o.prop(scene, "qa_show_pr_shell", text="有效碰撞壳 (+粒子半径)")
                col_o.prop(scene, "qa_only_active_colliders", text="仅亮正在顶布料的")
            col_o.prop(scene, "qa_show_lr_needles", text="LocalRange 限位针")
            if scene.qa_show_lr_needles:
                col_o.prop(scene, "qa_lr_needles_all", text="显示全部限位针")
            col_o.prop(scene, "qa_vis_scan_auto_aim", text="点榜单自动对准角度")


# ===================== Panel 4: AI Results Shelf & Collapsed Advanced Tools =====================

class QA_PT_ai_results(bpy.types.Panel):
    bl_label = "AI 成果验收"
    bl_idname = "QA_PT_ai_results"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Cloth QA"
    bl_order = 3

    def draw(self, context):
        h = _h()
        layout = self.layout
        wm = context.window_manager
        scene = context.scene
        state = h._QA_CACHE.get(scene.name)

        # Top toolbar: refresh / report / export folder
        rbox = layout.box()
        row_h = rbox.row(align=True)
        row_h.operator("cloth_qa.opt_refresh_runs", text="刷新成果", icon="FILE_REFRESH")
        row_h.operator("cloth_qa.opt_open_report", text="打开报告", icon="TEXT")
        if h._OPT_LAST_EXPORT_DIR:
            row_h.operator("cloth_qa.opt_open_export_dir", text="", icon="FILE_FOLDER")
        rbox.prop(wm, "qa_opt_run_select", text="")

        run, _, _ = h._get_selected_opt_run_and_champ(wm, 1)
        if run is not None:
            data = run["data"]
            auth = data.get("authored_baseline") or {}
            auth_sc = (auth.get("full_score") or {}).get("total_score", 0.0)
            rbox.label(text=f"原版基线：{auth_sc:.1f} 分", icon="BOOKMARKS")

            for ch in (data.get("champions") or [])[:3]:
                rank = int(ch.get("champion_rank", 1))
                fsc = ch.get("full_score") or {}
                cgpu = ch.get("gpu_visibility") or {}
                ft_ov = (ch.get("full_telemetry") or {}).get("overall") or {}
                sh_ratio = float(ft_ov.get("self_hit_ratio", 0.0) or 0.0)
                sh_f = int(ft_ov.get("self_hit_frames", 0) or 0)
                sh_area = float(ft_ov.get("self_hit_area_cm2", 0.0) or 0.0)

                cbox = rbox.box()
                title = f"冠军 #{rank} · {fsc.get('total_score', 0):.1f}分 ({fsc.get('grade', '')})"
                cbox.label(text=title, icon="SOLO_ON" if rank == 1 else "OUTLINER_OB_LIGHT")
                if sh_f > 0 and (sh_area >= 5.0 or sh_ratio >= 0.03):
                    wrow = cbox.row()
                    wrow.alert = (sh_area >= 20.0 or sh_ratio >= 0.12)
                    wrow.label(text=f"自穿模：{sh_ratio * 100:.1f}% ({sh_f}帧)", icon="ERROR")
                else:
                    cbox.label(text=f"自穿模：{sh_ratio * 100:.1f}%")

                row_btn = cbox.row(align=True)
                op_ab = row_btn.operator("cloth_qa.opt_compare_champion", text="对比原版", icon="MOD_MIRROR")
                op_ab.champion_rank = rank
                op_me3 = row_btn.operator("cloth_qa.opt_export_me3_copy", text="导出 ME3 副本", icon="EXPORT")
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
            rbox.label(text="暂无炼丹结果，AI 跑完后点「刷新成果」", icon="INFO")

        if h._OPT_LAST_STATUS:
            rbox.label(text=h._OPT_LAST_STATUS, icon="CHECKMARK")

        # Dynamic multi-domain chain summary (hidden when no chain results exist)
        ch_run = h._get_selected_chain_run(wm)
        if ch_run is not None:
            cdata = ch_run["data"]
            cst = ch_run["status"]
            st_lbl = "全部锁定" if cst == "completed" else ("防回退停机" if cst == "stopped_on_regression" else cst)
            c_box = layout.box()
            ch_row = c_box.row(align=True)
            ch_row.label(
                text=f"多域接力：{st_lbl} ({ch_run['locked_count']}/{ch_run['total_planned']}域)",
                icon="LINKED",
            )
            ch_row.operator("cloth_qa.opt_open_chain_report", text="汇总", icon="TEXT")
            c_box.prop(wm, "qa_opt_chain_select", text="")
            if cdata.get("stop_reason"):
                wrow = c_box.row()
                wrow.alert = True
                wrow.label(text=str(cdata["stop_reason"])[:86], icon="ERROR")
            brow = c_box.row(align=True)
            brow.enabled = bool(ch_run.get("final_me3_dir"))
            brow.operator("cloth_qa.opt_load_chain_as_b", text="设为 B 版对比", icon="MOD_MIRROR")
            brow.operator("cloth_qa.opt_open_chain_me3", text="ME3目录", icon="FILE_FOLDER")


class QA_PT_manual_tuning(bpy.types.Panel):
    bl_label = "手动微调物理"
    bl_idname = "QA_PT_manual_tuning"
    bl_parent_id = "QA_PT_ai_results"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Cloth QA"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        h = _h()
        layout = self.layout
        scene = context.scene
        wm = context.window_manager
        state = h._QA_CACHE.get(scene.name)
        if not state:
            layout.label(text="请先加载模型并试播", icon="INFO")
            return

        focus = state.get("focus_cloth", "")
        authored_map = state.get("authored_by_cloth", {})

        # Quick fill from champion / authored baseline
        rbox = layout.box()
        row_q = rbox.row(align=True)
        row_q.operator("cloth_qa.tune_read_authored", text="填入原值", icon="PASTEDOWN")
        row_q.operator("cloth_qa.tune_reset", text="重置", icon="LOOP_BACK")
        row_q.operator("cloth_qa.tune_copy_params", text="复制", icon="COPYDOWN")
        run, _, _ = h._get_selected_opt_run_and_champ(wm, 1)
        if run is not None:
            row_ch = rbox.row(align=True)
            row_ch.label(text="载入冠军:")
            for rk in (1, 2, 3):
                op_f = row_ch.operator("cloth_qa.opt_fill_champion", text=f"#{rk}")
                op_f.champion_rank = rk
        if focus and focus in authored_map:
            ai = authored_map[focus]
            rbox.label(text=f"原值[{h._cloth_label(focus)}]: 阻尼={ai['damping']:.3f} · 重力={ai['gravity_y']:.1f} · 子步={ai['substeps']}")

        # TransferMotion & main switches
        sbox = layout.box()
        sbox.label(text="TransferMotion 与总开关", icon="PREFERENCES")
        row_tm = sbox.row(align=True)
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

        # Feel & stiffness sliders
        fbox = layout.box()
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

        row_go = layout.row()
        row_go.scale_y = 1.2
        row_go.alert = bool(state.get("tune_dirty"))
        row_go.operator("cloth_qa.tune_refresh", text="应用调参并刷新预览", icon="FILE_REFRESH")
        if h._TUNE_LAST_STATUS:
            layout.label(text=h._TUNE_LAST_STATUS, icon="CHECKMARK")

        # A/B parameter diff checklist (moved here from main panel to keep main panel short)
        ab = state.get("ab")
        if ab:
            pdiff = ab.get("param_diff_by_cloth", {})
            odiff = ab.get("override_diff_lines", [])
            dbox = layout.box()
            dcol = dbox.column(align=True)
            lines_to_show = list(odiff)
            if focus:
                lines_to_show += list(pdiff.get(focus, []))
            else:
                for cn, lns in pdiff.items():
                    scn = h._cloth_cn_short(cn) or cn
                    for ln in lns:
                        lines_to_show.append(f"[{scn}] {ln}")
            if lines_to_show:
                dcol.label(text=f"当前 A/B 参数差异明细 ({len(lines_to_show)}项)", icon="FILE_TEXT")
                for ln in lines_to_show[:8]:
                    dcol.label(text=f"• {ln}")
                if len(lines_to_show) > 8:
                    dcol.label(text=f"…其余 {len(lines_to_show) - 8} 项已省略")
            else:
                dcol.label(text="A 与 B 物理参数完全一致", icon="CHECKMARK")


class QA_PT_local_alchemy(bpy.types.Panel):
    bl_label = "本地发起炼丹"
    bl_idname = "QA_PT_local_alchemy"
    bl_parent_id = "QA_PT_ai_results"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Cloth QA"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        h = _h()
        layout = self.layout
        wm = context.window_manager
        scene = context.scene
        state = h._QA_CACHE.get(scene.name)
        focus = state.get("focus_cloth", "") if state else ""

        # <1s Structure pre-flight audit (with focused cloth IssuesCn + span/hem + LO texture suffix details)
        aud_box = layout.box()
        row_ah = aud_box.row(align=True)
        row_ah.operator("cloth_qa.run_structure_audit", text="⚡ 1秒结构预检", icon="MOD_REMESH")
        lo_aud = (state.get("lo_texture_audit") or None) if state else None
        if isinstance(lo_aud, dict):
            lo_st = str(lo_aud.get("Status", "PASS"))
            lo_row = aud_box.row()
            if lo_st == "CRITICAL":
                lo_row.alert = True
                lo_row.label(text=f"[LO红警] {lo_aud.get('SummaryCn', '')}", icon="ERROR")
            elif lo_st != "PASS":
                lo_row.label(text=f"[LO提示] {lo_aud.get('SummaryCn', '')}", icon="INFO")
            else:
                lo_row.label(text=str(lo_aud.get("SummaryCn", "LO 贴图规范通过")), icon="CHECKMARK")
        audits = (state.get("structure_audits") or {}) if state else {}
        if audits:
            aud_box.prop(scene, "qa_show_struct_audit", text="3D 视口标亮问题")
            if focus and focus in audits:
                a_item = audits[focus]
                st_str = str(a_item.get("Status", "PASS"))
                ic = "ERROR" if st_str == "CRITICAL" else ("INFO" if st_str == "WARN" else "CHECKMARK")
                if st_str == "CRITICAL":
                    aud_box.alert = True
                hb = a_item.get("HemCoverageBudget") or {}
                hem_tag = f" · 闭环周长 {float(hb.get('HemCircumferenceCm', 0)):.0f}cm" if hb.get("IsClosedHem") else ""
                aud_box.label(
                    text=f"[{st_str}] {h._cloth_label(focus)}（垂长 {float(a_item.get('ClothHeightSpanMm', 0)):.0f}mm{hem_tag}）",
                    icon=ic,
                )
                for iss in (a_item.get("IssuesCn") or [])[:6]:
                    aud_box.label(text=f"• {iss}")
                if not a_item.get("IssuesCn"):
                    aud_box.label(text=str(a_item.get("SummaryCn", "结构健康")))
            else:
                crit_list = [k for k, v in audits.items() if isinstance(v, dict) and v.get("Status") == "CRITICAL"]
                if crit_list:
                    aud_box.alert = True
                    aud_box.label(text=f"结构红警：{', '.join(h._cloth_label(x) for x in crit_list)}", icon="ERROR")
                    for ck in crit_list[:3]:
                        aud_box.label(text=f"• [{h._cloth_label(ck)}] {audits[ck].get('SummaryCn', '')}")
                else:
                    aud_box.label(text=f"已检 {len(audits)} 域，无结构硬伤", icon="CHECKMARK")

        # Simplified 3-tier launch + exam/profile selectors (underlying CLI params stay untouched)
        lbox = layout.box()
        lbox.prop(wm, "qa_opt_simple_tier", text="炼丹档位")
        tier = getattr(wm, "qa_opt_simple_tier", "STANDARD")
        exp_t = h._OPT_SIMPLE_TIER_PRESETS.get(tier, (720, 1, "6", "auto"))
        cur_t = (
            int(getattr(wm, "qa_opt_trials", 720)),
            int(getattr(wm, "qa_opt_rounds", 1)),
            str(getattr(wm, "qa_opt_stage1_vis_cams", "6") or "6"),
            str(getattr(wm, "qa_opt_stage1_backend", "auto") or "auto"),
        )
        hidden_labels = {
            "qa_opt_use_gpu": "GPU加速",
            "qa_opt_colliders": "碰撞体",
            "qa_opt_chain_calibrate": "接力校准",
        }
        hidden_diffs = []
        for hk, hdef in h._OPT_HIDDEN_DEFAULTS.items():
            hv = bool(getattr(wm, hk, hdef))
            if hv != hdef:
                hidden_diffs.append(f"{hidden_labels[hk]}={'开' if hv else '关'}")
        if cur_t != exp_t or hidden_diffs:
            w_t = lbox.row()
            w_t.alert = True
            parts_msg = []
            if cur_t != exp_t:
                parts_msg.append(f"{cur_t[0]}组×{cur_t[1]}轮 · {cur_t[2]}机位/{cur_t[3]}")
            if hidden_diffs:
                parts_msg.append("隐藏开关: " + ", ".join(hidden_diffs))
            w_t.label(text="实际生效参数：" + " | ".join(parts_msg), icon="INFO")

        lbox.prop(wm, "qa_opt_exam_select", text="考卷")
        chain_mode = bool(getattr(wm, "qa_opt_chain_mode", False))
        if not chain_mode:
            lbox.prop(wm, "qa_opt_profile_select", text="评分卡")
        lbox.prop(wm, "qa_opt_chain_mode", text="多域自动串联 (--chain-domains)")
        if chain_mode:
            lbox.prop(wm, "qa_opt_chain_domains", text="域顺序")
        else:
            lbox.label(text=f"目标：{h._cloth_label(focus) if focus else '请先用吸管聚焦单部位'}")

        running = (h._OPT_BG_PROC is not None and h._OPT_BG_PROC.poll() is None)
        if running:
            lbox.label(text=h._OPT_BG_STATUS or "后台炼丹运行中...", icon="TIME")
            lbox.operator("cloth_qa.opt_stop_run", text="停止后台炼丹", icon="CANCEL")
        else:
            row_run = lbox.row()
            row_run.scale_y = 1.15
            row_run.enabled = bool(focus or chain_mode)
            btn_lbl = "启动多域接力炼丹" if chain_mode else "启动后台炼丹"
            row_run.operator("cloth_qa.opt_start_run", text=btn_lbl, icon="PLAY")


PANEL_CLASSES = [
    QA_PT_main_control,
    QA_PT_env_and_cache,
    QA_PT_multi_compare,
    QA_PT_action_library,
    QA_PT_action_manage,
    QA_PT_camera_and_clipping,
    QA_PT_ai_results,
    QA_PT_manual_tuning,
    QA_PT_local_alchemy,
]
# [Gemini-Web]
# [Antigravity]
