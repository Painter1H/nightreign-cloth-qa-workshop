"""Blender 4.2+ / 5.x Extension entry for Nightreign Cloth QA Workshop (v3.8.0)."""
from __future__ import annotations

import os
import subprocess
import sys
import webbrowser
from pathlib import Path
import bpy
from bpy.props import BoolProperty, StringProperty

from . import load_qa_blender


_PIP_PROC: subprocess.Popen | None = None
_PIP_STATUS: str = ""
_EXTRACT_PROC: subprocess.Popen | None = None
_EXTRACT_STATUS: str = ""


def _on_pref_path_changed(self, context):
    load_qa_blender.invalidate_env_cache()


def _pip_poll_timer():
    global _PIP_PROC, _PIP_STATUS
    if _PIP_PROC is None:
        return None
    rc = _PIP_PROC.poll()
    if rc is None:
        return 1.0
    out_txt = ""
    try:
        if _PIP_PROC.stdout:
            out_txt = _PIP_PROC.stdout.read() or ""
    except Exception:
        pass
    _PIP_PROC = None
    load_qa_blender.invalidate_env_cache()
    env = load_qa_blender.check_runtime_env(force_refresh=True)
    if env.get("optuna_ok"):
        _PIP_STATUS = f"安装成功！Optuna {env.get('optuna_ver', '')} 已就绪"
    else:
        tail = (out_txt.strip().splitlines()[-1] if out_txt.strip() else f"exit={rc}")
        _PIP_STATUS = f"安装失败（{tail[:70]}），可改用插件外 scripts/install_optuna_blender.bat"
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            area.tag_redraw()
    return None


def _extract_poll_timer():
    global _EXTRACT_PROC, _EXTRACT_STATUS
    if _EXTRACT_PROC is None:
        return None
    rc = _EXTRACT_PROC.poll()
    if rc is None:
        return 1.0
    out_txt = ""
    try:
        if _EXTRACT_PROC.stdout:
            out_txt = _EXTRACT_PROC.stdout.read() or ""
    except Exception:
        pass
    _EXTRACT_PROC = None
    load_qa_blender.invalidate_env_cache()
    env = load_qa_blender.check_runtime_env(force_refresh=True)
    if rc == 0 and env.get("anim_ok"):
        _EXTRACT_STATUS = f"动作包提取完成！已自动就绪：{env.get('anim_dir', '')}"
    else:
        tail = (out_txt.strip().splitlines()[-1] if out_txt.strip() else f"exit={rc}")
        _EXTRACT_STATUS = f"提取失败：{tail[:80]}"
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            area.tag_redraw()
    return None


class ClothQaOpenUserDataDir(bpy.types.Operator):
    bl_idname = "cloth_qa.open_user_data_dir"
    bl_label = "打开用户数据 / 外部词典目录"
    bl_description = "在资源管理器里打开持久化用户目录（升级插件不丢失 custom_dicts 外部词典与缓存）"

    def execute(self, context):
        env = load_qa_blender.check_runtime_env()
        udir = Path(env["user_data_dir"])
        udir.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(udir))
        except Exception:
            subprocess.Popen(["explorer", str(udir)])
        return {"FINISHED"}


class ClothQaRefreshEnvCheck(bpy.types.Operator):
    bl_idname = "cloth_qa.refresh_env_check"
    bl_label = "刷新环境自检"
    bl_description = "重新检测 .NET 10、Smithbox、游戏目录、动作包、Optuna 与 OpenCL 显卡加速状态"

    def execute(self, context):
        load_qa_blender.check_runtime_env(force_refresh=True)
        self.report({"INFO"}, "环境自检已刷新")
        return {"FINISHED"}


class ClothQaOpenExternalUrl(bpy.types.Operator):
    bl_idname = "cloth_qa.open_external_url"
    bl_label = "打开官方下载页"
    bl_description = "在浏览器打开对应工具的官方安全下载页面"

    url: StringProperty(default="")

    def execute(self, context):
        if self.url:
            webbrowser.open(self.url)
        return {"FINISHED"}


class ClothQaInstallOptuna(bpy.types.Operator):
    bl_idname = "cloth_qa.install_optuna"
    bl_label = "一键安装 Optuna"
    bl_description = "自动向当前 Blender 内置 Python 增量安装 optuna（用于高级多目标自动炼丹，安装期间不卡死界面）"

    def execute(self, context):
        global _PIP_PROC, _PIP_STATUS
        if _PIP_PROC is not None and _PIP_PROC.poll() is None:
            self.report({"WARNING"}, "Optuna 正在后台安装中，请稍候...")
            return {"CANCELLED"}
        py = sys.executable
        # Try standard pip install first, then --user with PyPI / mirror fallback inside one clean python one-liner
        installer_code = (
            "import subprocess, sys; "
            "subprocess.run([sys.executable, '-m', 'ensurepip', '--upgrade'], check=False); "
            "r = subprocess.run([sys.executable, '-m', 'pip', 'install', '--upgrade', 'optuna']); "
            "r = r if r.returncode == 0 else subprocess.run([sys.executable, '-m', 'pip', 'install', '--user', '--upgrade', 'optuna']); "
            "r = r if r.returncode == 0 else subprocess.run([sys.executable, '-m', 'pip', 'install', '--user', '--upgrade', 'optuna', '-i', 'https://pypi.tuna.tsinghua.edu.cn/simple']); "
            "sys.exit(r.returncode)"
        )
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        _PIP_PROC = subprocess.Popen(
            [py, "-c", installer_code],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
        )
        _PIP_STATUS = "正在后台安装 Optuna（约需 15~60 秒，请稍候）..."
        bpy.app.timers.register(_pip_poll_timer, first_interval=1.2)
        self.report({"INFO"}, _PIP_STATUS)
        return {"FINISHED"}


class ClothQaExtractAnims(bpy.types.Operator):
    bl_idname = "cloth_qa.extract_nr_anims"
    bl_label = "一键从本机正版游戏只读提取 6 个动作包"
    bl_description = "调用你本机的 Smithbox 从正版《黑夜君临》游戏目录只读提取 6 个 c0000 动作包（绝不改动游戏本体文件，无需 UXM 全解包）"

    def execute(self, context):
        global _EXTRACT_PROC, _EXTRACT_STATUS
        if _EXTRACT_PROC is not None and _EXTRACT_PROC.poll() is None:
            self.report({"WARNING"}, "动作包正在后台提取中，请稍候...")
            return {"CANCELLED"}
        env = load_qa_blender.check_runtime_env(force_refresh=True)
        sb_dir = env.get("smithbox_dir") or ""
        g_dir = env.get("game_dir") or ""
        if not sb_dir or not env.get("deps_ok"):
            self.report({"ERROR"}, "请先在上方填写本机 Smithbox 根目录（确保依赖已绿勾）")
            return {"CANCELLED"}
        if not g_dir or not env.get("oodle_ok"):
            self.report({"ERROR"}, "请先在上方填写《黑夜君临》游戏目录（含 oo2core_9_win64.dll）")
            return {"CANCELLED"}

        if not env.get("exe_ok") or not env.get("dotnet_ok"):
            self.report({"ERROR"}, "请先确认 ClothQaRunner.exe 与 .NET 10.0 运行时均已绿勾")
            return {"CANCELLED"}

        prefs = context.preferences.addons[__package__].preferences
        out_dir = load_qa_blender._clean_path(prefs.anim_dir)
        if out_dir is None:
            out_dir = Path(env["user_data_dir"]) / "nr_c0000_anims"
            prefs.anim_dir = str(out_dir)

        cmd = [
            str(env["exe_path"]),
            "--extract-anims",
            "--game-dir", str(g_dir),
            "--smithbox", str(sb_dir),
            "--out", str(out_dir),
        ]
        if env.get("oodle_path"):
            cmd += ["--oodle", str(env["oodle_path"])]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        _EXTRACT_PROC = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
        )
        _EXTRACT_STATUS = f"正在只读提取 6 个动作包到 {out_dir}（约 5~15 秒）..."
        bpy.app.timers.register(_extract_poll_timer, first_interval=1.0)
        self.report({"INFO"}, _EXTRACT_STATUS)
        return {"FINISHED"}


def _which(exe_name: str) -> str | None:
    import shutil
    return shutil.which(exe_name)


class ClothQaAddonPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    smithbox_dir: StringProperty(
        name="Smithbox 根目录 (必填)",
        description="指向你本机解压好的 Smithbox 3.0+ 主文件夹（插件会自动读取其中的 Libs\\Havok/SoulsFormats DLL 与 Res\\HavokTypeRegistry20180100_NR.xml，无需单独填两处）",
        subtype="DIR_PATH",
        default="",
        update=_on_pref_path_changed,
    )
    game_dir: StringProperty(
        name="游戏 Game 目录 (留空自动探测 Steam)",
        description="指向《艾尔登法环：黑夜君临》的 Game 文件夹（仅只读读取 oo2core_9_win64.dll 及按需提取动作包，绝不写入或修改游戏目录）",
        subtype="DIR_PATH",
        default="",
        update=_on_pref_path_changed,
    )
    anim_dir: StringProperty(
        name="动作库目录 (nr_c0000_anims)",
        description="存放你从正版游戏导出的 6 个 c0000*.anibnd.dcx 动作包的文件夹；留空时默认使用用户数据目录下的 nr_c0000_anims（点下方一键提取即可自动生成）",
        subtype="DIR_PATH",
        default="",
        update=_on_pref_path_changed,
    )
    cache_dir: StringProperty(
        name="缓存目录 (留空=Blender持久化目录)",
        description="保存试播、实时调参和炼丹记录的文件夹；留空则自动放在 Blender 扩展用户目录中",
        subtype="DIR_PATH",
        default="",
        update=_on_pref_path_changed,
    )
    show_advanced: BoolProperty(
        name="显示高级依赖覆盖（一般无需修改）",
        description="仅当你单独拆分了 DLL / 注册表 / oo2core 路径时才需要展开",
        default=False,
    )
    libs_dir: StringProperty(
        name="Havok / SoulsFormats DLL 目录 (高级覆盖)",
        description="可选：手动覆盖 DLL 所在文件夹（通常留空，填上方 Smithbox 根目录即可）",
        subtype="DIR_PATH",
        default="",
        update=_on_pref_path_changed,
    )
    res_dir: StringProperty(
        name="Havok 注册表目录 (高级覆盖)",
        description="可选：手动覆盖包含 HavokTypeRegistry20180100_NR.xml 的目录（通常留空，自动从 Smithbox\\Res 读取）",
        subtype="DIR_PATH",
        default="",
        update=_on_pref_path_changed,
    )
    oodle_path: StringProperty(
        name="oo2core_9_win64.dll 路径 (高级覆盖)",
        description="可选：直接指定 oo2core_9_win64.dll 文件路径（通常留空，自动从游戏目录探测）",
        subtype="FILE_PATH",
        default="",
        update=_on_pref_path_changed,
    )
    extra_opt_runs_dir: StringProperty(
        name="附加炼丹结果目录 (可选)",
        description="可选：额外扫描指定目录中的炼丹结果（例如外部命令行生成的 _qa_opt_runs 文件夹），让「AI 成果验收」面板展架与 OPT_CHAMPION 对比自动发现",
        subtype="DIR_PATH",
        default="",
        update=_on_pref_path_changed,
    )

    def draw(self, context):
        layout = self.layout
        env = load_qa_blender.check_runtime_env()

        # 7-item beginner-friendly health check
        sbox = layout.box()
        hrow = sbox.row(align=True)
        hrow.label(text="环境自检（前 5 项全绿即可试播调参，全部绿勾即可畅享 GPU 自动炼丹）", icon="INFO")
        hrow.operator("cloth_qa.refresh_env_check", text="刷新自检", icon="FILE_REFRESH")

        col = sbox.column(align=True)
        # 1. Runner EXE
        col.label(
            text=f"1. 求解器 ClothQaRunner.exe：{'就绪' if env['exe_ok'] else '缺失（请重新安装插件 zip）'}",
            icon="CHECKMARK" if env["exe_ok"] else "ERROR",
        )
        # 2. .NET 10 Runtime
        r_net = col.row(align=True)
        if env["dotnet_ok"]:
            r_net.label(text=f"2. .NET 10 运行时：就绪 ({env['dotnet_ver']})", icon="CHECKMARK")
        else:
            r_net.label(text="2. .NET 10 运行时：未安装（必须安装 .NET 10 Runtime x64）", icon="ERROR")
            op_net = r_net.operator("cloth_qa.open_external_url", text="去微软官网下载", icon="URL")
            op_net.url = "https://dotnet.microsoft.com/download/dotnet/10.0"

        # 3. Smithbox (Havok + SoulsFormats + Registry)
        r_sb = col.row(align=True)
        if env["deps_ok"] and env["res_ok"]:
            r_sb.label(text=f"3. Smithbox 依赖与注册表：就绪（{env['deps_mode']}）", icon="CHECKMARK")
        else:
            r_sb.label(text="3. Smithbox 依赖：未配置（请在下方选择本机 Smithbox 3.0+ 根目录）", icon="ERROR")
            op_sb = r_sb.operator("cloth_qa.open_external_url", text="下载 Smithbox", icon="URL")
            op_sb.url = "https://github.com/vawser/Smithbox/releases"

        # 4. Oodle (game dir)
        if env["oodle_ok"]:
            col.label(text=f"4. Oodle 解压库 (oo2core_9)：就绪", icon="CHECKMARK")
        else:
            col.label(text="4. Oodle 解压库：未找到（请填写下方《黑夜君临》Game 游戏目录）", icon="ERROR")

        # 5. Animation library (6 archives)
        r_anim = col.row(align=True)
        if env["anim_ok"]:
            extra_warn = ""
            if env.get("anim_missing_optional"):
                extra_warn = f"（缺可选扩展包：{', '.join(env['anim_missing_optional'])}）"
            r_anim.label(text=f"5. 动作库 (c0000)：就绪{extra_warn}  ({env['anim_dir']})", icon="CHECKMARK")
        else:
            r_anim.label(text="5. 动作库 (c0000)：未找到（配置好 Smithbox 与游戏目录后，点右侧一键提取）", icon="ERROR")
        if env["deps_ok"] and env["oodle_ok"] and (not env["anim_ok"] or env.get("anim_missing_optional")):
            r_anim.operator("cloth_qa.extract_nr_anims", text="一键只读提取动作包", icon="IMPORT")

        # 6. Optuna (optional but recommended for auto-opt)
        r_opt = col.row(align=True)
        if env["optuna_ok"]:
            r_opt.label(text=f"6. Optuna 炼丹优化器：就绪 (v{env['optuna_ver']})", icon="CHECKMARK")
        else:
            r_opt.label(text="6. Optuna 炼丹优化器：未安装（不装也可自动用 NumPy 兜底，装上炼丹更聪明）", icon="INFO")
            r_opt.operator("cloth_qa.install_optuna", text="一键安装 Optuna", icon="IMPORT")

        # 7. OpenCL GPU Acceleration
        if env["opencl_ok"]:
            col.label(text=f"7. OpenCL 显卡初试加速：就绪 ({env['opencl_device']})", icon="CHECKMARK")
        else:
            col.label(text="7. OpenCL 显卡初试加速：未检测到独立 OpenCL 显卡（炼丹会自动回退多核 CPU，不影响使用）", icon="INFO")

        if _PIP_STATUS:
            sbox.label(text=f"Optuna 安装状态：{_PIP_STATUS}", icon="TIME")
        if _EXTRACT_STATUS:
            sbox.label(text=f"动作包提取状态：{_EXTRACT_STATUS}", icon="TIME")

        # Essential Paths (Only 3 simple folders!)
        pbox = layout.box()
        pbox.label(text="核心路径配置（只需配置这 3 项，开箱即用）", icon="FILE_FOLDER")
        pbox.prop(self, "smithbox_dir")
        pbox.prop(self, "game_dir")
        pbox.prop(self, "anim_dir")
        pbox.prop(self, "cache_dir")

        # Collapsible Advanced overrides
        abox = layout.box()
        abox.prop(self, "show_advanced", icon="TRIA_DOWN" if self.show_advanced else "TRIA_RIGHT", emboss=False)
        if self.show_advanced:
            abox.prop(self, "extra_opt_runs_dir")
            abox.prop(self, "libs_dir")
            abox.prop(self, "res_dir")
            abox.prop(self, "oodle_path")

        ubox = layout.box()
        row = ubox.row(align=True)
        row.label(text=f"用户持久化目录：{env['user_data_dir']}", icon="USER")
        row.operator("cloth_qa.open_user_data_dir", text="打开目录", icon="FILE_FOLDER")


def _get_user_data_dir() -> Path:
    if hasattr(bpy.utils, "extension_path_user"):
        try:
            return Path(bpy.utils.extension_path_user(__package__, create=True))
        except Exception:
            pass
    return Path(bpy.utils.user_resource("DATAFILES")) / "nightreign_cloth_qa"


def register():
    addon_dir = Path(__file__).resolve().parent
    user_dir = _get_user_data_dir()
    load_qa_blender.configure_extension_paths(__package__, addon_dir, user_dir)
    for cls in (
        ClothQaOpenUserDataDir,
        ClothQaRefreshEnvCheck,
        ClothQaOpenExternalUrl,
        ClothQaInstallOptuna,
        ClothQaExtractAnims,
        ClothQaAddonPreferences,
    ):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
        bpy.utils.register_class(cls)
    load_qa_blender.register_qa_ui(force=True)


def unregister():
    load_qa_blender.unregister_qa_ui()
    for cls in (
        ClothQaAddonPreferences,
        ClothQaExtractAnims,
        ClothQaInstallOptuna,
        ClothQaOpenExternalUrl,
        ClothQaRefreshEnvCheck,
        ClothQaOpenUserDataDir,
    ):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
# [Gemini-Web]
# [Antigravity]
