# `cloth_qa v3.8.2` 永久快检回归测试与维护约定

## 1. 快速运行命令

```powershell
# 默认 --fast 档（纯静态 + 核心单测，约 1~7 秒，不依赖外部游戏资产与显卡）
python tests\run_regression.py

# 仅跑 OpenCL GPU 硬件回归锁（缺外部样本或显卡时自动 SKIP 不误报）
python tests\run_regression.py --gpu

# 全量验收（--fast 9 项 + --gpu 5 项 = 14 项）
python tests\run_regression.py --all
```

> 可选显式覆盖参数：`--smithbox <dir>`、`--anim-dir <dir>`、`--parts <file.partsbnd.dcx>`、`--cloth <domain>`（对应环境变量 `SMITHBOX_DIR` / `CLOTH_QA_ANIM_DIR` / `CLOTH_QA_TEST_PARTS`）。默认纯相对自动探测，不写死任何个人绝对路径；全程对源资产严格只读，零残留临时目录。

## 2. 覆盖范围（共 14 项）

- **`--fast` 档（9 项）**：
  1. `cli_consistency`：AST/正则交叉核对 `cloth_opt_engine.py` 与 `runner_proj\Program.cs` 声明的全部 CLI 标志，校验 `load_qa_blender.py`、`blender_extension\__init__.py`、`cloth_opt_workflows.py` 发出的参数 100% 匹配。
  2. `redline_guard`：永久红线拦截校验（`AirDrag` / `CollidersEnable` / `LocalRangeEnable` 在 Python 白名单与 C# `ClothQaGpuPipeline` / `ClothQaHkxWriter` 中均不可放行）。
  3. `scorer_and_samplers`：`cloth_scorer.py` 连续 ≥4 帧穿帮重罚单测、`cloth_opt_samplers.py` 多通道 Morris 防误杀倒 U/耦合维且冻结死维单测、`TriStyleCmaEsOrchestrator` 批量生成与收敛单测。
  4. `package_and_privacy`：`blender_manifest.toml` 版本为 `3.8.2`、`dist\nightreign_cloth_qa_v3.8.2.zip` 零游戏资产/零第三方 DLL/零隐私泄露，且 `bin\` 与核心 `.py`（含 `qa_ui_panels.py` / `qa_viewport_overlay.py` / `qa_multi_compare.py`）与源码目录 SHA256 逐位一致。
  5. `ui_panels_integrity`：静态校验 `qa_ui_panels.py` 全部 9 个面板（4 主面板 + 5 子面板）的 `bl_parent_id` 闭环、全部 `h.<attr>` 宿主符号存在性、双模式 `__main__` 代理与热重载/解绑守卫、属性注册与卸载清零清单 1:1 对齐（`Scene=43 / WM=44`），以及 `_build_ab_run_plan` 空串/未知预设拦截。
  6. `lo_and_radius_cliff_audit`：校验 LO `_l` 贴图后缀审计输出结构、Check-5b 碰撞体半径断崖检测与膝/肘桥接球过滤防跨骨假阳性。
  7. `crease_peak_anti_dilution`：校验长卷尖峰折痕网格尺度归一化与 Top-5 病灶防稀释/防霸榜逻辑。
  8. `overlay_and_multi_compare`：校验 `qa_viewport_overlay.py` 进程级单例注册表、`qa_multi_compare.py` 2~4 套并发求解与按需透视叠加层（`qa_multi_sync_overlays` + `show_mc_hits`）及 `reset_file=True, preserve_ui=True` 契约。
  9. `v382_deadlock_and_multidisp`：校验 `format_optimizer_backend` 精确标签、校准/优化帕累托死锁检测（互斥红线/全员淘汰/低分零梯度与正常样本 0 误报）、C# 共享 `MatchClothDisplayMeshes` 多显示网排除静态体、遮腿裙摆有限 `maxN` 红线与 `FLVER BoundingBox` 溢出审计及活体 `--audit-structure` JSON 校验。
- **`--gpu` 档（5 项历史 Bug 永久回归锁）**：
  1. `check_opencl`：`ClothQaRunner.exe --check-opencl` 返回 `ok=true` 与 `global_mem_mb` / `max_mem_alloc_mb`。
  2. `s1_single_vs_dual`（S1 锁）：单卷 `mode="short"` vs 双卷 `mode="full"`（`vis_frame_stride=2`）8 项核心指标逐位 100% 一致。
  3. `m2_cam6_vs_cam14_ratio`（M2 锁）：初试 6 机位 / 14 机位均值比落在 `0.90 ~ 1.06`，防特写过校正复发。
  4. `m3_lazy_vis_rebuild`（M3 锁）：关闭 `--vis-enable` 启动后依次发 `full(s=2) → short(6c) → full(s=1)` 自动重建覆盖不漏帧。
  5. `m1_engine_routing_and_compare`（M1 锁）：`cpu + finals=auto + vis=opencl` 走 `gpu_strict_standalone + opencl_in_vram` 且 0 `.f32` 落盘；`finals=cpu + vis=opencl` 明确告警且不写 `base_cache`；`--compare-parts --vis-backend opencl`（配无效 `--blender-exe`）零落盘产出 `opencl_in_vram` 真实分数。

## 3. 稳态冻结区 vs 童子军微创区维护约定

- **稳态冻结区（C# / OpenCL 内核：`ClothQaRunner.cs`、`runner_proj/ClothQaGpu*.cs`、`runner_proj/ClothQaHkxWriter.cs`）**：无真实 Bug 或新算子需求不主动大拆重写；若改动须重跑 `run_regression.py --all` 与 `0.0000 mm` 写回对账，并重新打包验证 `dist\` 三方 SHA256 一致。
- **童子军微创区（Python 编排与界面层：`load_qa_blender.py` / `qa_ui_panels.py` / `qa_multi_compare.py` / `cloth_opt_engine.py` / `cloth_opt_workflows.py` / `cloth_scorer.py`）**：改动交付前先跑绿 `python tests\run_regression.py --fast`（涉及后端路由/视觉流程时加跑 `--all`），每修一个真实 Bug 补一条对应回归用例。

*—— by Antigravity / [Gemini-Web]*
