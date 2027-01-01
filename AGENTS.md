# AGENTS.md — AI Agent 操作指南（Nightreign Cloth QA Workshop v3.8.2）

本仓库是《艾尔登法环：黑夜君临》（Elden Ring Nightreign）Havok 2018 布料物理离线仿真、`<1s` 前置结构体检、OpenCL 1.2 全显存 14 机位穿模雷达、自动炼丹、多域串联接力与安全写回工具链。
当你受用户委托分析、诊断或优化某个 `.partsbnd.dcx` 皮肤包的布料物理时，请严格按下方标准流程通过 CLI 驱动工具链，**不要手搓二进制解析或直接编辑 `_c.hkx`**。

---

## 1. 安全红线（必须遵守）

1. **绝不覆盖原文件**：写回一律通过 `ClothQaRunner.exe --apply-params` 输出到独立的新目录/新文件名；写完后核对原 `.partsbnd.dcx` 哈希零变动。
2. **仅改真机白名单参数**：自动优化与写回只允许操作引擎真机运行时参数（阻尼、重力、拉伸/弯曲/限位刚度、子步数、v3.7 正交精雕旋钮、`TransferMotion` 曲线与对称碰撞胶囊）。严禁将非运行时调试项（`AirDrag` / `CollidersEnable` / `LocalRangeEnable`）纳入搜索或写回。
3. **仅限离线 ME3 测试**：游戏启用 EAC 反作弊，所有游戏内验证必须通过 Mod Engine 3（ME3）离线模式加载，严禁修改 Steam 游戏安装目录。
4. **证据诚实**：明确区分「离线仿真 / OpenCL 14 机位通过」与「游戏内 ME3 实机终验」，离线全绿不能替代游戏内实机验货。
5. **严禁污染仓库**：不要把 `.dcx` / `.hkx` / `.flver` / `.tpf` / `.bdt` / `.bhd`、`oo2core_9_win64.dll` 或任何 Smithbox DLL 放入本仓库或提交到 Git。
6. **设备自适应红线**：显存与片上共享内存护栏按设备实测上限（`CL_DEVICE_MAX_MEM_ALLOC_SIZE` / `CL_DEVICE_GLOBAL_MEM_SIZE` / `CL_DEVICE_LOCAL_MEM_SIZE`）动态计算，禁止写死特定显卡型号常量。

---

## 2. 标准端到端工作流（AI 替人类调布料）

### 步骤 1：确认运行依赖与可执行文件
需要用户本机已准备：**`.NET 10.0 Runtime`**、**`Smithbox 3.0+`** 目录（含 `Libs\` 与 `Res\`）、正版游戏 **`Game\`** 目录（含 `oo2core_9_win64.dll`）。
- 若仓库内尚无 `bin\ClothQaRunner.exe`：先运行构建脚本（需 `.NET 10 SDK` + PowerShell 7）：
  ```powershell
  .\runner_proj\build_runner.ps1 -SmithboxDir "<SmithboxDir>"
  ```
- 若尚无 6 个 `c0000` 动作包，直接用内置原生提取器只读提取（不改游戏目录，无需 PowerShell 7）：
  ```powershell
  .\bin\ClothQaRunner.exe --extract-anims --game-dir "<GameDir>" --smithbox "<SmithboxDir>" --out "<AnimDir>"
  ```
- **完成标准**：`bin\ClothQaRunner.exe --check-opencl` 正常退出且 `<AnimDir>` 内至少存在 `c0000.anibnd.dcx` 与 `c0000_a00_hi.anibnd.dcx`。

### 步骤 2：`<1s` 前置结构体检与域名摸底
先执行前置结构体检（覆盖暗桩、稀疏边、切弦边、Check 5 关节碰撞体裂口、**Check-5b 碰撞体半径断崖**、Check 6 底摆覆盖步幅预算、**遮腿裙摆有限 `maxN` 死锁红线**、**`FLVER BoundingBox` 溢出/`NaN/Inf` 审计**与 **LO `_l` 贴图后缀审计**），获取精确的布料域名列表（如 `Skirt`、`Cape`）与结构红警（单域多副显示网已由 `MatchClothDisplayMeshes` 全自动识别，无需手工制作代理包）：
```powershell
.\bin\ClothQaRunner.exe --audit-structure --parts "<OrigParts.partsbnd.dcx>" `
  --exam "exam_suites/duchess_exam.json" --anim-dir "<AnimDir>" --smithbox "<SmithboxDir>" `
  --out-json "<AuditOutDir>\structure_audit.json"
```
- 若发现 `CRITICAL` 级结构硬伤（如误钉暗桩、严重碰撞体断崖、遮腿裙摆有限 `maxN` 死锁、`FLVER BoundingBox` 异常或底摆周长严重不足），优先反馈给用户先修模型/骨骼，避免靠物理参数硬顶。
- 若 `--calibrate-profile` 或炼丹结果触发 **`feasibility_alert == "STOP_PURE_SIM_DEADLOCK"`**：严禁继续追加试次、轮次或盲目放宽碰撞体护栏，须暂停自动写回并将冲突指标汇报给用户，评估改走静息修型或真/伪物理混合方案。

### 步骤 3：可选专属校准与多版本同尺盲比
- **专属评分卡校准**（约 5 秒，输出静态贴身间隙、底摆步幅与肇事碰撞体排行）：
  ```powershell
  python .\cloth_opt_engine.py --calibrate-profile `
    --parts "<OrigParts.partsbnd.dcx>" --cloth "<ClothDomainName>" `
    --exam "duchess_exam" --anim-dir "<AnimDir>" --smithbox "<SmithboxDir>" `
    --out-dir "<CalibOutDir>"
  ```
- **多版本同尺盲比**（支持 OpenCL 全显存 14 机位零落盘）：
  ```powershell
  python .\cloth_opt_engine.py --compare-parts "<PartsA.partsbnd.dcx>,<PartsB.partsbnd.dcx>" `
    --cloth "<ClothDomainName>" --exam "duchess_exam" --vis-backend opencl `
    --anim-dir "<AnimDir>" --smithbox "<SmithboxDir>" --out-dir "<CompareOutDir>"
  ```

### 步骤 4：运行自动进化炼丹（单域 / 多域串联接力）
- **单域全显存自动炼丹**（默认 `Morris + Tri-Style Full CMA-ES`、`--vis-backend auto`、`--stage1-vis-cams 6`）：
  ```powershell
  python .\cloth_opt_engine.py `
    --parts "<OrigParts.partsbnd.dcx>" `
    --cloth "<ClothDomainName>" `
    --exam "duchess_exam,recluse_exam" `
    --trials 720 --finals 16 --rounds 2 `
    --stage1-backend auto --finals-backend auto --vis-backend auto `
    --opt-colliders auto `
    --anim-dir "<AnimDir>" --smithbox "<SmithboxDir>" `
    --out-dir "<RunOutDir>"
  ```
- **多域自动串联接力**（`--chain-domains auto` 按里层→中层→外层→肩披→袖带→发辫自动排序，每棒隔离写回 + `0.0000 mm` 对账 + 前序已锁定域防回退门禁）：
  ```powershell
  python .\cloth_opt_engine.py `
    --parts "<OrigParts.partsbnd.dcx>" `
    --chain-domains auto `
    --exam "duchess_exam,recluse_exam" `
    --trials 480 --rounds 1 `
    --anim-dir "<AnimDir>" --smithbox "<SmithboxDir>" `
    --out-dir "<ChainOutDir>"
  ```
- 常用参数说明（完整列表查 `python .\cloth_opt_engine.py --help`）：
  - `--exam`：支持 `duchess_exam`（女爵）、`recluse_exam`（隐士）、`wylder_exam`（追踪者）以及主次权重联考（如 `recluse_exam:0.7,duchess_exam:0.3`）。
  - `--profile`：支持 `light_veil`、`regular_skirt`、`heavy_cape`、`short_shawl`（v3 通用骨架）或自定义校准卡 JSON。
  - `--vis-backend auto|opencl|blender`：默认 `auto` 优先走 OpenCL 1.2 全显存 14 机位零落盘光栅化，无显卡或超限自动无缝回退无头 Blender 扫描。
  - `--sampler cmaes|tpe`：默认 `cmaes`（内置纯 NumPy Full CMA-ES 三风格并行管理器，零额外依赖）。

### 步骤 5：解读产物、向人类汇报并安全隔离写回
读取 `<RunOutDir>\review_summary.md`（含 **Top-5 病灶归因卡** 与同域自穿模统计）和 `<RunOutDir>\candidates.json`，对比原档与三套冠军（`#1 稳健防穿` / `#2 均衡推荐` / `#3 飘逸灵动`）的核心指标，**先请人类确认选哪套冠军再写回**：
```powershell
.\bin\ClothQaRunner.exe --apply-params "<RunOutDir>\candidates.json" `
  --champion 2 --cloth "<ClothDomainName>" `
  --parts "<OrigParts.partsbnd.dcx>" --out-parts "<NewIsolatedDir>\parts\<same_name>.partsbnd.dcx" `
  --sync-lo --anim-dir "<AnimDir>" --smithbox "<SmithboxDir>" `
  --out-json "<NewIsolatedDir>\writeback_report.json"
```
- **完成标准**：退出码 `0`、`writeback_report.json` 离线复算对账最大误差 `< 0.1 mm`、原 `.partsbnd.dcx` 未被修改；提醒用户通过 ME3 离线启动游戏做最终实机验收。

---

## 3. 代码导航与回归验证（按需查阅，避免盲读大文件）

| 任务场景 | 先看文件 |
| :--- | :--- |
| 查看全部求解/体检/雷达/写回/校验 CLI 参数 | `.\bin\ClothQaRunner.exe --help` 或 `runner_proj/Program.cs` |
| 前置 6 项结构体检、Check-5b 断崖与 LO `_l` 审计 | `runner_proj/ClothQaStructureAudit.cs` |
| OpenCL 1.2 同显存 14 机位可见性光栅化 | `runner_proj/ClothQaGpuVisScan.cs` |
| 了解优化搜索空间、双卷融合、两段式碰撞体分组 | `cloth_opt_engine.py` |
| 了解 QMC + Morris + 三风格 Full CMA-ES 采样器 | `cloth_opt_samplers.py` |
| 了解校准、盲比、Top-5 归因卡与多域串联接力 | `cloth_opt_workflows.py` |
| 了解 v3 评分卡、防稀释折痕、CVaR/连续穿帮与红线 | `cloth_scorer.py`、`score_profiles/*.json` |
| 查看内置 62 条动作词典与 3 套已签字角色考卷 | `anim_dict.json`、`exam_suites/*.json` |
| 排查 Blender 插件 UI 面板、视口叠加层与多版本并排对比 | `blender_extension/__init__.py`、`qa_ui_panels.py`、`qa_viewport_overlay.py`、`qa_multi_compare.py`、`load_qa_blender.py`（按函数定位搜索） |
| 修改后重新打包并做三方 SHA256 校验 | `.\build_blender_extension.ps1 -SmithboxDir "<SmithboxDir>" -Version "3.8.2" [-SyncLocalBlender]` |
| 运行永久回归测试（改动代码前后的交差门禁） | `python tests\run_regression.py --fast`（或 `--all` 含 OpenCL GPU 锁） |
