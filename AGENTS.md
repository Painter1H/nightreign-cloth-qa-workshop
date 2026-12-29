# AGENTS.md — AI Agent 操作指南（Nightreign Cloth QA Workshop）

本仓库是《艾尔登法环：黑夜君临》（Elden Ring Nightreign）Havok 2018 布料物理离线仿真、穿模雷达、自动炼丹与安全写回工具链。
当你受用户委托分析或优化某个 `.partsbnd.dcx` 皮肤包的布料物理时，直接按下方标准流程通过 CLI 驱动工具链，**不要手搓二进制解析或直接编辑 `_c.hkx`**。

---

## 1. 安全红线（必须遵守）

1. **绝不覆盖原文件**：写回一律通过 `ClothQaRunner.exe --apply-params` 输出到独立的新目录/新文件名；写完后核对原 `.partsbnd.dcx` 哈希零变动。
2. **仅改真机白名单参数**：自动优化与写回只允许操作引擎真机运行时参数（阻尼、重力、拉伸/弯曲/限位刚度、子步数、`TransferMotion` 曲线与对称碰撞胶囊）。严禁将非运行时调试项（`AirDrag` / `CollidersEnable` / `LocalRangeEnable`）纳入搜索或写回。
3. **仅限离线 ME3 测试**：游戏启用 EAC 反作弊，所有游戏内验证必须通过 Mod Engine 3（ME3）离线模式加载，严禁修改 Steam 游戏安装目录。
4. **证据诚实**：明确区分「离线仿真/GPU 显眼度通过」与「游戏内 ME3 实机终验」，离线全绿不能替代游戏内实机验货。
5. **严禁污染仓库**：不要把 `.dcx` / `.hkx` / `.flver`、`oo2core_9_win64.dll` 或任何 Smithbox DLL 放入本仓库或提交到 Git。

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

### 步骤 2：摸底目标皮肤包的布料域
先做一次短片段仿真 + 双轨穿模雷达，读取 `qa_meta.json` 和 `qa_report.json` 获取精确的布料域名称（如 `FK_Skirt`、`BD_cape`）与基线穿模数据：
```powershell
.\bin\ClothQaRunner.exe --parts "<OrigParts.partsbnd.dcx>" --out "<ProbeOutDir>" `
  --anim-dir "<AnimDir>" --smithbox "<SmithboxDir>" --clips "a000_000000:1@60,a000_023200:2" --radar
```
- **完成标准**：从 `<ProbeOutDir>\qa_meta.json` 确认准确的 `--cloth` 域名列表。

### 步骤 3：运行自动进化炼丹（OpenCL GPU 初试 + 60Hz/14 机位复试）
使用 Blender 内置 Python（推荐，已自带 `numpy` 及可选 `optuna`，且复试可调无头 Blender GPU 14 机位扫描）或系统 Python 运行 `cloth_opt_engine.py`：
```powershell
python .\cloth_opt_engine.py `
  --parts "<OrigParts.partsbnd.dcx>" `
  --cloth "<ClothDomainName>" `
  --exam "duchess_exam,recluse_exam" `
  --trials 300 --finals 16 --stage1-backend auto --opt-colliders auto `
  --anim-dir "<AnimDir>" --smithbox "<SmithboxDir>" `
  --blender-exe "<blender.exe>" --out-dir "<RunOutDir>"
```
- 常用参数说明（完整列表查 `python .\cloth_opt_engine.py --help`）：
  - `--exam`：支持 `duchess_exam`（女爵）、`recluse_exam`（隐士）或逗号去重联考 `duchess_exam,recluse_exam`（均已 `verified: true`）。
  - `--opt-colliders auto`：两段式优化（42% 纯物理先导 → 58% 对称碰撞胶囊×物理联合冲顶，内置站立防鼓包红线）。
  - `--stage1-backend auto`：优先 OpenCL GPU（超 1,300 粒子或无 OpenCL 显卡自动无缝回退多核 CPU）。
  - 多部位优化时采用**串联接力**：每精炼完一个域，先按步骤 5 写出独立副本，再以该副本作为下一域的 `--parts` 输入，最后做全 8 域回归检查。
- **完成标准**：`<RunOutDir>\review_summary.md` 与 `<RunOutDir>\candidates.json` 生成且包含 `#1 / #2 / #3` 三套冠军方案。

### 步骤 4：解读产物并向人类汇报选型
读取 `<RunOutDir>\review_summary.md`（人类可读摘要）与 `<RunOutDir>\candidates.json`（结构化指标），对比原档与三套冠军（`#1 稳健防穿` / `#2 均衡推荐` / `#3 飘逸灵动`）的穿模降幅、静立膨胀（防鼓包）、飘逸度与站立微抖，**先请人类确认选哪套冠军再写回**。

### 步骤 5：安全隔离写回独立 ME3 副本
```powershell
.\bin\ClothQaRunner.exe --apply-params "<RunOutDir>\candidates.json" `
  --champion 2 --cloth "<ClothDomainName>" `
  --parts "<OrigParts.partsbnd.dcx>" --out-parts "<NewIsolatedDir>\parts\<same_name>.partsbnd.dcx" `
  --sync-lo --anim-dir "<AnimDir>" --smithbox "<SmithboxDir>" `
  --out-json "<NewIsolatedDir>\writeback_report.json"
```
- **完成标准**：退出码 `0`、`writeback_report.json` 离线复算对账最大误差 `< 0.1 mm`、原 `.partsbnd.dcx` 未被修改；提醒用户通过 ME3 离线启动游戏做最终实机验收。

---

## 3. 代码导航（按需查阅，避免盲读大文件）

| 任务场景 | 先看文件 |
| :--- | :--- |
| 查看全部求解/雷达/写回/校验 CLI 参数 | `.\bin\ClothQaRunner.exe --help` 或 `runner_proj/Program.cs` |
| 了解优化搜索空间、两段式碰撞体分组、产物结构 | `cloth_opt_engine.py` |
| 了解评分卡权重、防铁板与站立防鼓包红线 | `cloth_scorer.py`、`score_profiles/*.json` |
| 查看内置 62 条动作词典与已校验角色考卷 | `anim_dict.json`、`exam_suites/*.json` |
| 排查 Blender 插件 UI、面板与偏好设置问题 | `blender_extension/__init__.py`、`load_qa_blender.py`（仅按函数定位搜索，勿整文件通读） |
| 修改后重新打包纯净 Blender Extension zip | `.\build_blender_extension.ps1 -SmithboxDir "<SmithboxDir>" -Version "<Ver>"` |

*—— by Antigravity*
