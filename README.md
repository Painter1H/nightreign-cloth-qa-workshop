# 黑夜君临 · 布料可视化工坊（Nightreign Cloth QA Workshop）v3.8.2

> 一套专为《艾尔登法环：黑夜君临》（Elden Ring Nightreign）人物替换 Mod 作者打造的 **Blender 4.2+ / 5.x 插件与 CLI 工程工具链**：不用反复开关游戏，在 Blender 视口里就能 **60 FPS 预览真机级 Havok 2018 布料物理、`<1s` 静态/动态结构预检、2~4 套全模型同屏并排对比、热更新实时调参，并借助 OpenCL 1.2 全显存零落盘 14 机位自动「炼丹」与多层服装自动串联接力，最后安全克隆独立 ME3 测试副本**。

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Blender](https://img.shields.io/badge/Blender-4.2%2B%20%2F%205.2%20LTS-orange.svg)](https://www.blender.org/)
[![.NET](https://img.shields.io/badge/.NET-10.0%20Runtime-purple.svg)](https://dotnet.microsoft.com/download/dotnet/10.0)

---

## 核心功能一览

1. **物理透视眼、60 FPS 流畅回放与 `<1s` 前置结构体检**
   - 直接读取 `.partsbnd.dcx` 中的 FLVER2 网格与 Havok 2018 `_c.hkx` 布料物理，逐帧仿真并在 Blender 视口流畅回放。
   - **8 项前置结构预检 + LO `_l` 贴图后缀审计**：不到 1 秒即可揪出误钉 `OP[5]` 暗桩、稀疏列距/切弦长边、直系关节碰撞体接缝裂口（Check 5）、**碰撞体半径断崖预警（Check-5b）**、闭环底摆覆盖步幅预算（Check 6）、**遮腿裙摆有限 `maxN` 死锁红线**、**`FLVER BoundingBox` 溢出与 `NaN/Inf` 审计**及远景 `_l` 贴图后缀缺失，并在 3D 视口实时高亮问题点线。
   - 硬件深度测试双色穿模高亮（**深红=布料穿身、橙红=布料互穿**）、同域自穿模检测（Track C）、碰撞胶囊（含 `+pR` 粒子半径外扩壳）、`LocalRange` 限位针与热力图层。
2. **精简 4+5 N-Panel 界面、2~4 套并排对比与实时热调参**
   - 4 个主面板（**看片主控**、**动作试播**、**视角与穿模排错**、**AI 成果验收**）+ 5 个原生默认折叠子面板（**环境与历史缓存**、**多方案全模型并排**、**词典管理**、**手动微调物理**、**本地发起炼丹**，`qa_ui_panels.py`），配合进程级单例视口叠加层（`qa_viewport_overlay.py`），消除跨 `.blend` 切换重影。
   - **2~4 套全模型并发并排对比与分级叠加层**（`qa_multi_compare.py`）：支持线程池并发求解与按需同步穿模高亮、热力图、碰撞体/`+pR` 壳、模拟网与限位针，同时保留叠影 / 半透 / 并排 A/B 对比与自动参数 Diff。
   - 吸管戳选单部位约 1~2 秒原地零闪烁热刷新，支持 10 步撤销快照池与 62 条官方中文动作词典；内置 3 套已签字转正的官方角色考卷（**女爵 Duchess**、**隐士 Recluse**、**追踪者 Wylder**，支持主次权重去重联考）。
3. **v3.8.2 自动进化炼丹（多副显示网自动识别 + 帕累托死锁止损 + OpenCL 全显存 14 机位）**
   - **全工程多显示网 `MeshSim` 域自动识别**：单一真相源 `MatchClothDisplayMeshes()` 自动归类同一模拟域下的全部副显示网（如锁子甲/毛边/里衬），直接对完整 `.partsbnd.dcx` 炼丹零假阳性，彻底免除手工剥离代理包。
   - **帕累托死锁检测与早停保护**：在校准与炼丹收口自动检测互斥红线死锁与零梯度天花板（`STOP_PURE_SIM_DEADLOCK`），多轮首轮早停并在多域串联中阻断 `#2` 盲目写回，提示改走静息修型或伪物理混合方案。
   - **全显存零落盘 14 机位可见性光栅化**：纯 OpenCL 1.2 核（`ClothQaGpuVisScan.cs`）在显存内直接完成 14 机位真实遮挡与穿模像素统计，初试默认开启 6 机位真视觉直筛，复试全显存零 `.f32` 落盘，无 OpenCL 显卡或超显存护栏时**自动无感回退多核 CPU + 无头 Blender 扫描**。
   - **零依赖权威采样引擎**：QMC 冷启动 + 4 通道 Morris 全局敏感度筛选 + 纯 NumPy Full CMA-ES **三风格并行管理器**（均衡 / 稳健防穿 / 飘逸灵动），配合 4 套 v3 通用骨架评分卡（`light_veil`、`regular_skirt`、`heavy_cape`、`short_shawl`）、连续穿帮事件与 CVaR 尾部风险裁判、长卷尖峰折痕网格尺度归一化与防稀释机制。
   - **全套实战工作流与多域串联接力**：支持专属评分卡校准（`--calibrate-profile`）、多方案同尺盲比（`--compare-parts`）、Top-5 病灶归因卡，以及 `--chain-domains` 多层服装自动排序串联接力与前序域防回退门禁。
   - **安全隔离写回**：一键克隆独立的 ME3 测试副本（含远景 `_l` 同步与离线 `.me3` 配置），自动做 `0.0000 mm` 级 60Hz 离线仿真对账，**绝不修改你的原 Mod 文件**。

---

## 版本演进（v3.5.0 → v3.8.2）

| 版本 | 核心里程碑 |
| :--- | :--- |
| **v3.6.0** | `<1s` 静态结构预检（`ClothQaStructureAudit.cs`）；GPU/CPU 同口径折痕、下摆反卷、局部揉团面积保留率指标；新增 `short_shawl` 评分卡；轨道 B 互穿分账、主次联考权重与基础动作防回退门禁。 |
| **v3.7.0** | 6 项引擎不变量与 16 项正交精雕旋钮；4 套评分卡升级为 v3 通用骨架；肢体外露探针、动态气球/横向撕裂/瞬跳指标；Check 5（关节碰撞体裂口）与 Check 6（闭环底摆步幅预算）动态体检；`cloth_opt_workflows.py` 校准/盲比/闭环多轮精磨工作流。 |
| **v3.8.0** | 纯 OpenCL 1.2 全显存 14 机位零落盘可见性光栅化（`ClothQaGpuVisScan.cs`）与初试 6 机位真视觉直筛；QMC + 4 通道 Morris 筛选 + 三风格 Full CMA-ES 采样器（`cloth_opt_samplers.py`）；Track C 同域自穿模检测；Top-5 病灶归因卡；`--chain-domains` 单/多域自动串联接力与防回退门禁；`qa_ui_panels.py` 面板重构与永久回归套件 `tests/run_regression.py`。 |
| **v3.8.1** | LO `_l` 贴图后缀审计；Check-5b 碰撞体半径断崖预警与膝/肘桥接球严格过滤；长卷尖峰折痕网格尺度归一化与 Top-5 防稀释；进程级单例 `qa_viewport_overlay.py`；2~4 套全模型同屏并排对比 `qa_multi_compare.py`；`build_blender_extension.ps1 -SyncLocalBlender` 三方 SHA256 同步校验；独立盲审全量修复与 `--all` 13/13 回归全绿。 |
| **v3.8.2** | 全工程 8 处入口统一接入 `MatchClothDisplayMeshes()` 精准识别单域多副显示网（彻底免手工代理包）；`qa_multi_compare.py` 线程池并发求解与分级透视叠加层同步；帕累托死锁检测器（`STOP_PURE_SIM_DEADLOCK` 首轮早停 + 多域串联阻断写回）；遮腿裙摆有限 `maxN` 占比红线与 `FLVER BoundingBox` 溢出/`NaN/Inf` 确定性审计；精确优化器后端标签与独立盲审 11 项全修、`--all` 14/14 回归全绿。 |

---

## 运行环境要求（极简：仅需 Smithbox）

本插件**不夹带任何游戏版权资产和第三方 DLL**，使用前请确认本机具备以下 4 项免费环境：

| 依赖项 | 说明 | 获取方式 |
| :--- | :--- | :--- |
| **Blender 5.2 LTS（推荐） / 4.2+** | **已实机验收：Blender 5.2.6 LTS**（4.2~4.5 为理论兼容，欢迎反馈） | [Blender 官网](https://www.blender.org/download/) |
| **.NET 10.0 Runtime (x64)** | 运行自研高速求解器 `ClothQaRunner.exe` 与一键动作包提取所需（安装 .NET 10 Runtime 或 Desktop Runtime 均可） | [微软官网下载 .NET 10](https://dotnet.microsoft.com/download/dotnet/10.0) |
| **Smithbox 3.0+** | 提供开源 Havok/SoulsFormats 解析库与 NR 注册表 | [Smithbox Releases](https://github.com/vawser/Smithbox/releases) |
| **正版《黑夜君临》游戏目录** | 仅只读读取 `oo2core_9_win64.dll` 与提取 6 个 `c0000` 动作包 | Steam 正版安装目录 |

> **可选增强**：默认内置纯 NumPy Full CMA-ES 三风格引擎，无需任何额外包即可满血炼丹；如需切换 TPE 引擎，可在插件设置页点击 **「一键安装 Optuna」**。

---

## 5 分钟零基础安装步骤

- 人类点鼠标安装请看 👉 **[零基础保姆级安装教程 (docs/INSTALL_GUIDE_ZH.md)](docs/INSTALL_GUIDE_ZH.md)**
- 直接交给 AI 助手（Claude Code / Codex / Cursor 等）自动跑 CLI 体检、炼丹与写回，请把本仓库交给 AI，它会自动读取根目录的 👉 **[AI Agent 操作指南 (AGENTS.md)](AGENTS.md)**

1. 前往本仓库右侧 **[Releases](../../releases)** 页面，下载最新的 **`nightreign_cloth_qa_v3.8.2.zip`**（不用解压）。
2. 打开 Blender → 顶部菜单 **编辑 (Edit)** → **偏好设置 (Preferences)** → **获取扩展 (Get Extensions)** → 右上角下拉箭头 → **从磁盘安装 (Install from Disk...)** → 选中下载的 `.zip` 文件。
3. 勾选启用「**黑夜君临 · 布料可视化工坊**」，展开插件设置页，只需配置 **2~3 个路径**：
   - **Smithbox 根目录**：指向你本机解压好的 Smithbox 文件夹；
   - **游戏 Game 目录**：通常会自动探测 Steam 路径，未自动填出时手动指向 `ELDEN RING NIGHTREIGN\Game`；
   - **动作库目录**：直接点环境自检第 5 项右侧的 **「一键只读提取动作包」**，插件会自动用你本机的 Smithbox 从正版游戏提取 6 个 `c0000` 动作包（绝不改动游戏本体文件，约 10 秒完成）。
4. 回到 3D 视口，按键盘 **`N`** 键展开右侧边栏 → 点击 **`Cloth QA`** 标签页 → 选择你的 `.partsbnd.dcx` 皮肤包 → 点击 **「一键试播此皮肤包」** 开始体验！

---

## 从源码自行构建与回归测试（开发者可选）

```powershell
# 1. 需要 .NET 10 SDK、PowerShell 7 (pwsh) 与本机 Smithbox 3.0+
.\build_blender_extension.ps1 -SmithboxDir "<你的Smithbox根目录>" -Version "3.8.2"

# 2. 可选：构建后自动同步至本机已安装的 Blender 扩展目录并做 源码==ZIP==本机 三方 SHA256 校对
.\build_blender_extension.ps1 -SmithboxDir "<你的Smithbox根目录>" -Version "3.8.2" -SyncLocalBlender

# 3. 产物会生成在 dist\nightreign_cloth_qa_v3.8.2.zip（自带版权与脱敏自动审计）

# 4. 运行永久回归测试（默认 --fast 约 1~5 秒，零外部资产依赖；--all 含 OpenCL GPU 回归锁）
python tests\run_regression.py --fast
```

---

## 安全红线与免责声明

- **仅限离线模式使用 ME3 测试**：《艾尔登法环：黑夜君临》启用了 Easy Anti-Cheat（EAC）反作弊系统。所有 Mod 测试**必须通过 Mod Engine 3（ME3）在离线模式（`start_online = false`）下加载**，切勿直接覆盖游戏安装目录文件，也切勿携带 Mod 进入联机模式；违规操作导致的封号或存档风险由使用者自行承担。
- **绝不覆盖原文件**：插件的安全写回器强制拒绝写入与原 `.partsbnd.dcx` 相同的路径，只生成独立测试副本。
- **物理红线保护**：自动炼丹与写回器从底层严禁搜索或写回非运行时调试参数（`AirDrag` / `CollidersEnable` / `LocalRangeEnable`），确保输出 100% 符合游戏引擎规范。
- **版权声明**：本项目仅用于个人学习与离线 Mod 制作辅助，不附带、不分发任何游戏本体资产与第三方版权 DLL，详情见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

---

## 协议

本项目采用 **[MIT License](LICENSE)** 开源，维护者：**Painter1H**。
