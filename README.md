# 黑夜君临 · 布料可视化工坊（Nightreign Cloth QA Workshop）v3.5.0

> 一套专为《艾尔登法环：黑夜君临》（Elden Ring Nightreign）人物替换 Mod 作者打造的 **Blender 4.2+ / 5.x 插件**：不用反复开关游戏，在 Blender 视口里就能 **60 FPS 预览真机级 Havok 2018 布料物理、一眼定位穿模、热更新实时调参、同屏 A/B 对比，并借助 OpenCL 显卡加速自动「炼丹」找最优参数与碰撞体尺寸，最后安全克隆独立 ME3 测试副本**。

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Blender](https://img.shields.io/badge/Blender-4.2%2B%20%2F%205.2%20LTS-orange.svg)](https://www.blender.org/)
[![.NET](https://img.shields.io/badge/.NET-10.0%20Runtime-purple.svg)](https://dotnet.microsoft.com/download/dotnet/10.0)

---

## 核心功能一览

1. **物理透视眼 & 60 FPS 流畅回放**
   - 直接读取 `.partsbnd.dcx` 中的 FLVER2 网格与 Havok 2018 `_c.hkx` 布料物理，逐帧仿真并在 Blender 中流畅回放。
   - 支持碰撞胶囊（含 `+pR` 粒子半径外扩壳）、`LocalRange` 限位针、拉伸/深度热力图、以及硬件深度测试双色穿模高亮（**深红=布料穿身、橙红=布料互穿**）。
2. **内置 62 条官方中文动作词典 & 角色专属考卷**
   - 内置常用跑/走/冲刺/180°急转/跳落/法术/夜行者技艺绝招词典，支持导入外部词典或直接扫描任意 `.anibnd.dcx` / `.hkx`。
   - 内置经 5 项体检通过的「女爵」与「隐士」专属考卷（支持单考或去重联考）。
3. **实时调参与同屏 A/B 对比（支持 10 步 Ctrl+Z 撤销）**
   - 吸管戳选单部位即可约 1~2 秒原地零闪烁热刷新；支持叠影、半透、并排三种 A/B 对比模式与自动参数 Diff。
   - 内置校准过的游戏第三人称镜头（`QA_GameCam`）与 14 机位显眼度扫描，精准揪出玩家真正看得见的穿帮帧并一键跳转。
4. **v3.5.0 自动进化炼丹（OpenCL GPU 秒级初试 + GPU 14 机位复试）**
   - **OpenCL 显卡初试加速**：在本地独立显卡上并行求解物理与双轨穿模雷达，支持 `150 / 300 / 480` 组快速档位；遇到超密网格或无 OpenCL 显卡时**自动无感回退多核 CPU**。
   - **物理 × 碰撞体两段式联合优化**：自动把身体碰撞胶囊按人体部位左右严格镜像分组微调，配合**站立防鼓包红线**，只搜 100% 真机 `_c.hkx` 可写回的合法参数，最终输出 **#1 稳健防穿 / #2 均衡推荐 / #3 飘逸灵动** 三套冠军方案。
   - **安全隔离写回**：一键克隆独立的 ME3 测试副本（含远景 `_l` 同步与离线 `.me3` 配置），自动做 `< 0.1 mm` 离线仿真对账，**绝不修改你的原 Mod 文件**。

---

## 运行环境要求（极简：只需 Smithbox，无需 DSAnimStudio）

本插件**不夹带任何游戏版权资产和第三方 DLL**，使用前请确认本机具备以下 4 项免费环境：

| 依赖项 | 说明 | 获取方式 |
| :--- | :--- | :--- |
| **Blender 5.2 LTS（推荐） / 4.2+** | **已实机验收：Blender 5.2.6 LTS**（4.2~4.5 为理论兼容，欢迎反馈） | [Blender 官网](https://www.blender.org/download/) |
| **.NET 10.0 Runtime (x64)** | 运行自研高速求解器 `ClothQaRunner.exe` 与一键动作包提取所需（安装 .NET 10 Runtime 或 Desktop Runtime 均可） | [微软官网下载 .NET 10](https://dotnet.microsoft.com/download/dotnet/10.0) |
| **Smithbox 3.0+** | 提供开源 Havok/SoulsFormats 解析库与 NR 注册表 | [Smithbox Releases](https://github.com/vawser/Smithbox/releases) |
| **正版《黑夜君临》游戏目录** | 仅只读读取 `oo2core_9_win64.dll` 与提取 6 个 `c0000` 动作包 | Steam 正版安装目录 |

> **可选增强**：安装 `Optuna` 后自动炼丹更聪明；插件设置页提供 **「一键安装 Optuna」按钮**，不装也会自动用内置 NumPy 引擎正常运行。

---

## 5 分钟零基础安装步骤

- 人类点鼠标安装请看 👉 **[零基础保姆级安装教程 (docs/INSTALL_GUIDE_ZH.md)](docs/INSTALL_GUIDE_ZH.md)**
- 直接交给 AI 助手（Antigravity / Claude Code / Codex / Cursor 等）自动跑 CLI 炼丹与写回，请直接把本仓库交给 AI，它会自动读取根目录的 👉 **[AI Agent 操作指南 (AGENTS.md)](AGENTS.md)**

1. 前往本仓库右侧 **[Releases](../../releases)** 页面，下载最新的 **`nightreign_cloth_qa_v3.5.0.zip`**（不用解压）。
2. 打开 Blender → 顶部菜单 **编辑 (Edit)** → **偏好设置 (Preferences)** → **获取扩展 (Get Extensions)** → 右上角下拉箭头 → **从磁盘安装 (Install from Disk...)** → 选中下载的 `.zip` 文件。
3. 勾选启用「**黑夜君临 · 布料可视化工坊**」，展开插件设置页，只需配置 **2~3 个路径**：
   - **Smithbox 根目录**：指向你本机解压好的 Smithbox 文件夹；
   - **游戏 Game 目录**：通常会自动探测 Steam 路径，未自动填出时手动指向 `ELDEN RING NIGHTREIGN\Game`；
   - **动作库目录**：直接点环境自检第 5 项右侧的 **「一键只读提取动作包」**，插件会自动用你本机的 Smithbox 从正版游戏提取 6 个 `c0000` 动作包（绝不改动游戏本体文件，约 10 秒完成）。
4. （可选）点第 6 项右侧 **「一键安装 Optuna」**，等出现绿勾即可。
5. 回到 3D 视口，按键盘 **`N`** 键展开右侧边栏 → 点击 **`Cloth QA`** 标签页 → 选择你的 `.partsbnd.dcx` 皮肤包 → 点击 **「一键试播此皮肤包」** 开始体验！

---

## 从源码自行构建（开发者可选）

```powershell
# 1. 需要 .NET 10 SDK、PowerShell 7 (pwsh) 与本机 Smithbox 3.0+
.\build_blender_extension.ps1 -SmithboxDir "你的Smithbox根目录" -Version "3.5.0"

# 2. 产物会生成在 dist\nightreign_cloth_qa_v3.5.0.zip（自带版权与脱敏自动审计）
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

*—— by Antigravity*
