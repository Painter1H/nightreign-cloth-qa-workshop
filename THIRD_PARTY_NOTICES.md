# 第三方开源组件致谢与版权声明（Third-Party Notices）

本项目（**Nightreign Cloth QA Workshop / 黑夜君临 · 布料可视化工坊**）本身以 MIT 协议开源，**严格遵守游戏版权与第三方开源许可边界**：

## 1. 严禁分发的版权与第三方文件

本仓库及所有 GitHub Release 插件包中，**绝不包含**以下任何文件：
- FromSoftware / Bandai Namco 游戏本体资产（如 `.partsbnd.dcx`、`.anibnd.dcx`、`.hkx`、`.flver`、`.tpf`、`.bdt`、`.bhd` 等）；
- RAD Game Tools 专有解压库 `oo2core_9_win64.dll`；
- 任何第三方工具的编译产物 DLL（如 Smithbox 的 `Andre.*.dll`、`Havok.*.dll`、`HavokTypeRegistry20180100_NR.xml` 等）。

上述运行依赖均由用户在本地自行获取正版游戏与官方开源工具，并在插件设置页指向本机目录以**只读方式**调用。

## 2. 致谢的开源项目与工具生态

本项目在离线解析、并行计算与工作流中依赖或配合以下优秀社区项目（请尊重其各自原始开源协议）：
- **Smithbox**（vawser 及贡献者）— 提供 `Andre.Core`、`Andre.SoulsFormats`、`Andre.IO` 及 `Havok.hk2018` / `HavokTypeRegistry20180100_NR.xml`：https://github.com/vawser/Smithbox
- **SoulsFormats**（TKGP / JKAnderson 及社区维护者）— 魂系容器与 FLVER2 格式解析库
- **HKLib / Havok.Files** — Havok 2018 序列化与类型定义支持
- **Mod Engine 3 (ME3)** — 用于离线隔离加载 Mod 测试：https://github.com/garyttierney/me3
- **Blender**（Blender Foundation）— 4.2+ / 5.x 3D 视口、Extension 插件体系与 GPU 离屏渲染接口
- **NumPy**（NumPy Developers）— 随 Blender 内置提供，用于内置 QMC、4 通道 Morris 敏感度筛选与 Full CMA-ES 三风格进化引擎（BSD License）：https://numpy.org/
- **Optuna**（Preferred Networks）— 可选的高级多目标超参数搜索引擎（MIT License）：https://github.com/optuna/optuna
- **OpenCL**（Khronos Group）— 用于本地显卡批量物理初试、均匀网格穿模雷达（Track A/B/C）与同显存 14 机位可见性光栅化加速
