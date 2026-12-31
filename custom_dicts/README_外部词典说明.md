# 外部动作词典使用说明（`custom_dicts/`）

本目录用于存放 **自定义 / 第三方 Mod 动作词典（`.json`）**，与内置 `../anim_dict.json` 完全隔离——升级工具不会覆盖你自己的词典。

## 两种加载方式

1. **自动扫描目录（即放即用）**：把 `.json` 词典直接丢进本目录 `custom_dicts/`，在 Blender 侧栏【动作试播 → 词典管理】点「**刷新词典**」即自动合并进下拉列表。
2. **面板一键导入**：点【动作试播 → 词典管理】里的「**导入外部词典 (.json)**」，选择电脑上任意位置的 `.json` 文件（例如直接指到你自己 Mod 工程目录里），支持随时一键卸载。

## 不想手写 JSON？直接自动扫描生成

在 Blender【动作试播 → 词典管理】点击「**从 .anibnd/.hkx 扫描生成词典**」，选中任意 `.anibnd.dcx` 或单个松散 `.hkx` 动作文件：
- 工具会自动调 `ClothQaRunner.exe --scan-anibnd` 扫描包内全部合法动画（同时支持原版样条压缩 `hkaSplineCompressedAnimation` 与自制未压缩 `hkaInterleavedUncompressedAnimation`）；
- 自动读取时长、60fps 帧数、根运动状态并匹配英文原名；
- 自动把生成的 `.json` 保存到本目录并立即载入下拉菜单，你只需把常用几条的 `cn_name` 改成顺口的中文名即可。

## JSON 字段规范（最小示例见同目录 `示例_高危动作快捷包.json`）

- `name`：词典名称（用于面板提示）。
- `skeleton_archive`（可选）：该词典动作对应的源骨架 `.anibnd.dcx` 路径（**优先按相对本 JSON 所在目录解析**，也支持绝对路径；不填则默认复用 `nr_c0000_anims/c0000.anibnd.dcx`）。
- `categories`：分类数组 `[{ "id": "分类ID", "name": "面板显示名" }]`。
- `clips`：单条动作数组，每项包含：
  - `id`：动作名（`.anibnd.dcx` 内的 `.hkx` 文件名，不含扩展名；若 `archive` 直接指单个 `.hkx`，可填任意识别名）。
  - `cn_name`：面板里显示的中文名。
  - `category`：所属分类 ID。
  - `archive`：目标 `.anibnd.dcx` 或单个松散 `.hkx` 路径（优先按**相对本 JSON 所在目录**解析，也可写绝对路径或 `nr_c0000_anims` 下的文件名）。
  - `default_loops`：默认循环次数（整数 `1~10`）。
  - `skeleton_archive`（可选）：单条动作专属骨架覆盖。
  - `note`（可选）：悬停提示说明。
- `presets`（可选）：多动作一键组合包 `[{ "id": "...", "name": "...", "clips": ["路径|动作ID:循环数", ...] }]`。

*—— by [Gemini-Web]*
