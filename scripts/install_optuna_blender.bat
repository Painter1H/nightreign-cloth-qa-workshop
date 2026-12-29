@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
title 一键给 Blender 内置 Python 安装 Optuna（自动进化炼丹优化器）

echo ====================================================================
echo   黑夜君临 · 布料可视化工坊 v3.5.0 —— Optuna 一键安装工具
echo ====================================================================
echo.
echo 说明：
echo   - Optuna 是自动进化炼丹的高级多目标搜索引擎（不装也能用内置 NumPy 兜底）。
echo   - 本脚本只向 Blender 内置 Python 增量安装 optuna，不改动系统 Python。
echo.

set "PY_EXE="

:: 1. 自动扫描常见 Blender 安装路径（官网版 + Steam 版）
for %%D in (C D E F G H) do (
    for %%V in (5.2 5.1 5.0 4.5 4.4 4.3 4.2) do (
        if not defined PY_EXE (
            if exist "%%D:\Program Files\Blender Foundation\Blender %%V\%%V\python\bin\python.exe" (
                set "PY_EXE=%%D:\Program Files\Blender Foundation\Blender %%V\%%V\python\bin\python.exe"
            )
        )
    )
    if not defined PY_EXE (
        for %%P in ("%%D:\Program Files (x86)\Steam\steamapps\common\Blender" "%%D:\Program Files\Steam\steamapps\common\Blender" "%%D:\SteamLibrary\steamapps\common\Blender") do (
            if exist "%%~P" (
                for /d %%S in ("%%~P\*") do (
                    if not defined PY_EXE (
                        if exist "%%~S\python\bin\python.exe" (
                            set "PY_EXE=%%~S\python\bin\python.exe"
                        )
                    )
                )
            )
        )
    )
)

if defined PY_EXE (
    echo [自动探测到 Blender Python]:
    echo   "%PY_EXE%"
    echo.
    choice /C YN /M "是否安装到此 Blender？(Y=确认安装 / N=手动输入路径)"
    if errorlevel 2 set "PY_EXE="
)

if not defined PY_EXE (
    echo.
    echo 请把你电脑上 Blender 安装目录拖进这个窗口（或直接粘贴路径，例如 D:\Blender\5.2），然后按回车：
    set /p "BL_DIR=> "
    set "BL_DIR=!BL_DIR:"=!"
    if exist "!BL_DIR!\python\bin\python.exe" (
        set "PY_EXE=!BL_DIR!\python\bin\python.exe"
    ) else (
        for /d %%S in ("!BL_DIR!\*") do (
            if exist "%%~S\python\bin\python.exe" set "PY_EXE=%%~S\python\bin\python.exe"
        )
    )
)

if not defined PY_EXE (
    echo.
    echo [错误] 未找到 python\bin\python.exe，请检查路径后重试。
    pause
    exit /b 1
)

echo.
echo [1/2] 正在检查 pip...
"%PY_EXE%" -m ensurepip --upgrade >nul 2>&1

echo [2/2] 正在安装 optuna（如网络较慢请耐心等待约 15~60 秒）...
"%PY_EXE%" -m pip install --upgrade optuna
if errorlevel 1 (
    echo.
    echo [提示] 常规安装失败（可能是权限或网络），正在尝试用户目录 + 清华镜像安装...
    "%PY_EXE%" -m pip install --user --upgrade optuna -i https://pypi.tuna.tsinghua.edu.cn/simple
)

echo.
"%PY_EXE%" -c "import optuna; print('[成功] Optuna 已就绪，版本:', optuna.__version__)"
if errorlevel 1 (
    echo [失败] Optuna 安装未成功。你仍可正常使用插件，炼丹会自动回退内置 NumPy 引擎。
) else (
    echo 请回到 Blender 插件设置页点一下「刷新环境自检」，即可看到绿勾！
)
echo.
pause
:: [Antigravity]
