<#
.SYNOPSIS
    Read-only VFS extractor for Elden Ring Nightreign c0000 animation archives required by Nightreign Cloth QA Workshop.
    Uses the user's own local Smithbox (Andre.IO.dll) and Steam game directory. Never modifies any game file.
.PARAMETER GameDir
    Path to the user's Elden Ring Nightreign "Game" folder (containing Data0.bdt / oo2core_9_win64.dll).
.PARAMETER SmithboxDir
    Path to the user's local Smithbox root folder (containing Libs\Andre.IO.dll and Assets\UXM Dictionaries).
.PARAMETER OutDir
    Destination folder for the extracted 6 c0000*.anibnd.dcx archives.
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$GameDir,
    [Parameter(Mandatory = $true)]
    [string]$SmithboxDir,
    [Parameter(Mandatory = $true)]
    [string]$OutDir
)

$ErrorActionPreference = "Stop"

# Normalize if user picked parent folder of Game
if (-not (Test-Path -LiteralPath (Join-Path $GameDir "oo2core_9_win64.dll")) -and (Test-Path -LiteralPath (Join-Path $GameDir "Game\oo2core_9_win64.dll"))) {
    $GameDir = Join-Path $GameDir "Game"
}
if (-not (Test-Path -LiteralPath (Join-Path $GameDir "oo2core_9_win64.dll"))) {
    throw "未在游戏目录找到 oo2core_9_win64.dll：$GameDir（请确认指向 ELDEN RING NIGHTREIGN\Game 文件夹）"
}

$libs = if (Test-Path -LiteralPath (Join-Path $SmithboxDir "Libs\Andre.IO.dll")) {
    Join-Path $SmithboxDir "Libs"
} elseif (Test-Path -LiteralPath (Join-Path $SmithboxDir "Andre.IO.dll")) {
    $SmithboxDir
} else {
    throw "未在 Smithbox 目录找到 Libs\Andre.IO.dll：$SmithboxDir（请确认已下载最新版 Smithbox 3.0+）"
}

$sbRoot = if ((Split-Path -Leaf $libs) -ieq "Libs") { Split-Path -Parent $libs } else { $SmithboxDir }
$dictDir = Join-Path $sbRoot "Assets\UXM Dictionaries"
if (-not (Test-Path -LiteralPath $dictDir)) {
    throw "未找到 Smithbox 的 UXM 词典目录：$dictDir"
}

$targetPaths = @(
    "/chr/c0000.anibnd.dcx",
    "/chr/c0000_a00_hi.anibnd.dcx",
    "/chr/c0000_a00_lo.anibnd.dcx",
    "/chr/c0000_a2x.anibnd.dcx",
    "/chr/c0000_a4x.anibnd.dcx",
    "/chr/c0000_a9x.anibnd.dcx"
)

$env:PATH = "$libs;$GameDir;$env:PATH"
Push-Location -LiteralPath $libs
try {
    [System.AppDomain]::CurrentDomain.add_AssemblyResolve({
        param($sender, $args)
        $asmName = (New-Object System.Reflection.AssemblyName($args.Name)).Name
        $candidate = Join-Path $libs "$asmName.dll"
        if (Test-Path -LiteralPath $candidate) {
            return [System.Reflection.Assembly]::LoadFrom($candidate)
        }
        return $null
    })

    Add-Type -Path (Join-Path $libs "Andre.Core.dll")
    Add-Type -Path (Join-Path $libs "Andre.SoulsFormats.dll")
    Add-Type -Path (Join-Path $libs "Andre.IO.dll")

    Write-Host "[1/2] 正在只读挂载正版游戏虚拟文件系统 (绝不改动任何游戏文件)..."
    $vfs = [Andre.IO.VFS.ArchiveBinderVirtualFileSystem]::FromGameFolder($GameDir, [Andre.Core.Game]::NR, $dictDir)
    try {
        New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
        $okCount = 0
        Write-Host "[2/2] 正在提取 6 个基础与夜行者动作包到：$OutDir"
        foreach ($p in $targetPaths) {
            if (-not $vfs.FileExists($p)) {
                Write-Warning "游戏归档中未找到：$p（跳过）"
                continue
            }
            $mem = $vfs.ReadFileOrThrow($p)
            $bytes = $mem.ToArray()
            $dst = Join-Path $OutDir ([System.IO.Path]::GetFileName($p))
            [System.IO.File]::WriteAllBytes($dst, $bytes)
            $mb = [Math]::Round($bytes.Length / 1MB, 2)
            Write-Host "  [OK] $([System.IO.Path]::GetFileName($p)) ($mb MB)"
            $okCount++
        }
        if ($okCount -lt 2) {
            throw "核心动作包提取不足（仅成功 $okCount 个），请检查游戏目录与 Smithbox 版本。"
        }
        Write-Host "EXTRACT_ANIMS_OK: 共提取 $okCount / $($targetPaths.Count) 个动作包 -> $OutDir"
    } finally {
        $vfs.Dispose()
    }
} finally {
    Pop-Location
}
# [Antigravity]
