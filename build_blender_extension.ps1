<#
.SYNOPSIS
    Build clean open-source Blender 4.2+ / 5.2 Extension zip package for Nightreign Cloth QA Workshop (v3.8.0+).
    STRICTLY excludes all copyrighted game assets (.dcx/.hkx/oo2core_9_win64.dll) and third-party DLLs (Smithbox/Havok/SoulsFormats).
.PARAMETER SkipBuildExe
    Skip recompiling bin\ClothQaRunner.exe before packaging.
.PARAMETER SmithboxDir
    Optional path to local Smithbox root folder (passed to runner_proj\build_runner.ps1 when compiling).
.PARAMETER Version
    Override manifest version (default: 3.8.2).
.PARAMETER SyncLocalBlender
    Optional switch: after building & auditing ZIP, sync files to local Blender installed extension directory and verify 3-way SHA256 equality (source == zip == local Blender).
.PARAMETER BlenderExtDir
    Optional explicit local Blender extension directory (auto-discovers under %APPDATA%\Blender Foundation\Blender\*\extensions\user_default\nightreign_cloth_qa when omitted).
#>
param(
    [switch]$SkipBuildExe,
    [string]$SmithboxDir = "",
    [string]$Version = "3.8.2",
    [switch]$SyncLocalBlender,
    [string]$BlenderExtDir = ""
)

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem

$qaDir = $PSScriptRoot
$extSrc = Join-Path $qaDir "blender_extension"
$distDir = Join-Path $qaDir "dist"
$stageDir = Join-Path $distDir "_stage_build"

if (-not $SkipBuildExe) {
    Write-Host "[1/4] Building ClothQaRunner.exe (pure C# spline decoder + native anim extractor, zero DSAnimStudio)..."
    $buildScript = Join-Path $qaDir "runner_proj\build_runner.ps1"
    if (-not [string]::IsNullOrWhiteSpace($SmithboxDir)) {
        & $buildScript -SmithboxDir $SmithboxDir
    } else {
        & $buildScript
    }
    if ($LASTEXITCODE -ne 0) { throw "build_runner.ps1 failed with exit code $LASTEXITCODE" }
}

Write-Host "[2/4] Staging clean Blender Extension files (Version=$Version)..."
if (Test-Path -LiteralPath $stageDir) {
    Remove-Item -LiteralPath $stageDir -Recurse -Force
}
New-Item -ItemType Directory -Force -Path `
    $stageDir, `
    (Join-Path $stageDir "bin"), `
    (Join-Path $stageDir "scripts"), `
    (Join-Path $stageDir "custom_dicts"), `
    (Join-Path $stageDir "score_profiles"), `
    (Join-Path $stageDir "exam_suites") | Out-Null

# 1. Manifest (inject requested version cleanly) & __init__.py
$manifestRaw = [System.IO.File]::ReadAllText((Join-Path $extSrc "blender_manifest.toml"), [System.Text.Encoding]::UTF8)
$manifestOut = [Regex]::Replace($manifestRaw, '(?m)^version\s*=\s*"[^"]*"', "version = `"$Version`"")
[System.IO.File]::WriteAllText((Join-Path $stageDir "blender_manifest.toml"), $manifestOut, [System.Text.UTF8Encoding]::new($false))
Copy-Item -LiteralPath (Join-Path $extSrc "__init__.py") -Destination (Join-Path $stageDir "__init__.py")

# 2. Core Python modules, built-in dictionary, calibrated score profiles & verified exam suites
foreach ($pyf in @("load_qa_blender.py","qa_ui_panels.py","qa_viewport_overlay.py","qa_multi_compare.py","gpu_visibility_scan.py","run_contact_radar.py","cloth_scorer.py","cloth_opt_engine.py","cloth_opt_workflows.py","cloth_opt_samplers.py","cloth_opt_gpu_worker.py","anim_dict.json")) {
    Copy-Item -LiteralPath (Join-Path $qaDir $pyf) -Destination (Join-Path $stageDir $pyf)
}

foreach ($pf in @("light_veil.json", "regular_skirt.json", "heavy_cape.json", "short_shawl.json")) {
    $pp = Join-Path $qaDir "score_profiles\$pf"
    if (Test-Path -LiteralPath $pp) {
        Copy-Item -LiteralPath $pp -Destination (Join-Path $stageDir "score_profiles\$pf")
    }
}
foreach ($ef in (Get-ChildItem (Join-Path $qaDir "exam_suites") -Filter "*.json" -ErrorAction SilentlyContinue)) {
    if ($ef.Name -like "*_validate.json") { continue }
    Copy-Item -LiteralPath $ef.FullName -Destination (Join-Path $stageDir "exam_suites\$($ef.Name)")
}

# 3. Helper scripts (read-only animation extractor using user's own Smithbox & game dir)
foreach ($sf in @("extract_nr_anims.ps1")) {
    $sp = Join-Path $qaDir "scripts\$sf"
    if (Test-Path -LiteralPath $sp) {
        Copy-Item -LiteralPath $sp -Destination (Join-Path $stageDir "scripts\$sf")
    }
}

# 4. Example custom dictionary files (seeded to user persistent folder on first enable)
$customSrc = Join-Path $qaDir "custom_dicts"
foreach ($fn in @("README_外部词典说明.md", "示例_高危动作快捷包.json")) {
    $p = Join-Path $customSrc $fn
    if (Test-Path -LiteralPath $p) {
        Copy-Item -LiteralPath $p -Destination (Join-Path $stageDir "custom_dicts\$fn")
    }
}

# 5. Precompiled first-party ClothQaRunner.exe runtime ONLY (ZERO third-party or game DLLs)
foreach ($fn in @("ClothQaRunner.exe", "ClothQaRunner.dll", "ClothQaRunner.runtimeconfig.json")) {
    $srcF = Join-Path $qaDir "bin\$fn"
    if (-not (Test-Path -LiteralPath $srcF)) { throw "Missing runner binary: $srcF" }
    Copy-Item -LiteralPath $srcF -Destination (Join-Path $stageDir "bin\$fn")
}

# 6. Automated Copyright & Privacy Audit before zipping
Write-Host "[3/4] Running automated copyright & privacy audit on staged package..."
$stagedFiles = Get-ChildItem -LiteralPath $stageDir -Recurse -File
foreach ($f in $stagedFiles) {
    $rel = [System.IO.Path]::GetRelativePath($stageDir, $f.FullName).Replace('\', '/')
    if ($f.Extension -in @(".dcx", ".hkx", ".flver", ".tpf", ".bdt", ".bhd")) {
        throw "AUDIT FAILED: Copyrighted game asset found in stage: $rel"
    }
    if ($f.Extension -eq ".dll" -and $f.Name -ne "ClothQaRunner.dll") {
        throw "AUDIT FAILED: Third-party DLL found in stage: $rel"
    }
    if ($f.Extension -in @(".py", ".toml", ".json", ".ps1", ".md")) {
        $txt = [System.IO.File]::ReadAllText($f.FullName, [System.Text.Encoding]::UTF8)
        $privacyRegex = '(?i)([a-z]:\\users\\|Desktop[\\/]AI|人物替换Mod|角色工程|DSAnimStudio|SoulsAssetPipeline|防火女|深渊监视者|亚尔特留斯|firekeeper|abyss\s*watcher|artorias|A3_base|H4_sweet|m26_hugB|opt_proxy|v28_v\d+|exp_v28|smooth_leg|recluse_preview|build_v27|build_v19|bd_m_5060|bd_m_5020|\bc1400\b|\bc3040\b|\bc7720\b|\bFK_[a-z0-9_]+|\bBD_cape\b)'
        $m = [Regex]::Match($txt, $privacyRegex)
        if ($m.Success) {
            throw "AUDIT FAILED: Personal local path, legacy dependency, or private project identifier ('$($m.Value)') found in $rel"
        }
    }
}
Write-Host "  AUDIT_PASS: $($stagedFiles.Count) files verified (0 game assets, 0 third-party DLLs, 0 personal paths)."

# 7. Create Blender Extension ZIP (manifest at zip root, forward slashes)
New-Item -ItemType Directory -Force -Path $distDir | Out-Null
$zipName = "nightreign_cloth_qa_v${Version}.zip"
$zipPath = Join-Path $distDir $zipName
if (Test-Path -LiteralPath $zipPath) { Remove-Item -LiteralPath $zipPath -Force }

Write-Host "[4/4] Packing $zipPath..."
$fs = [System.IO.File]::Open($zipPath, [System.IO.FileMode]::Create)
try {
    $za = New-Object System.IO.Compression.ZipArchive($fs, [System.IO.Compression.ZipArchiveMode]::Create, $false, [System.Text.Encoding]::UTF8)
    try {
        $files = $stagedFiles | Sort-Object FullName
        foreach ($f in $files) {
            $rel = [System.IO.Path]::GetRelativePath($stageDir, $f.FullName).Replace('\', '/')
            $entry = $za.CreateEntry($rel, [System.IO.Compression.CompressionLevel]::Optimal)
            $es = $entry.Open()
            try {
                $inFs = [System.IO.File]::OpenRead($f.FullName)
                try { $inFs.CopyTo($es) } finally { $inFs.Dispose() }
            } finally {
                $es.Dispose()
            }
        }
    } finally {
        $za.Dispose()
    }
} finally {
    $fs.Dispose()
}

Remove-Item -LiteralPath $stageDir -Recurse -Force

$fi = Get-Item -LiteralPath $zipPath
$hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $zipPath).Hash.ToLower().Substring(0, 16)
Write-Host "EXT_BUILD_OK: $($fi.FullName) ($([Math]::Round($fi.Length / 1KB, 1)) KB | $($fi.Length) B | sha16=$hash)"

# 8. Optional local Blender extension sync + 3-way SHA256 verification (source == zip == local Blender) [Antigravity]
if ($SyncLocalBlender) {
    $targets = New-Object System.Collections.Generic.List[string]
    if (-not [string]::IsNullOrWhiteSpace($BlenderExtDir)) {
        $targets.Add($BlenderExtDir)
    } else {
        $appData = if (-not [string]::IsNullOrWhiteSpace($env:APPDATA)) { $env:APPDATA } else { [Environment]::GetFolderPath('ApplicationData') }
        $blRoot = if (-not [string]::IsNullOrWhiteSpace($appData)) { Join-Path $appData "Blender Foundation\Blender" } else { "" }
        if (-not [string]::IsNullOrWhiteSpace($blRoot) -and (Test-Path -LiteralPath $blRoot)) {
            foreach ($vd in (Get-ChildItem -LiteralPath $blRoot -Directory | Sort-Object Name -Descending)) {
                $cand = Join-Path $vd.FullName "extensions\user_default\nightreign_cloth_qa"
                if (Test-Path -LiteralPath $cand) {
                    $targets.Add($cand)
                }
            }
        }
    }
    if ($targets.Count -eq 0) {
        throw "SYNC_LOCAL_BLENDER_FAILED: No installed nightreign_cloth_qa extension directory found under APPDATA. Pass -BlenderExtDir explicitly or install ZIP via Blender first."
    }

    $zaRead = [System.IO.Compression.ZipFile]::OpenRead($zipPath)
    try {
        $zipRelSet = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
        foreach ($entry in $zaRead.Entries) {
            if (-not [string]::IsNullOrEmpty($entry.Name)) {
                [void]$zipRelSet.Add($entry.FullName.Replace('\', '/'))
            }
        }

        foreach ($dstRoot in $targets) {
            Write-Host "[Sync] Updating local Blender extension: $dstRoot"

            # 8a. Prune stale files not present in current ZIP manifest (skip __pycache__)
            $pruned = 0
            if (Test-Path -LiteralPath $dstRoot) {
                foreach ($existing in (Get-ChildItem -LiteralPath $dstRoot -Recurse -File -ErrorAction SilentlyContinue)) {
                    $relExisting = [System.IO.Path]::GetRelativePath($dstRoot, $existing.FullName).Replace('\', '/')
                    if ($relExisting -match '(^|/)__pycache__(/|$)') { continue }
                    if (-not $zipRelSet.Contains($relExisting)) {
                        Remove-Item -LiteralPath $existing.FullName -Force
                        $pruned++
                    }
                }
                # Remove empty directories left after pruning (skip __pycache__)
                foreach ($d in (Get-ChildItem -LiteralPath $dstRoot -Recurse -Directory -ErrorAction SilentlyContinue | Sort-Object { $_.FullName.Length } -Descending)) {
                    if ($d.Name -eq '__pycache__') { continue }
                    if ((Get-ChildItem -LiteralPath $d.FullName -Force -ErrorAction SilentlyContinue | Measure-Object).Count -eq 0) {
                        Remove-Item -LiteralPath $d.FullName -Force -ErrorAction SilentlyContinue
                    }
                }
            }

            # 8b. Write all ZIP entries & perform strict 3-way SHA256 verification (source == zip == local Blender)
            $checked = 0
            $threeWayChecked = 0
            foreach ($entry in $zaRead.Entries) {
                if ([string]::IsNullOrEmpty($entry.Name)) { continue }
                $relFwd = $entry.FullName.Replace('\', '/')
                $relWin = $relFwd.Replace('/', '\')
                $dstFile = Join-Path $dstRoot $relWin
                $dstParent = Split-Path -Parent $dstFile
                if (-not (Test-Path -LiteralPath $dstParent)) {
                    New-Item -ItemType Directory -Force -Path $dstParent | Out-Null
                }
                $ms = New-Object System.IO.MemoryStream
                try {
                    $es = $entry.Open()
                    try { $es.CopyTo($ms) } finally { $es.Dispose() }
                    $bytes = $ms.ToArray()
                } finally {
                    $ms.Dispose()
                }
                [System.IO.File]::WriteAllBytes($dstFile, $bytes)

                # Verify exact SHA256 match between ZIP entry and written local Blender file
                $sha = [System.Security.Cryptography.SHA256]::Create()
                try {
                    $zHash = ([System.BitConverter]::ToString($sha.ComputeHash($bytes))).Replace("-", "").ToLower()
                } finally {
                    $sha.Dispose()
                }
                $dHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $dstFile).Hash.ToLower()
                if ($zHash -ne $dHash) {
                    throw "SYNC_SHA256_MISMATCH: $relWin (zip=$zHash vs local=$dHash)"
                }

                # 3-way check against source tree (skip dynamically version-injected blender_manifest.toml)
                if ($relFwd -ne "blender_manifest.toml") {
                    $srcFile = if ($relFwd -eq "__init__.py") {
                        Join-Path $extSrc "__init__.py"
                    } else {
                        Join-Path $qaDir $relWin
                    }
                    if (-not (Test-Path -LiteralPath $srcFile)) {
                        throw "SYNC_3WAY_SOURCE_MISSING: $relFwd -> $srcFile"
                    }
                    $sHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $srcFile).Hash.ToLower()
                    if ($sHash -ne $zHash -or $sHash -ne $dHash) {
                        throw "SYNC_3WAY_SHA256_MISMATCH: $relFwd (src=$sHash vs zip=$zHash vs local=$dHash)"
                    }
                    $threeWayChecked++
                }
                $checked++
            }
            Write-Host "  SYNC_OK: $checked/$checked files synced (pruned $pruned stale) & 3-way SHA256 verified ($threeWayChecked src==zip==local) -> $dstRoot"
        }
    } finally {
        $zaRead.Dispose()
    }
}
# [Gemini-Web]
# [Antigravity]
