<#
.SYNOPSIS
    Build clean open-source Blender 4.2+ / 5.2 Extension zip package for Nightreign Cloth QA Workshop (v3.5.0+).
    STRICTLY excludes all copyrighted game assets (.dcx/.hkx/oo2core_9_win64.dll) and third-party DLLs (Smithbox/Havok/SoulsFormats).
.PARAMETER SkipBuildExe
    Skip recompiling bin\ClothQaRunner.exe before packaging.
.PARAMETER SmithboxDir
    Optional path to local Smithbox root folder (passed to runner_proj\build_runner.ps1 when compiling).
.PARAMETER Version
    Override manifest version (default: 3.5.0).
#>
param(
    [switch]$SkipBuildExe,
    [string]$SmithboxDir = "",
    [string]$Version = "3.5.0"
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
foreach ($pyf in @("load_qa_blender.py","gpu_visibility_scan.py","run_contact_radar.py","cloth_scorer.py","cloth_opt_engine.py","cloth_opt_gpu_worker.py","anim_dict.json")) {
    Copy-Item -LiteralPath (Join-Path $qaDir $pyf) -Destination (Join-Path $stageDir $pyf)
}

foreach ($pf in @("light_veil.json", "regular_skirt.json", "heavy_cape.json")) {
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
        if ($txt -match 'C:\\Users\\Administrator|Desktop\\AI|DSAnimStudio') {
            throw "AUDIT FAILED: Personal local path or legacy dependency reference found in $rel"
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
# [Gemini-Web]
# [Antigravity]
