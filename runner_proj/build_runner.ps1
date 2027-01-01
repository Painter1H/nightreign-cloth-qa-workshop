# Build standalone ClothQaRunner.exe (net10.0) directly via installed .NET SDK Roslyn + AppHost (zero NuGet / zero DSAnimStudio needed)
param(
    [string]$SmithboxDir = ""
)

$ErrorActionPreference = "Stop"

# Microsoft.NET.HostModel.dll targets .NET 8+/10; auto-delegate to PowerShell 7 (pwsh) when invoked from Windows PowerShell 5.1 [Gemini-Web]
if ($PSVersionTable.PSVersion.Major -lt 7) {
    $pwshCmd = Get-Command pwsh -ErrorAction SilentlyContinue
    if ($pwshCmd) {
        $fwd = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $PSCommandPath)
        if (-not [string]::IsNullOrWhiteSpace($SmithboxDir)) {
            $fwd += @("-SmithboxDir", $SmithboxDir)
        }
        & $pwshCmd.Source @fwd
        exit $LASTEXITCODE
    }
    throw "build_runner.ps1 requires PowerShell 7+ (pwsh) to load .NET 10 Microsoft.NET.HostModel.dll."
}

$projDir = $PSScriptRoot
$qaDir = Split-Path -Parent $projDir
$binDir = Join-Path $qaDir "bin"
New-Item -ItemType Directory -Force -Path $binDir | Out-Null

# Resolve Smithbox Libs directory (parameter -> SMITHBOX_DIR env -> sibling/parent workspace probe)
if ([string]::IsNullOrWhiteSpace($SmithboxDir)) {
    $SmithboxDir = $env:SMITHBOX_DIR
}
if ([string]::IsNullOrWhiteSpace($SmithboxDir)) {
    # Probe common relative paths without hardcoding user-specific paths
    $probeDirs = @(
        (Join-Path $qaDir "Smithbox"),
        (Join-Path (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $qaDir)))) "工具\Smithbox")
    )
    foreach ($pd in $probeDirs) {
        if (Test-Path -LiteralPath (Join-Path $pd "Libs\Havok.hk2018.dll")) {
            $SmithboxDir = $pd
            break
        }
    }
}
if ([string]::IsNullOrWhiteSpace($SmithboxDir)) {
    throw "Smithbox directory not found. Pass -SmithboxDir <path-to-Smithbox> or set environment variable SMITHBOX_DIR."
}
$sbLibs = if (Test-Path -LiteralPath (Join-Path $SmithboxDir "Libs\Havok.hk2018.dll")) {
    Join-Path $SmithboxDir "Libs"
} elseif (Test-Path -LiteralPath (Join-Path $SmithboxDir "Havok.hk2018.dll")) {
    $SmithboxDir
} else {
    throw "Cannot find Havok.hk2018.dll under SmithboxDir: $SmithboxDir"
}

# Discover latest .NET 10 SDK from `dotnet --list-sdks`
$sdkLines = & dotnet --list-sdks
$sdkLine = $sdkLines | Where-Object { $_ -match '^10\.' } | Select-Object -Last 1
if (-not $sdkLine) { $sdkLine = $sdkLines | Select-Object -Last 1 }
if ($sdkLine -notmatch '^(\S+)\s+\[(.+)\]$') {
    throw "Cannot parse dotnet SDK path from: $sdkLine"
}
$sdkVer = $Matches[1]
$sdkRoot = $Matches[2]
$sdkDir = Join-Path $sdkRoot $sdkVer
$dotnetRoot = Split-Path -Parent $sdkRoot

$cscDll = Join-Path $sdkDir "Roslyn\bincore\csc.dll"
$refPackRoot = Join-Path $dotnetRoot "packs\Microsoft.NETCore.App.Ref"
$refVerDir = Get-ChildItem $refPackRoot | Where-Object { $_.Name -match '^10\.' } | Sort-Object Name -Descending | Select-Object -First 1
if (-not $refVerDir) { $refVerDir = Get-ChildItem $refPackRoot | Sort-Object Name -Descending | Select-Object -First 1 }
$refDir = Join-Path $refVerDir.FullName "ref\net10.0"

$hostPackRoot = Join-Path $dotnetRoot "packs\Microsoft.NETCore.App.Host.win-x64"
$hostVerDir = Get-ChildItem $hostPackRoot | Where-Object { $_.Name -match '^10\.' } | Sort-Object Name -Descending | Select-Object -First 1
if (-not $hostVerDir) { $hostVerDir = Get-ChildItem $hostPackRoot | Sort-Object Name -Descending | Select-Object -First 1 }
$appHostTpl = Join-Path $hostVerDir.FullName "runtimes\win-x64\native\apphost.exe"
$hostModelDll = Join-Path $sdkDir "Microsoft.NET.HostModel.dll"

$outDll = Join-Path $binDir "ClothQaRunner.dll"
$outExe = Join-Path $binDir "ClothQaRunner.exe"
$outCfg = Join-Path $binDir "ClothQaRunner.runtimeconfig.json"

# Build response file for csc.dll
$rspPath = Join-Path $projDir "csc_build.rsp"
$rspLines = New-Object System.Collections.Generic.List[string]
$rspLines.Add("-target:exe")
$rspLines.Add("-optimize+")
$rspLines.Add("-langversion:latest")
$rspLines.Add("-nullable:disable")
$rspLines.Add("-nowarn:CS8600,CS8601,CS8602,CS8603,CS8604,CS8618,CS8625,CS0649,CS0169,CS1701,CS1702")
$rspLines.Add("-nologo")
$rspLines.Add("-out:`"$outDll`"")

foreach ($r in (Get-ChildItem $refDir -Filter "*.dll")) {
    $rspLines.Add("-r:`"$($r.FullName)`"")
}
foreach ($dll in @("Andre.Core.dll","Andre.SoulsFormats.dll","Andre.IO.dll","Havok.Core.dll","Havok.Shared.dll","Havok.Formats.dll","Havok.hk2018.dll","Havok.Files.dll")) {
    $rspLines.Add("-r:`"$(Join-Path $sbLibs $dll)`"")
}
$rspLines.Add("`"$(Join-Path $projDir 'Program.cs')`"")
$rspLines.Add("`"$(Join-Path $projDir 'ClothQaAnimExtractor.cs')`"")
$rspLines.Add("`"$(Join-Path $projDir 'HavokSplineDecoder.cs')`"")
$rspLines.Add("`"$(Join-Path $projDir 'ClothQaRadar.cs')`"")
$rspLines.Add("`"$(Join-Path $projDir 'ClothQaValidator.cs')`"")
$rspLines.Add("`"$(Join-Path $projDir 'ClothQaStructureAudit.cs')`"")
$rspLines.Add("`"$(Join-Path $projDir 'ClothQaBatchEval.cs')`"")
$rspLines.Add("`"$(Join-Path $projDir 'ClothQaGpuBatch.cs')`"")
$rspLines.Add("`"$(Join-Path $projDir 'ClothQaGpuRadar.cs')`"")
$rspLines.Add("`"$(Join-Path $projDir 'ClothQaGpuVisScan.cs')`"")
$rspLines.Add("`"$(Join-Path $projDir 'ClothQaGpuPipeline.cs')`"")
$rspLines.Add("`"$(Join-Path $projDir 'ClothQaHkxWriter.cs')`"")
$rspLines.Add("`"$(Join-Path $qaDir 'ClothQaRunner.cs')`"")

[System.IO.File]::WriteAllLines($rspPath, $rspLines, [System.Text.UTF8Encoding]::new($false))

Write-Host "[1/3] Compiling ClothQaRunner.dll (SDK $sdkVer, Smithbox=$sbLibs)..."
& dotnet $cscDll "@$rspPath"
if ($LASTEXITCODE -ne 0) { throw "csc compilation failed with exit code $LASTEXITCODE" }

Write-Host "[2/3] Writing ClothQaRunner.runtimeconfig.json..."
$rtJson = @{
    runtimeOptions = @{
        tfm = "net10.0"
        framework = @{
            name = "Microsoft.NETCore.App"
            version = "10.0.0"
        }
        rollForward = "LatestMinor"
    }
} | ConvertTo-Json -Depth 5
[System.IO.File]::WriteAllText($outCfg, $rtJson, [System.Text.UTF8Encoding]::new($false))

Write-Host "[3/3] Creating native apphost ClothQaRunner.exe..."
if (Test-Path $hostModelDll) {
    [void][System.Reflection.Assembly]::LoadFrom($hostModelDll)
    [Microsoft.NET.HostModel.AppHost.HostWriter]::CreateAppHost(
        $appHostTpl,
        $outExe,
        "ClothQaRunner.dll",
        $false,
        [NullString]::Value
    )
} else {
    throw "Microsoft.NET.HostModel.dll not found at $hostModelDll"
}

$fi = Get-Item $outExe
Write-Host "BUILD_OK: $($fi.FullName) ($($fi.Length) B) + ClothQaRunner.dll ($((Get-Item $outDll).Length) B)"
# [Gemini-Web]
# [Antigravity]
