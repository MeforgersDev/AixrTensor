# Native Windows C caller; use official pinned DLPack header.
param([ValidateSet("debug","release")][string]$Profile="release")
$ErrorActionPreference="Stop"
$root=Split-Path -Parent $PSScriptRoot
if (!$env:DLPACK_INCLUDE) { throw "DLPACK_INCLUDE is required" }
$header=Join-Path $env:DLPACK_INCLUDE "dlpack/dlpack.h"
if (!(Test-Path $header)) { throw "Official DLPack header not found: $header" }
$expected="61d04d0898d4eda1b7fca6a63d8076892c24d04d2dd44aca16452b13acef0ef2"
if ((Get-FileHash -Algorithm SHA256 $header).Hash.ToLowerInvariant() -ne $expected) { throw "Wrong official DLPack header" }
if (!$env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR=Join-Path $root "target" }
New-Item -Type Directory -Force $env:CARGO_TARGET_DIR | Out-Null
$env:CARGO_TARGET_DIR=(Resolve-Path $env:CARGO_TARGET_DIR).Path
$buildArgs=@("build","--locked","--manifest-path",(Join-Path $root "Cargo.toml"))
if ($Profile -eq "release") { $buildArgs+="--release" }
& cargo @buildArgs
if ($LASTEXITCODE -ne 0) { throw "Rust build failed" }
# Locate Visual Studio's MSVC/SDK environment and import it into this PowerShell
# session. clang's MSVC target can then link against the generated DLL import lib.
$vswhere=Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio/Installer/vswhere.exe"
if (!(Test-Path $vswhere)) { throw "Visual Studio Build Tools required" }
$vs=& $vswhere -latest -products "*" -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) { throw "MSVC x64 toolchain not available" }
$devcmd=Join-Path $vs "Common7/Tools/VsDevCmd.bat"
$settings=& cmd.exe /d /c ('call "' + $devcmd + '" -arch=x64 -host_arch=x64 >nul && set')
if ($LASTEXITCODE -ne 0) { throw "Unable to load Visual Studio environment" }
foreach ($line in $settings) {
    $idx=$line.IndexOf("=")
    if ($idx -gt 0) { [Environment]::SetEnvironmentVariable($line.Substring(0,$idx),$line.Substring($idx+1),"Process") }
}
$clang=(Get-Command clang.exe -ErrorAction Stop).Source
$bin=Join-Path $env:CARGO_TARGET_DIR $Profile
$lib=Join-Path $bin "aixr_dlpack.dll.lib"
$dll=Join-Path $bin "aixr_dlpack.dll"
if (!(Test-Path $lib) -or !(Test-Path $dll)) { throw "Rust DLL or generated import lib not found" }
$env:PATH="$bin;$env:PATH"
foreach ($source in @("dlpack_harness","w18_harness")) {
    $sourcePath=Join-Path $PSScriptRoot "$source.c"
    $exe=Join-Path $env:CARGO_TARGET_DIR "$source-$Profile.exe"
    & $clang "--target=x86_64-pc-windows-msvc" "-std=c11" "-Wall" "-Wextra" "-Werror" "-Wpedantic" "-I$(Join-Path $root 'include')" "-isystem" $env:DLPACK_INCLUDE $sourcePath $lib "-o" $exe
    if ($LASTEXITCODE -ne 0) { throw "Native C compilation/link failed: $source" }
    & $exe
    if ($LASTEXITCODE -ne 0) { throw "Native C harness failed: $source" }
}
