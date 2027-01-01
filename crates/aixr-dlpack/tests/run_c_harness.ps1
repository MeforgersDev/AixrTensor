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
foreach ($source in @("dlpack_harness","w18_harness","w19_exchange_harness","w20_retained_harness","w21_batch_harness")) {
    $sourcePath=Join-Path $PSScriptRoot "$source.c"
    $exe=Join-Path $env:CARGO_TARGET_DIR "$source-$Profile.exe"
    & $clang "--target=x86_64-pc-windows-msvc" "-std=c11" "-Wall" "-Wextra" "-Werror" "-Wpedantic" "-I$(Join-Path $root 'include')" "-isystem" $env:DLPACK_INCLUDE $sourcePath $lib "-o" $exe
    if ($LASTEXITCODE -ne 0) { throw "Native C compilation/link failed: $source" }
    & $exe
    if ($LASTEXITCODE -ne 0) { throw "Native C harness failed: $source" }
}
# Real dynamic plugin ownership/reload, no static DLL import.
$loaderExe=Join-Path $env:CARGO_TARGET_DIR "w20-loader-$Profile.exe"
& $clang "--target=x86_64-pc-windows-msvc" "-std=c11" "-Wall" "-Wextra" "-Werror" "-Wpedantic" "-I$(Join-Path $root 'include')" "-isystem" $env:DLPACK_INCLUDE (Join-Path $PSScriptRoot "w20_loader.c") "-o" $loaderExe
if ($LASTEXITCODE -ne 0) { throw "Native plugin loader compile failed" }
& $loaderExe $dll
if ($LASTEXITCODE -ne 0) { throw "Native plugin unload/reload failed" }
# Link the entire native public ABI set and verify process-local ownership
# isolation. The above official-header SHA remains mandatory.
$workspace=Split-Path -Parent (Split-Path -Parent $root)
$packages=@("aixr-capi","aixr-typed-capi","aixr-graph-capi","aixr-typed-graph-capi","aixr-runtime-capi","aixr-pipeline-capi","aixr-text-capi","aixr-dlpack")
$allBuild=@("build","--locked","--manifest-path",(Join-Path $workspace "Cargo.toml"))
if ($Profile -eq "release") { $allBuild+="--release" }
$includes=@()
$libs=@()
foreach ($name in $packages) {
    $allBuild+=@("-p",$name)
    $includes+="-I$(Join-Path $workspace "crates/$name/include")"
    $importLib=Join-Path $bin (($name.Replace("-","_"))+".dll.lib")
    $libs+=$importLib
}
& cargo @allBuild
if ($LASTEXITCODE -ne 0) { throw "Multi-ABI Rust build failed" }
foreach ($importLib in $libs) {
    if (!(Test-Path $importLib)) { throw "Missing Rust import library: $importLib" }
}
$exe=Join-Path $env:CARGO_TARGET_DIR "w19-cross-abi-$Profile.exe"
& $clang "--target=x86_64-pc-windows-msvc" "-std=c11" "-Wall" "-Wextra" "-Werror" "-Wpedantic" @includes "-isystem" $env:DLPACK_INCLUDE (Join-Path $PSScriptRoot "w19_cross_abi.c") @libs "-o" $exe
if ($LASTEXITCODE -ne 0) { throw "Multi-ABI native C link failed" }
& $exe (Join-Path $workspace "crates/aixr-text-capi/tests/tiny-text.gguf") (Join-Path $workspace "crates/aixr-pipeline-capi/fixtures/cpu.pipeline.json") (Join-Path $workspace "crates/aixr-pipeline-capi/fixtures/inputs.json")
if ($LASTEXITCODE -ne 0) { throw "Multi-ABI C caller failed" }
# Native PE import/export symbol audit, not an inferred source-only check.
$dumpbin=(Get-Command dumpbin.exe -ErrorAction Stop).Source
$total=0
foreach ($name in $packages) {
    $headerPath=Join-Path $workspace "crates/$name/include"
    $declared=@(
        foreach ($h in Get-ChildItem -Path $headerPath -Filter "*.h") {
            foreach ($match in [regex]::Matches((Get-Content -Raw $h.FullName),'(aixr_[a-z_0-9]+)\(')) {
                $match.Groups[1].Value
            }
        }
    ) | Sort-Object -Unique
    $module=Join-Path $bin (($name.Replace("-","_"))+".dll")
    $dump=& $dumpbin /nologo /exports $module
    if ($LASTEXITCODE -ne 0) { throw "PE export discovery failed: $module" }
    $exported=@(
        foreach ($line in $dump) {
            if ($line -match '^\s+\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+(aixr_[a-z_0-9]+)\b') {
                $Matches[1]
            }
        }
    ) | Sort-Object -Unique
    if (!$declared -or !$exported) { throw "Empty C ABI symbol manifest: $name" }
    $difference=Compare-Object -ReferenceObject @($declared) -DifferenceObject @($exported)
    if ($difference) { $difference | Out-String | Write-Host; throw "C declaration/export mismatch: $name" }
    $total+=@($exported).Count
}
Write-Host "W19 exact official C declarations / native PE exports: $total functions"
# Windows C-side AddressSanitizer. A compatible Clang runtime is optional
# on the runner; explicitly report its absence rather than labeling an
# ordinary C run as instrumented. Actual Rust instrumentation and LSan
# remain separate from this C-side proof.
$resource=& $clang --print-resource-dir
if ($LASTEXITCODE -ne 0 -or !$resource) { throw "Cannot inspect Clang sanitizer resource directory" }
$sanDir=Join-Path $resource "lib/windows"
$sanDll=Join-Path $sanDir "clang_rt.asan_dynamic-x86_64.dll"
if (!(Test-Path $sanDll)) {
    $sanDll=Join-Path (Split-Path -Parent $clang) "clang_rt.asan_dynamic-x86_64.dll"
}
$sanImport=Join-Path $sanDir "clang_rt.asan_dynamic-x86_64.lib"
if ((Test-Path $sanDll) -and (Test-Path $sanImport)) {
    $env:PATH="$(Split-Path -Parent $sanDll);$env:PATH"
    $env:ASAN_OPTIONS="detect_leaks=0:halt_on_error=1"
    $san=@("--target=x86_64-pc-windows-msvc","-std=c11","-Wall","-Wextra","-Werror","-Wpedantic","-fsanitize=address","-fno-omit-frame-pointer","-g")
    foreach ($source in @("dlpack_harness","w18_harness","w19_exchange_harness","w20_retained_harness","w21_batch_harness")) {
        $sourcePath=Join-Path $PSScriptRoot "$source.c"
        $sanExe=Join-Path $env:CARGO_TARGET_DIR "$source-win-asan-$Profile.exe"
        & $clang @san "-I$(Join-Path $root 'include')" "-isystem" $env:DLPACK_INCLUDE $sourcePath $lib "-o" $sanExe
        if ($LASTEXITCODE -ne 0) { throw "Windows C ASan compile/link failed: $source" }
        & $sanExe
        if ($LASTEXITCODE -ne 0) { throw "Windows C ASan harness failed: $source" }
    }
    $sanExe=Join-Path $env:CARGO_TARGET_DIR "w19-cross-abi-win-asan-$Profile.exe"
    & $clang @san @includes "-isystem" $env:DLPACK_INCLUDE (Join-Path $PSScriptRoot "w19_cross_abi.c") @libs "-o" $sanExe
    if ($LASTEXITCODE -ne 0) { throw "Windows multi-ABI C ASan compile/link failed" }
    & $sanExe (Join-Path $workspace "crates/aixr-text-capi/tests/tiny-text.gguf") (Join-Path $workspace "crates/aixr-pipeline-capi/fixtures/cpu.pipeline.json") (Join-Path $workspace "crates/aixr-pipeline-capi/fixtures/inputs.json")
    if ($LASTEXITCODE -ne 0) { throw "Windows multi-ABI C ASan caller failed" }
    Write-Host "Windows C ASan executed successfully; Rust ASan and LSan not run by this step"
} else {
    Write-Host "Windows C ASan NOT_RUN_UNAVAILABLE: native Clang ASan runtime/import library not installed"
}
