# Builds and validates the whole C++ engine, on Windows.
#
#   .\build.ps1                          g++, all the tests, fake backend
#   $env:LIBTORCH = 'C:\libtorch'
#   .\build.ps1                          the real engine (CMake + MSVC + LibTorch)
#   .\build.ps1 -Libtorch C:\libtorch    the same, without the variable
#
# TWO PATHS:
#
#   g++      : builds everything and runs the validation tests, but the engine
#              has ONLY THE FAKE BACKEND -- it evaluates positions with made-up
#              numbers, to check rules, search and concurrency.
#   LibTorch : the real engine, the one that loads the network. It needs CMake,
#              Visual Studio with the C++ tools, and LibTorch for Windows.
param(
    [string]$Libtorch = $(if ($env:LIBTORCH) { $env:LIBTORCH } else { $env:DAMA_LIBTORCH })
)

# "Continue" and not "Stop": when the output is REDIRECTED (as preflight.ps1
# does), PowerShell 5.1 wraps every standard-error line of a native command in
# an ErrorRecord, which "Stop" would make fatal. The EXIT CODES are checked
# instead, and $? is not used after a native command.
$ErrorActionPreference = "Continue"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path

# A missing tool is reported with a message.
function Fail($m) { Write-Host ""; Write-Host "  X  $m"; Write-Host ""; exit 1 }

# --- LibTorch path: CMake + MSVC ----------------------------------------------
if ($Libtorch) {
    # The folder must be a LibTorch usable by CMake: wrong path, archive not
    # extracted and a variant without the CMake files get their own message.
    if (-not (Test-Path (Join-Path $Libtorch 'share\cmake\Torch'))) {
        Fail "'$Libtorch' does not contain share\cmake\Torch: wrong path,
      archive not extracted, or a LibTorch variant without the CMake
      files."
    }
    # Wrong variant: the Linux and Windows folders look identical.
    if (@(Get-ChildItem (Join-Path $Libtorch 'lib') -Filter *.dll -ErrorAction SilentlyContinue).Count -eq 0) {
        Fail "'$Libtorch\lib' contains no DLLs: this is the LibTorch for
      LINUX. The Windows one is needed, Release variant, built with MSVC
      (MinGW does not work: the libraries are built with MSVC)."
    }
    # Visual Studio is LOOKED FOR, not expected on the PATH: the build tools put
    # cmake, ninja and the compiler inside the Visual Studio folder, on the PATH
    # only of the "Developer PowerShell".
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    $vsroot = $null
    if (Test-Path $vswhere) {
        $vsroot = (& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null | Select-Object -First 1)
    }

    $cmake = (Get-Command cmake -ErrorAction SilentlyContinue)
    $cmakeExe = if ($cmake) { $cmake.Source } else { $null }
    if (-not $cmakeExe -and $vsroot) {
        $c = Join-Path $vsroot 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
        if (Test-Path $c) { $cmakeExe = $c }
    }
    if (-not $cmakeExe) {
        Fail "cmake not found, neither on the PATH nor inside Visual Studio.
      Install it (winget install Kitware.CMake) or run without
      -Libtorch for the engine with the fake backend only."
    }

    # The compiler environment. Without it cmake configures and then cannot find cl.exe.
    $vcvars = $null
    if ($vsroot) {
        $v = Join-Path $vsroot 'VC\Auxiliary\Build\vcvars64.bat'
        if (Test-Path $v) { $vcvars = $v }
    }
    if (-not $vcvars -and -not (Get-Command cl -ErrorAction SilentlyContinue)) {
        Fail "MSVC compiler not found. The Visual Studio 'Build Tools for C++'
      are needed. LibTorch for Windows is built with MSVC:
      MinGW is not compatible."
    }

    Write-Host "visual studio: $(if ($vsroot) { $vsroot } else { 'already in the environment' })"
    Write-Host "cmake:         $cmakeExe"
    Write-Host "libtorch:      $Libtorch"

    # LibTorch and Python's torch must MATCH (version and CUDA tag): the engine
    # loads a TorchScript exported by that torch. A mismatch is a warning.
    $bv = Join-Path $Libtorch 'build-version'
    if (Test-Path $bv) {
        $vLib = (Get-Content $bv -TotalCount 1).Trim()
        $vPy = (& python -c "import torch;print(torch.__version__)" 2>$null)
        if ($LASTEXITCODE -eq 0 -and $vPy -and "$vPy".Trim() -ne $vLib) {
            Write-Host "  !   LibTorch $vLib against torch $($vPy.Trim()): different versions."
            Write-Host "      The engine loads a TorchScript exported by Python's torch;"
            Write-Host "      if loading fails, this is the most likely cause."
        } else {
            Write-Host "version: $vLib (consistent with Python's torch)"
        }
    }

    $build = Join-Path $here 'build'

    # The two commands run INSIDE the compiler environment, opened by
    # vcvars64.bat, through a temporary batch file: PowerShell does not inherit
    # the environment of a child process.
    $script = Join-Path ([IO.Path]::GetTempPath()) ("dama_build_" + [guid]::NewGuid().ToString('N') + ".bat")

    # THE PATHS DO NOT GO INTO THE BATCH FILE; the names of the variables that
    # hold them do. Environment variables reach the child process in Unicode, so
    # the file stays pure ASCII whatever the code page of cmd.exe.
    $env:DAMA_B_HERE  = $here
    $env:DAMA_B_BUILD = $build
    $env:DAMA_B_LT    = $Libtorch
    $env:DAMA_B_CMAKE = $cmakeExe
    $env:DAMA_B_VCV   = $vcvars
    # vcvars64.bat looks for vswhere.exe, which with the Build Tools is not on
    # the PATH: its folder is added.
    $inst = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer'

    $lines = @('@echo off')
    if (Test-Path $inst) { $env:DAMA_B_INST = $inst; $lines += 'set "PATH=%DAMA_B_INST%;%PATH%"' }
    if ($vcvars) { $lines += 'call "%DAMA_B_VCV%" >nul || exit /b 1' }
    $lines += 'cd /d "%DAMA_B_HERE%" || exit /b 1'
    # --config Release: the Visual Studio generator is multi-configuration and
    # ignores CMAKE_BUILD_TYPE.
    $lines += '"%DAMA_B_CMAKE%" -B "%DAMA_B_BUILD%" -S "%DAMA_B_HERE%" -DWITH_LIBTORCH=ON -DCMAKE_PREFIX_PATH="%DAMA_B_LT%" -DCMAKE_BUILD_TYPE=Release || exit /b 1'
    $lines += '"%DAMA_B_CMAKE%" --build "%DAMA_B_BUILD%" --config Release || exit /b 1'
    # The file is pure ASCII; Oem is what cmd.exe expects.
    Set-Content -Path $script -Value $lines -Encoding Oem

    Write-Host ""
    Write-Host "== configure and build (MSVC, Release) =="
    & cmd /c "`"$script`""
    $rc = $LASTEXITCODE
    Remove-Item $script -Force -ErrorAction SilentlyContinue
    if ($rc -ne 0) {
        Fail "build failed (exit $rc). See the output above.
      Check that LibTorch is the Windows variant built with MSVC and
      that it matches the installed CUDA version."
    }

    # Location of the executable, NORMALIZED: the Visual Studio generator puts
    # it in build\Release\, the Ninja one in build\; DAMA_CPP_ENGINE always
    # points to build\.
    $found = Get-ChildItem -Path $build -Recurse -Filter 'dama_engine.exe' -ErrorAction SilentlyContinue |
             Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $found) { Fail "built, but dama_engine.exe cannot be found under $build" }
    $exe = Join-Path $build 'dama_engine.exe'
    if ($found.FullName -ne $exe) { Copy-Item $found.FullName $exe -Force }

    # DLLs next to the executable, also where it was moved above: Windows has
    # no rpath, and without them the exe stops before main with 0xc0000135.
    $libdir = Join-Path $Libtorch 'lib'
    Copy-Item (Join-Path $libdir '*.dll') $build -Force -ErrorAction SilentlyContinue
    $rel = Join-Path $build 'Release'
    if (Test-Path $rel) { Copy-Item (Join-Path $libdir '*.dll') $rel -Force -ErrorAction SilentlyContinue }

    # The binary MUST start.
    $helpOut = & $exe --help 2>&1
    if ($LASTEXITCODE -ne 0) {
        Fail "dama_engine.exe was built but does NOT START (exit $LASTEXITCODE).
      If it printed nothing, DLLs are missing: check that
      $libdir contains the .dll files and that they are the Windows ones.
      $helpOut"
    }
    # And it must be able to load a network. The binary is asked by trying to
    # load a file that does not exist: the error that comes back says whether
    # the LibTorch backend is compiled in (--help does not say it).
    $probe = & $exe --mode selfplay --n-games 1 --n-threads 1 --n-sims 2 --weights /nonexistent_.pt 2>&1
    if ("$probe" -match 'WITHOUT LibTorch') {
        Fail "built, but the binary declares it does NOT have LibTorch:
      -DWITH_LIBTORCH=ON had no effect. Delete $build and try again."
    }

    Write-Host ""
    Write-Host "BUILD OK with the LibTorch backend: $exe"
    Write-Host "use it with:  `$env:DAMA_CPP_ENGINE='$exe'"
    Write-Host "before producing results, run parity_check (see README.md)."
    exit 0
}

# --- g++ path: everything except the LibTorch backend -------------------------
$gpp = (Get-Command g++ -ErrorAction SilentlyContinue)
if (-not $gpp) { Fail "g++ not found on the PATH (a C++20 compiler is needed)." }
Write-Host "g++: $($gpp.Source)"

function Build-And-Run($name, $runArgs) {
    Write-Host ""
    Write-Host "--- $name ---"
    & g++ -std=c++20 -O2 -march=native -pthread "$here\$name.cpp" -o "$here\$name.exe"
    if ($LASTEXITCODE -ne 0) { Fail "build of $name failed" }
    if ($runArgs) { & "$here\$name.exe" @runArgs } else { & "$here\$name.exe" }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Build-And-Run "perft"
Build-And-Run "encoder_parity"
Build-And-Run "mcts_selfplay_test"
Build-And-Run "threading_test" @("8", "150", "256")
Build-And-Run "selfplay_mt_test" @("6", "4", "50", "$here\selfplay_test.bin")
Build-And-Run "arena_test" @("12", "4", "30")

# main executable (not a test: it is only compiled)
Write-Host ""
Write-Host "--- dama_engine ---"
& g++ -std=c++20 -O2 -march=native -pthread "$here\main.cpp" -o "$here\dama_engine.exe"
if ($LASTEXITCODE -ne 0) { Fail "build of dama_engine failed" }
Write-Host "built: $here\dama_engine.exe (use --help for the options)"
Write-Host ""
Write-Host "WARNING: this binary has only the FAKE BACKEND -- it evaluates"
Write-Host "positions with made-up numbers. Fine for the tests, NOT for playing"
Write-Host "or for generating samples. For the real engine:"
Write-Host "    `$env:LIBTORCH='C:\path\to\libtorch'; .\build.ps1"
exit 0
