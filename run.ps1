<#
run.ps1 - launch of the run on Windows, with checks BEFORE starting.
Mirror of run.sh: a check that does not pass stops the launch with the
reason.

  .\run.ps1
  $env:DAMA_CYCLES = 100; .\run.ps1

DIFFERENCE FROM LINUX: on Windows build.ps1 WITHOUT LibTorch compiles the C++
engine with g++, so it
only has the fake backend -- useful to validate the pipeline, useless for
playing. For the neural network, set LIBTORCH before building: build.ps1 then
uses CMake, Visual Studio and LibTorch for Windows (see engine_c/README.md).
Without the real engine the run goes through the Python path: correct, much
slower.
#>
[CmdletBinding()]
param(
    [switch]$Force,          # start even if the checks give warnings
    [int]$Retry = 0          # how many times to restart the run if the process dies
)

$ErrorActionPreference = 'Continue'
Set-Location -Path $PSScriptRoot

$py = (Get-Command python -ErrorAction SilentlyContinue)
if (-not $py) { $py = (Get-Command python3 -ErrorAction SilentlyContinue) }
if (-not $py) { Write-Host "  X  no python interpreter found."; exit 1 }
$PY = $py.Source

# --- configuration (can be overridden from the environment) -------------------
# DAMA_DEVICE has no fixed value: it is decided after PROBING the card, a little
# further down.
if (-not $env:DAMA_WEIGHTS_DIR) { $env:DAMA_WEIGHTS_DIR = 'weights' }
if (-not $env:DAMA_CYCLES)      { $env:DAMA_CYCLES = '100' }

# The compiled engine, if present, is used. The path is the one build.ps1
# produces.
if (-not $env:DAMA_CPP_ENGINE) {
    $exeDef = Join-Path $PSScriptRoot 'engine_c\build\dama_engine.exe'
    if (Test-Path $exeDef) { $env:DAMA_CPP_ENGINE = $exeDef }
}

# ENGINE THREADS: more than the usable cores, since the threads spend much of
# their time waiting for the card. They change how many games run in parallel,
# not how each one is played; benchmark.py --sweep finds the value for a given
# machine.
if (-not $env:DAMA_CPP_THREADS) {
    $logical = [Environment]::ProcessorCount
    $env:DAMA_CPP_THREADS = [string][int][Math]::Max(4, [Math]::Floor($logical * 0.75))
}
# THE LOG LIVES INSIDE THE WEIGHTS FOLDER, with everything else the run
# produces: each run has its own.
#
# The folder is created here: Tee-Object opens the file when the pipeline
# starts, before the conductor creates it.
if (-not (Test-Path $env:DAMA_WEIGHTS_DIR)) {
    New-Item -ItemType Directory -Force -Path $env:DAMA_WEIGHTS_DIR | Out-Null
}
$Log = if ($env:DAMA_LOG) { $env:DAMA_LOG }
       else { Join-Path $env:DAMA_WEIGHTS_DIR 'run.log' }

$warnings = 0
function Ok($m)    { Write-Host "  ok  $m" }
function Warn($m)  { Write-Host "  !   $m"; $script:warnings++ }
function Abort($m) { Write-Host ""; Write-Host "  X  $m"; Write-Host ""; Write-Host "Launch aborted."; exit 1 }

Write-Host "=== checks before the launch ==="

# 1. torch present and consistent with the requested device.
$t = & $PY -c "import torch;print(torch.__version__);print(torch.version.cuda)" 2>&1
if ($LASTEXITCODE -ne 0) { Abort "torch cannot be imported:`n      $t" }
$lines = @($t)
Ok "torch $($lines[0])"

# 2. The requested device is really usable.
#    A real allocation is made, as on Linux, beyond is_available().
$gpuProbe = @"
import torch
try:
    torch.zeros(8, device='cuda') * 2
    print('YES ' + torch.cuda.get_device_name(0))
except Exception as e:
    print('NO ' + type(e).__name__ + ': ' + str(e))
"@

# The answer is looked for AMONG THE LINES: torch can print warnings before
# it.
function Get-GpuName($lines) {
    foreach ($l in @($lines)) { if ("$l".StartsWith('YES ')) { return "$l".Substring(4) } }
    return $null
}

# If nobody asked for a device, it is chosen BY LOOKING: a usable card is
# used.
if (-not $env:DAMA_DEVICE) {
    $name = Get-GpuName (& $PY -c $gpuProbe 2>&1)
    if ($name) {
        $env:DAMA_DEVICE = 'cuda'
        Ok "device chosen automatically: cuda ($name)"
    } else {
        $env:DAMA_DEVICE = 'cpu'
        Ok "device chosen automatically: cpu (no usable GPU)"
    }
}

if ($env:DAMA_DEVICE -ne 'cpu') {
    $g = & $PY -c $gpuProbe 2>&1
    $name = Get-GpuName $g
    if ($name) {
        Ok "GPU $name"
    } else {
        Abort "requested device '$($env:DAMA_DEVICE)' but the GPU is not usable.
      $g
      On this machine torch might be the CPU-only build: check with
        python -c ""import torch;print(torch.version.cuda)""
      If it prints None, install a build with CUDA or launch on the CPU:
        `$env:DAMA_DEVICE='cpu'; .\run.ps1"
    }
} else {
    # The opposite: the CPU requested with a usable card next to it is
    # blocked.
    $g = & $PY -c $gpuProbe 2>&1
    $name = Get-GpuName $g
    if ($name) {
        Warn "device set to CPU, but this machine has a usable GPU: $name
      On the CPU the same run is orders of magnitude slower. To use the GPU:
        `$env:DAMA_DEVICE='cuda'; .\run.ps1"
    } else {
        Ok "device: cpu (no usable GPU on this machine)"
    }
}

# 3. C++ engine: if present, it must be able to load a network AND know the
#    options the conductor passes to it.
if ($env:DAMA_CPP_ENGINE) {
    if (-not (Test-Path $env:DAMA_CPP_ENGINE)) {
        # A path without .exe gets its own message.
        $withExe = "$($env:DAMA_CPP_ENGINE).exe"
        if (Test-Path $withExe) {
            Abort "C++ engine not found: $($env:DAMA_CPP_ENGINE)
      But $withExe exists -- on Windows the extension is needed:
        `$env:DAMA_CPP_ENGINE='$withExe'"
        }
        Abort "C++ engine not found: $($env:DAMA_CPP_ENGINE)
      Build it with:  cd engine_c; .\build.ps1
      Or launch without it:  `$env:DAMA_CPP_ENGINE=''; .\run.ps1"
    }
    $probe = & $env:DAMA_CPP_ENGINE --mode selfplay --n-games 1 --n-threads 1 --n-sims 2 --weights /nonexistent_.pt 2>&1
    if ("$probe" -match 'WITHOUT LibTorch') {
        Warn "the C++ engine is built WITHOUT LibTorch: it only has the fake backend.
      The samples produced would have NO playing value. build.ps1 produces it
      when LIBTORCH is not set: set it and rebuild (cd engine_c; .\build.ps1)."
    } else {
        Ok "C++ engine: can load a network"
    }
    $help = & $env:DAMA_CPP_ENGINE --help 2>&1
    foreach ($opt in @('--temp-plies', '--c-puct-b', '--n-sims-b')) {
        if ("$help" -notmatch [regex]::Escape($opt)) {
            Abort "the C++ engine is OLDER than the Python code: it does not know
      $opt, which the conductor passes to it. It would fall back to the Python
      path at every cycle, without anything shouting it. Rebuild it: cd engine_c; .\build.ps1"
        }
    }
    Ok "engine up to date (knows the options the conductor uses)"

    # THE FALLBACK. With the compiled engine the process pool is not created. If
    # the engine fails for a cycle, the conductor falls back to the Python path
    # and creates that pool with DAMA_WORKERS, so the pool size is checked too
    # (see point 5).
    $nwFallback = if ($env:DAMA_WORKERS) {
        [int]$env:DAMA_WORKERS
    } else {
        [Math]::Min([Math]::Max(1, [Environment]::ProcessorCount - 1), 64)
    }
    if ($nwFallback -gt 4) {
        Write-Host "  i   if the engine broke, the fallback would use $nwFallback Python"
        Write-Host "      processes: on Windows that is the configuration at risk of a native"
        Write-Host "      crash. It costs nothing to be safe:  `$env:DAMA_WORKERS='4'"
        Write-Host "      (with the engine active the pool is not even created)"
    }
} else {
    # "i" and not "!": this line does NOT increase the warning counter.
    Write-Host "  i   C++ engine disabled: self-play through the Python path (much slower)"
}

# 4. Dry run left on: it produces samples with no playing value, and the loss
#    goes down anyway.
if ($env:DAMA_CPP_FAKE -and $env:DAMA_CPP_FAKE -ne '0') {
    Abort "DAMA_CPP_FAKE is on: the engine would run WITHOUT a network and the samples
      would have no playing value. Turn it off:  `$env:DAMA_CPP_FAKE=''"
}

# 5. The crash of parallel self-play on the CPU, which is a WINDOWS defect and
#    so is checked here and not in run.sh.
#
#    Without the C++ engine and with a large process pool (the default is
#    cores-1) the run can die of an "access violation" inside the forward pass
#    of the network: a NATIVE crash, which Python cannot catch. A smaller pool
#    avoids it. It is a warning and not a stop (-Force goes on). It applies on
#    the GPU too: without the C++ engine the pool exists in both cases.
$pythonPool = (-not $env:DAMA_CPP_ENGINE)
if ($pythonPool) {
    $nw = if ($env:DAMA_WORKERS) {
        [int]$env:DAMA_WORKERS
    } else {
        [Math]::Min([Math]::Max(1, [Environment]::ProcessorCount - 1), 64)
    }
    $where = if ($env:DAMA_DEVICE -eq 'cpu') { "on the CPU" } else { "with the network on $($env:DAMA_DEVICE)" }
    if ($nw -gt 4) {
        Warn "parallel self-play $where with $nw worker processes: on Windows
      it is the configuration that crashes natively during training (see
      docs/running.md). The pool exists with the graphics card too, so the risk
      does not go away. The only remedy found is a smaller pool:
        `$env:DAMA_WORKERS='4'; .\run.ps1"
    } else {
        Ok "$nw worker processes (within the safe limit on Windows)"
    }
}

# 6. Previous state: if present, the run RESUMES, and it is said before.
$state = Join-Path $env:DAMA_WEIGHTS_DIR 'train_state.pkl'
if (Test-Path $state) {
    $c = & $PY -c "import pickle,sys;print(pickle.load(open(sys.argv[1],'rb'))['cycle'])" $state 2>&1
    if ($LASTEXITCODE -eq 0) {
        Ok "state found: resumes from cycle $([int]$c + 1) (folder $($env:DAMA_WEIGHTS_DIR))"
    } else {
        Warn "state present but unreadable: the run would restart from cycle 1"
    }
} else {
    Ok "no previous state: starting from cycle 1"
}

if ($warnings -gt 0 -and -not $Force) {
    Write-Host ""
    Write-Host "  $warnings warning(s). To start anyway:  .\run.ps1 -Force"
    exit 1
}

$games = if ($env:DAMA_GAMES) { $env:DAMA_GAMES } else { '400' }
Write-Host ""
Write-Host "=== start: $($env:DAMA_CYCLES) cycles, device=$($env:DAMA_DEVICE), log in $Log ==="
Write-Host "    games/cycle=$games"
Write-Host "    follow with:  .\watch.ps1 -Follow"
Write-Host ""

# -u turns off buffering, so the log arrives line by line.
# Python's exit code survives the pipeline because Tee-Object is a cmdlet and not
# a native command: $LASTEXITCODE stays the one of python.
#
# AUTOMATIC RESTART (-Retry N), for a NATIVE crash of the process pool. The
# state is written AT EVERY CYCLE, atomically: at most the cycle in progress
# is lost, and the conductor resumes from the next one. Every restart is
# printed and ends up in the log, where the dashboard counts it.
#
# A conductor that dies in less than a minute is rejecting the configuration:
# it is not restarted.
$attempts = 0
while ($true) {
    $start = Get-Date
    & $PY -u conductor.py 2>&1 | Tee-Object -FilePath $Log -Append
    $rc = $LASTEXITCODE
    if ($rc -eq 0) { break }

    $duration = ((Get-Date) - $start).TotalSeconds
    Write-Host ""
    Write-Host "[run.ps1] the conductor exited with status $rc after $([int]$duration)s (see $Log)"
    if ($Retry -le 0) {
        Write-Host "[run.ps1] automatic restart disabled. To enable it:  .\run.ps1 -Retry 20"
        break
    }

    # INTENTIONAL STOP, which is not restarted. Two ways:
    #
    #   1. the file STOP in the weights folder -- it also works remotely, and it
    #      can be created while the run is going, without hurry;
    #   2. the code with which Windows marks a process interrupted by Ctrl-C
    #      (Python can also exit with 1, hence point 1).
    $stopFile = Join-Path $env:DAMA_WEIGHTS_DIR 'STOP'
    if (Test-Path $stopFile) {
        Write-Host "[run.ps1] found $($stopFile): intentional stop, not restarting."   # $($x) and not $x: after a variable the colon opens a
                                                                          # scope qualifier (as in $env:NAME)
        Remove-Item $stopFile -Force -ErrorAction SilentlyContinue
        break
    }
    if ($rc -eq -1073741510 -or $rc -eq 3221225786) {
        Write-Host "[run.ps1] interrupted from the keyboard: not restarting."
        break
    }
    if ($duration -lt 60) {
        Write-Host "[run.ps1] died in less than a minute: it is not an occasional crash,"
        Write-Host "          it is the configuration. Not retrying."
        break
    }
    if ($attempts -ge $Retry) {
        Write-Host "[run.ps1] the $Retry restart attempts are used up."
        break
    }
    $attempts++
    $msg = "[run.ps1] RESTART $attempts/$Retry in 15s (resumes from the cycle after the last one saved)"
    Write-Host $msg
    # Through Tee-Object, like the conductor's output, and not Out-File: in
    # Windows PowerShell 5.1 Tee-Object writes the log in UTF-16.
    $msg | Tee-Object -FilePath $Log -Append | Out-Null
    Start-Sleep -Seconds 15
}
if ($attempts -gt 0) {
    Write-Host "[run.ps1] the run needed $attempts restart(s): look for them in the log."
}
exit $rc
