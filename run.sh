#!/usr/bin/env bash
# Launch of the production run, with checks BEFORE starting.
#
#   ./run.sh
#
# Every check that does not pass stops the launch with the reason: the device,
# the C++ engine, a dry run left on, a run to resume.
#
# To override a value, pass it in the environment:
#   DAMA_CYCLES=200 ./run.sh
set -u

cd "$(dirname "$0")"
PY=$(command -v python3 || command -v python)
[ -n "$PY" ] || { echo "ERROR: no python interpreter found."; exit 1; }

# --- configuration (can be overridden from the environment) -------------------
export DAMA_DEVICE="${DAMA_DEVICE:-cuda}"
# `-` and not `:-`: an EMPTY value passed on purpose (DAMA_CPP_ENGINE= ./run.sh,
# which disables the engine) stays empty; the default applies only if the
# variable is not defined at all.
export DAMA_CPP_ENGINE="${DAMA_CPP_ENGINE-$PWD/engine_c/build/dama_engine}"
export DAMA_CPP_THREADS="${DAMA_CPP_THREADS:-$(nproc 2>/dev/null || echo 8)}"
export DAMA_WEIGHTS_DIR="${DAMA_WEIGHTS_DIR:-weights}"
export DAMA_CYCLES="${DAMA_CYCLES:-100}"
LOG="${DAMA_LOG:-run.log}"

fail() { echo; echo "  X  $*"; echo; echo "Launch aborted."; exit 1; }
ok()   { echo "  ok  $*"; }

echo "=== checks before the launch ==="

# 1. CUDA -- nvidia-smi talks to the driver, while PyTorch needs the CUDA
#    runtime: the check is whether torch can really allocate on the GPU.
if [ "$DAMA_DEVICE" != "cpu" ]; then
    gpu=$("$PY" - <<'PY' 2>&1
import torch
try:
    if not torch.cuda.is_available():
        print("NO: torch.cuda.is_available() is false"); raise SystemExit
    torch.zeros(8, device="cuda") * 2      # forces cuInit + a real allocation
    print("YES: " + torch.cuda.get_device_name(0))
except Exception as e:
    print(f"NO: {type(e).__name__}: {e}")
PY
)
    case "$gpu" in
        YES:*) ok "GPU${gpu#YES:}" ;;
        *)     fail "requested device '$DAMA_DEVICE' but the GPU is not usable.
      ${gpu#NO: }
      With DAMA_DEVICE=cpu the run goes all the same but orders of magnitude
      slower: it is not an acceptable fallback on this machine.
      If the GPU is really absent, launch explicitly: DAMA_DEVICE=cpu ./run.sh" ;;
    esac
fi

# 2. C++ engine -- without it the run takes an order of magnitude longer, so
#    it runs only on request.
if [ -n "$DAMA_CPP_ENGINE" ]; then
    [ -x "$DAMA_CPP_ENGINE" ] || fail "C++ engine not found or not executable:
      $DAMA_CPP_ENGINE
      Build it with:   cd engine_c && ./build.sh
      Or launch without it:   DAMA_CPP_ENGINE= ./run.sh"
    ok "C++ engine: $DAMA_CPP_ENGINE ($DAMA_CPP_THREADS threads)"

    # Can it load a network? Without LibTorch the engine starts but fails at
    # every cycle, and the conductor falls back to the Python path. The ENGINE IS
    # ASKED: loading a file that does not exist is attempted, and the error that
    # comes back says whether the LibTorch backend is compiled in.
    probe=$("$DAMA_CPP_ENGINE" --mode selfplay --n-games 1 --n-threads 1 \
            --n-sims 2 --weights /nonexistent_.pt 2>&1 | head -5)
    case "$probe" in
        *"WITHOUT LibTorch"*)
            fail "the C++ engine was built WITHOUT LibTorch: it cannot load the
      network and would fall back to the Python path at every cycle.
      Rebuild it:
        cd engine_c && rm -rf build
        ARCH=\$(python -c \"import torch;c=torch.cuda.get_device_capability();print(f'{c[0]}.{c[1]}')\")
        cmake -B build -S . -DCMAKE_BUILD_TYPE=Release -DWITH_LIBTORCH=ON \\
              -DCMAKE_PREFIX_PATH=/workspace/libtorch -DTORCH_CUDA_ARCH_LIST=\$ARCH
        cmake --build build -j" ;;
        *)
            ok "can load a network (LibTorch present)" ;;
    esac

    # Is the binary UP TO DATE with respect to the Python code calling it? The
    # conductor always passes --temp-plies to the arena; an engine without the
    # option exits with "unknown option" and the conductor falls back to the
    # Python path.
    help=$("$DAMA_CPP_ENGINE" --help 2>&1)
    for option in --temp-plies --c-puct-b --n-sims-b; do
        case "$help" in
            *"$option"*) ;;
            *) fail "the C++ engine is OLDER than the Python code: it does not know
      $option, which the conductor passes to it. It would fall back to the
      Python path at every cycle, with the defective arena, without anything
      shouting it. Rebuild it:   cmake --build engine_c/build -j" ;;
        esac
    done
    ok "engine up to date (knows the options the conductor uses)"
else
    echo "  i   C++ engine disabled: self-play through the Python path (much slower)"
fi

# 3. Dry run left on: it produces samples WITHOUT playing value, and the loss
#    goes down anyway.
[ "${DAMA_CPP_FAKE:-0}" = "0" ] || fail "DAMA_CPP_FAKE is on: the engine would run WITHOUT a network and the samples
      would have no playing value. It is fine only to test the plumbing.
      Turn it off:   unset DAMA_CPP_FAKE"

# 4. Previous state: if present, the run RESUMES, and it is said before.
st="$DAMA_WEIGHTS_DIR/train_state.pkl"
if [ -f "$st" ]; then
    c=$("$PY" -c "import pickle,sys;print(pickle.load(open(sys.argv[1],'rb'))['cycle'])" "$st" 2>/dev/null || echo "?")
    ok "state found: resumes from cycle $((c+1)) (folder $DAMA_WEIGHTS_DIR)"
else
    ok "no previous state: starting from cycle 1"
fi

echo
echo "=== start: $DAMA_CYCLES cycles, device=$DAMA_DEVICE, log in $LOG ==="
echo "    games/cycle=${DAMA_GAMES:-400}  arena up to ${DAMA_SPRT_MAX_GAMES:-400}"
echo "    follow with:  ./watch.sh -f     or   tail -f $LOG"
echo "    search calibration (with the run stopped):  python calibrate.py"
echo

# -u turns off Python's buffering, so `tail -f` follows the log line by line.
#
# No `exec`, and PIPESTATUS[0] is propagated: in a pipeline the exit status is
# the one of the LAST command, tee.
"$PY" -u conductor.py 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
[ "$rc" -eq 0 ] || echo "[run.sh] the conductor exited with status $rc (see $LOG)"
exit "$rc"
