# `checkerboard/` — PlazDraughts as a CheckerBoard engine

[CheckerBoard](https://www.fierz.ch/download.php), by Martin Fierz, loads
draughts engines as DLLs on 64-bit Windows. `plazdraughts64.dll` plays Italian
draughts there with run B's champion (cycle 200), embedded in the DLL, and the
search of `engine_c/` on the processor: no graphics card, no LibTorch, no ONNX
Runtime. The package to download, with its instructions in Italian and English,
is the release
[`checkerboard-1.0`](https://github.com/LeonardoPlazzogna/PlazDraughts/releases/tag/checkerboard-1.0).

```
src/checkerboard.cpp   getmove, islegal and enginecommand, CheckerBoard's interface
src/engine.hpp         the network as an evaluator for the search, with a time limit
src/net.hpp            the network in plain C++ (AVX2+FMA or plain x86-64, chosen at load)
src/weights.S          embeds weights/runB-c200.bin in the DLL
engine/mcts.hpp        engine_c/mcts.hpp with a stop test, for the time per move
tools/export_weights.py  the weights of an ONNX network, in the order net.hpp reads them
tools/onnx_read.py     a minimal ONNX reader, without the onnx package
tools/package.py       the download package
tests/parity.cpp       the network against the browser engine, on 300 positions
tests/cbmatch.cpp      the DLL through CheckerBoard's interface, against Kingsrow
tests/speed.cpp        simulations per second, by number of threads
tests/reference.mjs    writes tests/data/reference.txt from web/ in headless Chrome
package/               the package's README, LEGGIMI, license and third-party notices
```

The rules, the encoder and the position come from `engine_c/` (`dama.hpp`,
`encoder.hpp`, `position.hpp`).

## Build

With [MSYS2](https://www.msys2.org/)'s g++ (ucrt64), and Python with NumPy for
the weights, from this folder:

```bash
./build.sh
```

It writes `weights/runB-c200.bin` from `../web/models/runB-c200.onnx` if it is
not there, then `build/plazdraughts64.dll`, statically linked so it needs no
other DLL, and the three tests.

## Tests

```bash
build/parity.exe tests/data/reference.txt
build/cbmatch.exe build/plazdraughts64.dll "C:\Program Files\CheckerBoard64\engines\kr_italian64.dll" 2
build/speed.exe
```

`parity.exe` compares the C++ network with the browser engine on 300 positions
from random play, on both code paths. `cbmatch.exe` asks both DLLs which moves
are legal on 150 positions (the same pairs must be accepted, and they must be
PlazDraughts' legal moves), then plays games between the two through
CheckerBoard's interface, checking every move and the board the DLL writes back.

## Package

```bash
python tools/package.py
```

writes `dist/PlazDraughts-1.0-CheckerBoard-win64.zip` (the DLL, `README.txt`,
`LEGGIMI.txt`, `LICENSE.txt`, `THIRD-PARTY.txt`) and prints its size and sha256.

## Options

In CheckerBoard, "Level" sets the time per move; "Play now" ends the search at
once. The engine command `set threads N` (1..16) changes the threads of the
search, by default half the logical cores, at most 6.
