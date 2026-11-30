# Italian draughts engine — C++ version (`engine_c/`)

Multi-thread self-play and arena engine with batched inference. The workers are
threads in the same process: an evaluation request is a pointer, the answer a
write to shared memory, and a dispatcher merges the requests of all the threads
into one forward pass.

```
thread_1 ... thread_N  --(queue)-->  DISPATCHER  --(1 forward)-->  BACKEND
     ^                                   |                       (LibTorch/GPU)
     +--------(answer to the caller)-----+
```

## Files

| Component | File | Checked by |
|---|---|---|
| Rules and move generation | `dama.hpp` | `perft.cpp`: perft 1–7 identical to Python |
| State and transitions | `position.hpp` | every test |
| Encoder and compact action | `encoder.hpp` | `encoder_parity.cpp`: numerical parity with Python |
| MCTS tree | `mcts.hpp` | `mcts_selfplay_test.cpp`: complete games, count invariants |
| Multi-thread batching hub | `inference_hub.hpp` | `threading_test.cpp`: stress test up to 32 threads |
| Self-play and parallel driver | `selfplay.hpp` | `selfplay_mt_test.cpp`: sample invariants |
| Arena | `arena.hpp` | `arena_test.cpp`: symmetry, perspective, distinct games |
| Dataset writer | `dataset.hpp` | `tests/test_cpp_dataset.py`: round-trip into the Python training |
| Abstract and fake backend | `nn_backend.hpp` | the tests above |
| LibTorch backend | `libtorch_backend.hpp` | `parity_check.cpp`: 0.000e+00 against PyTorch |
| Executable | `main.cpp` | `tests/test_cpp_conductor.py` |

## Build and validation

Without LibTorch — no external dependency, everything compiles and the tests run:

```bash
./build.sh            # Linux/macOS   (.\build.ps1 on Windows)
```

It builds and runs in sequence: `perft`, `encoder_parity`, `mcts_selfplay_test`,
`threading_test`, `selfplay_mt_test`, `arena_test`, plus the `dama_engine`
executable. The engine built this way has only the fake backend.

With CMake (equivalent, plus `ctest`):

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build -j && ctest --test-dir build --output-on-failure
```

With LibTorch, to use a real network and the GPU:

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release -DWITH_LIBTORCH=ON \
      -DCMAKE_PREFIX_PATH=/path/to/libtorch
cmake --build build -j
```

On Windows `build.ps1` does the same with `--config Release` (the Visual Studio
generator is multi-configuration), copies the LibTorch DLLs next to the
executable and checks that the binary starts and can load a network:

```powershell
.\build.ps1 -LibTorch C:\path\to\libtorch
```

It needs LibTorch in its Windows variant and Visual Studio with the C++ tools.

## Usage

From the project root, with the engine built with LibTorch:

```bash
# generates self-play games and writes the dataset for the Python training
./engine_c/build/dama_engine --weights model_jit.pt --device cuda --n-games 200 \
                             --n-threads 16 --n-sims 400 --out dataset.bin
```

The TorchScript model is exported from the Python network:

```bash
python engine_c/tools/export_jit.py weights/champion.pt model_jit.pt
```

The dataset is read back by training with `cpp_dataset.load_dataset()`, in the
form `train.train_on_samples` expects. The conductor uses the engine for
self-play and arena when `DAMA_CPP_ENGINE` points to it.

## The LibTorch backend

Runs A and B were played by this engine built with LibTorch and CUDA, on Windows
with a graphics card ([`docs/results.md`](../docs/results.md), §6). Before a
build is used to produce results, on the machine with LibTorch, from the project
root:

```bash
python engine_c/tools/export_jit.py weights/champion.pt model_jit.pt cuda
./engine_c/build/parity_check model_jit.pt cuda
```

It must print `PARITY OK` (difference < 1e-4 from PyTorch on the same inputs).
The last argument of the export is the device the reference is computed on, and
it must be the one the check runs on: CPU and CUDA differ by ~1e-3 on their own.

The backend sits behind an abstraction: concurrency, batching, MCTS and
self-play are tested with a deterministic fake backend. Built without LibTorch,
the backend raises an explicit error if it is used.

On Linux, where the sanitizers work:

```bash
g++ -std=c++20 -O1 -g -fsanitize=thread -pthread threading_test.cpp -o tsan_test && ./tsan_test 8 100 256
```

## Performance

Runs A and B averaged 18.6 and 20.5 minutes per cycle of 400 games, with every
periodic measurement included ([`docs/results.md`](../docs/results.md), §6).

With the fake backend — move generation, MCTS and encoding only, without the cost
of a network:

- self-play at 50 simulations a move, 4 threads: ~30 games a second;
- hub: mean batch of 10 positions with 4 threads, 145 with 32 threads.
