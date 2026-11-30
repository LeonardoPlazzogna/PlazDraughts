#!/bin/sh
# Builds the CheckerBoard engine with MSYS2's g++ (ucrt64), statically linked so
# the DLL needs no other DLL, and the tests next to it. The network's weights
# come from ../web/models/runB-c200.onnx (tools/export_weights.py, numpy).
#   ./build.sh
set -e
cd "$(dirname "$0")"
mkdir -p build weights
[ -f weights/runB-c200.bin ] || python tools/export_weights.py ../web/models/runB-c200.onnx weights/runB-c200.bin
FLAGS="-std=c++20 -O3 -Wall -Wextra -Wno-unused-parameter"
g++ $FLAGS -shared -static -static-libgcc -static-libstdc++ -o build/plazdraughts64.dll \
    src/checkerboard.cpp src/weights.S src/plazdraughts.def
echo "built build/plazdraughts64.dll ($(stat -c %s build/plazdraughts64.dll) bytes)"
for t in tests/*.cpp; do
  n=$(basename "$t" .cpp)
  g++ $FLAGS -static -o "build/$n.exe" "$t" src/weights.S
  echo "built build/$n.exe"
done
