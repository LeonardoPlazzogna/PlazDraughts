"""
The weights of an ONNX network of PlazDraughts, in the order net.hpp reads them.

        python tools/export_weights.py ../web/models/runB-c200.onnx weights/runB-c200.bin

The ONNX export already folded every batch normalisation into the convolution
before it (each Conv has a bias), so the network is: convolutions with bias,
ReLU, the squeeze-and-excitation gates, the two heads. The tensors are found by
the name of the node that uses them, never by position in the file, and every
shape is checked against the architecture (6 blocks, 96 channels, SE 96->12,
value head 16 channels and 96 hidden, 3 WDL logits).

File format: b"PDW1", then uint32 count of floats, then the floats (float32,
little endian), then the contempt as one more float32.
"""
from __future__ import annotations
import struct
import sys
import os

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onnx_read import load

C, BLOCKS, SE, VC, VH = 96, 6, 12, 16, 96


def main(src: str, dst: str) -> None:
    g = load(src)
    W = g["weights"]
    by_out = {n["outputs"][0]: n for n in g["nodes"]}

    def conv(prefix: str, shape: tuple):
        n = by_out[f"{prefix}/Conv_output_0"]
        w, b = W[n["inputs"][1]], W[n["inputs"][2]]
        assert w.shape == shape, (prefix, w.shape, shape)
        assert b.shape == (shape[0],), (prefix, b.shape)
        return [w.astype(np.float32), b.astype(np.float32)]

    def gemm(prefix: str, shape: tuple):
        n = by_out[f"{prefix}/Gemm_output_0"] if f"{prefix}/Gemm_output_0" in by_out else by_out[prefix]
        assert n["attrs"].get("transB") == 1
        w, b = W[n["inputs"][1]], W[n["inputs"][2]]
        assert w.shape == shape, (prefix, w.shape, shape)
        return [w.astype(np.float32), b.astype(np.float32)]

    parts = conv("/stem/stem.0", (C, 7, 3, 3))
    for k in range(BLOCKS):
        parts += conv(f"/trunk/trunk.{k}/c1", (C, C, 3, 3))
        parts += conv(f"/trunk/trunk.{k}/c2", (C, C, 3, 3))
        parts += gemm(f"/trunk/trunk.{k}/se/fc1", (SE, C))
        parts += gemm(f"/trunk/trunk.{k}/se/fc2", (C, SE))
    parts += conv("/policy_head/policy_head.0", (C, C, 1, 1))
    parts += conv("/policy_head/policy_head.3", (8, C, 1, 1))
    parts += conv("/v_conv/v_conv.0", (VC, C, 1, 1))
    parts += gemm("/v_fc1", (VH, VC * 64))
    parts += gemm("wdl", (3, VH))

    # value = P(win) - P(loss) - contempt * P(draw): the contempt is the
    # constant multiplied by the draw slice
    mul = next(n for n in g["nodes"] if n["op"] == "Mul" and n["outputs"][0] == "/Mul_1_output_0")
    contempt = float(np.asarray(W[mul["inputs"][1]]).reshape(-1)[0])

    flat = np.concatenate([p.reshape(-1) for p in parts]).astype("<f4")
    with open(dst, "wb") as f:
        f.write(b"PDW1")
        f.write(struct.pack("<I", flat.size))
        f.write(flat.tobytes())
        f.write(struct.pack("<f", contempt))
    print(f"{flat.size} floats, contempt {contempt}, written to {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
