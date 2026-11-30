"""
A minimal reader of ONNX files, without the onnx package: ONNX is a protobuf
message, and only a few fields are needed -- the graph's nodes and its weights
(initializers).

    python tools/onnx_read.py ../web/models/runB-c200.onnx          prints the graph
    python tools/onnx_read.py ../web/models/runB-c200.onnx --dump   and every weight's shape

Field numbers from onnx.proto (ModelProto.graph = 7; GraphProto: node = 1,
initializer = 5, input = 11, output = 12; NodeProto: input = 1, output = 2,
name = 3, op_type = 4, attribute = 5; TensorProto: dims = 1, data_type = 2,
float_data = 4, int64_data = 7, name = 8, raw_data = 9; AttributeProto: name = 1,
f = 2, i = 3, s = 4, t = 5, floats = 7, ints = 8, type = 20).
"""
from __future__ import annotations
import struct
import sys

import numpy as np


def _varint(buf: bytes, i: int) -> tuple[int, int]:
    shift = result = 0
    while True:
        b = buf[i]
        i += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, i
        shift += 7


def fields(buf: bytes):
    """(field number, wire type, value) for every field of one message."""
    i = 0
    while i < len(buf):
        key, i = _varint(buf, i)
        num, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(buf, i)
        elif wt == 1:
            v = buf[i:i + 8]; i += 8
        elif wt == 2:
            n, i = _varint(buf, i)
            v = buf[i:i + n]; i += n
        elif wt == 5:
            v = buf[i:i + 4]; i += 4
        else:
            raise ValueError(f"wire type {wt} not handled")
        yield num, wt, v


def _packed_varints(v: bytes) -> list[int]:
    out, i = [], 0
    while i < len(v):
        x, i = _varint(v, i)
        out.append(x)
    return out


def tensor(buf: bytes) -> tuple[str, np.ndarray]:
    dims, dtype, name, raw, floats, ints = [], 1, "", None, [], []
    for num, wt, v in fields(buf):
        if num == 1:
            dims.extend(_packed_varints(v) if wt == 2 else [v])
        elif num == 2:
            dtype = v
        elif num == 8:
            name = v.decode()
        elif num == 9:
            raw = v
        elif num == 4:
            floats.extend(struct.unpack(f"<{len(v) // 4}f", v) if wt == 2 else struct.unpack("<f", v))
        elif num == 7:
            ints.extend(_packed_varints(v) if wt == 2 else [v])
    np_type = {1: np.float32, 7: np.int64, 6: np.int32}[dtype]
    if raw is not None:
        arr = np.frombuffer(raw, dtype=np_type).copy()
    elif dtype == 1:
        arr = np.array(floats, dtype=np.float32)
    else:
        arr = np.array(ints, dtype=np_type)
    return name, arr.reshape(dims) if dims else arr


def attribute(buf: bytes):
    name, value = "", None
    ints, floats = [], []
    for num, wt, v in fields(buf):
        if num == 1:
            name = v.decode()
        elif num == 2:
            value = struct.unpack("<f", v)[0]
        elif num == 3:
            value = v if v < (1 << 63) else v - (1 << 64)
        elif num == 4:
            value = v.decode(errors="replace")
        elif num == 5:
            value = tensor(v)[1]
        elif num == 8:
            ints.extend(_packed_varints(v) if wt == 2 else [v])
        elif num == 7:
            floats.extend(struct.unpack(f"<{len(v) // 4}f", v) if wt == 2 else struct.unpack("<f", v))
    if ints:
        value = [x if x < (1 << 63) else x - (1 << 64) for x in ints]
    if floats:
        value = floats
    return name, value


def node(buf: bytes) -> dict:
    n = {"inputs": [], "outputs": [], "name": "", "op": "", "attrs": {}}
    for num, wt, v in fields(buf):
        if num == 1:
            n["inputs"].append(v.decode())
        elif num == 2:
            n["outputs"].append(v.decode())
        elif num == 3:
            n["name"] = v.decode()
        elif num == 4:
            n["op"] = v.decode()
        elif num == 5:
            k, val = attribute(v)
            n["attrs"][k] = val
    return n


def _value_info_name(buf: bytes) -> str:
    for num, wt, v in fields(buf):
        if num == 1:
            return v.decode()
    return ""


def load(path: str) -> dict:
    data = open(path, "rb").read()
    graph = next(v for num, wt, v in fields(data) if num == 7)
    nodes, weights, inputs, outputs = [], {}, [], []
    for num, wt, v in fields(graph):
        if num == 1:
            nodes.append(node(v))
        elif num == 5:
            name, arr = tensor(v)
            weights[name] = arr
        elif num == 11:
            inputs.append(_value_info_name(v))
        elif num == 12:
            outputs.append(_value_info_name(v))
    # constants written as Constant nodes count as weights too
    for n in nodes:
        if n["op"] == "Constant" and "value" in n["attrs"]:
            weights[n["outputs"][0]] = n["attrs"]["value"]
    return {"nodes": nodes, "weights": weights, "inputs": inputs, "outputs": outputs}


if __name__ == "__main__":
    g = load(sys.argv[1])
    print("inputs", g["inputs"], "outputs", g["outputs"])
    for n in g["nodes"]:
        ins = [f"{x}{list(g['weights'][x].shape) if x in g['weights'] else ''}" for x in n["inputs"]]
        print(f"{n['op']:<18} {', '.join(ins)} -> {', '.join(n['outputs'])}  {n['attrs'] if n['op'] != 'Constant' else ''}")
    if "--dump" in sys.argv:
        total = sum(a.size for a in g["weights"].values() if a.dtype == np.float32)
        print("float weights:", total)
