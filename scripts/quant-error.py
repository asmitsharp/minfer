"""Measure how much each block format changes real weights.

original weights -> quantize (Python gguf) -> decode (our Rust code) -> compare

The model file has no unrounded big tensors, so the "originals" are the Q8_0
weights of output.weight, decoded. That is fine for the 4 and 5 bit formats, but
would flatter Q8_0 itself, so Q8_0 is not measured.

Run from the repo root:
    ~/.cache/myfer/venv/bin/python scripts/quant-error.py
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader
from gguf.quants import dequantize, quantize

MODEL = Path.home() / ".cache/myfer/qwen2.5-0.5b-instruct-q4_k_m.gguf"
TENSOR = "output.weight"
ROWS = 1000
BLOCK_BYTES = {"Q4_0": 18, "Q4_1": 20, "Q5_0": 22, "Q5_1": 24}


def rust_decode(fmt, blocks):
    run = subprocess.run(
        ["cargo", "run", "-q", "-p", "myfer-nums", "--example", "dequant", fmt],
        input="\n".join(b.tobytes().hex() for b in blocks),
        stdout=subprocess.PIPE,
        text=True,
    )
    if run.returncode != 0:
        sys.exit("the Rust side failed, see the error above")
    bits = [[int(w, 16) for w in line.split()] for line in run.stdout.splitlines()]
    return np.array(bits, dtype=np.uint32).view(np.float32)


tensor = next(t for t in GGUFReader(MODEL).tensors if t.name == TENSOR)
# Rows spread over the whole tensor, not just its start.
rows = np.linspace(0, tensor.data.shape[0] - 1, ROWS).astype(int)
original = dequantize(tensor.data[rows], GGMLQuantizationType.Q8_0).astype(np.float32)
original = original.reshape(-1, 32)
rms = np.sqrt(np.mean(original.astype(np.float64) ** 2))

print(f"{original.size} weights from {TENSOR}, typical size (RMS) {rms:.5f}\n")
print("format  bits/weight  relative RMS error  largest error  vs Q4_0")
base = None
for fmt, size in BLOCK_BYTES.items():
    blocks = quantize(original, GGMLQuantizationType[fmt]).reshape(-1, size)
    diff = rust_decode(fmt, blocks).astype(np.float64) - original
    error = np.sqrt(np.mean(diff**2)) / rms
    base = base or error
    print(
        f"{fmt}    {size * 8 / 32:11.2f}  {error:18.2%}  {np.abs(diff).max():13.5f}"
        f"  {error / base:6.2f}x"
    )
