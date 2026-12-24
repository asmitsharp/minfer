"""Compare our Rust block decoders with the `gguf` package, bit for bit.

Run from the repo root:
    ~/.cache/myfer/venv/bin/python scripts/check-dequant.py
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader
from gguf.quants import dequantize

MODEL = Path.home() / ".cache/myfer/qwen2.5-0.5b-instruct-q4_k_m.gguf"
BLOCKS = 1000
BLOCK_BYTES = {"Q4_0": 18, "Q4_1": 20, "Q5_0": 22, "Q5_1": 24, "Q8_0": 34}
# Formats that store a minimum (another f16) right after the scale.
HAS_MIN = {"Q4_1", "Q5_1"}

rng = np.random.default_rng(4)


def random_blocks(fmt, size):
    blocks = rng.integers(0, 256, size=(BLOCKS, size), dtype=np.uint8)
    # Real scales are small; random bytes would also give infinity and NaN.
    scales = rng.uniform(-0.1, 0.1, size=BLOCKS).astype("<f2")
    blocks[:, :2] = scales.view(np.uint8).reshape(BLOCKS, 2)
    if fmt in HAS_MIN:
        mins = rng.uniform(-1, 1, size=BLOCKS).astype("<f2")
        blocks[:, 2:4] = mins.view(np.uint8).reshape(BLOCKS, 2)
    return blocks


def real_blocks(reader, fmt, size):
    """The first blocks of the first tensor with this format, or None."""
    for t in reader.tensors:
        if t.tensor_type == GGMLQuantizationType[fmt]:
            raw = np.asarray(t.data).reshape(-1)[: BLOCKS * size]
            return t.name, raw.reshape(-1, size).copy()
    return None


def check(fmt, source, blocks):
    expected = dequantize(blocks, GGMLQuantizationType[fmt]).astype(np.float32)
    run = subprocess.run(
        ["cargo", "run", "-q", "-p", "myfer-nums", "--example", "dequant", fmt],
        input="\n".join(b.tobytes().hex() for b in blocks),
        stdout=subprocess.PIPE,
        text=True,
    )
    if run.returncode != 0:
        sys.exit("the Rust side failed, see the error above")

    bits = [[int(w, 16) for w in line.split()] for line in run.stdout.splitlines()]
    ours = np.array(bits, dtype=np.uint32).view(np.float32)
    assert ours.shape == expected.shape, f"{ours.shape} != {expected.shape}"

    wrong = ours.view(np.uint32) != expected.view(np.uint32)
    name = f"{fmt} {source}"
    if not wrong.any():
        print(f"OK: {name}: {len(blocks)} blocks, {expected.size} weights, all bit-exact")
        return True

    print(f"MISMATCH: {name}: {wrong.sum()} of {expected.size} weights differ")
    b = int(np.argmax(wrong.any(axis=1)))
    print(f"first bad block is {b}: {blocks[b].tobytes().hex(' ')}")
    print("weight       ours     python")
    for j in range(32):
        mark = "  <-- wrong" if wrong[b, j] else ""
        print(f"{j:6} {ours[b, j]:10.5f} {expected[b, j]:10.5f}{mark}")
    return False


reader = GGUFReader(MODEL) if MODEL.exists() else None
if reader is None:
    print(f"no model at {MODEL}, checking random blocks only")

ok = True
for fmt, size in BLOCK_BYTES.items():
    ok &= check(fmt, "random", random_blocks(fmt, size))
    real = real_blocks(reader, fmt, size) if reader else None
    if real:
        ok &= check(fmt, f"real ({real[0]})", real[1])
sys.exit(0 if ok else 1)
