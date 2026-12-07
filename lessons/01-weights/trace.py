#!/usr/bin/env python3
"""Follow one number from the file on disk to a float, printing every step.

Run from the project folder:
    python3 lessons/01-weights/trace.py
    python3 lessons/01-weights/trace.py model.layers.0.self_attn.q_norm.weight
"""

import json
import struct
import sys

import numpy as np

PATH = "models/Qwen3-0.6B/model.safetensors"
name = sys.argv[1] if len(sys.argv) > 1 else "model.norm.weight"

with open(PATH, "rb") as f:
    data = f.read()


def show_bytes(b):
    return " ".join(f"{x:02X}" for x in b)


print("STEP 1: the first 8 bytes hold the header length")
print(f"  bytes on disk:        {show_bytes(data[0:8])}")
header_len = struct.unpack("<Q", data[0:8])[0]
print(f"  read little-endian:   {header_len}  (the smallest byte comes first, so read them right to left)")

print("\nSTEP 2: the next", header_len, "bytes are JSON")
header = json.loads(data[8 : 8 + header_len])
print(f"  the JSON starts with: {data[8:8 + 70].decode()}...")
print(f"  it describes {len(header) - 1} tensors (plus __metadata__)")
print(f'  the entry for "{name}":')
print(f"    {json.dumps(header[name])}")

print("\nSTEP 3: find the tensor's bytes")
data_start = 8 + header_len
start, end = header[name]["data_offsets"]
print(f"  data section starts at byte 8 + {header_len} = {data_start}")
print(f"  this tensor: bytes {data_start} + {start} to {data_start} + {end}")
print(f"  that's {end - start} bytes = {(end - start) // 2} numbers × 2 bytes each (bf16)")
raw = data[data_start + start : data_start + end]

print("\nSTEP 4: turn the first number into a float32")
print(f"  its 2 bytes on disk:  {show_bytes(raw[0:2])}")
bits = np.frombuffer(raw, dtype=np.uint16)
print(f"  as a uint16:          0x{int(bits[0]):04X}  (little-endian again: the bytes swap places)")
wide = bits.astype(np.uint32)
shifted = wide << 16
print(f"  widen + shift by 16:  0x{int(shifted[0]):08X}")
values = shifted.view(np.float32)
print(f"  read as float32:      {float(values[0])}")
print(f"  (the wrong way, .astype instead of .view, would give {float(shifted[0])})")

print("\nSTEP 5: the whole tensor, reshaped")
tensor = values.reshape(header[name]["shape"])
first = ", ".join(f"{v:.4f}" for v in tensor.ravel()[:5])
print(f"  shape {tensor.shape}, first 5 values: [{first}]")
