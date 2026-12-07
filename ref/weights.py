"""Lesson 1: read a .safetensors file by hand.

The explanation is in lessons/01-weights/LESSON.md. Check with: ./run 01
"""

import json
import struct

import numpy as np


def bf16_to_f32(bits):
    """Turn bf16 values into float32 values.

    bits: a NumPy array of dtype uint16, each element holding one bf16 value.
    Returns a float32 array of the same shape.
    """
    # A bf16 is the top 16 bits of a float32. To rebuild the float32:
    #
    #   1. widen:       uint16 -> uint32, so there's room for 32 bits
    #                   0x3F80 -> 0x00003F80
    #   2. shift:       move the 16 bits into the top half, zeros in the bottom half
    #                   0x00003F80 << 16 -> 0x3F800000
    #   3. reinterpret: read those same 32 bits as a float32 (.view keeps the bits)
    #                   0x3F800000 -> 1.0
    wide = bits.astype(np.uint32)
    shifted = wide << 16
    return shifted.view(np.float32)


def load_safetensors(path):
    """Read a .safetensors file.

    Returns a dict: {tensor name: float32 NumPy array with the tensor's shape}.
    Handles the dtypes "F32", "F16" and "BF16", and skips the "__metadata__" entry.
    """
    # Read the whole file into memory as one long string of bytes.
    with open(path, "rb") as f:
        data = f.read()

    # Part 1 of the file: 8 bytes holding N, the length of the header.
    # "<Q" means: little-endian ("<"), unsigned 64-bit integer ("Q").
    # struct.unpack always returns a tuple, so [0] takes the one number out.
    header_len = struct.unpack("<Q", data[0:8])[0]

    # Part 2: the next N bytes are JSON text describing every tensor.
    header = json.loads(data[8 : 8 + header_len])

    # Part 3: the raw numbers start right after the header.
    # Every data_offsets value is counted from here, not from the start of the file.
    data_start = 8 + header_len

    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":  # extra info about the file, not a tensor
            continue

        # Cut this tensor's bytes out of the file.
        start, end = info["data_offsets"]
        raw = data[data_start + start : data_start + end]

        # Turn the bytes into numbers. How depends on how they were stored.
        if info["dtype"] == "BF16":
            # NumPy has no bf16 type: read each 2 bytes as a uint16, then convert.
            values = bf16_to_f32(np.frombuffer(raw, dtype=np.uint16))
        elif info["dtype"] == "F16":
            # NumPy does have float16, so it can convert the values itself.
            values = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        elif info["dtype"] == "F32":
            values = np.frombuffer(raw, dtype=np.float32)
        else:
            raise ValueError(f"{name}: dtype {info['dtype']} isn't supported")

        # The numbers come out as one flat list; give them the tensor's shape.
        tensors[name] = values.reshape(info["shape"])

    return tensors
