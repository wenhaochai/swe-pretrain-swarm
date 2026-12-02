"""Diagnostic only: run a test with PyTorch's fp32 -> bf16 round-to-nearest-even.

The installed Triton interpreter truncates this cast. Do not use this runner to
claim a native interpreter pass, GPU parity, or timing.
"""
import os
import runpy
import sys
from pathlib import Path

os.environ['TRITON_INTERPRET'] = '1'
import numpy as np
import torch
import triton.language as tl
from triton.runtime import interpreter as interp


def main():
    original = interp._convert_float

    def convert(data, src, dst, rounding):
        if src == tl.float32 and dst == tl.bfloat16 and rounding is None:
            return torch.from_numpy(np.array(data, dtype=np.float32, copy=True)).to(torch.bfloat16).view(torch.uint16).numpy()
        return original(data, src, dst, rounding)

    # Isolate ties with even/odd low bits, exponent carry and signed values.
    probe = np.array([0x3f808000, 0x3f818000, 0x3fff8001, 0xbf818001], dtype=np.uint32).view(np.float32)
    expected = np.array([0x3f80, 0x3f82, 0x4000, 0xbf82], dtype=np.uint16)
    assert np.array_equal(convert(probe, tl.float32, tl.bfloat16, None), expected)
    print('DIAGNOSTIC RNE EMULATION (not native Triton): cast probe raw / RNE',
          original(probe, tl.float32, tl.bfloat16, None).tolist(), expected.tolist(), flush=True)
    interp._convert_float = convert
    try:
        sys.argv = sys.argv[1:]
        path = Path(sys.argv[0]).resolve()
        sys.path.insert(0, str(path.parent))
        runpy.run_path(str(path), run_name='__main__')
    finally:
        interp._convert_float = original


if __name__ == '__main__':
    main()
