"""Verify the two FP32 saved-state controls actually lower differently on SM90."""
import argparse
import json
from pathlib import Path
import re
import sys

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

sys.path.insert(0, str(Path(__file__).resolve().parent))
from saved_state_vjp import vjp


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--json', type=Path)
    args = ap.parse_args()
    out = []
    sig = {k: '*fp32' for k in ('TG', 'TU', 'S', 'D', 'DG', 'DU')}
    sig.update(N='i32', MODE='constexpr', BLOCK='constexpr')
    for mode, arm in enumerate(('separate', 'fma')):
        k = triton.compile(ASTSource(vjp, sig, constexprs=dict(MODE=mode, BLOCK=512)),
                           target=GPUTarget('cuda', 90, 32),
                           options=dict(enable_fp_fusion=False, num_warps=4))
        ptx = k.asm['ptx']
        fmas = re.findall(r'^\s*(?:@\S+\s+)?(fma(?:\.[a-z0-9]+)*\.f32)\s', ptx, re.M)
        row = dict(arm=arm, target='sm90', block=512, num_warps=4, cubin_bytes=len(k.asm['cubin']),
                   fp32_fma_ptx=fmas)
        if not row['cubin_bytes'] or bool(fmas) != bool(mode):
            raise ValueError(f'unexpected lowering: {row}')
        out.append(row)
        print(row, flush=True)
    if args.json:
        with args.json.open('x') as f:
            json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()
