"""Inspect stack/local usage for offline compiled AttnRes kernels at the largest block count.

Run with python -I. Prints actual cubin resources, not a runtime bandwidth estimate.
"""
import argparse
import importlib.util
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--widths', type=int, nargs='+', default=[512,768,1024,1280,1536,2048])
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('ar_audit', Path(__file__).with_name('inkling_attnres_v2.py'))
    ar = importlib.util.module_from_spec(spec); sys.modules[spec.name] = ar; spec.loader.exec_module(ar)
    dump = Path(triton.__file__).parent/'backends/nvidia/bin/cuobjdump'
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp)/'kernel.cubin'
        for d in args.widths:
            bd = ar._pick_block_d(d)
            for nq, family, residual in [(1,'ar1','bf16'), (1,'ar1','fp32'), (3,'ar_nq','bf16')]:
                for phase in ['fwd', 'bwd']:
                    kernel = getattr(ar, f'_{family}_{phase}_kernel')
                    const = dict(D=d, NB=12, FUSE_LN=True, BLOCK_D=bd, ROWS_PER_CTA=ar._rows_per_cta(32768, bd, 12, nq))
                    sig = {}
                    for k in kernel.arg_names:
                        if k in const:
                            sig[k] = 'constexpr'
                        elif k.endswith('_ptr'):
                            bf = k.startswith('B') or (k.startswith('DB') and 'PART' not in k) or k in ('P_ptr','DP_ptr','Y_ptr','DY_ptr')
                            sig[k] = ('*'+residual if k in ('P_ptr','DP_ptr') else
                                      '*bf16' if bf else '*fp32')
                        else:
                            sig[k] = 'fp32' if k in ('eps', 'scale') else 'i32'
                    result = triton.compile(ASTSource(kernel, sig, const), target=GPUTarget('cuda',90,32), options={'num_warps': ar._pick_warps(bd)})
                    binary.write_bytes(result.asm['cubin'])
                    report = subprocess.check_output([dump,'-res-usage',binary], text=True)
                    stats = {key: int(re.search(r'\b'+key+r':(\d+)', report)[1]) for key in ('REG','STACK','LOCAL')}
                    print(d, nq, residual, phase, stats, flush=True)


if __name__ == '__main__':
    main()
