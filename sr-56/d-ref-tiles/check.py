"""Exercise the actual reference kernels with interpreter BF16 RNE, not the CPU fallback."""
from contextlib import ExitStack
from pathlib import Path
import os
import sys
from unittest.mock import patch

os.environ['TRITON_INTERPRET']='1'
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'job'))
import ref_tiles_op as op
import torch


def run():
    # Pin the shim to the existing trusted research checkout, kept out of the payload.
    sys.path.append(str(Path(sys.argv[1]).resolve()))
    from check_parity import enable_interpreter_rne
    torch.set_num_threads(1)
    def actual(blocks,p,q,eps):
        raw=op.ar._BlockAttnRes.apply(q,p,eps,*blocks)
        return raw[0] if q.ndim==1 else raw.unbind(0)
    with ExitStack() as stack:
        enable_interpreter_rne(stack); stack.enter_context(patch.object(op.ar,'block_attn_res',actual))
        print(op.check(torch.device('cpu'),int(sys.argv[2]),5657),flush=True)
    assert op.ar.BWD_TILES==4


if __name__=='__main__': run()
