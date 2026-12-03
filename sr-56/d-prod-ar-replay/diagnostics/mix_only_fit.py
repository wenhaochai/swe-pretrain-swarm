"""Keep stock RMSNorm and dispatcher; change only the pre-normalization mix kernel."""
from collections import Counter
from contextlib import ExitStack
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import fit_args as f


def measure(arm):
    assert arm in ('stock','mix-only','tiled')
    f.torch.set_num_threads(1); counts=Counter()
    items=f.windows('/data/train/sessions.jsonl.gz',40,9)
    with ExitStack() as stack:
        if arm=='mix-only':
            def mix(blocks,partial,query,eps):
                assert f.torch.is_grad_enabled()
                counts['one' if query.ndim==1 else 'three']+=1
                return f.ar.block_attn_res(blocks,partial,query,eps)
            stack.enter_context(patch.object(f.ar,'_use_triton',lambda *args:True))
            stack.enter_context(patch.object(f.M,'_fused_block_attn_res',mix))
        vals=f.run('tiled' if arm=='tiled' else 'stock',5657,items,3)
    assert len(vals)==7 and all(map(math.isfinite,vals))
    if arm=='mix-only': assert min(counts['one'],counts['three'])>0
    return dict(treatment=arm,fit_nll=vals[:3],held_train_bpb=vals[3:],mix_calls=dict(counts),probe_arg_bytes=sum(len(x)-i for x,i in items[3:]))


if __name__=='__main__': print('[mix-fit] '+json.dumps(measure(sys.argv[1])),flush=True)
