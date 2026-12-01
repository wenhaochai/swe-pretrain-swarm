"""Local CPU audit; reconstruct selector arrays with a short setup replay and score frozen models.
python -I selector_audit.py RAW EMA. No data-derived outputs are packaged.
"""
import os
import sys
import tempfile
from pathlib import Path

if __name__=='__main__':
    here=Path(__file__).resolve().parent; wrapper=here/'cpu_horizon.py'; raw,ema=sys.argv[1:]; work=tempfile.mkdtemp(prefix='sr54-selector-')
    # Inject after setup, before optimization; score the original frozen checkpoints, not the setup model.
    src=(wrapper.read_text()); place="__file__ = str(recipe/'train.py')"
    hook='''        if rank == 0:
            frozen = [M.load(p, device).model for p in CHECKPOINTS]
            sums = np.zeros(3); rows = []
            for doc in val_eval_docs:
                scores = [FP.eval_trunk_bpb(m, ctok, toks, cats_mmap, offs, [doc], 0, 1) for m in frozen]
                (u,n),(v,n2) = scores
                assert n == n2 and n > 0
                rows.append((int(doc_indices[doc]),n,u,v)); sums += [u*n,v*n,n]
            print('selector rows (source index, token bytes, raw, EMA)',rows,flush=True)
            print('aggregate',sums[:2]/sums[2], 'bytes',sums[2],flush=True)
            assert sums[2]==31952 and np.allclose(sums[:2]/sums[2], [1.964229,1.969318],rtol=0,atol=1e-6)
            return
'''.replace('CHECKPOINTS',repr([raw,ema]))
    target='        model = M.MHGAU(mcfg).to(device)'
    assert src.count(place)==1
    src=src.replace(place, 'assert source.count('+repr(target)+')==1\nsource=source.replace('+repr(target)+','+repr(hook+target)+')\n'+place)
    sys.argv=[str(wrapper),str(Path(work)/'out'),'--max_steps','960']; __file__=str(wrapper)
    exec(compile(src,__file__,'exec'),globals())
