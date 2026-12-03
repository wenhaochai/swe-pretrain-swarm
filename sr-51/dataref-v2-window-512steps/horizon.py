"""Longer fixed-step comparison; no checkpoint reuse, stock vs selector at each seed."""
from pathlib import Path
import runpy,sys
import numpy as np
base=Path(__file__).resolve().parents[1];parent=base/'dataref-v2-depth12-newpanel'/'repeat.py';sys.path.insert(0,str(parent.parent));import repeat as R
D=R.D;S=D.S;short=Path('/tmp/sr51-v2-depth12-newpanel-v1');assert S.sha(parent)=='563fa46b9e01e4f3028d69fd9eda905229413117e2c0b93d2815e03380102e07'
if __name__=='__main__':
    cmd=sys.argv[1];out=Path(sys.argv[2]).resolve();D.V.verify()
    if cmd=='prepare':runpy.run_path(str(parent),run_name='__main__')
    elif cmd=='work':
        s=int(sys.argv[3]);assert s in S.seeds and S.load(out/'panel.json')==S.load(short/'panel.json')==S.load(R.ref/'panel.json');S.data=R.ref/'data';S.sources.update(D.V.arms);fit=D.C.variant(S.fit,[('--layers 6 ',''),('--loop_end 3 ',''),('--max_steps 128','--max_steps 512'),("m['steps']==128 and m['total_tokens']==65536","m['steps']==512 and m['total_tokens']==262144")])
        for a in S.arms:
            fit(out,s,a);d=out/f'{s}-{a}';m=S.load(d/'config.json')['model'];assert (m['layers'],m['loop_end'],m['loop_num_passes'],m['hidden'],m['full_attn_every'],m['full_attn_offset'])==(12,12,1,64,6,3);assert S.sha(d/'custom_tok.json')==S.sha(short/d.name/'custom_tok.json')
        S.pair(out,s);assert np.array_equal(np.asarray(S.load(out/f'pair{s}.json'))[:,:3],np.asarray(S.load(short/f'pair{s}.json'))[:,:3]);(out/f'checked{s}').touch(exist_ok=False)
    elif cmd=='report':
        assert all((out/f'checked{s}').is_file() for s in S.seeds);S.report(out)
    else:raise ValueError(cmd)
