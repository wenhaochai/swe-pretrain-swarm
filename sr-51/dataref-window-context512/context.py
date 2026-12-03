"""Run the pinned transfer study at T512/B1 without editing either trainer."""
import inspect,sys
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[1];sys.path.insert(0,str(base/'dataref-window-transfer'));import study as S
assert S.sha(Path(S.__file__))=='fe542d90a8a8a8a66a370bd6cc795e9f1b8b4e609d75d9cb3af02c5da892474a'

def variant(fn,replacements):
    text=inspect.getsource(fn)
    for old,new in replacements:
        assert text.count(old)==1;text=text.replace(old,new)
    env=vars(S).copy();exec(compile(text,str(S.__file__),'exec'),env);return env[fn.__name__]

fit=variant(S.fit,[('--seq_len 256 --batch 2','--seq_len 512 --batch 1')]);pair=variant(S.pair,[('context==256','context==512'),('plan(len(ids),256','plan(len(ids),512')]);prior=Path('/tmp/sr51-ref-window-quality-v1')
if __name__=='__main__':
    cmd=sys.argv[1];out=Path(sys.argv[2]).resolve()
    if cmd=='prepare':S.prepare(out)
    elif cmd=='work':
        s=int(sys.argv[3]);assert s in S.seeds
        for a in S.arms:
            fit(out,s,a);assert S.sha(out/f'{s}-{a}'/'custom_tok.json')==S.sha(prior/f'{s}-{a}'/'custom_tok.json')
        pair(out,s);old=np.array(S.load(prior/f'pair{s}.json'));new=np.array(S.load(out/f'pair{s}.json'));assert np.array_equal(old[:,:3],new[:,:3]);(out/f'matched{s}').touch(exist_ok=False)
    elif cmd=='report':
        assert all((out/f'matched{s}').is_file() for s in S.seeds);S.report(out)
    else:raise ValueError(cmd)
