"""Replay the two head radii and test a fixed 2x readout only after training."""
import hashlib
import json
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
OLD=Path('/workspace/hydra-headradius46')
seed=int(sys.argv[2]); path=Path(sys.argv[1]); assert not path.exists()
source=(OLD/'check.py').read_bytes()
assert hashlib.sha256(source).hexdigest()=='ea7c27cab648780efade0bcfe42119c33214d6b41b9a5bf6625e5a23e78e1769'
refbytes=(OLD/f'{seed}.json').read_bytes()
assert hashlib.sha256(refbytes).hexdigest()=={46211:'be4374cdfb967e4d6dc60d4b7dfab5f8a77e874a615fdc8b3f90fee197a7ba35',46212:'64963b4768b75e4c44f7947deada2720ad13e7a4d4ec7ca49c640df1d1b2664d'}[seed]
ref=json.loads(refbytes); data={}


def readout(m, panels, logits, eos, torch, F, arm):
    for panel,docs in panels.items():
        acc={}
        for seq,mask,_ in docs:
            xi=torch.from_numpy(seq)[None]; target=xi[:,1:]; am=torch.from_numpy(mask[1:]); om=(~am)&(target[0]!=eos)
            z=logits(m,xi[:,:-1]); pred=z.argmax(-1); ranks=(z>z.gather(-1,target[:,:,None])).sum(-1)+1
            for k,sel in [('arg',am),('other',om)]:
                for mult in ([1,2] if arm=='half' else [1]):
                    b=F.cross_entropy((z*mult).transpose(1,2),target,reduction='none')[0].double()/math.log(2)
                    acc.setdefault(f'{k}_bits_x{mult}',[]).append(float(b[sel].sum()))
                acc.setdefault(k+'_correct',[]).append(int((pred==target)[0][sel].sum())); acc.setdefault(k+'_rank',[]).append(int(ranks[0][sel].sum()))
        data.setdefault(arm,{})[panel]=acc
        for k in ('arg','other'): assert acc[k+'_bits_x1']==ref['arms'][arm]['256']['scores'][panel][k+'_bits']


# Source is pinned; add an evaluator only at 256. Output contains anonymous sums, never logits.
code=source.decode().split('\n# END RUNNER')[0]
mark='                with torch.no_grad(): rms=logits'; assert code.count(mark)==1
code=code.replace(mark,'                if step==256:\n                    with torch.inference_mode(): readout(m,panels,logits,eos,torch,F,arm)\n'+mark)
old="    with out.open('x') as f: json.dump(r,f,allow_nan=False,indent=2); f.write('\\n')"; assert code.count(old)==1
code=code.replace(old,"    assert r['dev_events']==0 and r['counts']==baseline['counts']\n    with out.open('x') as f: json.dump(dict(seed=seed,counts=counts,data=data,runner=hfile(Path(__file__)),seconds=r['seconds']),f,allow_nan=False,indent=2); f.write('\\n')")
code=code.replace('{46211:27,46212:28}', '{46211:25,46212:29}')
env={'__file__':__file__, 'readout':readout,'baseline':ref,'data':data};exec(compile(code,str(OLD/'check.py'),'exec'),env);env['run']()
