"""Matched CPU replay; fresh trajectory per seed, no fitted artifacts saved."""
import sys, hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
assert sys.flags.isolated and sys.flags.dont_write_bytecode and not sys.flags.optimize
assert len(sys.argv)==3 and Path(sys.argv[1]).resolve().parent==here
arc=Path('/workspace/hydra-causalcopy46'); oldrun=arc/'run.py'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(oldrun)=='f0eaccf310b5e533c7043c70cf5ae98211383fd01c336d7bc3f575d9c17db5ea' and sha(arc/'lookup.py')=='bd061f536f1665c2c7818b350e315304129aae9eacfd69dc97c3d98c03285eb1'
old=oldrun.read_text(); spec=old[old.index('p=Path('):old.index('r.update(copy_source_sha')]; exec(compile(spec,str(oldrun),'exec'))
for src in (arc/'lookup.py',here/'online.py'):exec(compile(src.read_bytes(),str(src),'exec'))
archive=arc/f'{seed}.json'; assert sha(archive)=={46211:'8293b790858cce4b3b427842ebd5c2b0433205a90fc078deb6635224ba4a6000',46212:'296fedda55cca2e0bdf1feec5d948de92659fcdb87e3d9a29a3640c163c70b1c'}[seed]; archived=json.loads(archive.read_bytes())
r.update(archive_sha=sha(archive),online_sha=sha(here/'online.py'),grid=GRID.tolist(),arms=['raw','fixed','global','per_order'],cpu=sorted(os.sched_getaffinity(0)),original_other=[int(((~mask[1:])&(seq[1:]!=eos)).sum()) for seq,mask,_ in ordered]);save();print(seed,'training',r['cpu'],flush=True)
@torch.inference_mode()
def compare(panel):
    sums={k:{'arg_bits':[],'other_bits':[]} for k in r['arms']}
    for seq,mask,_ in panel:
        xi=torch.from_numpy(seq)[None];target=xi[:,1:]; am=torch.from_numpy(mask[1:]);om=(~am)&(target[0]!=eos); z=logits(m,xi[:,:-1]); nll=F.cross_entropy(z.transpose(1,2),target,reduction='none')[0].double();chosen,order=lookup(seq[:-1],eos);cand=torch.tensor(chosen); active=cand>=0;hit=cand==target[0]
        base=-nll+math.log(.8); combined=torch.where(hit,torch.logaddexp(base,torch.full_like(base,math.log(.2))),base)
        losses={'raw':nll,'fixed':torch.where(active,-combined,nll)}
        for k,wv in zip(('global','per_order'),means(seq[:-1],eos,chosen,order,nll.numpy())):
            wv=torch.from_numpy(wv); lb=-nll+torch.log1p(-wv);losses[k]=-torch.where(hit,torch.logaddexp(lb,wv.log()),lb)
        for k,lossvec in losses.items():
            bits=lossvec/math.log(2)
            for name,sel in [('arg_bits',am),('other_bits',om)]:sums[k][name].append(float(bits[sel].sum()))
    return sums
loop=old[old.rindex('\nfor step,batch'):old.index('    m.eval();cell=')];exec(compile(loop+'''    m.eval();cell={}
    for name,panel in [('original',ordered),('transfer',transfer)]:
        cell[name]=compare(panel); expected=archived['runs'][str(step)][name]
        assert cell[name]['raw']==expected['raw']==prev['runs'][str(step)][name] and cell[name]['fixed']==expected['ordered']
    r['runs'][str(step)]=cell;save();print(seed,step,'exact controls',flush=True)
''',str(__file__),'exec')); assert not s._DEV_EVENTS;r['seconds']=time.monotonic()-t0;save()
