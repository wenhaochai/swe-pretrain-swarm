"""One matched trajectory per seed; control replays and new whole-session readout."""
import hashlib, inspect, os, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
GATE=Path('/workspace/hydra-gateneural46'); GATE_RUN='03227dcd16a94210da1a6ac5ac8e0f560e96d8ce6c95f7e969c99ab2f544bee1'
PINS={46211:'326cdfe5a7f3389e562ba56d47baa7c47d0615f030093b90f9d256c1ca3cb5ad',46212:'1d09462f01ac260ba486edf3dcc53c1f56e6d79003d1f515f8794cfc296ee250'}
assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
source=(GATE/'run.py').read_bytes();assert hashlib.sha256(source).hexdigest()==GATE_RUN
# Supply the existing codec by reference, without refitting it or changing any training input.
getsource=inspect.getsource
captures=[]
def capture(fn):
    src=getsource(fn)
    if fn.__name__=='load_train_panel_eos':
        assert src.count('    decoder = SimpleNamespace')==1;captures.append(True)
        src=src.replace('    decoder = SimpleNamespace','    global fresh_codec\n    fresh_codec = ctok\n    decoder = SimpleNamespace')
    return src
inspect.getsource=capture
exec(source.decode().split("print(seed, 'starting training'")[0]);inspect.getsource=getsource; assert captures==[True]
original=panel; prev=json.loads(pinned(GATE/f'{seed}.json',PINS[seed])); assert counts==prev['denominators'] and s.selection==prev['selection']
sel={};exec(compile((ROOT/'panel.py').read_bytes(),str(ROOT/'panel.py'),'exec'),sel)
from nanotb.appl import decode_offsets
chosen,audit=sel['select'](scores); fresh,den=sel['encode_panel'](chosen,s.fresh_codec,scores,decode_offsets);del chosen
r.pop('mass_sums');r.update(gate_sha=GATE_RUN,history_sha=PINS[seed],selector_sha=sha(ROOT/'panel.py'),arms=['raw','cap80','gate'],selection=audit,denominators=den,original_denominators=counts,controls={});save()
print(seed,'panel fixed',audit['scanned'],{k:sum(v) for k,v in den.items()},flush=True)

@torch.inference_mode()
def fresh_score():
    sums={k:{v:[] for v in ('arg_bits','other_bits')} for k in r['arms']}
    for i,blocks in enumerate(fresh):
        bits={k:{v:[] for v in sums[k]} for k in sums}
        for seq,mask in blocks:
            xi=torch.from_numpy(seq)[None]; target=xi[0,1:];y0=target.numpy(); am=torch.from_numpy(mask[1:]); om=(~am)&(target!=eos)
            L=logits(m,xi[:,:-1]);nll=F.cross_entropy(L.transpose(1,2),target[None],reduction='none')[0].double(); p=L[0].softmax(-1,dtype=torch.float64).numpy()
            A0,B0,act=zip(*hist_rows(seq[:-1],y0,eos)); _,cap=hist_probs((-nll).exp(),torch.tensor(A0,dtype=torch.float64),torch.tensor(B0,dtype=torch.float64),torch.tensor(act));prob=np.empty(len(y0))
            for j,(a,b) in enumerate(sparse_rows(seq[:-1],eos)):
                q,mass=gate_row(p[j],a,b); assert 0<=mass<=.8 and abs(q.sum()-1)<2e-14 and np.all(q>0);prob[j]=q[y0[j]]
            for k,loss in [('raw',nll),('cap80',-cap.log()),('gate',torch.from_numpy(-np.log(prob)))]:
                b=loss/math.log(2)
                for v,mask0 in [('arg_bits',am),('other_bits',om)]:bits[k][v].append(float(b[mask0].sum()))
        for k in sums:
            for v in sums[k]:sums[k][v].append(math.fsum(bits[k][v]))
        print(seed,'fresh repos scored',i+1,flush=True)
    return sums

loop=causal[causal.rindex('\nfor step,batch'):causal.index('    m.eval();cell=')]
exec(loop+'''    m.eval();age=str(step);assert panel is original
    ctrl,_=score(); assert ctrl==prev['runs'][age]
    r['controls'][age]={k:ctrl[k] for k in r['arms']};save();print(seed,age,'exact historical replay',flush=True)
    if step==256:r['runs'][age]=fresh_score()
''');assert not s._DEV_EVENTS;r['seconds']=time.monotonic()-t0;save();print(seed,'complete',flush=True)
