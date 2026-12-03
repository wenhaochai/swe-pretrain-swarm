"""Train only the two matched historical trajectories; new readout only at 256."""
import hashlib, inspect, os, sys, textwrap
from pathlib import Path
from types import SimpleNamespace
FRESH=Path('/workspace/hydra-gatefresh-resume46'); ROOT=Path(__file__).resolve().parent
FS='900909453588fcc135f433f2244cc0249ba7d51df432755871a03cd0864f646f'; PS='982b88e0c540d1006c7721874e69406c8ceecfcb3442be950c01ab52a4d51c54'
FH={46211:'c6b409a13583316df572c043a8247c49acd4d7591a48409d5a74495befd4063b',46212:'d43713f2f89187c15e25137040ba928be4fc773e3fee57c12e9c762463a7feef'}
def readpin(p,h):
    b=p.read_bytes();assert hashlib.sha256(b).hexdigest()==h;return b.decode()
fr=readpin(FRESH/'run.py',FS);exec(fr[:fr.index('sel={};')]); whole=json.loads(pinned(FRESH/f'{seed}.json',FH[seed]));sel={};exec(readpin(FRESH/'panel.py',PS),sel)
chosen,audit=sel['select'](scores);assert audit==whole['selection']
from nanotb.appl import decode_offsets
# Execute the validation branch of the actual pinned loader, not a prefix-only approximation.
loader0=f.read_text();code=loader0[loader0.index('        ids = ctok.encode(text)',loader0.index('def load_train_panel_eos')):loader0.index('            weights = np.where',loader0.index('def load_train_panel_eos'))]; env=dict(np=np,ctok=s.fresh_codec,decoder=SimpleNamespace(detokenize=s.fresh_codec.decode),eos_id=eos,decode_offsets=decode_offsets,model_output_mask=scores.model_output_mask,span_bytes=scores.span_bytes)
exec('def pack(text, spans):\n    held_out=True; repo=0; panel_name="fresh"; val_packs={}\n'+textwrap.indent(textwrap.dedent(code),'    ')+'    return val_packs.get(0)\n',env)
cnf=(D/'hydra-conflictconfirm46/run.py').read_text();line=next(x.strip() for x in cnf.splitlines() if x.strip().startswith('lo=max(0,spans[0][0]-256);hi='));exec('def crop(txt,spans):\n    docs=[];repo=0\n    '+line[:line.index(';used.update')]+'\n    return docs[0][1:]\n',env)
exec(compile((ROOT/'audit.py').read_bytes(),str(ROOT/'audit.py'),'exec'),env)
fresh=[]; rec=[]; kept=[]
for i,(t,(a,c,g)) in enumerate(chosen):
    assert scores.span_bytes(t,g)==whole['denominators']['arg_bytes'][i]
    text,ss=env['crop'](t,g);pack=env['pack'](text,ss);entry=env['audit_pack'](t,(a,c,g),text,ss,pack);rec.append(entry)
    if pack is not None:fresh.append([(pack[0],pack[1])]);kept.append(i)
del chosen
keys=('arg_bytes','arg_targets','other_targets');den={k:[rec[i][k] for i in kept] for k in keys}
r.pop('mass_sums');r.update(arms=['raw','cap80','gate'],fresh_whole_sha=FH[seed],selector_sha=PS,audit_source_sha=sha(ROOT/'audit.py'),historical_fresh_runner_sha=FS,history_sha=PINS[seed],gate_sha=GATE_RUN,selection=audit,kept=kept,crops=rec,denominators=den,original_denominators=counts,controls={});save();print('selected',len(kept),{k:sum(v) for k,v in den.items()},flush=True)
exec(fr[fr.index('@torch.inference_mode()\ndef fresh_score'):fr.index('loop=causal')]);loop=causal[causal.rindex('\nfor step,batch'):causal.index('    m.eval();cell=')]
exec(loop+'''    m.eval();age=str(step);assert panel is original
    ctrl,_=score();assert ctrl==prev['runs'][age];r['controls'][age]={k:ctrl[k] for k in r['arms']};assert r['controls'][age]==whole['controls'][age];save();print(seed,age,'exact controls',flush=True)
    if step==256:r['runs'][age]=fresh_score()
''');assert not s._DEV_EVENTS;r['seconds']=time.monotonic()-t0;save();print(seed,'complete',flush=True)
