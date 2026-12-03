"""One local coordinate-roll trajectory; historical controls are read-only."""
import hashlib
import inspect
import os
import sys
from pathlib import Path

if not sys.flags.isolated or not sys.flags.dont_write_bytecode or sys.flags.optimize:
    raise SystemExit('run with python3 -IB, without -O')
assert len(sys.argv) == 3
HOME = Path(__file__).resolve().parent
seed = int(sys.argv[2]); cpu = {46211:25,46212:29}[seed]
assert os.sched_getaffinity(0) == {cpu}
output = Path(sys.argv[1]).resolve(); assert output.name == f'{seed}.json' and not output.exists() and not output.with_suffix('.tmp').exists()
assert output.parent == HOME or (HOME.parent not in output.parents and output.parent != HOME.parent)
hfile = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
REF = HOME.parent / 'hydra-repotransfer46'
matched = HOME.parent / 'hydra-headshift46/run.py'
assert hfile(matched) == '6883a8facd4cc0bd54d84de8a07277bf8eea59428e6a6ad00f866296bba145ca'
framework = matched.read_text(); modeldir=HOME.parent/'inkling2-quiet-msggate-eq3349'
for path,pin in [(modeldir/'model.py','7c58f21a601d42432603eaae2c590bacaf354c547d2ceee9cd3bc5280acc8d2c'),(modeldir/'optim_zero1.py','91860bef64dccf1a590e7b764fcaf600aed6507ddf286b177f651c1bae35eddf'),(modeldir/'inkling_sconv.py','85aae8ad15d032961ed3e50b52974ebe1cbe623331fd202e332c217d6d8d6c13'),(modeldir/'inkling_attn_fused.py','a2b4dfac45228ee62056b6f47f08f31e273bce0ac56dc58c1b60b86233abefa8'),(modeldir/'inkling_attnres.py','f91090c6adf28850ab3396275995d1fe7bb36477d205428e8647c40f41275f37'),(Path('/task/nanotb/score.py'),'818a91e8cc39be1da9935b0c72911442623cc14e46e7c56ead5b69ca885c0409'),(Path('/task/nanotb/appl.py'),'bdc41c3ef1f3c24884cea07de78ab176fcc408fbcbaf03c3aef26c05eb9c84b3')]: assert hfile(path)==pin,path
with Path('/data/train/sessions.jsonl.gz').open('rb') as fdata:
    corpus=hashlib.sha256()
    for chunk in iter(lambda:fdata.read(4<<20),b''): corpus.update(chunk)
corpus=corpus.hexdigest(); assert corpus=='64ef9c3b307219403a7b54921744d703206693993f5c915fb191b13221f47a39'
# Executes pinned reference imports, training tensors, checks, sorted panels, archive, and denominators.
exec(compile(framework[framework.index('source = REF'):framework.index('r = dict(seed=')],str(matched),'exec'))
counts={p:[[z[2],int(z[1][1:].sum()),int(((~z[1][1:])&(z[0][1:]!=eos)).sum())] for z in docs] for p,docs in panels.items()}
for panel,keys in [('original',['per_repo_bytes','per_repo_targets']),('transfer',['transfer_bytes','transfer_targets','transfer_other'])]:
    for i,key in enumerate(keys): assert [row[i] for row in counts[panel]]==ref[key]
assert torch.get_num_threads()==torch.get_num_interop_threads()==1 and not torch.cuda.is_available()
sched=np.random.default_rng(seed).integers(0,len(x),size=(256,B))
r=dict(seed=seed,cpu=cpu,runner=hfile(Path(__file__)),framework=hfile(matched),archive=hfile(archive),corpus_sha256=corpus,transfer_repo_digest=ref['transfer_repo_digest'],counts=counts,schedule_sha256=hashlib.sha256(sched.astype('<i8').tobytes()).hexdigest(),runs={},causal_ages=[])
m=build(False,seed); m.use_hydramem=True; m.eval()
with torch.no_grad():
    head,emb=m.lm_head.weight,m.embed.weight
    assert head.requires_grad and head.shape==emb.shape==(2048,32) and head.untyped_storage().data_ptr()!=emb.untyped_storage().data_ptr()
    aligned=head.clone(); assert torch.equal(aligned,(emb*32)/math.sqrt(32))
    snap={k:(v.clone(),v.requires_grad,id(v)) for k,v in m.named_parameters()}
    seq=x[:1]; cu,_=s.MB.doc_boundaries(seq,eos_id=eos); hidden=m.hidden(seq.flatten(),cu); base_logits=logits(m,seq)
    head.copy_(head.roll(+1,dims=1))  # only intervention, before constructing the optimizer
    for k,v in m.named_parameters():
        old,flag,ident=snap[k]; assert v.requires_grad==flag and id(v)==ident
        if k!='lm_head.weight': assert torch.equal(v,old),k
    del snap
    assert torch.equal(head[:,0],aligned[:,-1]) and torch.equal(head[:,1:],aligned[:,:-1]) and (head!=aligned).any(1).all()
    assert torch.equal(head.sort(1).values,aligned.sort(1).values) and not torch.equal(head,aligned.roll(1,0))
    norms=lambda a: a.double().norm(dim=1)
    torch.testing.assert_close(norms(head),norms(aligned),rtol=1e-14,atol=0)
    actual=logits(m,seq); oracle=F.linear(hidden.roll(-1,-1),aligned).reshape_as(actual)
    torch.testing.assert_close(actual,oracle,atol=4e-6,rtol=1e-6)
    assert not torch.allclose(actual,base_logits) and not torch.allclose(actual,base_logits.roll(1,-1))
    r['oracle']={'max_logit_error':float((actual-oracle).abs().max()),'max_row_norm_error':float((norms(head)-norms(aligned)).abs().max())}
opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01,foreach=False); proj=m.memory.ngram_proj.weight
group=opt.param_groups[0]; group['params']=[v for v in group['params'] if v is not proj]; opt.add_param_group(dict(params=[proj],lr=.002*.5/math.sqrt(160))); assert not opt.state
exec(compile(framework[framework.index('inherit(text[text.index(\'@torch.inference_mode()'):framework.index('for step in range(257)')],str(matched),'exec'))
for step in range(257):
    if step:
        batch=sched[step-1]; m.train(); loss=F.cross_entropy(logits(m,x[batch]).transpose(1,2),y[batch],reduction='none'); weights=weight[batch]; opt.zero_grad(); ((weights*loss).sum()/weights.sum()).backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    if step not in (0,32,96,256): continue
    causal(m); r['causal_ages'].append(step)
    r['runs'][str(step)]={p:evaluate(docs) for p,docs in panels.items()}
    assert not s._DEV_EVENTS; r.update(seconds=time.monotonic()-t0,dev_events=0); save(); print(seed,step,'complete',flush=True)
