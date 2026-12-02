"""Matched CPU smoke and first 12 repo-excluded TRAIN sessions; never packaged."""
import shutil, gzip, importlib.util, json, os, subprocess, sys
from pathlib import Path
import numpy as np
import torch

here=Path(__file__).resolve().parent
control=here.parent/'native-window32-eighth-o';candidate=here;prior,out,stored=map(Path,sys.argv[1:4]);out.mkdir(exist_ok=False);data=out/'input'
sys.path.append('/task');from nanotb import score,bpb
src=control/'recipe/model.py';dst=candidate/'recipe/model.py'
for p in (control/'recipe').glob('*.py'):
    if p.name!='model.py':assert p.read_bytes()==(candidate/'recipe'/p.name).read_bytes()
def load(name,p):
    sys.path.insert(0,str(p.parent));spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);sys.path.pop(0);return m
old,new=load('old_model',src),load('new_model',dst);torch.set_num_threads(1)
c=dict(new.CONFIG,hidden=64,inter=160,heads=4,kv_heads=2,head_dim=16,vocab=1024)
a,b=[m.ParallelQwen3Winner(c) for m in (old,new)]
for net in (a,b):net.init_weights(23)
st=a.state_dict();assert st.keys()==b.state_dict().keys()
for k,v in st.items():assert torch.equal(v,b.state_dict()[k]),k
ids=torch.arange(19);cu=torch.tensor([0,1,8,19],dtype=torch.int32)

src_train=Path('/data/train');tr=data/'train';tr.mkdir(parents=True);(data/'tokenizer.json').symlink_to('/data/tokenizer/tokenizer.json')
with gzip.open(prior/'train/sessions.jsonl.gz','rt') as f:excluded={json.loads(line)['repo_key'] for line in f}
prior_held=set();held=[];fit=set();block=[];used=set()
with gzip.open(src_train/'sessions.jsonl.gz','rb') as f:
    for j,line in enumerate(f):
        row=json.loads(line);key=row.get('repo_key');t=row['text']
        if len(prior_held)<12:
            if key and key not in excluded|prior_held and len(score.tool_args_spans(t,score.tool_call_spans(t,score.assistant_spans(t))))>=4:prior_held.add(key)
            continue
        if j<5000:continue
        if not fit:
            if not key or key in excluded|prior_held:block.clear();continue
            block.append((line,key))
            if len(block)==32:
                start=j-31;fit={k for _,k in block}
                with gzip.open(tr/'sessions.jsonl.gz','wb') as fo:fo.writelines(l for l,_ in block)
            continue
        if not key or key in excluded|prior_held|used|fit:continue
        spans=score.tool_args_spans(t,score.tool_call_spans(t,score.assistant_spans(t)))
        if len(spans)>=4:held.append((t,spans));used.add(key)
        if len(held)==12:break
assert len(prior_held)==len(used)==len(held)==12 and not ((fit|used)&(excluded|prior_held)) and not fit&used
off=np.load(src_train/'offsets.npy',allow_pickle=False)[start:start+32];baseoff=int(off[0,0]);np.save(tr/'offsets.npy',off-baseoff);np.memmap(src_train/'tokens.bin',np.uint32,'r')[baseoff:off[-1,1]].tofile(tr/'tokens.bin');print('fresh fit start',start,flush=True)
reference=json.loads((here.parent/'native-ffn-two-lag/results.json').read_text());results={'control':reference['control']}
for label,base,mod in [('cap',candidate,new)]:
    op=out/label
    recipe=out/(label+'-code');shutil.copytree(base/'recipe',recipe,ignore=shutil.ignore_patterns('__pycache__'))
    trainer=recipe/'train.py';source=trainer.read_text();anchor='            batch_cur = first_batch if step == 1 else loader.next(device)';assert source.count(anchor)==1
    trainer.write_text(source.replace(anchor,anchor+'\n            with open(os.path.join(args.out,"hashes"),"a") as f: print(__import__("hashlib").sha256(b"".join(t.detach().contiguous().numpy().tobytes() for t in batch_cur if torch.is_tensor(t))).hexdigest(),file=f)'))
    subprocess.run([sys.executable,'-IB',str(here.parent/'native-ffn-two-lag/trainer_check.py'),str(data),str(op),str(recipe)],check=True)
    m=mod.load(str(op),'cpu');bits=[];sizes=[];early_bits=[];early_bytes=[]
    with torch.inference_mode():
        for text,spans in held:
            ids=m.tokenize(text);off=np.asarray(m.token_offsets(text));mask=score.model_output_mask(text,off,spans);early=score.model_output_mask(text,off,spans[:4]);total=first=0.;count=0
            for lo,hi,score_start,_ in bpb.plan(len(ids),1024,None,ids[0]):
                s=max(score_start,lo+1);ix=np.flatnonzero(mask[s:hi])+s
                if len(ix):
                    x=torch.tensor(ids[lo:hi]);ce=torch.nn.functional.cross_entropy(m.logits(x[None])[0,ix-lo-1],x[ix-lo],reduction='none').double();total+=ce.sum().item();first+=ce[early[ix]].sum().item();count+=len(ix)
            assert count==mask.sum();bits.append(total/np.log(2));sizes.append(score.span_bytes(text,spans));early_bits.append(first/np.log(2));early_bytes.append(score.span_bytes(text,spans[:4]))
    results[label]=dict(all=sum(bits)/sum(sizes),early=sum(early_bits)/sum(early_bytes),later=(sum(bits)-sum(early_bits))/(sum(sizes)-sum(early_bytes)),session_bits=bits,session_bytes=sizes)
assert (stored/'custom_tok.json').read_bytes()==(out/'cap/custom_tok.json').read_bytes()
x,y=results.values();assert x['session_bytes']==y['session_bytes'];db=np.subtract(y['session_bits'],x['session_bits']);nb=np.array(x['session_bytes']);ix=np.random.default_rng(333).integers(12,size=(10000,12));results['contrast']=dict(delta=db.sum()/nb.sum(),wins=int((db<0).sum()),bytes=int(nb.sum()),interval=np.quantile(db[ix].sum(1)/nb[ix].sum(1),[.025,.975]).tolist());print(results['contrast'],flush=True)
hashes=[(k/'hashes').read_bytes() for k in (stored,out/'cap')];assert hashes[0]==hashes[1] and len(hashes[0].splitlines())==96
results['fixture']=dict(start=start,seed=23,fit_repositories=len(fit),prior_repositories_excluded=len(excluded|prior_held),held_repositories=len(used),matched_batches=96)
assert results['control']==json.loads((here.parent/'native-radius-confirm/results.json').read_text())['eighth']
# Measure cap occupancy without changing trained outputs or fitting to evaluation text.
counts=[];orig=mod.cap_value_rms
def observed(v):
    high=v.float().square().mean(-1)>1;counts.append((int(high.sum()),high.numel()));return orig(v)
mod.cap_value_rms=observed
with gzip.open(data/'train/sessions.jsonl.gz','rt') as f:prefix=m.tokenize(json.loads(next(f))['text'])[:1024]
with torch.inference_mode():m.logits(torch.tensor(prefix)[None])
mod.cap_value_rms=orig
assert len(counts)==24 and sum(n for n,_ in counts)>0
results['bound_fraction_fit_prefix']=sum(n for n,_ in counts)/sum(d for _,d in counts)
with (here/'results.json').open('x') as f:json.dump(results,f,indent=2);f.write('\n')
