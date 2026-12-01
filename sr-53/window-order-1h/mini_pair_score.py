"""Paired miniature training-order diagnostic. Input paths are not run artifacts for submission."""
import gzip, itertools, json, sys
import numpy as np
sys.path.append('/task')
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, load_model
from nanotb.bpb import token_bits

base, adjacent, alternate, sessions, start, stop, mode = sys.argv[1:]
# Both arms have exactly the same scoring code; only train.py crop order differs.
models = [load_model(base, ckpt, 'cpu') for ckpt in (adjacent,alternate)]
rows=[]; prefix=set(); choose=np.random.default_rng(53)
with gzip.open(sessions, 'rt') as f:
    for line in itertools.islice(f,int(start),int(stop)):
        text=json.loads(line)['text']; args=tool_args_spans(text,tool_call_spans(text,assistant_spans(text)))
        if mode=='random': args=[args[j] for j in choose.permutation(len(args))]
        for a,b in args:
            if not 1 <= b-a <= 700: continue
            lo=max(0,a-400); excerpt=text[lo:b]; n=len(text[a:b].encode('utf8')); values=[]
            for m in models:
                ids=m.tokenize(excerpt); mask=model_output_mask(excerpt,np.asarray(m.token_offsets(excerpt)),[(a-lo,b-lo)]); bits=token_bits(m,ids,'cpu')[mask]; assert len(bits) and np.isfinite(bits).all();values.append(bits.sum())
            rows.append([n,*values]);prefix.add(text[a:b][:16]);break
r=np.asarray(rows); den,adj,alt=r.sum(axis=0);rng=np.random.default_rng(0);sample=r[rng.integers(len(r),size=(4000,len(r)))].sum(axis=1); delta=(sample[:,2]-sample[:,1])/sample[:,0];print('prefix_count',len(prefix),'sessions',len(r),'bytes',int(den),'adjacent_bpb',adj/den,'interleaved_bpb',alt/den,'delta',(alt-adj)/den,'session_wins',int((r[:,2]<r[:,1]).sum()),'paired_session_bootstrap_95pct',np.quantile(delta,[.025,.975]).tolist())
