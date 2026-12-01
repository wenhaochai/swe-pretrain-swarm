"""Train-only diagnostic. Args: pinned direct-controls pilot, fast-surface sources, train jsonl.gz."""
import hashlib
import sys
from pathlib import Path

pilot = Path(sys.argv.pop(1))
source = pilot.read_bytes()
assert hashlib.sha256(source).hexdigest() == '0955e527818383256bffd6e5abfbc2b86eb4f149e2fcb8bb38511f1a723c091c'
# Rebuild exactly the prior tokenizer, trunk and pointer, stopping before calibration.
cut = b'grid=np.arange(-2,2.01,.25)'
assert source.count(cut) == 1
exec(compile(source.split(cut)[0], str(pilot), 'exec'))

@torch.inference_mode()
def context_probe(text):
    ids = encode(text)
    cat = tag.tag_session_slice(ids,0,len(ids))
    q = np.flatnonzero(np.isin(cat,[6,7]))-1
    assert (q>=0).all()
    # Pick three 256-token blocks; use identical sampled queries at all lengths.
    out = []
    for block in choose(np.unique(q//256),3):
        pos = choose(q[q//256==block],16)
        end = min((int(block)+1)*256,len(ids)-1)
        maxlen = (256,4096,32768)
        chunks=[]
        for lim in maxlen:
            start = max(0,(int(block)+1)*256-lim)
            x = torch.from_numpy(ids[start:end]); p = torch.from_numpy(pos-start)
            assert start%64==0 and int(p.min())>=0 and int(p.max())<len(x)
            _,rec = run(x,p,torch.from_numpy(ids[pos+1]),0.,0.,False)
            active=P.call_positions(x,tok.token_to_id('<tool_call>'),tok.token_to_id('</tool_call>'),tok.token_to_id('<|eot_id|>')).numpy()
            chunks.append((len(x),rec['gap'].numpy(),np.isin(p.numpy(),active)))
        common=np.logical_and.reduce([row[2] for row in chunks])
        for limit,(length,gap,active) in zip(maxlen,chunks):
            g=gap[common]; radius=(4*length+4)*np.finfo(np.float32).eps
            out.append([limit,len(pos),int(common.sum()),length,len(g)*length,int((g>=.10).sum()),int((abs(g-.10)<=radius).sum()),int((abs(g-.10)<=(4*32768+4)*np.finfo(np.float32).eps).sum())])
    return out

# First sixteen nonoverlapping sessions starting at ordinal 193, by metadata only.
fit_repos=rr['trunk'] | rr['pointer']; fit_text=textsets['trunk'] | textsets['pointer']; fit_ids=seen['trunk'] | seen['pointer']
rows=[]; skipped=0
with gzip.open(data,'rb') as f:
    for ordinal,line in enumerate(itertools.islice(f,192,256),193):
        rec=json.loads(line); text=rec['text']; digest=sha(text.encode())
        if rec['repo_key'] in fit_repos or rec['id'] in fit_ids or digest in fit_text:
            skipped+=1; continue
        fit_ids.add(rec['id']); fit_text.add(digest); rows.append(context_probe(text))
        if len(rows)==16: break
assert len(rows)==16
print('SPLIT last_ordinal/skipped/sessions',ordinal,skipped,len(rows))
for lim in (256,4096,32768):
    a=np.array([v for session in rows for v in session if v[0]==lim]); n=a[:,2].sum(); assert n
    print('LIMIT',lim,'sampled/common',a[:,1:3].sum(0).tolist(),'mean_source_len',round(a[:,4].sum()/n,2),'full_length_queries',int(a[a[:,3]==lim,2].sum()),'high/near_actual/near_32k',a[:,5:].sum(0).tolist(),flush=True)
print('DONE',seed,'seconds',time.monotonic()-start,flush=True)
