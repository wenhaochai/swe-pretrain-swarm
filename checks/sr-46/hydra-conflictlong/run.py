"""Prospective full-session replication of conflict gate, after freezing tokenization and the gate."""
from pathlib import Path
import hashlib,json,gzip,itertools,sys
root=Path(__file__).resolve().parent; parent=Path('/workspace/hydra-copyspan46/run.py'); agree=Path('/workspace/hydra-copyagree46/run.py');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(parent)=='7be39de184b930378ab65f9ee37b28b54424dd28a8932ab67fd916a2721294b2' and sha(agree)=='5041186e29c2518345cdc8f4da352633811d7ed9e6123ea046a8ed39ee2e874c'
env={'__file__':__file__};exec(parent.read_text().split('summary=dict(')[0],env);ref={'__name__':'old','__file__':str(agree)};exec(compile(agree.read_bytes(),str(agree),'exec'),ref)
np,tok,score,bpb,types,decode,eos=(env[k] for k in ('np','tok','score','bpb','types','decode_offsets','eos')); old=set(i for i,_ in env['fit']+env['ev']); assert len(old)==76
# Exclude normalized aliases and exact texts of every historical tokenizer / long-panel row.
keys=set();texts=set();docs=[];replay=0
with gzip.open('/data/train/sessions.jsonl.gz','rt') as stream:
    for i,line in enumerate(itertools.islice(stream,1800)):
        if i<768 and i not in old:continue
        item=json.loads(line); names={str(item.get(k) or '').strip().casefold() for k in ('repo','repo_key')}-{''}; text=item['text'];raw=text.encode();digest=hashlib.sha256(raw).digest()
        if i in old:
            assert names; keys.update(names);texts.add(digest);replay+=1;continue
        if not names or keys.intersection(names) or digest in texts or not 1<=len(raw)<=393216:continue
        a=score.assistant_spans(text); c=score.tool_call_spans(text,a);g=score.tool_args_spans(text,c); ab=score.span_bytes(text,g)
        if not ab:continue
        keys.update(names);texts.add(digest);docs.append((text,a,c,g,ab))
        if len(docs)==24:break
assert replay==76 and len(docs)==24
out=[]
for text,a,c,g,ab in docs:
    ids=np.asarray(tok.encode(text));assert tok.decode(ids.tolist())==text;off=decode(types.SimpleNamespace(detokenize=tok.decode),ids.tolist(),text);assert off is not None
    mask=np.logical_and.reduce([score.model_output_mask(text,off,v) for v in (a,c,g)]);assert not mask[0] and not mask[ids==eos].any();windows=bpb.plan(len(ids),32768,None,ids[0]); touched=np.zeros(len(ids),bool); cell={s:np.zeros((4,2),np.int64) for s in ('arg','other')}
    for lo,hi,st,prep in windows:
        assert not prep;st=max(st,lo+1);row=ids[lo:hi-1];choices=np.asarray(list(ref['choices'](row,eos))); cand,order,group=choices.T;check1,check2=env['lookup'](row,eos);assert np.array_equal(check1,cand) and np.array_equal(check2,order);assert not touched[st:hi].any();touched[st:hi]=1
        cut=st-lo-1;group=group[cut:];hit=cand[cut:]==ids[st:hi]; assert not (hit & (group==0)).any()
        for name,which in [('arg',mask[st:hi]),('other',~mask[st:hi] & (ids[st:hi]!=eos))]:
            for j in range(4):
                sel=which & (group==j);cell[name][j]+=[sel.sum(),(sel & hit).sum()]
    assert touched[1:].all() and not touched[0] and cell['arg'][:,0].sum()==mask.sum();out.append(dict(bytes=ab,windows=len(windows),**{s:x.tolist() for s,x in cell.items()}))
env['write']('results.json',dict(source_sha=sha(Path(__file__)),source_rows_scanned=i+1,excluded=76,docs=out));print('24 fresh sessions, 76 old rows excluded, complete.')
