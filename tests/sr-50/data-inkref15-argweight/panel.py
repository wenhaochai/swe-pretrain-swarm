"""CPU train-only audit. Run python -IB panel.py /new/scratch [baseline|compare]."""
import collections, hashlib, json, os, sys
from pathlib import Path
import numpy as np
import torch

scratch, mode = Path(sys.argv[1]), sys.argv[2]
root = Path(__file__).resolve().parents[3]
base = root/'sr-50/data-inkref15-control'
sys.path.insert(0,str(base if mode=='baseline' else root/'sr-50/data-inkref15-argweight'))
import train as tr

torch.set_num_threads(1)
src, off = tr.load_source_tokens('/data/train')
dec = tr.SourceDecoder('/data/tokenizer/tokenizer.json')
cache = scratch/'tok.json'
if not cache.exists():
    assert mode=='baseline'
    paths = tr.ES.auto_discover_subsets('/data/train')['paths']
    tok = tr.fit_copy_tokenizer(src,off,dec,32768,2800,0,extra_gz_paths=list(paths.values()),max_mb=48.)
    tok.save(str(cache))
tok = tr.M.CopyTikTok.load(str(cache)); tag = tr.ToolArgsTokenTagger(tok)
assert tag.enabled
rng = np.random.default_rng(38150)
indices = rng.choice(len(off),96,replace=False).reshape(2,48)

def primary(p):
    for doc in p:
        text,bos,eos = dec.decode_body(src,*off[doc]); assert bos and eos
        yield int(doc),text

def extra(info):
    stream=tr.ES.ExtraWindowStream('/data/train',tok,tag,rank=0,world=1,discovered_info=info)
    for sub in sorted(info['paths']):
        # Use production acceptance and terminal stub stripping; unique pass prefix, no mixture-share inference.
        docs=stream._iter_subset_docs(sub)
        for i in range(12): yield f'{sub}:{i}',next(docs)

short_lut=torch.from_numpy(tok.pb_lens<=2)
max_rel=0.

def adjusted(ti,ci,valid,before):
    global max_rel
    w=torch.from_numpy(before.astype(np.float32))
    out=tr.redistribute_arg_weight(w,torch.from_numpy(ti),torch.from_numpy(ci),torch.from_numpy(valid),short_lut).numpy()
    other=~valid | ((ci!=6)&(ci!=7))
    assert np.array_equal(out[other],w.numpy()[other]) and np.all(out[~other]>0)
    for mask in [valid,valid&(ci==6),valid&(ci==7)]:
        old=w.numpy()[mask].sum(dtype=np.float64)
        rel=abs(out[mask].sum(dtype=np.float64)-old)/max(1.,old)
        max_rel=max(rel,max_rel); assert rel<=2e-6
    return out.astype(np.float64)

def audit(docs):
    groups = collections.defaultdict(lambda: np.zeros(6))
    calls = collections.Counter()
    manifest=[]
    for doc,text in docs:
        manifest.append(doc)
        ids = np.r_[np.array([tok.bos_id]),tok.encode_to_numpy(text)]
        cat = tag.tag_session_slice(ids,0,len(ids)); lens = tok.pb_lens[ids]
        raw = b''.join(tok.pb[i] for i in ids); ends = np.cumsum(lens)
        # Independently locate argument spans; only count native supervised assistant targets.
        group = np.zeros(len(ids),np.int8); overlap = np.zeros(len(ids),np.int32)
        for m in tr.ARGS_B.finditer(raw):
            a,b=m.span(1); start,stop=np.searchsorted(ends,[a,b],side='right'); n=stop-start
            if n<1 or not np.all((cat[start:stop]==6)|(cat[start:stop]==7)): continue
            group[start:stop]=1 if n==1 else (2 if n<=8 else 3)
            # Assign the literal payload bytes (not JSON reserialization or token-piece lengths).
            widths=np.minimum(ends[start:stop],b)-np.maximum(ends[start:stop]-lens[start:stop],a)
            widths[-1]+=b-ends[stop-1]; assert widths.sum()==b-a
            overlap[start:stop]=widths; calls[str(group[start])]+=1
        assert np.array_equal(group>0,(cat==6)|(cat==7)),doc
        for start in range(0,len(ids),16384):
            sl=slice(start,min(start+16384,len(ids))); ti,ci,valid=tr.build_dense_targets(ids[sl][None],cat[sl][None],np.ones((1,len(ids[sl])),bool),tok.eos_id)
            g=np.roll(group[sl],-1); rawb=np.roll(overlap[sl],-1); plen=tok.pb_lens[ti]
            before=np.array([.11,.04,.28,.20,.28,.36,1.24,.96,.42])[ci]*valid
            after=before if mode=='baseline' else adjusted(ti,ci,valid,before)
            for c,label in [(6,'synth'),(7,'copy')]:
                for k,name in [(1,'singleton'),(2,'2-8'),(3,'9+')]:
                    sel=valid & (ci==c) & (g==k)
                    groups[f'{name}/{label}']+= [sel.sum(),rawb[sel].sum(),plen[sel].sum(),(plen[sel]==1).sum(),before[sel].sum(),after[sel].sum()]
                for thin,name in [(True,'width<=2'),(False,'width>2')]:
                    sel=valid & (ci==c) & ((plen<=2)==thin)
                    groups[f'{name}/{label}']+= [sel.sum(),rawb[sel].sum(),plen[sel].sum(),(plen[sel]==1).sum(),before[sel].sum(),after[sel].sum()]
    return dict(indices=manifest,calls=calls,groups={k:v.round(6).tolist() for k,v in groups.items()})

if __name__=='__main__':
    result=dict(cols=['targets','attributed_raw_bytes','piece_bytes','one_byte_pieces','control_mass','mass'],vocab=tok.vocab_size,tokenizer_sha=hashlib.sha256(cache.read_bytes()).hexdigest(),panels=[audit(primary(p)) for p in indices]+[audit(extra(tr.ES.auto_discover_subsets('/data/train')))]); 
    if mode=='compare':
        base_report=json.loads((Path(__file__).parent/'baseline.json').read_text())
        assert result['tokenizer_sha']==base_report['tokenizer_sha']
        for a,b in zip(result['panels'],base_report['panels'],strict=True):
            assert a['indices']==b['indices'] and a['calls']==b['calls']
            for k,v in a['groups'].items(): assert v[:-1]==b['groups'][k][:-1]
            for role in ('synth','copy'):
                lo,hi=(np.array(a['groups'][f'{w}/{role}']) for w in ('width<=2','width>2'))
                share=lo/(lo+hi); assert share[1]<share[5]<share[4]
        result['max_batch_mass_relative_error']=max_rel
    print(json.dumps(result,indent=2))
