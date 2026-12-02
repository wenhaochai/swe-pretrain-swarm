"""Offline diagnostic; run with python -I. No source module imports or serialized tokenizer output."""
import argparse, ast, collections, gzip, hashlib, itertools, json, random, re, time
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer, Regex, models, pre_tokenizers, trainers
import tiktoken

start = time.monotonic()
p = argparse.ArgumentParser()
p.add_argument('--train', type=Path, required=True)
p.add_argument('--source-tokenizer', type=Path, required=True)
p.add_argument('--job4', type=Path, required=True)
a = p.parse_args()
def literal(file, name):
    for node in ast.parse(file.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)
pat = literal(a.job4/'model.py','ISO_HOMO_COPY_BPE_PAT')
specials = literal(a.job4/'train.py','CANONICAL_SPECIALS')
header = '<|begin_of_text|><|start_header_id|>system<|end_header_id|>'
eot = '<|eot_id|>'
def sysbody(t):
    if t.startswith(header) and (end:=t.find(eot,len(header))) >= 0:
        return t[len(header):end]
    return None
# Read metadata and exact system bodies from bounded prefix; retain lengths not raw trajectories.
rows = []
with gzip.open(a.train/'sessions.jsonl.gz','rt') as f:
    for i,line in enumerate(itertools.islice(f,2048)):
        d = json.loads(line)
        if d.get('repo_key'):
            rows.append((i,d['repo_key'],sysbody(d['text'])))
rng = random.Random(63491); rng.shuffle(rows)
fit,ev=[],[]; repos=[collections.Counter(),collections.Counter()]
for row in rows:
    key = row[1]; side = int.from_bytes(hashlib.blake2s(key.encode(),digest_size=8).digest(),'big')%4 == 0
    dest = ev if side else fit
    if len(dest)<(192 if side else 768) and repos[side][key]<8:
        dest.append(row);repos[side][key]+=1
assert not set(repos[0]) & set(repos[1])
counts=collections.Counter(b for _,_,b in fit if b is not None)
bodyset={b for b,n in counts.most_common(4) if n>=4 and b}
# Standalone refit of job4's 32K regex/BPE recipe on fit rows only. Keep the same slice logic,
# source token boundaries, tool-span oversampling, and special handling. With fewer docs than the
# job4 target, repo-path overflow ordering is approximated by seeded slice order (no repo backfill).
off=np.load(a.train/'offsets.npy',mmap_mode='r'); src=np.memmap(a.train/'tokens.bin',mode='r',dtype=np.uint32)
base=Tokenizer.from_file(str(a.source_tokenizer)); raw=json.loads(a.source_tokenizer.read_text()); spids={z['content']:z['id'] for z in raw['added_tokens']}
bos,eos=spids['<|begin_of_text|>'],spids['<|end_of_text|>']; g=np.random.default_rng(1337); fitorder=g.permutation(len(fit)); texts=[]
for j,k in enumerate(fitorder):
    i=fit[k][0]; lo,hi=map(int,off[i]); L=hi-lo
    if L>4096:
        skip=0
        if j%20:
            eots=np.flatnonzero(src[lo:lo+max(4096,L//4)]==spids[eot]); skip=min(int(eots[0])+1,L-4096) if len(eots) else 0
            skip=int(g.integers(skip,L-4096+1)) if L-4096>skip else skip
        lo+=skip;hi=lo+4096
    lo+=int(src[lo]==bos); hi-=int(src[hi-1]==eos)
    texts.append(base.decode(src[lo:hi].tolist(),skip_special_tokens=False))
sample='\n'.join(texts[:48]); specials+= [v for z in raw['added_tokens'] if (v:=z['content']) not in specials and len(v)>=3 and v in sample][:64-len(specials)]
chunks=[];tc=[];ntc=0
for t in texts:
    s=t
    for st in specials:s=s.replace(st,'\n')
    chunks.extend(s[j:j+4096] for j in range(0,len(s),4096))
    for m in re.finditer(r'<tool_call>.*?</tool_call>',t,re.S):
        if ntc>=48*(2**20)*.1:break
        tc.append(m.group());ntc+=len(m.group())
hf=Tokenizer(models.BPE());hf.pre_tokenizer=pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(pat),behavior='isolated'),pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=False)])
hf.train_from_iterator(itertools.chain(chunks,tc),trainer=trainers.BpeTrainer(vocab_size=32768-len(specials),min_frequency=2,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=False))
good=list(range(33,127))+list(range(161,173))+list(range(174,256));other=[i for i in range(256) if i not in good];u2b={chr(c):b for c,b in zip(good+list(range(256,256+len(other))),good+other)}
ranks={bytes([i]):i for i in range(256)}
for m in json.loads(hf.to_str())['model']['merges']:
    b=bytes(u2b[c] for c in ''.join(m if not isinstance(m,str) else m.split(' ')));ranks.setdefault(b,len(ranks))
enc=tiktoken.Encoding(name='local_recipe_refit',pat_str=pat,mergeable_ranks=ranks,special_tokens={s:len(ranks)+i for i,s in enumerate(specials)})
def ids(t):return enc.encode(t,allowed_special='all')
# Entire raw serialized sessions including their literal BOS, plus exported EOS when present.
selected={i:(r,b) for i,r,b in ev}; hits=0; base_n=save_n=0; srcref=srcsave=0; matchedrepos=set(); eval_counts=collections.Counter(); minmax=[]; byte_total=0; bodybytes=0
with gzip.open(a.train/'sessions.jsonl.gz','rt') as f:
    for i,line in enumerate(itertools.islice(f,max(selected)+1)):
        if i not in selected: continue
        t=json.loads(line)['text'];r,b=selected[i];lo,hi=map(int,off[i]);x=ids(t);total=len(x)+int(src[hi-1]==eos);base_n+=total;srcref+=hi-lo;byte_total+=len(t.encode());saved=0
        if b in bodyset:
            hits+=1;matchedrepos.add(r);eval_counts[b]+=1;bodybytes+=len(b.encode()); bp=ids(b);h=ids(header);assert x[:len(h)+len(bp)+1]==h+bp+ids(eot)
            saved=len(bp)-1;save_n+=saved
            spref=base.encode(header+b+eot,add_special_tokens=False).ids;sh=base.encode(header,add_special_tokens=False).ids;sb=base.encode(b,add_special_tokens=False).ids;assert spref==sh+sb+[spids[eot]] and src[lo:lo+len(spref)].tolist()==spref;srcsave+=len(sb)-1
        minmax.append(saved/total)
print(json.dumps(dict(rows_scanned=2048,valid_rows=len(rows),fit_docs=len(fit),eval_docs=len(ev),fit_repos=len(repos[0]),eval_repos=len(repos[1]),repo_overlap=0,fit_parsed=sum(counts.values()),fit_unique=len(counts),eval_parsed=sum(b is not None for _,_,b in ev),eval_unique=len({b for _,_,b in ev if b is not None}),selected_macros=[dict(chars=len(b),bytes=len(b.encode()),fit_n=counts[b],eval_n=eval_counts[b],job4_refit_body_tokens=len(ids(b)),source_body_tokens=len(base.encode(b,add_special_tokens=False).ids)) for b in sorted(bodyset)],eval_hits=hits,eval_repos_hit=len(matchedrepos),eval_text_bytes=byte_total,eval_matched_bytes=bodybytes,job4_refit_vocab=enc.n_vocab,job4_refit_fit_chars=sum(map(len,texts)),job4_refit_tc_chars=ntc,job4_refit_total=base_n,job4_refit_saved=save_n,job4_refit_post_macro=base_n-save_n,job4_refit_pooled_pct=100*save_n/base_n,per_doc_pct_reduction_p10_p50_p90=list(100*np.percentile(minmax,[10,50,90])),source_total=srcref,source_saved=srcsave,elapsed_seconds=time.monotonic()-start),indent=2))
