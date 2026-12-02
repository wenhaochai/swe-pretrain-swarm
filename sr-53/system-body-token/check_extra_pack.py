"""Bounded extra-text integration, not a corpus prevalence or BPB estimate."""
import collections,itertools,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent));import train as m
from extra_pack import BOS,EOS,pack,records

seed=5366;tokens,off=m.load_source_tokens('/data/train');order=np.random.default_rng(seed).permutation(len(off));dec=m.SourceDecoder('/data/tokenizer/tokenizer.json');tok=m.fit_copy_tokenizer(tokens,off[order[48:1072]],dec,32768,512,seed,slice_toks=4096,max_mb=12);tag=m.ToolArgsTokenTagger(tok);assert 0<tok.vocab_size<=65535 and tok.system_bodies

def check(text):
    framed=('' if text.startswith(BOS) else BOS)+text+('' if text.endswith(EOS) else EOS)
    ref=np.asarray(tok.encode(framed),dtype=np.int64);assert tok.decode(ref)==framed
    ids,cats,hashes=pack(text,tok,tag,m._compute_doc_hashes_arr)
    assert np.array_equal(ids,ref) and ids[0]==tok.bos_id and ids[-1]==tok.eos_id
    assert np.array_equal(cats,tag.tag_session_slice(ref[:-1],0,len(ref))) and hashes==m._compute_doc_hashes_arr(ref.astype(np.uint16),tag)
    return len(ref)

for subset in ('a','b1','c1','d1'):
    stats=collections.Counter()
    for rec in itertools.islice(records(Path('/data/train/extra')/subset/'sessions.jsonl.gz'),16):
        s=rec['text'];stats['docs']+=1;stats['tokens']+=check(s);stats['had_bos']+=s.startswith(BOS);stats['had_eos']+=s.endswith(EOS);stats['macro_hits']+=bool(tok._split_system(s)[0])
    assert stats['docs']==16;print(subset,json.dumps(stats),flush=True)
# Exercise every framing combination on both macro-hit and fallback paths.
macro=m.M.SYSTEM_HEADER+next(iter(tok.system_bodies))+'<|eot_id|>tail'
for body in ('', 'aλ🚀'+BOS+'z',macro,BOS+macro+EOS):
    for start,end in itertools.product(('',BOS),('',EOS)):check(start+body+end)
print('16 constructed framing cases passed',flush=True)
