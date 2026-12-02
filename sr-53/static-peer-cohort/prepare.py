"""Fit the production-size vocabulary and make a real bounded train-only handoff outside the repo."""
import json
import sys
from pathlib import Path
import numpy as np

recipe, data, dest = map(Path,sys.argv[1:]); dest.mkdir(exist_ok=False); maps=dest/'maps'; maps.mkdir()
sys.path.insert(0,str(recipe)); import train
src=train.M.resolve_tokenizer_path(str(data/'tokenizer.json'),str(data)); dec=train.SourceDecoder(src)
toks,offs=train.load_source_tokens(str(data/'train')); seed=5397
exclude=set(map(int,np.random.default_rng((seed,9911)).choice(len(offs),size=min(128,len(offs)//8),replace=False)))
ctok=train.fit_copy_tokenizer(toks,offs,dec,target_vocab=32768,fit_docs=1400,seed=seed,exclude_src_set=exclude,slice_toks=4096,max_mb=32)
assert ctok.vocab_size==32768; ctok.save(str(dest/'custom_tok.json')); tag=train.ToolArgsTokenTagger(ctok)
docs=np.linspace(0,len(offs)-1,64,dtype=np.int64); train._FUSED_SETUP_CTX=(toks,offs,dec,ctok,tag,docs,str(maps))
_,lens,ph,sh,_=train._fused_worker_pass1((0,0,len(docs))); train._FUSED_SETUP_CTX=None
(maps/'tok_0.u16').rename(maps/'merged.u16'); (maps/'cat_0.u8').rename(maps/'merged_cats.u8'); ends=np.cumsum(lens)
for name,a in [('offs',np.stack([ends-lens,ends],axis=1)),('doc_indices',docs),('prompt_hashes',ph),('sess_hashes',sh)]:np.save(maps/(name+'.npy'),a)
p=dict(tmp_dir=str(maps),tokenizer_path=src,total_toks=int(ends[-1]),n_total_docs=len(offs),n_docs=len(docs),tok_fit_s=0.,retok_s=0.,workers=1,cal_mb_s_1c=0.); (dest/'packet.json').write_text(json.dumps(p));print(json.dumps(dict(tokens=p['total_toks'],docs=len(docs),vocab=ctok.vocab_size,mergeable=len(ctok.mergeable_ranks))),flush=True)
