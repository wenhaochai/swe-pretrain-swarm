"""Independent data-only inspection of byte-piece offsets and complete-render masking.
No model construction, training, or full-session tokenization/forward pass.
"""
import hashlib,collections,json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
R=Path(__file__).resolve().parent;D=Path('/workspace');W=D/'hydra-gatefresh-resume46'
def source(p,expected):
    data=p.read_bytes();assert hashlib.sha256(data).hexdigest()==expected;return data.decode()
assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
f=W/'check.py';env={'__file__':str(f),'__name__':'prior_checks'};exec(source(f,'f8d28a5a0a0bd5b9277430aeabab1de6fcdfabd7a758950dc6133e9ddbdafe18'),env);env['guards']();env['sources']()
# Fit only S2 tokenizer using pinned checker's prefix. No seed/checkpoint data involved.
code=f.read_text();body=code[code.index('    import importlib.util'):code.index('    mod={};')];exec('def codec():\n'+body+'    return tok,stage,s,decode_offsets\n',env);tok,stage,s,decode_offsets=env['codec']();mod={};exec((W/'panel.py').read_bytes(),mod);chosen,audit=mod['select'](s);data0=json.loads((R/'46211.json').read_bytes());assert data0['selection']==audit and len(data0['crops'])==32
counts=collections.Counter()
for (text,(asst,calls,args)),row in zip(chosen,data0['crops'],strict=True):
    lo=max(0,args[0][0]-256);hi=min(lo+20480,len(text));assert (lo,hi)==(row['char_start'],row['char_stop']);crop=text[lo:hi];ids=tok.encode(crop);off=decode_offsets(SimpleNamespace(detokenize=tok.decode),ids,crop);native=np.array(tok.token_offsets(crop));assert tok.decode(ids)==crop;counts['offset_rows']+=len(ids);counts['different_native_offsets']+=int((off!=native).any(1).sum());counts['crop_nonzero_char_start']+=lo!=0;counts['crop_right_clipped']+=hi<len(text)
    # Verify full parse is hierarchical and non-overlapping. Don't assume clipped tags parse.
    assert all(any(u<=x<y<=v for u,v in asst) for x,y in calls) and all(any(u<=x<y<=v for u,v in calls) for x,y in args);assert all(v<=u for (_,v),(u,_) in zip(args,args[1:]))
    if 'token_start' not in row:counts['ineligible']+=1;continue
    st,en=row['token_start'],row['token_stop'];oo=off[st:en];counts['qualified']+=1;counts['nonzero_token_start']+=bool(st);counts['partial_token_window']+=(en-st)<1023
    # Translate decoded offsets into full-text char coordinates before taking any masks.
    original=[s.model_output_mask(text,oo+lo,ss) for ss in (asst,calls,args)];m=np.logical_and.reduce(original);assert np.array_equal(m,original[2]);m[0]=False;assert m.sum()==row['arg_targets'];counts['verified_shifted_arg_targets']+=int(m.sum())
    literal=lambda spans,left,right:sum(len(text[max(u,left):min(v,right)].encode('utf8')) for u,v in spans if u<right and left<v)
    left=lo+int(oo[0,1]);right=lo+int(oo[-1,1]);assert literal(args,left,right)==row['arg_bytes'];counts['verified_literal_bytes']+=row['arg_bytes']
    ca,cc,cg=mod['spans'](s,crop);bad=s.model_output_mask(crop,oo,cg);bad[0]=False;counts['crop_reparse_different_repos']+=bool(np.any(m!=bad));counts['crop_reparse_different_targets']+=int((m!=bad).sum())
assert not stage._DEV_EVENTS
print(json.dumps(dict(sorted(counts.items())),indent=2))
