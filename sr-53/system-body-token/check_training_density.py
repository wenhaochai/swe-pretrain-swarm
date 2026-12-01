"""Train-only paired measurement: argument targets per padded training slot, averaging over rotation phase."""
import sys
import numpy as np
sys.path.insert(0, sys.argv[1]); import train as tr
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask

src, off = tr.load_source_tokens('/data/train')
d = tr.SourceDecoder('/data/tokenizer/tokenizer.json')
t = tr.fit_copy_tokenizer(src, off[:512], d, 32768, 256, 0, max_mb=4.)
rows = []
for i in np.random.default_rng(5302).choice(np.arange(576, len(off)), 256, replace=False):
    s, bos, eos = d.decode_body(src, *map(int, off[i]))
    a = tool_args_spans(s, tool_call_spans(s, assistant_spans(s)))
    idx = np.flatnonzero(model_output_mask(s, np.asarray(t.token_offsets(s)), a)) + int(bos)
    macro = t.encode(s); base = t._enc.encode(s, allowed_special='all'); shift = len(base)-len(macro)
    assert [base[k-int(bos)+shift] for k in idx] == [macro[k-int(bos)] for k in idx]
    rows.append([(len(base)+bos+eos, idx+shift), (len(macro)+bos+eos, idx)])
for T in [16384,32768]:
    for codec in [0,1]:
        lens = [r[codec][0] for r in rows]; offsets = np.c_[np.zeros(len(lens),dtype=int),lens]
        bins = tr.build_eval_aligned_bins(offsets,T,ctx_warmup=128)
        args = 0.; frac_short = 0
        for r in rows:
            n, idx = r[codec]; stride = T//2
            nw = max(1,(n-T+stride-1)//stride+1)
            for w in range(nw):
                start = min(w*stride,max(n-T,0)); lo = start + (128 if w else 1)
                args += (idx.searchsorted(start+T)-idx.searchsorted(lo))/nw
            frac_short += n<=T
        print(dict(T=T, macro=bool(codec), docs=len(rows), intact=frac_short, bins=len(bins), expected_arg_targets=round(args,1),targets_per_slot=round(args/(T*len(bins)),7)), flush=True)
