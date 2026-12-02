"""Compare two pinned model exports through the unmodified single CPU score worker."""
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path
from statistics import median

import numpy as np
import torch

base, cand = (Path(s).resolve() for s in sys.argv[1:3])
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

assert digest(base / 'train.py') == '4e72e91a07b8e4f0d847d5768e0d240158ce9984539e1451e8877f535e56f0ed'
models = [d / 'model.py' for d in (base, cand)]
assert list(map(digest, models)) == ['dabb1a24b1435e7831817058188f248e7ae6e2e2de3d1f4a84c1ea0ff599fbf9', 'f19ba6270da4ea1d78397cff375533c3ae2b854a0e3eff71d6e4f4fe83ee20bb']
sys.path[:0] = [str(base), '/task']
import train
from nanotb import score

torch.set_num_threads(1)
src, off = train.load_source_tokens('/data/train')
dec = train.SourceDecoder('/data/tokenizer/tokenizer.json')
tok = train.fit_copy_tokenizer(src, off[:512], dec, 32768, 256, 0, max_mb=4.)
assert tok.vocab_size == 32768
ctx = 128
cfg = dict(train.M.CONFIG, vocab=tok.vocab_size, bos_id=tok.bos_id, eos_id=tok.eos_id,
           hidden=64, mlp_dim=96, heads=2, kv_heads=2, head_dim=32, rope_dim=16,
           layers=2, seq_len=ctx, short_window=64, window_schedule=(64,-1))

def excerpts(seed):
    docs = []
    for i in np.random.default_rng(seed).permutation(np.arange(512, len(off))):
        text = dec.decode_body(src, *map(int, off[i]))[0]
        for m in score.ASST_RE.finditer(text):
            s = m.group()
            if len(s) > 4000:
                continue
            args = score.tool_args_spans(s, score.tool_call_spans(s, score.assistant_spans(s)))
            if score.span_bytes(s,args) > 0 and ctx < len(tok.encode(s)) <= 3*ctx:
                docs.append(dict(id=str(i), text=s))
                break
        if len(docs) == 3:
            return docs
    raise ValueError('insufficient excerpts')

rows = []
with tempfile.TemporaryDirectory() as tmp:
    ck = Path(tmp)
    tok.save(str(ck/'custom_tok.json'))
    net = train.M.MHGAU(cfg)
    net.reset_parameters(56)
    torch.save(net.state_dict(), ck/'model.pt')
    (ck/'config.json').write_text(json.dumps({'model': cfg}))
    torch.save(torch.linspace(.1,1.,tok.vocab_size), ck/'head_fisher.pt')
    del net
    for seed in (56,57):
        docs = excerpts(seed)
        path = ck/'excerpts.jsonl'
        path.write_text(''.join(json.dumps(d)+'\n' for d in docs))
        # Compare checkpoint loads and every logit separately, outside the worker timer.
        cpu = torch.device('cpu'); load_pairs = []
        eot = tok.token_to_id('<|eot_id|>'); cfg['eot_id'] = eot if seed == 56 else -1
        (ck/'config.json').write_text(json.dumps({'model': cfg}))
        tokens = tok.encode(docs[0]['text']); probe = torch.tensor([tokens[:ctx],tokens[-ctx:]])
        probe[:,ctx//2] = tok.eos_id; probe[:,ctx//2+2] = eot
        for i in range(5):
            ts=[None,None]; logits=[None,None]
            for k in ((i+seed)%2,1-(i+seed)%2):
                start=time.perf_counter(); m=score.load_model(str(models[k]),str(ck),cpu); ts[k]=time.perf_counter()-start
                assert m.eot_id == eot and hasattr(m,'head_fisher') == (k==0)
                logits[k]=m.logits(probe); del m
            assert torch.equal(*logits)
            if i: load_pairs.append(ts)
        ref = None
        pairs = []
        probes = []
        for i in range(5):
            times = [None, None]
            for k in ((i+seed)%2, 1-(i+seed)%2):
                start = time.perf_counter()
                r = score.worker(str(models[k]), str(ck), str(path), 0, 1, None,
                                 device=torch.device('cpu'), max_window=ctx, causal=True, stateless=True)
                times[k] = time.perf_counter()-start
                c, st = r.pop('causal'), r.pop('stateless')
                assert c['ok'] and c['checks'] and st['ok'] and not st['skipped'] and st['T'] > 0
                probes.append([k,c['max_diff'],st['max_diff']])
                assert not r['test_time_adaptation'] and not r['roundtrip_failures'] and not r['offset_failures']
                assert r['bytes_args'] > 0 and r['bits_args'] > 0 and r['scored_tokens'] == r['tokens']-len(docs)
                del r['seconds']
                if ref is None:
                    ref = r
                assert r == ref
            if i:
                pairs.append(times)
        rows.append(dict(seed=seed, accounting={k:v for k,v in ref.items() if k != "per_session"}, pairs=pairs, load_pairs=load_pairs, load_ratio=median(a/b for a,b in load_pairs), probes=probes,
                         paired_ratio=median(a/b for a,b in pairs)))
print(json.dumps(rows, indent=2))
