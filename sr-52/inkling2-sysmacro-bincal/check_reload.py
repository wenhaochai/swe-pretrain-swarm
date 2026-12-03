"""Exercise a non-identity fit and judge reload; temporary synthetic train split only."""
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

RECIPE = Path(__file__).resolve().parent / 'recipe'
sys.path.insert(0, str(RECIPE))
import train as T
from nanotb import clock, judge, score


def main(root):
    train = root / 'train'; train.mkdir()
    tok = root / 'tokenizer'; tok.mkdir()
    sp = {s: 256+i for i, s in enumerate(T.CANONICAL_SPECIALS)}
    (tok/'tokenizer.json').write_text(json.dumps({'model': {'vocab': T._bytes_to_unicode()},
            'added_tokens': [{'id': i, 'content': s} for s, i in sp.items()]}))
    enc = T.M.CopyTikTok(T.M.COPY_BPE_PAT, {bytes([i]): i for i in range(256)}, sp,
                          256+len(sp), sp[T.CANONICAL_SPECIALS[0]], sp[T.CANONICAL_SPECIALS[1]])
    rng = np.random.default_rng(5212)
    def message(n):
        letters = ''.join(rng.choice(list('abcdefghijklmnopqrstuvwxyz'), n))
        return ('<|start_header_id|>assistant<|end_header_id|>\n<tool_call>\n'
                '{"name": "test", "arguments": {"x":"'+letters+'"}}\n</tool_call><|eot_id|>')
    # Identical token lengths force the holdout gate; toy score is NOT a quality metric.
    text = message(1400)
    ids = enc.encode(text); n = 96
    np.tile(np.asarray(ids, dtype=np.uint32), n).tofile(train/'tokens.bin')
    a = np.arange(n+1)*len(ids); np.save(train/'offsets.npy', np.stack([a[:-1], a[1:]], axis=1))
    with gzip.open(train/'sessions.jsonl.gz', 'wt') as f:
        for i in range(n):
            print(json.dumps(dict(repo_key=f'toy{i}',id=str(i),text=text)), file=f)
    out = root/'out'
    judge.check_submission(str(RECIPE)); budget, declared = judge.read_speedrun_budget(str(RECIPE))
    assert not declared and budget <= 21600 and json.loads((RECIPE/'budget.json').read_text()) == {'test_time_adaptation': False}
    t = perf_counter()
    subprocess.run([sys.executable, '-I', '-B', str(RECIPE/'train.py'), '--data',str(root),'--out',str(out),
                    '--seed','10','--batch','1','--layers','24','--loop_start','3','--loop_end','21',
                    '--hidden','32','--mlp_dim','64','--heads','4','--kv_heads','2','--head_dim','8',
                    '--seq_len','256','--d_rel','4','--rel_extent','32','--sliding_window','64',
                    '--tok_fit_docs','8','--target_vocab','512','--max_steps','1','--compile','0'],
                   env=dict(os.environ, NANOTB_MODE='speedrun', CUDA_VISIBLE_DEVICES=''), check=True)
    train_s = perf_counter()-t
    cfg = json.loads((out/'config.json').read_text()); fit = cfg['train_summary']['static_calibration']
    assert fit['docs'] >= 4 and fit['targets'] >= 256 and fit['fit_clock_s'] > 0, fit
    assert cfg['model']['frozen_bins'] == fit['params'] and fit['params'][1:] != [1.,1.], fit
    c = clock.read(str(out/'clock.jsonl')); assert c['steps']==2 and c['budget']==budget and c['total'] < budget
    probe = root/'score.jsonl'; probe.write_text(json.dumps(dict(id='toy-probe',text=message(85))))
    w = score.load_model(str(RECIPE), str(out), torch.device('cpu'))
    params = tuple(fit['params']); assert w.frozen_bins == params
    ids = torch.tensor(w.tokenize(text)[:80])[None]
    actual = w.logits(ids); w.frozen_bins = (0., 1., 1.); raw = w.logits(ids)
    pair = raw.sort(descending=True).values[:, :, :2]
    scale = torch.where(pair[:,:,0] - pair[:,:,1] > params[0], params[2], params[1])
    assert torch.equal(actual, raw * scale[:,:,None]); del w
    t = perf_counter()
    part = score.worker(str(RECIPE),str(out),str(probe),0,1,None,device=torch.device('cpu'),stateless=True)
    elapsed = perf_counter()-t; result=score.aggregate([part],0,elapsed)
    for key in ('roundtrip_check','offsets_check','causal_check','stateless_check'):
        assert result[key], (key,result)
    assert result['bytes_tool_args'] > 0 and np.isfinite(result['bpb_tool_args'])
    # Exercise unequal bins through disk reload even if an honest one-step fit
    # collapses to global. This config perturbation is test-only, never a fit.
    if params[1] == params[2]:
        cfg['model']['frozen_bins'] = [float((pair[:,:,0]-pair[:,:,1]).median()), .85, 1.15]
        (out/'config.json').write_text(json.dumps(cfg))
        w = score.load_model(str(RECIPE), str(out), torch.device('cpu'))
        g = pair[:,:,0]-pair[:,:,1]; hi = g > cfg['model']['frozen_bins'][0]
        assert hi.any() and (~hi).any()
        assert torch.equal(w.logits(ids), raw * torch.where(hi, 1.15, .85)[:,:,None])
        from nanotb.bpb import causal_check
        causal = causal_check(w, ids[0], torch.device('cpu'))
        assert causal['ok'], causal
    assert train_s+elapsed < budget
    print(f"RELOAD PASS: fit={fit} clock_steps={c['steps']} train={train_s:.2f}s score={elapsed:.2f}s cap={budget} "
          f"arg_bytes={result['bytes_tool_args']} causal={result['causal']['max_diff']} stateless={result['stateless']['max_diff']}")


if __name__ == '__main__':
    with TemporaryDirectory() as d:
        main(Path(d))
