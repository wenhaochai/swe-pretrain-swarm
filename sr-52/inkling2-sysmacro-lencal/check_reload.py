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
    assert torch.get_num_threads() == 1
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
    frozen = cfg['model']['frozen_input_scale']
    assert fit['verified_docs'] >= 4 and frozen['base'] == fit['global_scale'], fit
    c = clock.read(str(out/'clock.jsonl')); assert c['steps']==2 and c['budget']==budget and c['total'] < budget
    probe = root/'score.jsonl'; probe.write_text(json.dumps(dict(id='toy-probe',text=message(85))))
    w = score.load_model(str(RECIPE), str(out), torch.device('cpu'))
    ids = torch.tensor(w.tokenize(text)[:80]).reshape(2, 40)  # nontrivial batch flattening
    def verify(w, frozen):
        cu, mx = T.M.doc_boundaries(ids, w.eos_id)
        with torch.no_grad():
            h = w.model.hidden(ids.flatten(), cu, mx)
            scales = dict(frozen.get('overrides', []))
            s = torch.tensor([scales.get(i, frozen.get('base', 1.)) for i in ids.flatten().tolist()])
            ref = torch.nn.functional.linear(h * s[:,None], w.model.lm_head.weight)
        assert torch.equal(w.logits(ids), ref.reshape(*ids.shape, -1))
    verify(w, frozen)
    t = perf_counter()
    part = score.worker(str(RECIPE),str(out),str(probe),0,1,None,device=torch.device('cpu'),stateless=True)
    elapsed = perf_counter()-t; result=score.aggregate([part],0,elapsed)
    for key in ('roundtrip_check','offsets_check','causal_check','stateless_check'):
        assert result[key], (key,result)
    assert result['bytes_tool_args'] > 0 and np.isfinite(result['bpb_tool_args'])
    # Separate disk reloads of the same trained weights; fixtures never passed to train.
    from nanotb.bpb import causal_check
    unique = ids.unique().tolist(); assert len(unique) > 2
    varied = {'base': 1.05, 'overrides': [[unique[0], 0.85], [unique[1], 1.15]]}
    for synthetic in (varied, {}, {'base': 1., 'overrides': []}):
        if synthetic:
            cfg['model']['frozen_input_scale'] = synthetic
        else:
            cfg['model'].pop('frozen_input_scale')
        (out/'config.json').write_text(json.dumps(cfg))
        w = score.load_model(str(RECIPE), str(out), torch.device('cpu'))
        assert (w.input_scale is not None) == bool(synthetic.get('overrides'))
        verify(w, synthetic)
        causal = causal_check(w, ids.flatten(), torch.device('cpu')); assert causal['ok'], causal
    assert train_s+elapsed < budget
    print(f"RELOAD PASS: fit={fit} clock_steps={c['steps']} train={train_s:.2f}s score={elapsed:.2f}s cap={budget} "
          f"arg_bytes={result['bytes_tool_args']} causal={result['causal']['max_diff']} stateless={result['stateless']['max_diff']}")


if __name__ == '__main__':
    with TemporaryDirectory() as d:
        main(Path(d))
