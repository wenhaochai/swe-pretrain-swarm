"""Smoke-train from scratch and test the scoring-side length correction."""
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
    sys.path.insert(0,str(RECIPE.parent.parent/'inkling2-length-group-fit'))
    from grouped import LengthFit
    raw=score.load_model(str(RECIPE),str(out),torch.device('cpu'))
    x=[]; ys=[]; tag=T.ToolArgsTokenTagger(raw.tok)
    for length in (71,81,91,101,111,121):
        seq=np.asarray(raw.tokenize(message(length)),dtype=np.int64)
        cats=tag.tag_session_slice(seq,0,len(seq)); pos=np.flatnonzero(np.isin(cats,[6,7]) & (np.arange(len(seq))>0))
        ids=torch.from_numpy(seq)[None,:]; x.append(raw.logits(ids)[0,pos-1].double()); ys.append(ids[0,pos])
    x=torch.cat(x); y=torch.cat(ys); assert len(y)>0
    lo,hi=.5,2.; observed=x.gather(1,y[:,None]).mean()
    for _ in range(28):
        mid=(lo+hi)/2
        if ((x*mid).softmax(-1)*x).sum(-1).mean()>observed: hi=mid
        else: lo=mid
    scale=(lo+hi)/2; fitter=LengthFit(raw.tok.pb_lens); fitter.add(x,y,scale); slope=fitter.solve(); assert abs(slope)>1e-5
    cfg_path=out/'config.json'; cfg=json.loads(cfg_path.read_text()); cfg['model']['frozen_length_head']=[scale,slope]; cfg_path.write_text(json.dumps(cfg))
    def reload(): return score.load_model(str(RECIPE),str(out),torch.device('cpu'))
    fitted=reload(); ids=torch.tensor(raw.tokenize(message(93))[:80]).reshape(2,40)
    z=raw.logits(ids); expected=z.double()*scale+slope*fitter.feature
    actual=fitted.logits(ids); err=float((actual-expected).abs().max()); assert err<1e-4,err
    assert torch.equal(actual,reload().logits(ids))
    probe=root/'probe.jsonl'; probe.write_text(json.dumps(dict(id='probe',text=message(85))))
    part=score.worker(str(RECIPE),str(out),str(probe),0,1,None,device=torch.device('cpu'),stateless=True)
    result=score.aggregate([part],0,1.)
    for key in ('causal_check','stateless_check','roundtrip_check','offsets_check'): assert result[key],key
    assert result['bytes_tool_args']>0
    samples={'raw':[],'fit':[]}
    for rep in range(6):
        arms=[('raw',raw),('fit',fitted)]
        for name,w in arms[::1 if rep%2==0 else -1]:
            t=perf_counter(); w.logits(ids); samples[name].append(perf_counter()-t)
    cfg['model']['frozen_length_head']=[1.,0.]; cfg_path.write_text(json.dumps(cfg)); assert torch.equal(z,reload().logits(ids))
    print(f'RELOAD PASS cal_rows={len(y)} scale={scale:.8f} slope={slope:.8f} max_error={err:.8g} bytes={result["bytes_tool_args"]} causal={result["causal"]["max_diff"]} stateless={result["stateless"]["max_diff"]} raw_ms={1000*np.median(samples["raw"]):.3f} fit_ms={1000*np.median(samples["fit"]):.3f} scratch_train_s={train_s:.3f}',flush=True)


if __name__=='__main__':
    with TemporaryDirectory() as d: main(Path(d))
