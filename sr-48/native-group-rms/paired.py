"""Native-vocab CPU startup/learning check, not a miniature dev benchmark."""
import gzip
import importlib.util
import json
from pathlib import Path
import sys

import torch
from tokenizers import Tokenizer

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here / 'recipe'), '/task']
import model as treatment
import train

spec = importlib.util.spec_from_file_location('global_rms',here.parents[1] / 'sr-50/native32-muon/recipe/model.py')
control = importlib.util.module_from_spec(spec)
spec.loader.exec_module(control)

def main():
    torch.set_num_threads(1)
    tok = Tokenizer.from_file('/data/tokenizer/tokenizer.json')
    seen, windows = set(), []
    with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
        for line in f:
            r = json.loads(line); key=r['repo_key']
            if key in seen: continue
            ids=tok.encode(r['text'],add_special_tokens=False).ids
            if len(ids)<67: continue
            seen.add(key); lo=len(ids)//2; windows.append(torch.tensor(ids[lo:lo+33]))
            if len(windows)==12: break
    assert len(windows)==12
    results={}
    for name,M in [('global',control),('grouped',treatment)]:
        cfg=dict(M.CONFIG,hidden=16,inter=32,layers=2,heads=2,kv_heads=2,head_dim=8)
        net=M.Qwen3(cfg); net.init_weights(0); opt=train.MuonH(net)
        rope=M.rope_tables(32,8,cfg['rope_theta'],'cpu')
        def loss(row):
            ids=row[:-1]; cu,mx=M.doc_boundaries(ids[None]); h=net.hidden(ids,*rope,cu,mx)
            return torch.nn.functional.cross_entropy((h@net.lm_head.weight.bfloat16().T).float(),row[1:])
        def means():
            with torch.no_grad(): return [sum(loss(row).item() for row in part)/len(part) for part in (windows[:8],windows[8:])]
        start=means()
        for i in range(32):
            net.zero_grad(set_to_none=True); loss(windows[i%8]).backward(); opt.step(.01,.004)
        end=means(); assert end[0]<start[0] and torch.isfinite(torch.tensor(end)).all()
        results[name]=dict(start_nats_fit_held=start,end_nats_fit_held=end,updates=32)
    print(json.dumps(results))

if __name__=='__main__': main()
