"""Local FFN-order replication using fresh repositories, seeds and checkpoints."""
import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from tokenizers import Tokenizer
sys.path.append('/task')
from nanotb import score


def fixture(old_held, out):
    src = Path('/data/train')
    train = out/'input/train'
    train.mkdir(parents=True)
    (train.parent/'tokenizer').symlink_to('/data/tokenizer', target_is_directory=True)
    offsets = np.load(src/'offsets.npy')
    tokens = np.memmap(src/'tokens.bin', mode='r', dtype='uint32')
    original = Tokenizer.from_file('/data/tokenizer/tokenizer.json')
    pending = {json.loads(line)['id'] for line in old_held.read_text().splitlines()}
    assert len(pending) == 4
    repos, slices, sizes = set(), [], []
    end = 0
    with gzip.open(src/'sessions.jsonl.gz','rt') as stream, (train/'tokens.bin').open('xb') as raw, (out/'held.jsonl').open('x') as held:
        for i, line in enumerate(stream):
            row = json.loads(line)
            repo, text = row['repo_key'], row['text']
            if pending:
                repos.add(repo)
                pending.discard(row['id'])
                continue
            if not repo or repo in repos:
                continue
            if len(slices) < 16:
                a,b = offsets[i]; doc = tokens[a:b]
                assert original.decode(doc.tolist(),skip_special_tokens=False).startswith(text)
                doc.tofile(raw); slices.append((end,end+len(doc))); end += len(doc)
            else:
                if len(text) > 100000:
                    continue
                spans = score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text)))
                size = score.span_bytes(text,spans)
                if not size:
                    continue
                sizes.append(size); held.write(json.dumps({'id':row['id'],'text':text})+'\n')
            repos.add(repo)
            if len(sizes)==8:
                break
    assert not pending and len(slices)==16 and len(sizes)==8
    np.save(train/'offsets.npy',np.array(slices,dtype=np.int64))
    return sum(sizes)


def run(control, treatment, old_held, out, reuse_panel=False, steps=320):
    for f in ('codec.py','train.py','data.py'):
        assert (control/f).read_bytes()==(treatment/f).read_bytes()
    panel = old_held if reuse_panel else out
    if reuse_panel:
        nbytes = json.loads((panel/'53-0'/'score.json').read_text())['bytes_args']
        assert nbytes == 58298
    else:
        nbytes = fixture(old_held,out)
    print('held argument bytes:',nbytes,flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    torch.set_num_threads(1)
    for seed in (53,79):
        scores, checks = {}, []
        for first in ((False,True) if seed==53 else (True,False)):
            code = treatment if first else control
            ck = out/f'{seed}-{int(first)}'
            subprocess.run([sys.executable,'-IB',str(code/'train.py'),'--smoke','--steps',str(steps),'--seed',str(seed),'--data',str(panel/'input'),'--out',str(ck)],env=env,check=True)
            s = json.loads((ck/'train_stats.json').read_text())
            assert s['steps']==steps and s['input_tokens']==256*steps
            if reuse_panel:
                for f in ('tokenizer.json','config.json'):
                    assert (ck/f).read_bytes()==(panel/ck.name/f).read_bytes()
            checks.append(((ck/'tokenizer.json').read_bytes(),(ck/'config.json').read_bytes(),s['parameters'],s['swa_steps']))
            r = score.worker(str(code),str(ck),str(panel/'held.jsonl'),0,1,str(ck/'score.json'),device=torch.device('cpu'))
            assert r['sessions']==8 and r['bytes_args']==nbytes and r['causal']['ok'] and not r['offset_failures'] and not r['roundtrip_failures']
            scores[first] = r['bits_args']/nbytes
            print(json.dumps(dict(seed=seed,ffn_first=first,bpb=scores[first],bytes_args=nbytes)),flush=True)
        assert checks[0]==checks[1]
        print('paired delta',seed,scores[True]-scores[False],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('control','treatment','old_held','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--reuse-panel',action='store_true',help='old_held is an existing replication panel directory')
    p.add_argument('--steps',type=int,default=320)
    run(**vars(p.parse_args()))
