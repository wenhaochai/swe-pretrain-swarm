"""Local FFN-order replication using fresh repositories, seeds and checkpoints."""
import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time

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


def run(control, treatment, old_held, out, reuse_panel=False, steps=320, unscaled=False, cutoff=None, arm_labels=None):
    labels = arm_labels or ('attention-first','ffn-first')
    limit = ['--cutoff',str(cutoff)] if cutoff is not None else ['--steps',str(steps)]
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
            subprocess.run([sys.executable,'-IB',str(code/'train.py'),'--smoke',*limit,'--seed',str(seed),'--data',str(panel/'input'),'--out',str(ck)]+(['--control'] if unscaled else []),env=env,check=True)
            s = json.loads((ck/'train_stats.json').read_text())
            assert s['input_tokens']==256*s['steps'] and s['seed']==seed
            if cutoff is None:
                assert s['steps']==steps
            else:
                assert abs(s['setup_s']+s['planned_loop_s']-cutoff)<1e-4
                assert len(s['swa_steps'])==5 and s['swa_steps'][-1]==s['steps']
            if reuse_panel:
                ref = panel/ck.name
                assert (ck/'tokenizer.json').read_bytes()==(ref/'tokenizer.json').read_bytes()
                cfg = json.loads((ref/'config.json').read_text())
                assert cfg['scale_residual_init'] is True
                cfg['scale_residual_init'] = not unscaled
                assert json.loads((ck/'config.json').read_text())==cfg
                if cutoff is None and steps==320:
                    prev = json.loads((ref/'train_stats.json').read_text())
                    assert all(prev[k]==s[k] for k in ('parameters','steps','input_tokens','seed','swa_steps'))
            checks.append(((ck/'tokenizer.json').read_bytes(),(ck/'config.json').read_bytes(),s['parameters'],s['swa_steps'] if cutoff is None else None))
            start = time.monotonic()
            r = score.worker(str(code),str(ck),str(panel/'held.jsonl'),0,1,str(ck/'score.json'),device=torch.device('cpu'))
            assert r['sessions']==8 and r['bytes_args']==nbytes and r['causal']['ok'] and not r['offset_failures'] and not r['roundtrip_failures']
            scores[first] = r['bits_args']/nbytes
            print(json.dumps(dict(seed=seed,scaled=not unscaled,arm=labels[int(first)],bpb=scores[first],bytes_args=nbytes,score_s=time.monotonic()-start)),flush=True)
        assert checks[0]==checks[1]
        print('paired delta',seed,scores[True]-scores[False],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('control','treatment','old_held','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--reuse-panel',action='store_true',help='old_held is an existing replication panel directory')
    limit = p.add_mutually_exclusive_group()
    limit.add_argument('--steps',type=int,default=320)
    limit.add_argument('--cutoff',type=float)
    p.add_argument('--unscaled',action='store_true')
    p.add_argument('--arm-labels',nargs=2,metavar=('CONTROL','TREATMENT'))
    run(**vars(p.parse_args()))
