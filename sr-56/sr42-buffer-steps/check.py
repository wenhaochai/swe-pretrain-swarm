"""Equal-step replay of the auto/166 trunk, not a timing benchmark."""
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tempfile
import torch

HERE = Path(__file__).resolve().parent
SRC = 'a2f901392b53e550d93e1265eeda669a25e4f067:sr-42/exp05-k2-wide16-deep24-surf-ddptr-swiglu2ts-rc-6h'
FILES = 'cuda_kernels lexical model optim_zero1 pointer rendercopy train triton_kernels'.split()
FLAGS = '--max_steps 6 --seq_len 512 --batch 1 --layers 4 --hidden 128 --mlp_dim 256 --heads 2 --kv_heads 2 --target_vocab 2048 --tok_fit_docs 32 --tok_fit_slice_toks 1024 --tok_fit_max_mb 4 --ce_chunk 128 --use_pointer 0 --use_rendercopy 0 --use_swa 0 --dyn_eval 0 --use_swiglu_tta 0 --ensemble_mode 1 --compile 0 --log_every 1'.split()


def metrics(out, log):
    s = json.loads((out/'config.json').read_text())['train_summary']
    losses = re.findall(r'^\[single\] step=\s*(\d+) .*?loss=([\d.]+) args_nll=([\d.]+)', log, re.M)
    assert len(losses) == s['steps'] == 6
    stages = [{k:v for k,v in x.items() if k in ('B','T','steps','handoff')} for x in s['stages']]
    assert len(stages) == 3 and sum(x['B']*x['T']*x['steps'] for x in stages) == s['total_tokens']
    return dict(losses=losses, stages=stages, exposure=s['total_tokens'], selection=s['selection'], probe=s['probe_counts'], tokenizer=hashlib.sha256((out/'custom_tok.json').read_bytes()).hexdigest())


def main(repo, data):
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4]); torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp); inp = root/'data'
        nt = runpy.run_path(str(HERE/'fixture.py'))['fixture'](data, inp)
        env = dict(os.environ, NANOTB_ROOT='/task', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', RAYON_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false', NANOTB_TOKENIZER=str(inp/'tokenizer.json'))
        rows=[]; outs=[]; walls=[]
        for arm, sha in [('owner','e987c721061179f44f8eb676f4cf5830fa4f11d67c54eeafa97c4b6dcd5506ed'),('native','4a68bb8bc711a3fdc3154a49d61c590a0ec5acb8a410278bf901b52d37c7c410')]:
            src = root/arm; src.mkdir(); out=root/(arm+'-out'); outs.append(out)
            for f in FILES:
                (src/(f+'.py')).write_bytes(subprocess.check_output(['git','-C',str(repo),'show',SRC+'/'+f+'.py']))
            if arm == 'native':
                patch=HERE.parent/'sr42-batch-buffer'
                subprocess.run(['git','-C',str(src),'apply',str(patch/'trainer.patch')],check=True)
                (src/'thread_encoder.py').write_bytes((patch/'thread_encoder.py').read_bytes())
            assert hashlib.sha256((src/'train.py').read_bytes()).hexdigest()==sha
            p=subprocess.run([sys.executable,'-IB',str(src/'train.py'),'--data',str(inp),'--out',str(out),'--seed','56',*FLAGS],env=env,capture_output=True,text=True)
            if p.returncode: raise RuntimeError(p.stdout[-4000:]+p.stderr[-4000:])
            rows.append(metrics(out,p.stdout)); walls.append(json.loads((out/'config.json').read_text())['train_summary']['wall_s'])
        matches={k:rows[0][k]==rows[1][k] for k in rows[0]}; states={}
        for f in ('model.pt','head_fisher.pt'):
            a,b=[torch.load(out/f,map_location='cpu',weights_only=True) for out in outs]
            if torch.is_tensor(a): a,b={'head':a},{'head':b}
            assert a.keys()==b.keys()
            states[f]=dict(count=len(a),different=[k for k in a if a[k].dtype!=b[k].dtype or not torch.equal(a[k],b[k])])
        print(json.dumps(dict(seed=56,source_tokens=nt,metrics=rows,equal=matches,tensors=states,trainer_wall_s=walls),indent=2))
        return int(not all(matches.values()) or any(s['different'] for s in states.values()))


if __name__ == '__main__':
    sys.exit(main(*(Path(p).resolve() for p in sys.argv[1:])))
