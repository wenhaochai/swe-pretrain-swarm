"""Resume missing preregistered arms after interruption; never overwrite a saved endpoint."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODELS = {'parent': ROOT/'sr-69/exp08-inkling-noloop-60m', 'gain': ROOT/'sr-50/inkling12-subscale-only/recipe'}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main(out):
    assert (out/'panel.json').read_bytes() == (HERE/'panel.json').read_bytes()
    assert not (out/'results.json').exists()
    panel = json.loads((out/'panel.json').read_text())
    assert sha(MODELS['parent']/'optim_zero1.py') == sha(MODELS['gain']/'optim_zero1.py')
    pairs = []
    for seed in range(56, 60):
        paths = [out/f'{arm}-{seed}.json' for arm in MODELS]
        jobs = [subprocess.Popen([sys.executable, '-I', str(HERE/'study.py'), str(out), 'worker', arm, str(seed)])
                for arm, path in zip(MODELS, paths) if not path.exists()]
        codes = [j.wait() for j in jobs]; assert not any(codes), codes
        a, b = [json.loads(p.read_text()) for p in paths]
        tag = 'A' if seed < 58 else 'B'
        for arm, row in zip(MODELS, (a,b)):
            assert (row['arm'], row['seed'], row['steps']) == (arm, seed, 100)
            assert row['raw_arg_bytes'] == panel['sets'][tag]['arg_bytes']
        assert a['sample_hash'] == b['sample_hash'] and a['sampled_arg_tokens'] == b['sampled_arg_tokens']
        assert a['pid'] != b['pid'] and b['n_params']-a['n_params'] == 1536
        pairs.append(dict(seed=seed,panel=tag,parent=a['span_bpb'],gain=b['span_bpb'],delta=b['span_bpb']-a['span_bpb']))
        print(pairs[-1], flush=True)
    result = dict(pairs=pairs, strict_wins=sum(r['delta']<0 for r in pairs), mean_delta=sum(r['delta'] for r in pairs)/4,
                  sources={arm:sha(p/'model.py') for arm,p in MODELS.items()}, optimizer=sha(MODELS['parent']/'optim_zero1.py'))
    with (out/'results.json').open('x') as f: json.dump(result,f,indent=2,allow_nan=False)

if __name__ == '__main__': main(Path(sys.argv[1]).resolve())
