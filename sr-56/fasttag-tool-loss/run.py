"""Run both objectives in balanced order and compare matched measurements."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

check = Path(__file__).resolve().with_name('check.py')
args = [str(Path(s).resolve()) for s in sys.argv[1:]]
results_dir = Path(os.environ['CHECK_RESULTS']).resolve()
results_dir.mkdir(exist_ok=False)
rows = []
with tempfile.TemporaryDirectory() as work:
    for seed, order in [(56, (.11, .055)), (57, (.055, .11))]:
        pair = {}
        for weight in order:
            run = subprocess.run([sys.executable,'-IB',str(check),*args], cwd=work, check=True, stdout=subprocess.PIPE,
                                 env=dict(os.environ,CHECK_SEED=str(seed),CHECK_WEIGHT=str(weight)))
            pair[weight] = json.loads(run.stdout)
            (results_dir/f'{seed}-{weight}.json').write_text(json.dumps(pair[weight],indent=2)+'\n')
            print('finished', seed, weight, file=sys.stderr, flush=True)
        control, half = pair[.11], pair[.055]
        for key in ('seed','padded','stage_steps','tokenizer','natural_fixture','arg_bytes','arg_tokens','inspected'):
            assert control[key] == half[key], key
        assert control['model'] != half['model']
        rows.append(dict(seed=seed,control=control,half=half,delta={k:half['arms'][k]['bpb']-v['bpb'] for k,v in control['arms'].items()}))
print(json.dumps(rows,indent=2))
