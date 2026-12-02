"""Print the pinned neighboring one-pass result; distinguish branch evidence from judge records."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

branch = 'sr-69/exp08-inkling-noloop-60m'
revision = 'd098e66c420d97d9fa1d03129243f38a32026c01'

def read(name):
    return subprocess.check_output(['git', '-C', sys.argv[1], 'show', f'{revision}:{branch}/{name}'])

attempt = json.loads(read('attempt.json'))
result = attempt['result']
print('owner record:', branch, revision, {k:result[k] for k in ('dev_bpb_tool_args','total_seconds','steps','tokens_b','stage_switch_steps','s_per_step')})
matched = []
with open(sys.argv[2]) as f:
    for line in f:
        r = json.loads(line)
        if any(x.get('sha256') == attempt['submission_sha256'] for x in r.get('files', [])):
            matched.append((r['id'], r.get('numbers', {}).get('dev_bpb_tool_args')))
print('collector archive matches:', matched)
recipe = Path(__file__).resolve().parent / 'recipe'
for p in sorted(recipe.iterdir()):
    if p.is_file() and p.suffix in ('.py','.json'):
        print(p.name, 'identical' if hashlib.sha256(read(p.name)).digest() == hashlib.sha256(p.read_bytes()).digest() else 'different')
