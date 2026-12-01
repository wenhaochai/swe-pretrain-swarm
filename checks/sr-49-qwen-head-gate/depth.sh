#!/bin/bash
# CPU-only: reproduce eight-block transfer with the same fixtures as fresh_panel.py.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
fit=$1
root=$2
mkdir "$root" "$root/checkpoints"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
for arm in 0 1; do
    code=$repo/sr-52/qwen15-parallel/recipe
    if (( arm )); then code=$repo/sr-49/qwen-head-gate; fi
    mkdir "$root/$arm"
    cp "$code"/{codec,data,model,train}.py "$root/$arm/"
    test "$(grep -c 'layers=2 if tiny else 8' "$root/$arm/train.py")" -eq 1
    sed -i 's/layers=2 if tiny else 8/layers=8/' "$root/$arm/train.py"
done
for seed in 0 1; do
    for arm in 0 1; do
        python -IB "$root/$arm/train.py" --data "$fit" --out "$root/checkpoints/$seed-$arm" --seed "$seed" --smoke --steps 384
    done
done
python -I - "$root/checkpoints" <<'PY'
import json, sys
from pathlib import Path
p=Path(sys.argv[1]); stats=[]
for seed in (0,1):
    pair=[]
    for arm in (0,1):
        d=p/f'{seed}-{arm}'; c=json.loads((d/'config.json').read_text()); t=json.loads((d/'train_stats.json').read_text())
        assert (c['layers'],c['dim'],c['context'],t['steps'],t['input_tokens'])==(8,64,128,384,98304)
        pair.append(t)
    assert pair[0]['swa_steps']==pair[1]['swa_steps'] and pair[1]['parameters']-pair[0]['parameters']==8*64*4
    stats.append(pair)
(p.parent/'stats.json').write_text(json.dumps(stats,indent=2)+'\n')
PY
python -IB "$here/fresh_panel.py" "$root/0" "$root/1" "$root/checkpoints" "$root/results.json"
