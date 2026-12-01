#!/bin/bash
# Run from any cwd. The original directories and the queued recipe are untouched.
set -eu -o pipefail
here=$(cd "$(dirname "$0")" && pwd); root=$(mktemp -d /tmp/sr52-depth.XXXXXXXX)
for arm in serial parallel; do
    mkdir "$root/$arm"
    for f in codec.py data.py model.py train.py; do
        if [[ $arm == serial ]]; then git -C "$here" show "844d60e:sr-48/qwen15-control/$f" > "$root/$arm/$f"; else cp "$here/recipe/$f" "$root/$arm/$f"; fi
    done
    p=$root/$arm/train.py; test "$(grep -c 'layers=2 if tiny else 8' "$p")" -eq 1; sed -i 's/layers=2 if tiny else 8/layers=8/' "$p"
done
python3 -IB "$here/pair.py" "$root/serial" "$root/parallel" "$1" "$2" "$3"
python3 -I - "$3" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); stats=[]
for seed in (0,1):
    pair=[]
    for arm in (0,1):
        d=root/f'{seed}-{arm}'; c=json.loads((d/'config.json').read_text()); t=json.loads((d/'train_stats.json').read_text()); assert c['layers']==8 and c['dim']==64 and t['steps']==384 and t['input_tokens']==98304; pair.append(t)
    assert pair[0]['parameters']==pair[1]['parameters'] and pair[0]['swa_steps']==pair[1]['swa_steps']; stats.append(pair)
(root/'depth_stats.json').write_text(json.dumps(stats,indent=2)+'\n')
PY
