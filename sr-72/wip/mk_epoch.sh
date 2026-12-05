#!/bin/bash
# mk_epoch.sh <name> <frac> <passes> <mode> <seed> '<budget.json>'  -> /workspace/epoch/<name>/ + <name>.tar.gz
set -e
name=$1; frac=$2; passes=$3; mode=$4; seed=$5; budget=$6
d=/workspace/epoch/$name
rm -rf $d; mkdir -p /workspace/epoch; cp -r /workspace/exp_epoch $d; rm -rf $d/__pycache__
sed -i "s/^FRAC = float(os.environ.get(\"V2_FRAC\", \"0.1\"))/FRAC = float(os.environ.get(\"V2_FRAC\", \"$frac\"))/" $d/train.py
sed -i "s/^EP_PASSES = int(os.environ.get(\"EP_PASSES\", \"1\"))/EP_PASSES = int(os.environ.get(\"EP_PASSES\", \"$passes\"))/" $d/train.py
sed -i "s/^EP_MODE = os.environ.get(\"EP_MODE\", \"scratch\")/EP_MODE = os.environ.get(\"EP_MODE\", \"$mode\")/" $d/train.py
if [ "$seed" != "0" ]; then
  sed -i "s/^    args = parse()$/    args = parse()\n    args.seed = $seed/" $d/train.py
fi
echo "$budget" > $d/budget.json
diff /workspace/exp_epoch/train.py $d/train.py || true
cat $d/budget.json
python3 /task/helpers/pack.py $d /workspace/epoch/$name.tar.gz >/dev/null
sha256sum /workspace/epoch/$name.tar.gz
