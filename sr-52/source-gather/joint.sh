#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
workers=$(mktemp -d /tmp/sr52-workers.XXXXXXXX)
for mode in A S T ST; do
    mkdir "$workers/$mode"
    cp "$here/../attempt-novelty/recipe/train.py" "$workers/$mode/"
    case "$mode" in *S*) git -C "$workers/$mode" apply "$here/source-gather.patch";; esac
    case "$mode" in *T*) git -C "$workers/$mode" apply "$here/native-shard.patch";; esac
done
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -I "$here/joint.py" "$1" "$workers"
