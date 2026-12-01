#!/bin/sh
# Local file rendezvous avoids resolving a cluster hostname.
set -eu
here=$(dirname "$(realpath "$0")")
export GLOO_SOCKET_IFNAME=lo WORLD_SIZE=2 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false TMPDIR=/tmp
RANK=0 python -IB "$here/check.py" "$@" & p0=$!
RANK=1 python -IB "$here/check.py" "$@" & p1=$!
s=0; wait "$p0" || s=1; wait "$p1" || s=1; exit "$s"
