#!/bin/bash
# Run only in this experiment worktree, reserve this single output for both fits.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=$(git -C "$D" rev-parse --show-toplevel); O=/workspace/sr51-u7-repo-balanced-args-run
branch=sr-51/u7-repo-balanced-args
cd "$R"; [[ $(git branch --show-current) == "$branch" && -z $(git status --porcelain) ]]
remote_pin() { [[ $(git ls-remote origin "refs/heads/$branch" | cut -f1) == $(git rev-parse HEAD) ]]; }
remote_pin; exec 9>"$O/launch.lock"; flock -n 9; (set -C; date -u > "$O/launch.started")
trap 'echo "Stopped at line $LINENO, exit $?" >&2' ERR
unit() { date -u; echo "Starting $1"; timeout 7000s nice -n 9 taskset -c 41 python -IBu "$D/run.py" "$1" "$O" > "$O/$1.log" 2>&1; echo "Finished $1"; }
publish() {
  base=$(git rev-parse --short HEAD); git commit -m "$1" -m "Builds-on: $branch@$base
Builds-on: sr-51/inkling2-unloop-nextt-ablation@7e9b38e2
Builds-on: sr-51/args8-repo-balance@659fa4f4
Co-Authored-By: Claude Code <noreply@anthropic.com>"; git push origin "HEAD:refs/heads/$branch"; remote_pin;
}
unit prepare; cp "$O/inputs.json" "$D/inputs.json"; git add "$D/inputs.json"; publish 'Freeze original-U input provenance, bias and initialized state hashes before fits'
unit seed0; unit seed1; unit report
for f in seed0.json seed1.json result.json; do cp "$O/$f" "$D/$f"; git add "$D/$f"; done
publish 'Publish validated TRAIN-only repository-balanced U7 aggregate and both raw seeds'; date -u
