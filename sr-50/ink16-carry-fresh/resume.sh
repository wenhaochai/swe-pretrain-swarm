#!/usr/bin/env bash
# Run AFTER prepare.py completes. Safe to rerun with the same local runtime.
set -euo pipefail
D=$(dirname "$(realpath "$0")"); G=$(realpath "$D/../.."); U=$(realpath "$1"); cpu=${CPU:-$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status |cut -d, -f1|cut -d- -f1)}
branch=sr-50/ink16-carry-fresh; attr='Co-Authored-By: Claude Code <noreply@anthropic.com>'
[[ $(git -C "$G" branch --show-current) == "$branch" && -s "$D/split.json" ]]
publish() {
  local message=$1; shift
  git -C "$G" add -- "$@"
  if ! git -C "$G" diff --cached --quiet -- "$@"; then git -C "$G" commit --only -m "$message" -m 'Builds-on: sr-50/ink16-carry-fresh@c2ecfd34a' -m "$attr" -- "$@"; fi
  git -C "$G" push origin "HEAD:refs/heads/$branch"
}
run() { taskset -c "$cpu" python3 -I "$D/run.py" "$1" "$U" "${@:2}"; }
publish 'Freeze replay-verified repository exclusions and fresh evaluation windows' "$D/split.json"
for s in 51971 51973; do for a in reset carry; do
  run fit "$s" "$a"
  publish "Save step-32 and step-96 $a checkpoint receipts for seed $s" "$D/fit-$s-$a.json"
done; done
run score; run report
publish 'Save both fixed horizons for every crossed seed and panel' "$D"/score-*.json "$D/results.json"
