"""Replay the first update following the final stage handoff in #d95abff."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--budget', type=float, required=True, help='train_budget from setup log')
    args = parser.parse_args()
    summary = json.loads((args.out / 'config.json').read_text())['train_summary']
    totals = {r['step']: r['total'] for line in (args.out / 'clock.jsonl').read_text().splitlines()
              if 'step' in (r := json.loads(line))}
    stage1, stage2, stage3 = summary['stages']
    transition = stage1['steps'] + stage2['steps']
    step = transition + 1
    assert transition == 5 and stage3['steps'] == 2  # This replay concerns this specific trace.
    # Step 4 has a mandatory sync. A sync in the handoff branch after step 5 retains
    # step 4's rate; a regular sync would refresh it. Both estimates are below budget.
    for dt in (totals[4]-totals[3], totals[5]-totals[4]):
        assert totals[transition] + dt < args.budget
    assert totals[step] >= args.budget and totals[step+1] > totals[step]
    print(f'final-stage-first={step} actual={totals[step]:.6f} budget={args.budget} '
          f'original_stop={summary["steps"]} guarded_stop={step} '
          f'additional_update_seconds={totals[step+1]-totals[step]:.6f}')


if __name__ == '__main__':
    main()
