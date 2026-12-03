"""Project fixed-work nanotb/364 wall time, not BPB, from measured speed ratios.

Inputs are the JSON reports from the two pilots' read_abba.py scripts.
Missing timings keep that stage at baseline. extra_seconds is the incremental
setup/probe cost vs /364; it must be supplied, not silently treated as zero.
This sensitivity estimate applies synchronized run_step ratios to the parent's
rounded stage-average update times. If loader waits or other non-scaling work
are appreciable, it overstates the benefit of a speedup. It is not a run result.
"""
import argparse
import json
import math


# /364 attempt.json: stage switch steps, total updates and rounded sec/update.
STAGES = [(1191, 0.540), (3763 - 1191, 0.625), (4578 - 3763, 1.184)]
PARENT_WALL = 3495.3873592196032


def project(small, large, extra_seconds, assume_aux_transfer=False):
    # All postfit176 timed blocks precede auxiliary cutoff 145; /364 S3
    # begins at that cutoff. Matching T and B does not match head work.
    large_ratio = large.get('speed_ratio')
    ratios = [small.get(s, {}).get('speed_ratio') for s in ('1', '2')] + [large_ratio if assume_aux_transfer else None]
    if not math.isfinite(extra_seconds) or any(r is not None and (not math.isfinite(r) or r <= 0) for r in ratios):
        raise ValueError('invalid cost or speed ratio')
    # Use only deltas. Baseline times do not account exactly for every ms;
    # keep unmodeled work, including judge scoring, at its observed cost.
    savings = [n * t * (1 - 1 / r) if r is not None else 0. for (n, t), r in zip(STAGES, ratios)]
    return dict(ratios=ratios, postfit_aux_on_ratio=large_ratio,
                assumed_aux_on_to_off_transfer=bool(assume_aux_transfer and large_ratio is not None),
                seconds_saved_by_stage=savings, break_even_extra_seconds=sum(savings),
                projected_total_seconds=PARENT_WALL - sum(savings) + extra_seconds)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stagefit'); p.add_argument('postfit'); p.add_argument('--extra-seconds', required=True, type=float)
    p.add_argument('--assume-aux-transfer', action='store_true',
                   help='what-if only: apply the aux-on postfit ratio to aux-off parent S3')
    args = p.parse_args()
    with open(args.stagefit) as a, open(args.postfit) as b:
        print(json.dumps(project(json.load(a), json.load(b), args.extra_seconds, args.assume_aux_transfer), indent=2))
