"""Join two external paired evaluations through their shared control; output aggregate BPB."""
import json
import math
import statistics
import sys
from pathlib import Path


def summarize(internal, fitted, uniform):
    assert internal['matched_microbatches'] == 256 and internal['matched_schedules'] == 128
    assert internal['repo_overlap'] == 0 and internal['all_payload_python_hashes_match']
    for pair in (fitted, uniform):
        assert pair['summary']['tokenizer_sha256'] == internal['sha256']['tokenizer']
        assert len(pair['rows']) == pair['summary']['repos'] == 12
    rows = []
    for a, b in zip(fitted['rows'], uniform['rows']):
        assert a['arg_bytes'] == b['arg_bytes'] > 0
        assert math.isclose(a['control_bits'], b['control_bits'], rel_tol=1e-7, abs_tol=1e-5)
        rows.append((a['arg_bytes'], a['control_bits'], a['prior_bits'], b['prior_bits']))
    n, off, args, const = map(sum, zip(*rows))
    assert n == fitted['summary']['arg_bytes'] == uniform['summary']['arg_bytes']
    d = [(a - u) / k for k, _, a, u in rows]
    loo = [((args - a) - (const - u)) / (n - k) for k, _, a, u in rows]
    return dict(seed=internal['seed'], updates=internal['updates'], train_tokens=internal['tokens'],
                internal_repos=internal['holdout_repos'], internal_bytes=internal['bytes'],
                internal_bpb=internal['results'], paired_microbatches=internal['matched_microbatches'],
                paired_schedules=internal['matched_schedules'], external_repos=len(rows), external_arg_bytes=n,
                external_bpb=dict(off=off/n, uniform=const/n, fitted=args/n),
                external_fitted_minus_uniform=(args-const)/n, external_uniform_minus_off=(const-off)/n,
                external_fitted_wins_vs_uniform=sum(x < 0 for x in d), external_median_fitted_minus_uniform=statistics.median(d),
                external_leave_one_repo_out_fitted_minus_uniform=[min(loo), max(loo)])


if __name__ == '__main__':
    internal, fitted, uniform = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
    print(json.dumps(summarize(internal, fitted, uniform), indent=2, allow_nan=False))
