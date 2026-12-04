"""Compare rank-0 wall intervals bounded by identical data_ref v2 progress records."""
import argparse
import json
import re
from pathlib import Path

# T here is the display value, not necessarily a token count. Verify exact B,T
# against both stage summaries before attributing differences to the kernel.
ROW = re.compile(r'\bm(\d+) step=\s*(\d+) stg=(\d+)\((\d+)x(\d+)\) t=\s*([\d.]+)s step_s=')


def intervals(text):
    prev = None
    out = {}
    for m in ROW.finditer(text):
        member, step, stage, display_t, batch = map(int, m.groups()[:5])
        shape = member, stage, display_t, batch
        t = float(m[6])
        if prev is not None and shape == prev[0]:
            _, start, t0 = prev
            if step <= start or t <= t0:
                raise ValueError('nonmonotone progress records; pass one run per file')
            key = (*shape, start, step)
            if key in out:
                raise ValueError('duplicate timing interval')
            out[key] = t - t0
        prev = shape, step, t
    return out


def compare(a, b):
    common = sorted(a.keys() & b.keys())
    groups = {}
    for key in common:
        groups.setdefault(key[:4], []).append(key)
    rows = []
    for (member, stage, display_t, batch), keys in groups.items():
        steps = sum(k[-1] - k[-2] for k in keys)
        ref = sum(a[k] for k in keys)
        candidate = sum(b[k] for k in keys)
        # Interior rounded timestamps cancel for touching intervals. Each
        # disjoint span retains two endpoints rounded to the nearest 0.1 s.
        spans = 1 + sum(x[-1] != y[-2] for x, y in zip(keys, keys[1:]))
        rows.append(dict(member=member, stage=stage, displayed_T=display_t, B=batch, intervals=len(keys), updates=steps,
                         control_ms=1000 * ref / steps, candidate_ms=1000 * candidate / steps,
                         delta_ms_candidate_minus_control=1000 * (candidate - ref) / steps,
                         delta_ms_rounding_bound=200 * spans / steps, throughput_ratio=ref / candidate))
    return dict(matched=rows, control_only=len(a) - len(common), candidate_only=len(b) - len(common))


POLICY = re.compile(r'\[preflight\] Inkling2Mini [^\n]*?N_loc=(\d+) peak_hbm=[\d.]+GiB ckpt=(\d+) split_ckpt=(\d+)')


def effective_policy(text):
    records = POLICY.findall(text)
    if len(records) != 1:
        raise ValueError('expected one GPU preflight summary per run')
    tokens, checkpoint, split = map(int, records[0])
    mode = ('split' if split else 'standard') if checkpoint else 'none'
    return tokens, mode


def compare_logs(control, candidate):
    a, b = effective_policy(control), effective_policy(candidate)
    if a != b:
        raise ValueError(f'incomparable preflight geometry or checkpoint policy: {a} vs {b}')
    return dict(preflight_N_loc=a[0], checkpoint_policy=a[1], **compare(intervals(control), intervals(candidate)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('control', type=Path)
    p.add_argument('candidate', type=Path)
    args = p.parse_args()
    print(json.dumps(compare_logs(args.control.read_text(), args.candidate.read_text()), indent=2))
