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
SNAPSHOT = re.compile(
    r'\[prof_cuda_events m(\d+) stage=S(\d+) T=(\d+) B=(\d+)\] '
    r'fwd_trunk=([\d.]+)ms ce_mtp=([\d.]+)ms bwd=([\d.]+)ms opt=([\d.]+)ms total=([\d.]+)ms'
)
SNAPSHOT_FIELDS = ('fwd_trunk', 'ce_mtp', 'bwd', 'opt', 'total')


def snapshots(text):
    out = {}
    for m in SNAPSHOT.finditer(text):
        member, stage, tok, batch = map(int, m.groups()[:4])
        key = member, stage
        if key in out:
            raise ValueError('duplicate CUDA event snapshot')
        vals = dict(zip(SNAPSHOT_FIELDS, map(float, m.groups()[4:])))
        out[key] = (tok, batch), vals
    return out


def compare_snapshots(a, b):
    common = sorted(a.keys() & b.keys())
    rows = []
    for member, stage in common:
        shape_a, vals_a = a[member, stage]
        shape_b, vals_b = b[member, stage]
        if shape_a != shape_b:
            raise ValueError(f'incomparable stage geometry in CUDA event snapshot S{stage}: {shape_a} vs {shape_b}')
        tok, batch = shape_a
        # Single-step rank-0 CUDA event snapshot at stage_steps == 25, not a stage mean.
        rows.append(dict(
            member=member, stage=stage, T=tok, B=batch, stage_step=25,
            control_ms=vals_a, candidate_ms=vals_b,
            delta_ms_candidate_minus_control={k: vals_b[k] - vals_a[k] for k in SNAPSHOT_FIELDS},
        ))
    return dict(matched=rows, control_only=len(a) - len(common), candidate_only=len(b) - len(common))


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
    return dict(
        preflight_N_loc=a[0],
        checkpoint_policy=a[1],
        **compare(intervals(control), intervals(candidate)),
        cuda_event_snapshots=compare_snapshots(snapshots(control), snapshots(candidate)),
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('control', type=Path)
    p.add_argument('candidate', type=Path)
    args = p.parse_args()
    print(json.dumps(compare_logs(args.control.read_text(), args.candidate.read_text()), indent=2))
