"""Read fixed TRAIN identities only. Emit aggregate structural counts, never examples."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'native-extra-d64-quality'))
from identity import repo, signature, words

USER = '<|start_header_id|>user<|end_header_id|>'
END = '<|eot_id|>'
TEMPLATES = {'issue': ('--- BEGIN ISSUE ---', '--- END ISSUE ---'),
             'issue_xml': ('<issue_description>', '</issue_description>'),
             'pr_xml': ('<pr_description>', '</pr_description>')}
PANEL_SHA = 'aa7c4cb94e186ad412da7df423f50ef55c1555bb07dd5746444707316f54ff7e'
FIT_SHA = 'f866c0aea13de0a685887c71492cbe1501aa45e76dff0b2e88adbd6cf9e57bf6'


def shape(prompt):
    """Marker order within each family: O=open, C=close; no prompt bytes returned."""
    parts = []
    for name, (op, cl) in TEMPLATES.items():
        seq = ''.join('O' if marker == op else 'C' for marker in
                      re.findall(re.escape(op) + '|' + re.escape(cl), prompt))
        if seq:
            parts.append(name + ':' + seq)
    return '+'.join(parts) or 'none'


def held_exclusion_keys(row):
    """Deny-side prototype ONLY: never decides admission or converts a failed gate to a pass."""
    repo(row)
    if not row.get('instance_id') or not row.get('id'):
        raise ValueError('incomplete primary identity')
    text = row['text']
    prefix, user, rest = text.partition(USER)
    prompt, end, tail = rest.partition(END)
    if not user or not end or '<|start_header_id|>' in prompt:
        raise ValueError('invalid first user turn')
    op, cl = TEMPLATES['issue_xml']
    if shape(prompt) != 'issue_xml:OCOOO':
        raise ValueError('not the measured topology')
    # First two markers must each occupy a whole line. Each later opener must
    # sit within a line, with non-whitespace on BOTH sides. No alternative
    # family, nested opener, stray closer or second standalone block allowed.
    matches = list(re.finditer(re.escape(op) + '|' + re.escape(cl), prompt))
    for i, m in enumerate(matches):
        left = prompt[:m.start()].rsplit('\n', 1)[-1].strip()
        right = prompt[m.end():].split('\n', 1)[0].strip()
        if (i < 2 and (left or right)) or (i >= 2 and not (left and right)):
            raise ValueError('unsupported marker placement')
    # Reuse the frozen normalization, ID validation, whole-body and span
    # construction. Only ignore the three inline references on the deny side.
    stop = matches[1].end()
    shadow = prefix + user + prompt[:stop] + prompt[stop:].replace(op, '') + end + tail
    keys = {k for k in signature(dict(row, text=shadow)) if k[0] not in {'prompt', 'text'}}
    return keys | {('prompt', hashlib.sha256(words(prompt).encode()).hexdigest()),
                   ('text', hashlib.sha256(text.encode()).hexdigest())}


def fixed_rows():
    import numpy as np
    root = Path('/data/train')
    panel = HERE.parent / 'inkling2-unloop-nextt-ablation/panel.json'
    fit_path = Path('/workspace/q51-vocab-transfer/fixture/train/offsets.npy')
    for path, digest in [(panel, PANEL_SHA), (fit_path, FIT_SHA)]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError('fixed input mismatch')
    manifest = json.loads(panel.read_bytes())
    full = np.load(root / 'offsets.npy', allow_pickle=False)
    offsets = np.load(fit_path, allow_pickle=False)
    ids = np.searchsorted(full[:, 0], offsets[:, 0]); fit = set(ids.tolist())
    held = dict(zip(manifest['eval_ids'], manifest['repo_keys'], strict=True))
    if (not np.array_equal(full[ids], offsets) or len(fit) != 1024 or len(held) != 48
            or not fit.isdisjoint(held)):
        raise ValueError('fixed population mismatch')
    wanted = fit.union(held)
    last = max(wanted)
    with gzip.open(root / 'sessions.jsonl.gz', 'rb') as stream:
        for i, raw in enumerate(stream):
            if i in wanted:
                row = json.loads(raw)
                if i in held and row['repo_key'] != held[i]:
                    raise ValueError('held repository mismatch')
                yield ('held' if i in held else 'fit'), row
            if i == last:
                break


def measure():
    counts = {s: defaultdict(Counter) for s in ('fit', 'held')}
    keys = {'fit': [], 'held': []}
    first = None
    for split, row in fixed_rows():
        c = counts[split]
        r = repo(row)
        prompt = row['text'].partition(USER)[2].partition(END)[0]
        boundary = shape(prompt)
        try:
            sig = signature(row)
            if not row.get('instance_id') or not row.get('id'):
                raise ValueError('incomplete primary identity')
        except ValueError as e:
            status = str(e)
            if status not in {'ambiguous first-user issue boundary', 'unrecognized first-user issue template',
                              'invalid task metadata', 'no complete first user turn', 'incomplete primary identity'}:
                raise
            if first is None:
                first = dict(split=split, status=status, shape=boundary)
            sig = set()
            if split == 'held' and status == 'ambiguous first-user issue boundary':
                try:
                    sig = held_exclusion_keys(row)
                except ValueError:
                    c['exclusion_only']['unsupported'] += 1
                else:
                    c['exclusion_only']['bounded_pair_then_three_inline_openers'] += 1
        else:
            status = 'ok'
        c['original_gate'][status] += 1
        c['structure'][status + ' / ' + boundary] += 1
        keys[split].append((r, sig))
    if [len(keys[s]) for s in ('fit', 'held')] != [1024, 48]:
        raise ValueError('incomplete stream')
    deny = set().union(*(s for _, s in keys['held']))
    held_repos = {r for r,_ in keys['held']}
    collisions = Counter()
    for r, sig in keys['fit']:
        kinds = {k for k, _ in sig & deny}
        collisions.update(kinds)
        collisions['any_key'] += bool(kinds)
        collisions['repo'] += r in held_repos
    return dict(original_first_failure=first, counts=counts,
                fit_rows_colliding_with_held_deny_prototype=collisions,
                held_unique_deny_keys=Counter(k for k,_ in deny),
                historical_quality_claim=False, panel_sha256=PANEL_SHA, fixture_sha256=FIT_SHA,
                distinct_repos={k:len({r for r,_ in v}) for k,v in keys.items()})


if __name__ == '__main__':
    print(json.dumps(measure(), indent=2, sort_keys=True))
