"""Strict primary-only split. No corpus-derived constants or persistent input cache."""
from collections import Counter
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import re

import numpy as np


def repo_key(value):
    # Same slug validation/canonicalization as the native-extra pilot c68b63ee
    # (canon_repo_key from sr-34 ea66ba7a). Do not infer keys from prompts.
    if not isinstance(value, str) or not re.fullmatch(r'[\w.-]+(?:/[\w.-]+)?', value.strip(), re.ASCII):
        return ''
    slug = value.strip().lower().removesuffix('.git')
    slug = re.sub(r'__\d+(?:\.\d+)*$', '', slug)
    return re.sub(r'/+|__', '_', slug).strip('_')


@dataclass(frozen=True)
class PrimarySplit:
    ids: tuple
    repos: tuple
    instances: tuple
    resolved: tuple
    held_repos: frozenset

    @property
    def fit(self):
        return [i for i, repo in enumerate(self.repos) if repo not in self.held_repos]

    def project(self, doc_indices):
        """doc_indices[retok_id] = source_id; require a full bijection."""
        idx = np.asarray(doc_indices)
        n = len(self.ids)
        if idx.shape != (n,) or idx.dtype.kind not in 'iu' or not np.array_equal(np.sort(idx), np.arange(n)):
            raise ValueError('incomplete or invalid source/retokenized mapping')
        inverse = np.empty(n, dtype=np.int64)
        inverse[idx] = np.arange(n)
        # Keep source order for seeded fit-only operations even if layout changes.
        fit = self.fit
        held = [i for i, repo in enumerate(self.repos) if repo in self.held_repos]
        meta = (np.asarray(self.resolved, dtype=np.int8)[fit], [self.repos[i] for i in fit],
                [self.instances[i] for i in fit])
        return inverse, inverse[fit], inverse[held], meta


def freeze(train_dir, toks, offs, decoder, seed, target_docs, min_repos=0):
    """Stream one canonical sessions file once; compare every row with its packed source span."""
    train = Path(train_dir).absolute()
    if train.name != 'train' or any((train / f).resolve() != train / f for f in
                                    ('sessions.jsonl.gz', 'tokens.bin', 'offsets.npy')):
        raise ValueError('strict input must be canonical primary train files')
    if (target_docs <= 0 or min_repos < 0 or not len(offs) or offs.dtype.kind not in 'iu' or offs.shape != (len(offs), 2)
            or offs[0, 0] != 0 or offs[-1, 1] != len(toks) or np.any(offs[:, 1] <= offs[:, 0])
            or not np.array_equal(offs[:-1, 1], offs[1:, 0])):
        raise ValueError('invalid source offsets or holdout target')
    ids, repos, instances, resolved = [], [], [], []
    with gzip.open(train / 'sessions.jsonl.gz', 'rb') as rows:
        for i, line in enumerate(rows):
            row = json.loads(line)
            keys = {repo_key(row[k]) for k in ('repo', 'repo_key') if row.get(k) is not None}
            if (i >= len(offs) or len(keys) != 1 or '' in keys or row.get('split', 'train') != 'train'
                    or any(not isinstance(row.get(k), str) or not row[k].strip() for k in ('id', 'instance_id', 'text'))
                    or type(row.get('resolved')) not in (int, bool) or row['resolved'] not in (0, 1)):
                raise ValueError(f'invalid primary metadata at source row {i}')
            lo, hi = map(int, offs[i])
            # Packed source is exactly the rendered UTF-8 followed by synthetic EOS.
            if (toks[lo] != decoder.bos_id or toks[hi-1] != decoder.eos_id
                    or decoder._packed.text(toks[lo:hi-1], errors='strict') != row['text']):
                raise ValueError(f'sessions/token alignment mismatch at source row {i}')
            ids.append(row['id'])
            repos.append(keys.pop())
            instances.append(row['instance_id'])
            resolved.append(row['resolved'])
    if len(ids) != len(offs) or len(set(ids)) != len(ids):
        raise ValueError('missing or duplicate primary session identity')
    counts = Counter(repos)
    ordered = sorted(counts, key=lambda r: (hashlib.sha256(f'primary-v1:{seed}:{r}'.encode()).digest(), r))
    held, n = set(), 0
    for repo in ordered[:-1]:  # never consume the last fit repo
        held.add(repo)
        n += counts[repo]
        if n >= target_docs and len(held) >= min_repos:
            break
    if n < target_docs or len(held) < min_repos:
        raise ValueError('insufficient disjoint repositories for requested holdout')
    return PrimarySplit(tuple(ids), tuple(repos), tuple(instances), tuple(resolved), frozenset(held))


def coverage(ids, cats, byte_lens, extent):
    if cats[-1] != 0:  # reject the legacy headerless fallback
        return 0, 0
    sl = slice(1, extent)
    mask = (cats[sl] == 6) | (cats[sl] == 7)
    return int(mask.sum()), int(byte_lens[ids[sl][mask]].sum())


def eval_panel(split, held_retok, doc_indices, offs, toks, cats, byte_lens, seq_len, windows):
    """First source-order doc per frozen repo with >=8 scored arg tokens and positive bytes.

    Union of novel target positions over the evaluator's consecutive half-stride windows.
    Token zero is input-only. Never substitute a fit doc, another repo, or a dummy score.
    """
    panel = {}
    extent = seq_len + (windows - 1) * max(1, seq_len // 2)
    lengths = np.asarray(byte_lens)
    for d in held_retok:
        repo = split.repos[doc_indices[d]]
        if repo in panel:
            continue
        lo, hi = map(int, offs[d])
        n, b = coverage(toks[lo:hi], cats[lo:hi], lengths, extent)
        if n >= 8 and b > 0:
            panel[repo] = int(d)
    if panel.keys() != split.held_repos:
        raise ValueError('missing scored argument coverage for frozen holdout repositories')
    return list(panel.values())
