"""Bounded offline induction of contextual token edits; no tokenizer or corpus I/O.

add() expects 1-D integer sequences and a hashable, stable repository identity.
Oversized fields or unmatched middles are skipped, not truncated. Context radii
are 1 and 3, with explicit field boundaries. Generalized patterns use Baker-like
parameterized matching: class, order and equality of lexical tokens all matter.
Each learned action is one non-recursive splice in ORIGINAL token coordinates.
Weights rank positive evidence; they are not probabilities or error reductions.
"""
from collections import OrderedDict
from difflib import SequenceMatcher
import gzip
import hashlib
import json
import math

import numpy as np


_FIELD = 8192
_DIFF = 384
_SPAN = 8
_EDITS = 16
_SINGLE = 32768
_SUPPORTED = 8192
_REPOS = 8
_FANOUT = 16
_HITS = 12000
_OUTPUT = 1500
_BOS, _EOS = -1, -2


def _vocab(canonical):
    c = np.asarray(canonical)
    if c.ndim != 1 or c.dtype.kind not in 'iu':
        raise ValueError('canonical must be a one-dimensional integer array')
    c = c.astype('<i8', copy=True)
    if np.any((c < len(c)) & (c != np.arange(len(c)))):
        raise ValueError('canonical entries must be identity or lexical classes')
    return c, hashlib.sha256(c.tobytes()).hexdigest()


def _tokens(seq, v):
    if len(seq) > _FIELD:
        return None
    a = np.asarray(seq)
    if a.ndim != 1 or (a.size and (a.dtype.kind not in 'iu' or
                                    a.min().item() < 0 or a.max().item() >= v)):
        raise ValueError('expected a one-dimensional sequence of vocabulary ids')
    return a.tolist()


def _symbol(token, pos, first, c):
    if token >= 0:
        cls = int(c[token])
        if cls >= len(c):
            # Distinguish two different variables of the same class from a
            # repeated occurrence of the first. BOS and EOS reserve -1,-2.
            start = first.setdefault(token, pos)
            return cls if start == pos else -3 - start
    return token


def _rules(a, b, lo, hi, start, end, c):
    # Inputs include one sentinel on each end; offsets here include the BOS.
    rhs = tuple(b[start:end])
    neighborhood = a[max(0, lo-3):hi+3]
    copies = {t for t in rhs if c[t] >= len(c) and t in neighborhood}
    for radius in (1, 3):
        left = a[max(0, lo-radius):lo]
        right = a[hi:hi+radius]
        if left != b[max(0, start-radius):start] or right != b[end:end+radius]:
            continue  # adjacent changed context is not evidence for this rule
        raw = tuple(left + a[lo:hi] + right)
        if not copies.issubset(raw):
            continue  # don't memorize a copied name after dropping its binder
        yield (0, len(left), hi-lo, raw, rhs)
        first = {}
        pat = tuple(_symbol(t, i, first, c) for i, t in enumerate(raw))
        if first:
            action = tuple(-1-first[t] if t in first else t for t in rhs)
            yield (1, len(left), hi-lo, pat, action)


class RuleMiner:
    def __init__(self, canonical: np.ndarray):
        self._c, self._sig = _vocab(canonical)
        self._single = OrderedDict()
        self._supported = OrderedDict()

    def _vote(self, key, repo):
        votes = self._supported.get(key)
        if votes is not None:
            if len(votes) < _REPOS and repo not in votes:
                votes.add(repo)
                self._supported.move_to_end(key)
            return
        prior = self._single.get(key)
        if prior is None:
            if len(self._single) == _SINGLE:
                self._single.popitem(last=False)
            self._single[key] = repo
        elif prior != repo:
            del self._single[key]
            if len(self._supported) == _SUPPORTED:
                self._supported.popitem(last=False)
            self._supported[key] = {prior, repo}

    def add(self, old_ids, new_ids, repo_id):
        """Collect bounded candidate rules; repeats in one repo add no votes."""
        if len(old_ids) > _FIELD or len(new_ids) > _FIELD:
            return
        a = _tokens(old_ids, len(self._c))
        b = _tokens(new_ids, len(self._c))
        if a == b:
            return
        p, i, j = 0, len(a), len(b)
        while p < min(i, j) and a[p] == b[p]:
            p += 1
        while i > p and j > p and a[i-1] == b[j-1]:
            i -= 1
            j -= 1
        if max(i-p, j-p) > _DIFF:
            return
        changes = [op for op in SequenceMatcher(None, a[p:i], b[p:j], autojunk=False)
                   .get_opcodes() if op[0] != 'equal']
        if len(changes) > _EDITS:
            return
        a, b = [_BOS, *a, _EOS], [_BOS, *b, _EOS]
        k = p + 1
        # Retain fixed-size repo fingerprints, not possibly large caller objects.
        # A hash collision undercounts distinct repos, never adds a witness.
        repo = hash(repo_id)
        for _, lo, hi, start, end in changes:
            if max(hi-lo, end-start) <= _SPAN:
                for rule in _rules(a, b, lo+k, hi+k, start+k, end+k, self._c):
                    self._vote(rule, repo)

    def finish(self, path):
        """Write only rules witnessed in at least two distinct repositories."""
        with gzip.open(path, 'wt', encoding='ascii') as f:
            f.write(json.dumps(['edit-rules-1', self._sig]) + '\n')
            for rule, votes in self._supported.items():
                f.write(json.dumps((*rule, len(votes)), separators=(',', ':')) + '\n')


class RuleBook:
    def __init__(self, path, canonical):
        self._c, sig = _vocab(canonical)
        self._roots = ({}, {})
        # Trie terminals (None) carry alternatives. Cap ambiguous fanout only
        # after ranking, so file order doesn't determine which actions survive.
        terminals = []
        with gzip.open(path, 'rt', encoding='ascii') as f:
            if json.loads(f.readline(200)) != ['edit-rules-1', sig]:
                raise ValueError('rule version or canonical vocabulary mismatch')
            for n, line in enumerate(iter(lambda: f.readline(1024), '')):
                if n >= _SUPPORTED:
                    raise ValueError('too many rules')
                mode, left, width, pat, action, votes = json.loads(line)
                node = self._roots[mode]
                for t in pat:
                    node = node.setdefault(t, {})
                if None not in node:
                    terminals.append(node.setdefault(None, []))
                weight = math.log2(1 + votes) * (1 + 0.04*len(pat) + 0.1*(not mode))
                node[None].append((weight, left, width, tuple(action)))
        for items in terminals:
            items.sort(reverse=True)
            del items[_FANOUT:]

    def proposals(self, old_ids):
        """Rank unique (lo, hi, replacement, weight) edits without applying any."""
        raw = _tokens(old_ids, len(self._c))
        if raw is None:
            return []
        a = [_BOS, *raw, _EOS]
        found = {}
        hits = 0
        for i in range(len(a)):
            if hits >= _HITS:
                break
            for mode, node in enumerate(self._roots):
                first = {}
                for j in range(i, min(i+_SPAN+6, len(a))):
                    t = a[j]
                    node = node.get(_symbol(t, j-i, first, self._c) if mode else t)
                    if node is None:
                        break
                    for w, left, width, action in node.get(None, ()):
                        lo = i+left-1  # subtract BOS to obtain original coordinates
                        repl = tuple(a[i-1-t] if t < 0 else t for t in action)
                        key = (lo, lo+width, repl)
                        hits += 1
                        if tuple(a[i+left:i+left+width]) != repl and w > found.get(key, 0):
                            found[key] = w
        ranked = sorted(found.items(), key=lambda item: -item[1])[:_OUTPUT]
        return [(*key, w) for key, w in ranked]
