"""Train-only per-window subword regularization on lexical BPE rows."""
import numpy as np


class CoherentSplit:
    def __init__(self, ranks, vocab_size, probability):
        self.left = np.full(vocab_size, -1, dtype=np.int32)
        self.right = self.left.copy()
        self.family = np.zeros(vocab_size, dtype=np.uint64)
        self.cut = int(probability * 2**32)
        # Pick one decomposition shared by the bare and spaced spellings when
        # both exist. Never split special tokens, structural syntax, or UTF-8.
        for word, idx in ranks.items():
            if len(word) < 4 or not word.isalpha():
                continue
            spaced = b' ' + word
            forms = [word, spaced] if spaced in ranks else [word]
            choices = []
            for j in range(1, len(word)):
                right = ranks.get(word[j:])
                left = [ranks.get(f[:-len(word)+j]) for f in forms]
                if right is not None and all(x is not None for x in left):
                    choices.append((max(right, *left), abs(2*j-len(word)), j))
            if not choices:
                continue
            j = min(choices)[2]
            for form in forms:
                i = ranks[form]
                self.left[i] = ranks[form[:-len(word)+j]]
                self.right[i] = ranks[word[j:]]
                self.family[i] = idx

    def expand(self, ids, cats, eligible, salt):
        # Stateless type selection: repetitions stay aligned within a segment,
        # independent of whether they occurred in arguments, thinking or tools.
        z = self.family[ids] + np.uint64(salt & 0xffffffffffffffff)
        z = (z ^ (z >> 30)) * np.uint64(0xbf58476d1ce4e5b9)
        z = (z ^ (z >> 27)) * np.uint64(0x94d049bb133111eb)
        selected = (self.left[ids] >= 0) & (((z ^ (z >> 31)) >> 32) < self.cut)
        ix = np.flatnonzero(selected)
        if not len(ix):
            return ids, cats, eligible
        # Right-align the crop: no lost end-of-document marker, no inter-document
        # transitions, and do not fabricate an EOS. Each child inherits its role.
        owner = np.repeat(np.arange(len(ids)), 1 + selected)
        out = ids[owner]
        start = ix + np.arange(len(ix))
        out[start] = self.left[ids[ix]]
        out[start+1] = self.right[ids[ix]]
        owner = owner[len(ix):]
        return out[len(ix):], cats[owner], eligible[owner]
