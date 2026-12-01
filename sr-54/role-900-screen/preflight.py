"""Offline recipe comparison. Read archive members as bytes, never extract or execute."""
import hashlib
import io
from pathlib import Path
import sys
import tarfile

HERE = Path(__file__).resolve().parent
BASE = set('cuda_kernels.py fit_pointer.py model.py optim_zero1.py pointer.py source_bytes.py train.py triton_kernels.py'.split())
EXTRA = 'atomic_tagger.py'
CAP = 64 << 20


def members(data, names):
    if len(data) > CAP: raise ValueError('archive cap')
    result = {}; total = 0
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as tf:
        for entry in tf:
            total += entry.size
            if entry.name not in names or entry.name in result or not entry.isfile() or total > CAP:
                raise ValueError('unexpected archive member')
            result[entry.name] = tf.extractfile(entry).read()
    if result.keys() != names: raise ValueError('missing source')
    return result


def compare(parent, candidate):
    if parent.keys() != BASE or candidate.keys() != BASE | {EXTRA}: raise ValueError('wrong files')
    if any(parent[k] != candidate[k] for k in BASE - {'train.py'}): raise ValueError('unrelated source changed')
    expected = parent['train.py']
    for old, new in [(b'import optim_zero1 as OZ\n', b'import optim_zero1 as OZ\nfrom atomic_tagger import AtomicThinkMixin\n'),
                     (b'class ToolArgsTokenTagger:', b'class BaseTagger:'),
                     (b'def pretag_corpus_parallel(', b'class ToolArgsTokenTagger(AtomicThinkMixin, BaseTagger):\n    pass\n\n\ndef pretag_corpus_parallel(')]:
        if expected.count(old) != 1: raise ValueError('ambiguous integration')
        expected = expected.replace(old,new)
    if candidate['train.py'] != expected: raise ValueError('unexpected trainer change')
    if hashlib.sha256(candidate[EXTRA]).hexdigest() != '9565e0464d979738dced604cbf3027bfec0e822eb2ec790a8204652c4c2e971a': raise ValueError('tagger changed')


def main(p, c):
    arms = []
    for path, recipe, names, sha in [(p,'source-decode',BASE,'2eeb48ea6fe4f748d5b7274fe0b6882a911a5387d2b5022821bf5ddc70b5e27b'),
                                      (c,'full-role-setup',BASE | {EXTRA},'6790a13481941450f51581303cf1ee28f0b00f48afe09d457dcf30e6f1efed46')]:
        data = Path(path).read_bytes(); assert hashlib.sha256(data).hexdigest() == sha
        files = members(data,names)
        assert all(v == (HERE.parent/recipe/'recipe'/k).read_bytes() for k,v in files.items()); arms.append(files)
    compare(*arms)
    for key in ('train.py','model.py',EXTRA,'unrelated.py'):
        altered = arms[1].copy(); altered[key] = altered.get(key,b'') + b'\n'
        try: compare(arms[0],altered)
        except ValueError: continue
        raise AssertionError(key)
    print('Exact official parent and candidate archives; seven unchanged sources, three trainer edits, pinned tagger. Four negative controls rejected.')


if __name__ == '__main__': main(*sys.argv[1:])
