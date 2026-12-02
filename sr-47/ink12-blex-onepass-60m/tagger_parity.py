"""Compare training labels on identical ids; never save tokens, tables or fitted weights."""
import ast
import hashlib
import os
import subprocess
import sys
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'RAYON_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
sys.path.insert(0, str(Path(__file__).resolve().parent / 'recipe'))
import numpy as np
import torch
import train as tr


def reference(forum):
    # Use the scored class, not the similarly named, later optimized base class.
    source = subprocess.check_output(['git', '-C', forum, 'show',
        'e8e07e48:sr-69/exp05-inkling-equal-steps/train.py'])
    if hashlib.sha256(source).hexdigest() != '5fecbfb2d8ceea46f8f6e1aefeb94a6f7143528e97d48c701444bd4fd427b8dc':
        raise ValueError('source differs from auto/293')
    tree = ast.parse(source)
    tree.body = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ToolArgsTokenTagger' or
                 isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and
                 n.targets[0].id in {'THINK_B','TOOL_B','ARGS_B'}]
    scope = dict(vars(tr))
    exec(compile(tree, 'auto293-tagger', 'exec'), scope)
    return scope['ToolArgsTokenTagger']


if __name__ == '__main__':
    torch.set_num_threads(1)
    ref_class = reference(sys.argv[1])
    src, offs = tr.load_source_tokens('/data/train')
    dec = tr.SourceDecoder('/data/tokenizer/tokenizer.json')
    tok = tr.fit_copy_tokenizer(src, offs, dec, target_vocab=32768, fit_docs=2800, seed=0)
    ref, fast = ref_class(tok), tr.ToolArgsTokenTagger(tok)
    assert ref.enabled and fast.enabled
    confusion = np.zeros((9, 9), dtype=np.int64)
    docs_differ = 0
    indices = np.random.default_rng(472026).choice(len(offs), 256, replace=False)
    for idx in indices:
        text, bos, eos = dec.decode_body(src, *map(int, offs[idx]))
        ids = np.asarray(([tok.bos_id] if bos else []) + tok.encode(text), dtype=np.int64)
        size = len(ids) + int(eos)
        a, b = (tagger.tag_session_slice(ids, 0, size) for tagger in (ref, fast))
        assert a.shape == b.shape == (size,)
        docs_differ += not np.array_equal(a, b)
        confusion += np.bincount(9*a.astype(np.int64)+b, minlength=81).reshape(9, 9)
    print('sessions', len(indices), 'sessions_differing', docs_differ, 'labels', confusion.sum(),
          'mismatches', confusion.sum()-confusion.trace(), 'reference_counts', confusion.sum(1).tolist(),
          'mismatch_cells', [(i,j,int(confusion[i,j])) for i,j in zip(*np.nonzero(confusion)) if i!=j])
