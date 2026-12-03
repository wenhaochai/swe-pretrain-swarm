"""NumPy job-4 Hydra lookup indices. Run as a script for synthetic CPU parity."""
import math
import operator
from functools import lru_cache
from pathlib import Path

import numpy as np


_MULT = ((1000003, 999983), (1300021, 1299989),
         (1600033, 1599997, 1599991), (1900009, 1899997, 1899991))


def keys(ids, eos, pad):
    """One unflattened window: return int64 current, lag1+1, lag2+1.

    Missing lags are pad+1. EOS belongs to the document it terminates.
    """
    cur = np.asarray(ids, dtype=np.int64)
    if cur.ndim != 1:
        raise ValueError('keys expects one 1-D window')
    lag1 = np.full_like(cur, pad + 1)
    lag2 = lag1.copy()
    keep = cur[:-1] != eos
    np.add(cur[:-1], 1, out=lag1[1:], where=keep)
    np.add(cur[:-2], 1, out=lag2[2:], where=keep[:-1] & keep[1:])
    return cur, lag1, lag2


@lru_cache(maxsize=32)
def _sizes(ceiling):
    if ceiling < 7:
        raise ValueError('row ceiling must be at least 7')
    sizes = []
    for n in range(ceiling, 1, -1):
        if all(n % d for d in range(2, math.isqrt(n) + 1)):
            sizes.append(n)
            if len(sizes) == 4:
                return tuple(sizes)


def rows(cur, l1, l2, nrows):
    """Return four int64 index vectors: bigram 0/1 then trigram 0/1.

    nrows is a production row ceiling or four actual table sizes in order.
    l1 and l2 already include +1, as returned by keys().
    """
    try:
        ceiling = operator.index(nrows)
    except TypeError:
        sizes = tuple(map(operator.index, nrows))
        if len(sizes) != 4 or min(sizes) <= 0:
            raise ValueError('expected four positive per-table sizes')
    else:
        sizes = _sizes(ceiling)
    cur, l1, l2 = (np.asarray(x, dtype=np.int64) for x in (cur, l1, l2))
    if cur.ndim != 1 or not cur.shape == l1.shape == l2.shape:
        raise ValueError('expected three equal-length vectors')
    out = []
    for mult, size in zip(_MULT, sizes):
        h = cur * mult[0] + l1 * mult[1]
        if len(mult) == 3:
            h += l2 * mult[2]
        out.append(h % size)
    return out


def _reference():
    """Load only selected CPU definitions from the authenticated archive, not its imports."""
    import ast
    import hashlib
    import io
    import json
    import subprocess
    import tarfile
    import torch
    import torch.nn.functional as F

    workspace = Path(__file__).resolve().parent.parent
    commit = '6570f2b9e501c2f1f57310bc8022728b64aeefa9'
    prefix = 'sr-46/inkling2-hydra-unloop-60m/'
    def blob(name):
        return subprocess.check_output(['git', '--git-dir=/shared/forum.git', 'show',
                                        f'{commit}:{prefix}{name}'])
    receipt = json.loads((workspace / 'job4-hydra-call.json').read_text())
    dispatch = (workspace / 'job4-hydra-call.started').read_text().split()
    if receipt['code'] != 0 or json.loads(receipt['stdout'])['job'] != 4 or dispatch[:2] != ['Dispatching', commit[:8]]:
        raise RuntimeError('job 4 receipt or dispatch mismatch')
    archive = (workspace / 'inkling2-hydra-unloop-60m.tar.gz').read_bytes()
    digest = hashlib.sha256(archive).hexdigest()
    if digest != json.loads(blob('attempt.json'))['submission_sha256']:
        raise RuntimeError('archive digest differs from submission')
    with tarfile.open(fileobj=io.BytesIO(archive), mode='r:gz') as tar:
        source = tar.extractfile('model.py').read()
    if source != blob('model.py'):
        raise RuntimeError('archive model differs from dispatched commit')

    names = {'_hydra_read', 'doc_boundaries', 'build_doc_meta', 'doc_boundaries_and_pos_np',
             'EosHydraNgramMemory', 'unweighted_rms_norm_f32'}
    nodes = [n for n in ast.parse(source).body if getattr(n, 'name', None) in names or
             (isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == '_HYDRA_MULT')]
    ns = dict(torch=torch, F=F, nn=torch.nn, math=math, np=np, EOS_ID=128001)
    exec(compile(ast.Module(nodes, type_ignores=[]), 'job4/model.py', 'exec'), ns)
    return ns, dict(job=4, commit=commit, archive_sha256=digest,
                    model_sha256=hashlib.sha256(source).hexdigest())


def test_parity():
    import torch
    import torch.nn.functional as F
    from unittest.mock import patch

    ref, provenance = _reference()
    torch.set_num_threads(1)
    eos, pad = 32758, 32768
    rng = np.random.default_rng(46)
    batches = [np.empty((1, 0), dtype=np.int64), [[0]], [[eos]], [[0, eos]],
               [[eos, eos, 0, 7, eos, 1], [2, 3, eos, 0, 5, eos]],
               [[pad-1, 0, 1], [2, 3, 4]]]
    random_ids = rng.integers(0, pad, (8, 257))
    random_ids[rng.random(random_ids.shape) < .16] = eos
    batches.append(random_ids)
    ceilings = (7, 2048, 4096, 8192)
    checked = masks = windows = tokens = 0
    sizes = {}
    for ceiling in ceilings:
        mem = ref['EosHydraNgramMemory'](dict(ngram_rows=ceiling, ngram_dim=4,
                                             hidden=1, vocab=pad, eps=1e-6))
        weights = [t.weight for t in mem.tables]
        actual = [w.shape[0] for w in weights]
        np.testing.assert_array_equal(actual, _sizes(ceiling))
        sizes[str(ceiling)] = actual
        for batch in batches:
            arr = np.asarray(batch, dtype=np.int64)
            ids = torch.tensor(arr)
            cu, mx = ref['doc_boundaries'](ids, eos)
            cu_np, mx_np, *_ = ref['doc_boundaries_and_pos_np'](arr, eos)
            np.testing.assert_array_equal(cu, cu_np)
            np.testing.assert_equal(mx, mx_np)
            _, _, _, same1, same2, _ = ref['build_doc_meta'](cu, ids.numel(), 8192, .1)
            # Independently reset NumPy at each window, but pass flattened batch to production.
            k = [np.concatenate(col) for col in zip(*(keys(w, eos, pad) for w in arr))]
            np.testing.assert_array_equal(k[0], arr.ravel())
            for lag, same in ((1, same1), (2, same2)):
                mask = np.zeros(ids.numel(), dtype=bool)
                mask[lag:] = same.flatten().numpy()
                np.testing.assert_array_equal(k[lag] != pad+1, mask)
                masks += len(mask)
            with patch.object(F, 'embedding', wraps=F.embedding) as calls, torch.no_grad():
                ref['_hydra_read'](ids.flatten(), same1, same2, weights, mem.ngram_proj.weight,
                                   pad, mem.eps, torch.float32)
            if calls.call_count != 4:
                raise AssertionError('expected four embedding reads')
            for head, (a, b, call) in enumerate(zip(rows(*k, ceiling), rows(*k, actual), calls.call_args_list)):
                if call.args[1] is not weights[head] or a.dtype != np.int64:
                    raise AssertionError('table order or index dtype mismatch')
                np.testing.assert_array_equal(a, b)
                np.testing.assert_array_equal(a, call.args[0].numpy())
                checked += len(a)
            if ceiling == ceilings[0]:
                windows += len(arr)
                tokens += arr.size
    return dict(passed=True, reference='CPU eager job4 embedding arguments', source=provenance,
                synthetic_batches=len(batches), synthetic_windows=windows, synthetic_tokens=tokens,
                seed=46, table_sizes=sizes, row_indices_compared=checked, mask_bits_compared=masks,
                row_mismatches=0, mask_mismatches=0)


if __name__ == '__main__':
    import json
    result = json.dumps(test_parity(), indent=2) + '\n'
    Path(__file__).resolve().with_name('parity.json').write_text(result)
    print(result, end='')
