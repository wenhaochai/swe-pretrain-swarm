"""Synthetic information-loss witness, not prevalence or model quality. Run with python -I."""
import ast
import hashlib
import json
from pathlib import Path

import numpy as np

source = Path('/opt/start/data_ref/train.py').read_bytes()
sha = hashlib.sha256(source).hexdigest()
assert sha == '7272462c6e34e9a8b8ab789c430c2ef7f4c40feb14978e3019f06e0cb2dd4437'
names = {'_pad_tail_2048', 'assemble_and_tag_bin_fast', 'build_dense_targets'}
functions = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name in names]
assert len(functions) == len(names)
ref = {'np': np}
exec(compile(ast.Module(body=functions, type_ignores=[]), 'pinned-v1-packing', 'exec'), ref)


def packed(previous_role, sf, target_role):
    ids = np.arange(10, 18)
    roles = np.array([0, 0, 0, 0, 7, 7, 0, 0], np.uint8)
    roles[3:5] = previous_role, target_role
    # Identical token IDs are intentional. Role metadata, not token identity, defines this label.
    i, c, e = ref['assemble_and_tag_bin_fast'](ids, roles, [(0, 0, len(ids), sf)], 8, 0, 99)
    t, ct, valid = ref['build_dense_targets'](i[None], c[None], e[None], 99)
    assert valid[3] and ct[3] == roles[4] and t[3] == ids[4]
    onset = roles[4] in (6, 7) and roles[3] not in (6, 7)
    return (i,c,e,t,ct,valid), bool(onset)


cases = 0
for target in [6, 7]:
    for prior in [6, 7]:
        a, a_on = packed(0, 4, target)
        b, b_on = packed(prior, 4, target)
        assert a_on and not b_on and all(np.array_equal(i,j) for i,j in zip(a,b))
        # Negative control: with no warmup the source-role difference survives packing.
        c, _ = packed(0, 0, target)
        d, _ = packed(prior, 0, target)
        assert c[1][3] != d[1][3]
        cases += 1
print(json.dumps({'reference_train_sha256': sha, 'role_pairs': cases, 'identical_packed_but_different_onset': cases,
                  'unmasked_negative_controls': cases, 'data_or_gpu_used': False}))
