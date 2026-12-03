"""Replicate the fixed-anchor contrast on 96 new native TRAIN rows."""
import hashlib
import importlib.util
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('anchor_trial',HERE.parent/'fixed-x0-mlp-transfer/run.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
previous_select=a.select


def select(n):
    old=np.random.default_rng(4912).choice(n,96,replace=False)
    with patch.object(a,'HERE',HERE.parent/'fixed-x0-mlp-transfer'):
        prior=previous_select(n)
    used=np.union1d(old,prior);assert len(used)==192
    rows=np.random.default_rng(4973).choice(np.setdiff1d(np.arange(n),used),96,replace=False)
    assert not np.intersect1d(rows,used).size
    print('ordered session hash',hashlib.sha256(rows.astype('<i8').tobytes()).hexdigest(),flush=True)
    return rows


if __name__=='__main__':
    with patch.object(a,'select',select),patch.object(a,'HERE',HERE):
        a.main()
