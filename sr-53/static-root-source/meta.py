"""Compare the post-retokenization metadata slicer including proper subsets."""
import ast
import sys
from pathlib import Path
import numpy as np


def make(recipe):
    node, = [n for n in ast.walk(ast.parse((Path(recipe)/'train.py').read_text())) if isinstance(n,ast.FunctionDef) and n.name=='_slice_raw_meta']
    scope={'np':np}; exec(ast.unparse(node),scope); return scope


old,new=map(make,sys.argv[1:]); count=0
for n in (0,1,135):
    meta=(np.arange(n,dtype=np.int8),[f'r{i}' for i in range(n)],[f'i{i}' for i in range(n)])
    for indices in (np.arange(n),np.arange(0,n,2),np.array([],dtype=np.int64)):
        old.update(doc_indices=indices,src_offs=np.zeros((n,2))); new.update(doc_indices=indices,retok_stats={'n_total_docs':n})
        for scope in (old,new):
            fn=scope['_slice_raw_meta']; assert fn(None) is None; r=fn(meta)
            assert (r is meta)==(len(indices)==n)
            np.testing.assert_array_equal(r[0],meta[0][indices]); assert r[1:]==tuple([items[i] for i in indices] for items in meta[1:])
        count+=1
print(f'{count} paired metadata cases passed')
