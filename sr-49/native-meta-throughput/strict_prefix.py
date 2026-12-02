"""Diagnostic only: apply the unchanged staged extra guard to a bounded prefix.
The exact functions are loaded from source (no importing/executing its trainer).
Run with python -I strict_prefix.py /path/to/extra_slot.py; no raw rows emitted.
"""
import ast
import collections
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

names = {'_canon','_repo','_pairs','_row','_prompt'}
tree = ast.parse(Path(sys.argv[1]).read_text())
parts = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
assert len(parts) == len(names)
ctx = dict(re=re, json=json, hashlib=hashlib)
for node in tree.body:
    # Resolve only the literal delimiter definitions used in the source guard.
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Tuple):
        keys = [i.id for i in node.targets[0].elts if isinstance(i,ast.Name)]
        if keys in (['SH','EH','EOT'],['USER','ASST']):
            exec(compile(ast.Module([node],[]),'<guard-delimiters>','exec'),ctx)
exec(compile(ast.Module(parts,[]),'<guard>','exec'),ctx)
counts = collections.Counter()
path = Path('/data/train/sessions.jsonl.gz')
if path.resolve() != path: raise ValueError('redirected input')
with gzip.open(path,'rb') as stream:
    for _ in range(256):
        line=stream.readline((16<<20)+1)
        if not line or len(line)>16<<20: raise ValueError('incomplete prefix')
        row=ctx['_row'](line)
        counts['rows']+=1
        counts['raw_alias_unequal']+=row.get('repo_key')!=row.get('repo')
        counts['unknown_or_conflicting_canonical_repo']+=ctx['_repo'](row) is None
        counts['unusable_first_user']+=ctx['_prompt'](row.get('text')) is None
# Probe the original fast-header routine separately on the two views. This is a
# field-level diagnostic, not a simulation of its chunk-boundary state machine.
parent = Path(__file__).resolve().parents[1] / 'ink18-system-macro-60m/recipe/train.py'
worker, = [ast.literal_eval(n.value) for n in ast.parse(parent.read_text()).body if isinstance(n, ast.Assign)
           and any(isinstance(a,ast.Name) and a.id == '_META_WORKER_CODE' for a in n.targets)]
parts = [n for n in ast.parse(worker).body if (isinstance(n,ast.Assign) and isinstance(n.targets[0], ast.Name)
         and n.targets[0].id in ('re_res','re_repo','re_repo2','re_inst')) or (isinstance(n,ast.FunctionDef) and n.name=='emit_hdr')]
legacy = dict(re=re, rows=[])
exec(compile(ast.Module(parts,[]),'<parent-header>','exec'),legacy)
reference = []
for view in ('sessions','traces'):
    path = Path('/data/train') / (view+'.jsonl.gz')
    if path.resolve() != path: raise ValueError('redirected input')
    with gzip.open(path,'rb') as stream:
        for idx in range(256):
            line=stream.readline((16<<20)+1)
            if not line or len(line)>16<<20: raise ValueError('incomplete prefix')
            row=json.loads(line,object_pairs_hook=ctx['_pairs'])
            rv=row['resolved']; key=row.get('repo_key') or row.get('repo') or ''; inst=row.get('instance_id') or ''
            tpl=(row['id'],rv,key,inst)
            if view=='sessions': reference.append(tpl)
            else: counts['ordered_prefix_field_mismatch']+=tpl!=reference[idx]
            legacy['emit_hdr'](line[:1024]); actual=legacy['rows'].pop().rstrip('\n').split('\t')
            expected=[str(-1 if rv is None else int(rv)),*(s.replace('\t',' ').replace('\n',' ') for s in (key,inst))]
            counts[view+'_legacy_header_mismatch']+=actual!=expected
print(json.dumps(counts))
