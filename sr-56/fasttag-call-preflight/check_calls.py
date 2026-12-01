"""Static preflight for flat recipe bundles. Does not load or execute recipe modules."""
import ast
import collections
import hashlib
import inspect
import json
from pathlib import Path
import sys
import tarfile


def archive_sources(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('unexpected archive digest')
    src = {}
    with tarfile.open(path, 'r:gz') as tf:
        for f in tf:
            name = f.name.removeprefix('./')
            if not name.endswith('.py'): continue
            if not f.isfile() or '/' in name or name in src or f.size > 8*1024*1024: raise ValueError(name)
            src[name] = tf.extractfile(f).read()
    return src


def signature(fn):
    p = inspect.Parameter; empty = p.empty; args = fn.args
    pos = args.posonlyargs + args.args
    params = [p(a.arg, p.POSITIONAL_ONLY if i<len(args.posonlyargs) else p.POSITIONAL_OR_KEYWORD,
                default=empty if i<len(pos)-len(args.defaults) else None) for i,a in enumerate(pos)]
    if args.vararg: params.append(p(args.vararg.arg,p.VAR_POSITIONAL))
    params.extend(p(a.arg,p.KEYWORD_ONLY,default=empty if d is None else None) for a,d in zip(args.kwonlyargs,args.kw_defaults))
    if args.kwarg: params.append(p(args.kwarg.arg,p.VAR_KEYWORD))
    return inspect.Signature(params)


def check(src):
    trees = {name[:-3]:ast.parse(text,filename=name) for name,text in src.items()}
    symbols = {}; rows = []
    for mod,tree in trees.items():
        for stmt in tree.body:
            if isinstance(stmt,ast.FunctionDef): symbols.setdefault((mod,stmt.name),[]).append(stmt)
    for mod,tree in trees.items():
        # Conservative module-wide veto for any potential shadowing of an import.
        bindings=collections.defaultdict(list)
        for n in ast.walk(tree):
            if isinstance(n,ast.Import):
                for a in n.names: bindings[a.asname or a.name.split('.')[0]].append((a.name,None))
            elif isinstance(n,ast.ImportFrom):
                for a in n.names: bindings[a.asname or a.name].append((None if n.level else n.module,a.name))
            elif isinstance(n,ast.Name) and isinstance(n.ctx,(ast.Store,ast.Del)): bindings[n.id].append(None)
            elif isinstance(n,ast.arg): bindings[n.arg].append(None)
            elif isinstance(n,(ast.FunctionDef,ast.ClassDef,ast.AsyncFunctionDef)): bindings[n.name].append(None)
        for n in ast.walk(tree):
            if not isinstance(n,ast.Call): continue
            obj=n.func
            if isinstance(obj,ast.Name): name=obj.id; attr=None
            elif isinstance(obj,ast.Attribute) and isinstance(obj.value,ast.Name): name=obj.value.id; attr=obj.attr
            else: continue
            options=set(bindings.get(name,()))
            candidates={(a,attr or b) for entry in options if entry is not None for a,b in [entry] if a in trees and ((attr is None) != (b is None))}
            if not candidates: continue
            result=dict(file=mod+'.py',line=n.lineno,target='|'.join(sorted(a+'.'+b for a,b in candidates)))
            rows.append(result)
            if len(options)!=1: result['status']='ambiguous'; continue
            fs=symbols.get(next(iter(candidates)),[])
            if len(fs)!=1 or fs[0].decorator_list: result['status']='not_plain_definition'; continue
            if any(isinstance(a,ast.Starred) for a in n.args) or any(k.arg is None for k in n.keywords): result['status']='unpacked'; continue
            sig=signature(fs[0]); keys=[k.arg for k in n.keywords]
            try:
                sig.bind(*([None]*len(n.args)),**dict.fromkeys(keys)); result['status']='bound'
            except TypeError as exc:
                result.update(status='mismatch',detail=str(exc),unexpected=sorted(set(keys)-set(sig.parameters)) if not fs[0].args.kwarg else [])
    return sorted(rows,key=lambda x:(x['file'],x['line'],x['target']))


def summarize(rows):
    return dict(counts=dict(collections.Counter(r['status'] for r in rows)),mismatches=[r for r in rows if r['status']=='mismatch'],sites=rows)


if __name__=='__main__':
    path,sha=sys.argv[1:]; print(json.dumps(summarize(check(archive_sources(Path(path),sha))),indent=2))
