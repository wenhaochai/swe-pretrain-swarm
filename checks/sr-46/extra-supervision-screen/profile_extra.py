"""Train-only two-block screen for judge-compatible tool argument supervision."""
import collections
import gzip
import itertools
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, '/task')
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, span_bytes


def audit(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
        if 'dev' in Path(os.fsdecode(args[0])).parts:
            raise RuntimeError('dev access not permitted')


def measure(rows):
    n = nbytes = abytes = positive = calls = valid = 0
    keys = set()
    tools = collections.Counter()
    tool_arg_bytes = collections.Counter()
    for row in rows:
        text = row['text']
        n += 1
        nbytes += len(text.encode())
        if row.get('repo_key'):
            keys.add(row['repo_key'])
        spans = tool_call_spans(text, assistant_spans(text))
        calls += len(spans)
        args = tool_args_spans(text, spans)
        valid += len(args)
        abytes += span_bytes(text, args)
        positive += bool(args)
        for a,b in spans:
            try:
                name = json.loads(text[a+len('<tool_call>'):b-len('</tool_call>')])['name']
            except (ValueError, KeyError, TypeError):
                continue
            if isinstance(name,str):
                tools[name] += 1
                tool_arg_bytes[name] += span_bytes(text, tool_args_spans(text, [(a,b)]))
    return dict(n=n,bytes=nbytes,arg_bytes=abytes,positive=positive,calls=calls,arg_calls=valid,
                repos=len(keys),arg_density=abytes/max(1,nbytes),tools=tools,tool_arg_bytes=tool_arg_bytes), keys


def mixture(rows, names):
    n=sum(rows[k]['bytes'] for k in names)
    return sum(rows[k]['arg_bytes'] for k in names)/max(1,n)


def main():
    sys.addaudithook(audit)
    root=Path('/data/train'); samples={}; panels={'select':{},'check':{},'confirm':{}}
    for folder in [root]+sorted(p.parent for p in (root/'extra').glob('*/sessions.jsonl.gz')):
        name = 'main' if folder==root else folder.name
        with gzip.open(folder/'sessions.jsonl.gz','rt') as f:
            seen=set(); samples[name]={}
            for panel in panels:
                obj,keys=measure(map(json.loads,itertools.islice(f,40)))
                assert obj['n']==40
                panels[panel][name]=obj
                samples[name][panel]=dict(obj,overlap_with_previous_blocks=len(keys & seen))
                seen.update(keys)
    train=panels['select'];check=panels['check']
    # Pick top three on selection block only; avoid sparse, outlier-driven sources.
    eligible=[k for k,v in train.items() if k!='main' and v['positive']>=0.9*v['n']]
    selected=sorted(eligible,key=lambda k:(-train[k]['arg_density'],k))[:3]
    baseline=[k for k in train if k!='main']
    target_names=set(train['main']['tools'])
    def compatible_density(rows, names):
        return sum(sum(v for tool,v in rows[k]['tool_arg_bytes'].items() if tool in target_names) for k in names)/sum(rows[k]['bytes'] for k in names)
    aligned=sorted(eligible,key=lambda k:(-compatible_density(train,[k]),k))[:3]
    confirm=panels['confirm']
    print(json.dumps({'confirm_compatible_density':{label:compatible_density(confirm,names) for label,names in [('aligned',aligned),('density_only',selected),('all_extra',baseline),('main',['main'])]},'aligned':aligned,'check_aligned_compatible_density':compatible_density(check,aligned),'check_density_only_compatible_density':compatible_density(check,selected),'check_all_compatible_density':compatible_density(check,baseline),'design':'Three successive blocks of 40 sessions per available subset: select, exploratory check, then fresh confirmation. Disjoint rows, NOT necessarily disjoint repositories. No BPB measurement. Equal rows per subset, pooled by actual bytes, not population weighted.', 'selected':selected,'eligible':eligible,'selection_density':mixture(train,selected),'check_selected_density':mixture(check,selected),'check_all_extra_density':mixture(check,baseline),'check_main_density':check['main']['arg_density'],'samples':samples},indent=2))


if __name__=='__main__':
    main()
