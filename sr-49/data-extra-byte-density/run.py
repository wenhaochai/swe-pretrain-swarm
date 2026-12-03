"""Literal TRAIN argument bytes after the discovery audit's disjoint prefix blocks."""
import importlib.util
import itertools
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0,'/task')
from nanotb.score import assistant_spans,tool_call_spans,tool_args_spans

HERE=Path(__file__).resolve().parent;ROOT=Path('/data/train')
spec=importlib.util.spec_from_file_location('extra',HERE.parent/'data-ref-v1-15m/recipe/extra_stream.py')
es=importlib.util.module_from_spec(spec);spec.loader.exec_module(es)


def measure(text):
    calls=tool_call_spans(text,assistant_spans(text));args=tool_args_spans(text,calls)
    return len(text.encode()),sum(len(text[a:b].encode()) for a,b in args),len(calls),len(args)


def report(rows):
    assert rows and all(t>0 and 0<=b<=t and n<=c for t,b,c,n in rows)
    t,b,c,n=map(sum,zip(*rows));return dict(sessions=len(rows),text_bytes=t,argument_bytes=b,tool_calls=c,recognized_calls=n,pooled_density=b/t,equal_session_density=statistics.mean(b/t for t,b,_,_ in rows))


def main():
    info=es.auto_discover_subsets(str(ROOT));all_native=[];out={}
    paths={None:ROOT/'sessions.jsonl.gz',**info['paths']}
    for sub,path in paths.items():
        start=192 if sub is None else 96;eligible=[];seen=0;changed=0
        for raw in itertools.islice(es._open_gz_lines(str(path)),start,start+256):
            seen+=1;obj=json.loads(raw);text=obj['text'];original=None
            if sub is None:
                original=measure(text);all_native.append(original)
            if not es._fast_accept_raw_line(raw,info['require_res1'],info['require_think'],info['require_tool_call']):continue
            if info['require_res1'] and obj.get('resolved') not in (1,True):continue
            if len(text)<256:continue
            if sub in info['strip_stub']:
                stripped=es._strip_trailing_empty_args_turn(text);changed+=stripped!=text;text=stripped
            if info['require_think'] and '<think>' not in text:continue
            if info['require_tool_call'] and '<tool_call>' not in text:continue
            eligible.append(original if original is not None else measure(text))
        assert seen==256;out[sub or 'native_eligible']=dict(**report(eligible),raw_rows=seen,stubs_stripped=changed)
    out['native_all']=report(all_native);summary=dict(groups=out,scope='Consecutive TRAIN rows, no holdout exclusion, rank stride, tokenizer, window sampling or model. Exact character spans counted as UTF-8 bytes, not scorer token denominators.')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
