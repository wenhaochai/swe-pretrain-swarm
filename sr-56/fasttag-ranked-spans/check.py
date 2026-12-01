"""Ranked-span accounting oracle on authored text; no learned model or data split."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
sys.path.insert(0,'/task')
from nanotb import score, appl, bpb


def codec(archive, digest, dst):
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==digest
    with tarfile.open(archive) as tar:
        entry=tar.getmember('model.py'); assert entry.isfile(); raw=tar.extractfile(entry).read()
    path=dst/'model.py';path.write_bytes(raw)
    tree=ast.parse(raw);tree.body=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='CopyTikTok'];assert len(tree.body)==1
    env=dict(np=np);exec(compile(tree,str(path),'exec'),env)
    tok=env['CopyTikTok'](r'(?s).',{bytes([i]):i for i in range(256)},{},258,256,257)
    return SimpleNamespace(tokenize=tok.encode,detokenize=tok.decode)


def fixtures():
    def hdr(role):return '<|start_header_id|>'+role+'<|end_header_id|>\n'
    eot='<|eot_id|>'; pre='<tool_call>\n{"name": "write", "arguments": '; post='}\n</tool_call>'
    for role in ['assistant','tool']:
        for condition in ['normal','leading_think','malformed_shell','truncated']:
            for args in ['{}','{"path": "résumé/軸🐈"}','{"v": ["é", {"x": "a\\nb"}]}']:
                shell=pre.replace('"arguments": ','"arguments":') if condition=='malformed_shell' else pre
                before=hdr(role)+('<think>'+pre+'{}'+post+'</think>\n' if condition=='leading_think' else '')+shell
                text=before+args+post+('' if condition=='truncated' else eot)
                wanted=[(len(before),len(before)+len(args))] if role=='assistant' and condition in ('normal','leading_think') else []
                yield text,wanted
    first=hdr('assistant')+pre; middle=first+'[]'+post+'\n'+pre
    yield middle+'{"b": 1}'+post+eot,[(len(first),len(first)+2),(len(middle),len(middle)+8)]
    yield '',[]


def costs(ids):
    v=np.arange(len(ids),dtype=np.float64)+1.;v[:1]=np.nan;return v


def run(m,sessions,tmp):
    docs=[];expect_bits=0.;expect_bytes=0;hits=0
    for i,(text,expected) in enumerate(sessions):
        ids=m.tokenize(text); assert ids==list(text.encode()) and m.detokenize(ids)==text
        off=appl.decode_offsets(m,ids,text);assert off is not None
        spans=score.assistant_spans(text);tc=score.tool_call_spans(text,spans);ag=score.tool_args_spans(text,tc);assert ag==expected
        mask=score.model_output_mask(text,off,ag);oracle=np.zeros(len(ids),bool)
        for a,b in expected:oracle[len(text[:a].encode()):len(text[:b].encode())]=True
        assert np.array_equal(mask,oracle)
        expect_bits+=costs(ids)[oracle].sum();expect_bytes+=int(oracle.sum());hits+=len(expected)
        docs.append(dict(id=str(i),text=text))
    tmp.write_text(''.join(json.dumps(d)+'\n' for d in docs));calls=[]
    def fake_load(*_):calls.append(1);return SimpleNamespace(**vars(m))
    with patch.object(score,'load_model',fake_load),patch.object(bpb,'token_bits',lambda model,ids,*a,**kw:costs(ids)):
        rows=[score.worker(str(tmp.parent),'unused',str(tmp),rank,2,None,device=torch.device('cpu'),causal=False) for rank in range(2)]
    out=score.aggregate(rows,0,0);assert len(calls)==4 and out['sessions']==len(docs) and out['offsets_check'] and out['roundtrip_check'];assert out['bits_tool_args']==expect_bits and out['bytes_tool_args']==expect_bytes and out['bpb_tool_args']==expect_bits/expect_bytes
    return dict(cases=len(docs),eligible_spans=hits,argument_bytes=expect_bytes,position_cost_sum=expect_bits,contributing_cases=sum(bool(spans) for text,spans in sessions),rank_partition=[r['sessions'] for r in rows])


if __name__=='__main__':
    for mod,sha in [(score,'e7ad4cdf0de3994d1f161c429a90854ad7c4a3830880a00b235d1c409f621be3'),(appl,'bdc41c3ef1f3c24884cea07de78ab176fcc408fbcbaf03c3aef26c05eb9c84b3')]:assert hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()==sha
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);rows=[]
        for k,(path,h) in enumerate(zip(sys.argv[1:],['057064183a9ea726a9b594fc8fbce27fc40379dcab52a70e49aa00f5d9d41b3f','3f7e088136096859e694f4d784d4ec7e09dd4b6eecc423d9e3e789520df95db0'])):
            dst=root/str(k);dst.mkdir();m=codec(Path(path),h,dst);rows.append(run(m,list(fixtures()),root/f'fixture{k}.jsonl'))
        assert len(rows)==2 and rows[0]==rows[1];print(json.dumps(rows,indent=2))
