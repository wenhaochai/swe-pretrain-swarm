"""Check native tokenization on whole TRAIN trajectories; no likelihood measurements."""
import gzip
import json
from pathlib import Path
import sys
import torch
from tokenizers import Tokenizer

sys.path[:0] = [str(Path(__file__).resolve().parent/'recipe'), '/task']
import model as M
from nanotb import score
from nanotb.appl import decode_offsets


def main(out):
    torch.set_num_threads(1)
    tok=Tokenizer.from_file('/data/tokenizer/tokenizer.json')
    cfg=dict(M.CONFIG,hidden=16,inter=32,layers=1,heads=2,kv_heads=2,head_dim=8)
    scorer=M._M(M.Qwen3(cfg),tok,torch.device('cpu'),cfg['seq_len'])
    seen=set(); records=[]
    with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
        for line in f:
            row=json.loads(line); key=row.get('repo_key')
            if not key or key in seen: continue
            seen.add(key); text=row['text']; ids=scorer.tokenize(text); rt=scorer.detokenize(ids)==text
            off=decode_offsets(scorer,ids,text); valid=off is not None and off.shape==(len(ids),2)
            spans=score.assistant_spans(text); calls=score.tool_call_spans(text,spans); args=score.tool_args_spans(text,calls)
            n=0
            if valid:
                mask=score.model_output_mask(text,off,spans) & score.model_output_mask(text,off,calls) & score.model_output_mask(text,off,args)
                n=int(mask.sum())
            records.append((len(ids),len(text.encode()),score.span_bytes(text,args),n,rt,valid))
            if len(seen)==24: break
    assert len(seen)==24
    tokens,utf8,argbytes,targets,rt,offsets=map(sum,zip(*records))
    result=dict(sessions=len(records),repos=len(seen),tokens=tokens,utf8_bytes=utf8,argument_bytes=argbytes,argument_targets=targets,roundtrip_passes=rt,offset_passes=offsets)
    with out.open('x') as f: json.dump(result,f,indent=2); f.write('\n')
    print(result,flush=True); assert rt==offsets==24 and targets>0 and argbytes>0


if __name__=='__main__': main(Path(sys.argv[1]))
