"""Compare local training labels to public span helpers on invented input only."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


def main(src,tokenizer):
    sys.path[:0]=[str(src),'/task'];import train as tr
    from nanotb import score
    from nanotb.appl import decode_offsets
    tok=tr.M.CopyTikTok.load(str(tokenizer));tagger=tr.ToolArgsTokenTagger(tok)
    assert tagger.enabled
    asst='<|start_header_id|>assistant<|end_header_id|>\n';end='<|eot_id|>'
    for name,arg,compact in [('ascii','{"path": "readme"}',False),('unicode','{"path": "café λ"}',False),
                             ('empty_object','{}',False),('array','[1, 2]',False),('compact','{"path":"readme"}',True)]:
        shell=('<tool_call>{"name":"example","arguments":'+arg+'}</tool_call>' if compact else
               '<tool_call>\n{"name": "example", "arguments": '+arg+'}\n</tool_call>')
        text=asst+shell+end;ids=tok.encode(text);arr=np.array(ids);labels=tagger.tag_session_slice(arr,0,len(ids))
        proxy=(labels==6)|(labels==7)
        spans=score.assistant_spans(text);calls=score.tool_call_spans(text,spans);args=score.tool_args_spans(text,calls)
        off=decode_offsets(SimpleNamespace(detokenize=tok.decode),ids,text);assert off is not None
        public=score.model_output_mask(text,off,args);nbytes=score.span_bytes(text,args)
        assert nbytes==(0 if compact else len(arg.encode()))
        print(json.dumps(dict(case=name,proxy_tokens=int(proxy.sum()),public_tokens=int(public.sum()),
                              proxy_only=int((proxy&~public).sum()),public_only=int((public&~proxy).sum()),
                              proxy_bytes=int(tok.pb_lens[arr[proxy]].sum()),public_bytes=nbytes)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('tokenizer',type=Path);a=p.parse_args();main(a.source.resolve(),a.tokenizer)
