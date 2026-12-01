"""Reuse the exact two-pass timing and prefix/EOS checks, changing only the paired extractors."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sr-45-implied-overlap'))
import bench


def extra_edges(tok):
    result=old_edges(tok)
    ordinary=(i for i in range(len(tok.pb)) if i not in tok.special_tokens.values() and i not in (tok.eos_id,tok.bos_id))
    first,second,fill=next(ordinary),next(ordinary),next(ordinary);call=tok.special_tokens['<tool_call>']
    x=[first,second]+[fill]*32770+[call,first]
    p,c,f=bench.block.candidates(x,tok);bench.exact((p,c,f),bench.scalar.candidates(x,tok))
    assert p[-1]==len(x)-1 and second in c[-1] and f[-1,:,5].max()>1
    result['extended_window_tokens']=len(x);return result


if __name__=='__main__':
    bench.scalar=bench.load('rival-margin');bench.block=bench.load('copy-log-table');bench.MODS=(bench.scalar,bench.block)
    old_edges=bench.edges;bench.edges=extra_edges;bench.main()
