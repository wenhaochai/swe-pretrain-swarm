"""Isolate partial RMS correction on the lone failed case; check factored mode on all four."""
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from one_query_actual import torch,treatment,probe


if __name__=='__main__':
    torch.set_num_threads(1); mode=int(sys.argv[1]); assert mode in (0,1,2)
    with treatment(True,mode):
        probe(1,[1.],ordered=True)
        if mode==2:
            probe(2,[1.],ordered=True); probe(4,[.001,1.],ordered=True)
