"""Check the gather-only change against stock on both compiled depths and a ragged row tile."""
from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import one_query_actual as qa
import one_padded_vjp as vjp
from one_dot_codegen import pair


if __name__=='__main__':
    qa.torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
        fw,bw=pair(Path(tmp),'unrolled','gather')
        stack.enter_context(patch.object(vjp,'_ar1_padded_fwd',fw))
        stack.enter_context(patch.object(qa,'_ar1_history_bwd',bw))
        stack.enter_context(qa.treatment(True,2))
        for depth in (2,4): qa.probe(depth,[1.],ordered=True,n=17,seed=97129+depth,pool=17)
