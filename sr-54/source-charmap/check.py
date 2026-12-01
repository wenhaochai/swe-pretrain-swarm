"""Warm interpreter constructor wall and process CPU; not parallel startup."""
import gc
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
RECIPE = HERE.parent/'full-role-setup/recipe'
sys.path[:0] = [str(RECIPE), '/task']
import train as cand


def same(a,b):
    assert a.pb == b.pb and a.added_contents == b.added_contents
    assert (a.bos_id,a.eos_id,a.eot_id) == (b.bos_id,b.eos_id,b.eot_id)
    assert a.decode_pieces is b.decode_pieces is None


def main():
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp)/'train.py'
        source.write_bytes(subprocess.check_output(['git','-C',str(HERE),'show','721aa19190f015864e236e4941b052ee524ae2b9:sr-54/full-role-setup/recipe/train.py']))
        spec = importlib.util.spec_from_file_location('original_train', source)
        base = importlib.util.module_from_spec(spec); spec.loader.exec_module(base)
        funcs = [base.SourceDecoder,cand.SourceDecoder]
        vocab = {k:i for i,k in enumerate(base._bytes_to_unicode())}
        vocab.update({'':300,'猫':303,'Ā猫':304,'🙂Ā':305,'\x00':306,'abc':307})
        path = Path(tmp)/'edge.json'
        path.write_text(json.dumps({'model':{'vocab':vocab},'added_tokens':[{'id':307,'content':'<|eot_id|>'}]}))
        a,b = [fn(path) for fn in funcs]; same(a,b)
        assert b.pb[304] == 'Ā猫'.encode() and b.pb[307]==b'<|eot_id|>' and b.pb[302]==b''
        real = '/data/tokenizer/tokenizer.json'; a,b = [fn(real) for fn in funcs]; same(a,b)
        ref = a; del a,b
        rows = []
        for k in range(10):
            row = [None,None]
            for arm in (k%2,1-k%2):
                gc.collect(); w,c = time.perf_counter(),time.process_time()
                obj = funcs[arm](real)
                row[arm] = [time.perf_counter()-w,time.process_time()-c]
                same(obj,ref); del obj
            rows.append(row)
        print(json.dumps(dict(pieces=len(ref.pb),rows=rows)))


if __name__=='__main__': main()
