"""Matched complete fixed-codec saves on a shared freshly fitted V32768 tokenizer."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
RECIPE=HERE.parent/'full-role-setup/recipe'
sys.path[:0]=[str(RECIPE),'/task']
import train as T
import model as M


def main():
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp); src=root/'old_model.py'
        src.write_bytes(subprocess.check_output(['git','-C',str(HERE),'show','721aa19:sr-54/full-role-setup/recipe/model.py']))
        expected=src.read_bytes().replace(b'json.dump(payload, f, separators=(",", ":"))',b'f.write(json.dumps(payload, separators=(",", ":")))')
        assert expected!=src.read_bytes() and expected==(RECIPE/'model.py').read_bytes()
        spec=importlib.util.spec_from_file_location('old_model',src); base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
        saves=[base.CopyTikTok.save,M.CopyTikTok.save]; path=root/'fixture.json'
        fixture=SimpleNamespace(mergeable_ranks={b'':0,b'\xff':3},special_tokens={'猫"\n':4},bos_id=4,eos_id=5,vocab_size=6,pat_str='x\\"')
        saves[0](fixture,str(path)); edge=path.read_bytes(); saves[1](fixture,str(path)); assert edge==path.read_bytes()
        toks,offs=T.load_source_tokens('/data/train'); dec=T.SourceDecoder('/data/tokenizer/tokenizer.json')
        tok=T.fit_copy_tokenizer(toks,offs,dec,32768,2800,0,slice_toks=4096,max_mb=48,tc_frac=.1)
        assert tok.vocab_size==32768
        saves[0](tok,str(path)); ref=path.read_bytes()
        rows=[]
        for k in range(12):
            row=[None,None]
            for j in (k%2,1-k%2):
                w,c=time.perf_counter(),time.process_time(); saves[j](tok,str(path))
                row[j]=[time.perf_counter()-w,time.process_time()-c]; assert path.read_bytes()==ref
            rows.append(row)
        loaded=M.CopyTikTok.load(str(path)); assert loaded.pb==tok.pb and loaded.special_tokens==tok.special_tokens
        assert (loaded.pat_str,loaded.bos_id,loaded.eos_id,loaded.vocab_size)==(tok.pat_str,tok.bos_id,tok.eos_id,tok.vocab_size)
        for text in ('', 'π\n\0猫🙂', '<tool_call>{"arguments":{}}</tool_call>', 'a\\n' * 1024):
            assert loaded.encode(text)==tok.encode(text) and loaded.decode(loaded.encode(text))==text
            assert loaded.token_offsets(text)==tok.token_offsets(text)
        print(json.dumps(dict(size=len(ref),sha256=hashlib.sha256(ref).hexdigest(),rows=rows)),flush=True)


if __name__=='__main__':main()
