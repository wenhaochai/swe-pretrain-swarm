"""Check production settings without building a large shard or launching a GPU job."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'recipe'))
import train


class ReachedShard(Exception): pass


def check(src):
    with TemporaryDirectory() as out:
        def shard(tokens, offsets, decoder, tokenizer, seed, rank, world, T, cap):
            assert (rank,world,T,cap)==(0,1,4096,33554432) and len(offsets)>0
            raise ReachedShard
        with patch.object(train,'shard',shard), patch.object(train,'fit_copy_tokenizer') as fit, patch.object(train.CopyTikTok,'load') as load:
            load.return_value.vocab_size=32768
            try: train.run(SimpleNamespace(out=out,data=src,smoke=False,seed=0))
            except ReachedShard: pass
            else: raise AssertionError('did not reach production dispatcher')
            assert fit.call_args.args[3:]==(32768,1024,0) and fit.call_args.kwargs==dict(slice_toks=2048,max_mb=8)


if __name__=='__main__': check(sys.argv[1]); print('production shard cap and tokenizer fit arguments verified (no full-size retokenization)')
