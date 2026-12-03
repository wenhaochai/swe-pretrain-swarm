"""Audit label coverage on a uniform train-session sample; emit aggregate counts only."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


def main(source, tokenizer, count, seeds, fit_seed=0):
    sys.path[:0]=[str(source),'/task'];import train as tr
    from nanotb import score
    from nanotb.appl import decode_offsets
    src,offs=tr.load_source_tokens('/data/train');dec=tr.SourceDecoder('/data/tokenizer/tokenizer.json')
    if tokenizer is None:
        # Use the trainer's parsed defaults, not a previously fitted or shipped vocabulary.
        saved=sys.argv;sys.argv=['train.py','--data','/data','--out','unused','--seed',str(fit_seed)]
        try: cfg=tr.parse()
        finally: sys.argv=saved
        tok=tr.fit_copy_tokenizer(src,offs,dec,cfg.target_vocab,cfg.tok_fit_docs,cfg.seed,
                                  slice_toks=cfg.tok_fit_slice_toks,max_mb=cfg.tok_fit_max_mb,tc_frac=cfg.tok_fit_tc_frac)
    else: tok=tr.M.CopyTikTok.load(str(tokenizer))
    tagger=tr.ToolArgsTokenTagger(tok);assert tagger.enabled
    decoder=SimpleNamespace(detokenize=tok.decode)
    def tally(stats,proxy,public,ids):
        stats['proxy_tokens']+=int(proxy.sum());stats['public_tokens']+=int(public.sum())
        stats['proxy_only']+=int((proxy&~public).sum());stats['public_only']+=int((public&~proxy).sum())
        stats['proxy_piece_bytes']+=int(tok.pb_lens[ids[proxy]].sum());stats['public_piece_bytes']+=int(tok.pb_lens[ids[public]].sum())
    for seed in seeds:
        result=Counter();prefix=Counter()
        for idx in np.random.default_rng(seed).choice(len(offs),count,replace=False):
            lo,hi=map(int,offs[idx]);text,bos,eos=dec.decode_body(src,lo,hi)
            body=tok.encode(text);ids=np.array(([tok.bos_id] if bos else [])+body+([tok.eos_id] if eos else []),dtype=np.int64)
            cats=tagger.tag_session_slice(ids[:len(ids)-int(eos)],0,len(ids));proxy=(cats==6)|(cats==7)
            off=decode_offsets(decoder,body,text);result['sessions']+=1
            if off is None:result['offset_failures']+=1;continue
            spans=score.assistant_spans(text);calls=score.tool_call_spans(text,spans);args=score.tool_args_spans(text,calls)
            public=np.zeros(len(ids),dtype=bool);public[int(bos):int(bos)+len(body)]=score.model_output_mask(text,off,args)
            result['calls']+=len(calls);result['argument_spans']+=len(args);result['public_span_bytes']+=score.span_bytes(text,args)
            result['sessions_different']+=int(np.any(public!=proxy));tally(result,proxy,public,ids)
            # Two 32K windows with half-window overlap, excluding the unpredicted first token.
            sl=slice(1,32768+16384);tally(prefix,proxy[sl],public[sl],ids[sl])
        print(json.dumps(dict(seed=seed,vocab=tok.vocab_size,requested=count,full_session=dict(result),first_two_windows=dict(prefix)),sort_keys=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('tokenizer',type=Path,nargs='?',help='omit to fit the production recipe in memory');p.add_argument('--fit-seed',type=int,default=0);p.add_argument('--count',type=int,default=24);p.add_argument('--seed',type=int,nargs='+',default=[53]);a=p.parse_args();main(a.source.resolve(),a.tokenizer,a.count,a.seed,a.fit_seed)
