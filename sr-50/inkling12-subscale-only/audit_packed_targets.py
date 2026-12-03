"""Check packing on train sessions 25-88 with the small preflight tokenizer.

Use the actual 12-layer bin builder, assembler, next-token mask and attention
boundaries; independently map each eligible packed target back to the judge's
whole-session argument mask. No fit or submission artifact is produced.
"""
from collections import Counter
from itertools import islice
from pathlib import Path
from types import SimpleNamespace
import gzip
import json
import sys
import numpy as np


def main(tokfile, output):
    sys.dont_write_bytecode = True
    recipe = Path(__file__).resolve().parent/'recipe'
    sys.path[:0] = [str(recipe), '/task']
    import train as T
    from nanotb import score
    from nanotb.appl import decode_offsets
    tok = T.M.CopyTikTok.load(str(tokfile)); tag = T.ToolArgsTokenTagger(tok)
    source, bounds = T.load_source_tokens('/data/train')
    source_tok = T.SourceDecoder('/data/tokenizer/tokenizer.json')
    bos = int((source[bounds[:,0]] == source_tok.bos_id).sum()); eos = int((source[bounds[:,1]-1] == source_tok.eos_id).sum())
    assert bos == eos == len(bounds)
    docs=[]; cats=[]; masks=[]; byte_count=0
    with gzip.open('/data/train/sessions.jsonl.gz','rt') as src:
        for idx,line in enumerate(islice(src,24,88),24):
            text = json.loads(line)['text']; a,b = map(int,bounds[idx]); s,hb,he = source_tok.decode_body(source,a,b)
            # The JSON includes the leading BOS text; the binary has an additional trailing EOS.
            body = tok.encode(s); rendered = tok.encode(text)
            assert hb and he and rendered == [tok.bos_id,*body] and tok.decode(rendered) == text
            off = decode_offsets(SimpleNamespace(detokenize=tok.decode),rendered,text); assert off is not None
            spans = score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text)))
            masks.append(np.r_[score.model_output_mask(text,off,spans),False]); byte_count += score.span_bytes(text,spans)
            ids = np.array([*rendered,tok.eos_id],dtype=np.uint16); docs.append(ids)
            cats.append(tag.tag_session_slice(ids[:-1],0,len(ids)))
    toks=np.concatenate(docs); roles=np.concatenate(cats); mask=np.concatenate(masks)
    ends=np.cumsum([len(d) for d in docs]); offs=np.stack([np.r_[0,ends[:-1]],ends],axis=1)
    _,hashes,*_=T.compute_prompt_hashes_and_shards(toks,offs,tag,16,1000)
    result={}
    for width in [16384,32768]:
        count=Counter()
        for epoch in range(4):
            bins=T.build_eval_aligned_bins(offs,width,one_win_per_sess=True,sess_hashes=hashes,ctx_warmup=128,epoch=epoch)
            for segs in bins:
                ids,c,e=T.assemble_and_tag_bin_fast(toks,roles,segs,width,tok.bos_id,tok.eos_id)
                y,cy,v=T.build_dense_targets(ids[None,:],c[None,:],e[None,:],tok.eos_id)
                cu,*_=T.M.doc_boundaries_and_pos_np(ids[None,:],eos_id=tok.eos_id)
                exp=np.zeros(width,bool); arg=np.zeros(width,bool); breaks=set(cu.tolist()); pos=0
                for k,lo,hi,warm in segs:
                    n=hi-lo; start=max(1,warm); dst=np.arange(pos+start-1,pos+n-1); target=np.arange(lo+start,hi)
                    ok=(toks[target]!=tok.eos_id)&(toks[target-1]!=tok.eos_id)
                    exp[dst]=ok;arg[dst]=ok&mask[target]
                    assert np.array_equal(y[dst],toks[target])
                    if pos: assert pos in breaks and ids[pos-1]==tok.eos_id and not v[pos-1]
                    pos+=n
                assert np.array_equal(v,exp) and np.array_equal(v&np.isin(cy,[6,7]),arg)
                count.update(bins=1,multi_session_bins=int(len(segs)>1),session_joins=len(segs)-1,eligible=int(v.sum()),argument_targets=int(arg.sum()),padding=width-pos)
        result[str(width)]=dict(count)
    # At V=1024 these sessions can be too long to share any natural bin. Test
    # join behavior separately on short EOS-terminated spans, not as corpus counts.
    join_fixture = [np.r_[row[-128:-1],tok.eos_id] for row in docs[:3]]
    ji=np.concatenate(join_fixture); jc=np.full(len(ji),6,dtype=np.uint8)
    jo=np.arange(4,dtype=np.int64)*128; jo=np.stack((jo[:-1],jo[1:]),axis=1)
    jb=T.build_eval_aligned_bins(jo,512); assert len(jb)==1 and len(jb[0])==3
    x,c,e=T.assemble_and_tag_bin_fast(ji,jc,jb[0],512,tok.bos_id,tok.eos_id)
    y,c,v=T.build_dense_targets(x[None,:],c[None,:],e[None,:],tok.eos_id)
    cu,*_=T.M.doc_boundaries_and_pos_np(x[None,:],eos_id=tok.eos_id)
    for j in [128,256]:
        assert j in cu and x[j-1]==tok.eos_id and not v[j-2:j].any()
        assert np.array_equal(y[j:j+126],x[j+1:j+127]) and v[j:j+126].all()
    report=dict(separate_eos_fixture_joins_checked=2,source_sessions=len(bounds),source_start_bos=bos,source_end_eos=eos,fixture_sessions=len(docs),fixture_arg_bytes=byte_count,vocab=tok.vocab_size,epochs=4,stages=result)
    with output.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(report,flush=True)


if __name__=='__main__':main(*(Path(p).resolve() for p in sys.argv[1:]))
