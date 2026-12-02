"""Check production macro tags and proxy byte normalization against judge definitions."""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_windows import T, decode_offsets, assistant_spans, tool_call_spans, tool_args_spans, model_output_mask
from nanotb.score import span_bytes


def main():
    src, offs = T.load_source_tokens('/data/train')
    dec = T.SourceDecoder('/data/tokenizer/tokenizer.json')
    test = np.random.default_rng(5222).choice(len(offs), 192, replace=False)
    fit = np.ones(len(offs), bool); fit[test] = False
    tok = T.fit_copy_tokenizer(src, offs[fit], dec, 32768, 2800, 0)
    tagger = T.ToolArgsTokenTagger(tok)
    assert tagger.enabled and tok.system_bodies
    wrapper = SimpleNamespace(detokenize=tok.decode)
    rows = []
    for i in test:
        body, bos, eos = dec.decode_body(src, *map(int, offs[i]))
        text = ('<|begin_of_text|>' if bos else '') + body + ('<|end_of_text|>' if eos else '')
        ids = tok.encode(text)
        assert tok.decode(ids) == text
        off = decode_offsets(wrapper, ids, text)
        assert off is not None
        ids = np.array(ids,dtype=np.uint16)
        rep = assistant_spans(text); calls = tool_call_spans(text,rep); args = tool_args_spans(text,calls)
        judge = np.logical_and.reduce([model_output_mask(text,off,s) for s in (rep,calls,args)])
        cats = tagger.tag_session_slice(ids[:len(ids)-int(eos)], 0, len(ids))
        proxy = (cats==6)|(cats==7)
        judge[0] = proxy[0] = False
        jbytes = span_bytes(text,args)
        tagbytes = int(tok.pb_lens[ids[proxy]].sum())
        matchedbytes = int(tok.pb_lens[ids[judge]].sum())
        rows.append((len(ids), int(judge.sum()), int((proxy & ~judge).sum()), int((judge & ~proxy).sum()),
                     jbytes, tagbytes, matchedbytes, int(proxy[1:32768].sum()), int(judge[1:32768].sum()),
                     int(np.count_nonzero(proxy[1:32768] != judge[1:32768]))))
    r = np.array(rows)
    print('fields=tokens judge_targets fp fn exact_span_bytes tagged_token_bytes judge_token_bytes first32k_proxy first32k_judge first32k_xor')
    print('docs',len(r),'totals',r.sum(0).tolist())
    print('docs_with_mask_difference',int(np.count_nonzero(r[:,2]+r[:,3])),
          'docs_with_byte_difference',int(np.count_nonzero(r[:,4]!=r[:,5])),
          'largest_abs_doc_byte_difference',int(np.max(np.abs(r[:,4]-r[:,5]))))
    assert np.all(r[:,1]+r[:,2]-r[:,3]>=0) and r[:,1].sum()>0


if __name__=='__main__':
    main()
