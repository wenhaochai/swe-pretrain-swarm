"""Paired train-only tool-argument exposure per allocated token at 16K/32K."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-unloop24-sysmacro-60m' / 'recipe'))
import model as M
import train as T


def measure(ids, cats, bounds, hashes, shards, n_shards, tok, size, epoch):
    bins, _, _ = T.pack_epoch_sharded_bins(bounds, size, shards, n_shards, None,
        hashes, True, 128, epoch)
    narg = nbytes = 0
    for segs in bins:
        rows = T.assemble_and_tag_bin_fast(ids, cats, segs, size, tok.bos_id, tok.eos_id)
        tgt, cat, valid = T.build_dense_targets(*(x[None, :] for x in rows), tok.eos_id)
        mask = valid & ((cat == 6) | (cat == 7))
        narg += int(mask.sum())
        nbytes += int(tok.pb_lens[tgt[mask]].sum())
    return np.array([len(bins)*size, narg, nbytes], dtype=np.int64)


def paired_inputs(seed=5207):
    src, offsets = T.load_source_tokens('/data/train')
    dec = T.SourceDecoder('/data/tokenizer/tokenizer.json')
    ix = np.random.default_rng(seed).choice(len(offsets), 384, replace=False)
    macro = T.fit_copy_tokenizer(src, offsets[ix[:128]], dec, 32768, 128, 0)
    plain = M.CopyTikTok(macro.pat_str, macro.mergeable_ranks, macro.special_tokens,
                         macro.vocab_size, macro.bos_id, macro.eos_id)
    for tok, name in [(plain,'plain'),(macro,'macro')]:
        tagger = T.ToolArgsTokenTagger(tok)
        seqs, tags = [], []
        for idx in ix[128:]:
            text, b, e = dec.decode_body(src, *map(int, offsets[idx]))
            arr = np.array(([tok.bos_id] if b else []) + tok.encode(text) + ([tok.eos_id] if e else []), dtype=np.uint16)
            seqs.append(arr)
            tags.append(tagger.tag_session_slice(arr[:len(arr)-int(e)], 0, len(arr)))
        ends = np.cumsum([0] + list(map(len,seqs)))
        bounds = np.column_stack([ends[:-1], ends[1:]])
        ids, cats = np.concatenate(seqs), np.concatenate(tags)
        _, hashes, shards, _, k = T.compute_prompt_hashes_and_shards(ids,bounds,tagger,16,1000)
        yield name, ids, cats, bounds, hashes, shards, k, tok


def main():
    for name, ids, cats, bounds, hashes, shards, k, tok in paired_inputs():
        for size in (16384,32768):
            rows = [measure(ids,cats,bounds,hashes,shards,k,tok,size,e) for e in range(8)]
            for period, counts in [('epoch0',rows[0]),('epochs0-7',sum(rows))]:
                slots,args,nbytes=counts
                print(name,size,period,'slots',slots,'arg_tokens',args,'arg_bytes',nbytes,'bytes_per_slot',f'{nbytes/slots:.8f}',flush=True)

if __name__ == '__main__':
    main()
