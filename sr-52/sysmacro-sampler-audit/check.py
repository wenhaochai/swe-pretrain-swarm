"""Measure sampler side effects of changing the tokenizer; no model fit or dev data."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-unloop24-sysmacro-60m' / 'recipe'))
import model as M
import train as T


def main():
    src, offs = T.load_source_tokens('/data/train')
    dec = T.SourceDecoder('/data/tokenizer/tokenizer.json')
    rng = np.random.default_rng(5207)
    ix = rng.choice(len(offs), 384, replace=False)
    macro = T.fit_copy_tokenizer(src, offs[ix[:128]], dec, 32768, 128, 0)
    plain = M.CopyTikTok(macro.pat_str, macro.mergeable_ranks, macro.special_tokens,
                         macro.vocab_size, macro.bos_id, macro.eos_id)
    # Same BPE ranks isolate the compression itself (the official pair also refits ranks).
    docs = [[], []]
    for i in ix[128:]:
        text, bos, eos = dec.decode_body(src, *map(int, offs[i]))
        for encoded, tok in zip(docs, [plain, macro]):
            ids = ([tok.bos_id] if bos else []) + tok.encode(text) + ([tok.eos_id] if eos else [])
            encoded.append(np.asarray(ids, dtype=np.uint16))
    out = []
    for encoded, tok in zip(docs, [plain, macro]):
        e = np.cumsum([0] + [len(x) for x in encoded]); bounds = np.column_stack((e[:-1],e[1:]))
        ph, sh, shard, n, _ = T.compute_prompt_hashes_and_shards(np.concatenate(encoded), bounds, T.ToolArgsTokenTagger(tok), 16, 1000)
        # Test prompt-based fallback, not the production metadata-aware holdout.
        hold = T.pick_unseen_holdout_docs(bounds,None,ph,48,0,32768)
        out.append((int(e[-1]), ph, sh, shard, n, set(hold)))
    (la,pa,sa,ga,na,ha),(lb,pb,sb,gb,nb,hb)=out
    pairs = np.triu_indices(len(pa),1)
    diffs = ((pa[:,None]==pa)!=(pb[:,None]==pb))[pairs].sum()
    print(f'docs={len(pa)} macros={len(macro.system_bodies)} plain_tokens={la} macro_tokens={lb} saved_frac={1-lb/la:.6f}')
    print(f'prompt_groups={na}/{nb} changed_pair_relations={diffs} changed_prompt_hashes={(pa!=pb).sum()} changed_session_hashes={(sa!=sb).sum()} changed_shards={(ga!=gb).sum()} holdout_intersection={len(ha&hb)}/{len(ha)}')

if __name__ == '__main__':
    main()
