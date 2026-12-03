"""Separate attention and MLP gain initializations on fresh, repo-capped short-call panels."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
from unittest.mock import patch
import zlib

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as R
from nanotb import score

ARMS = [('combined', 2., .5), ('attention', 2., 1.), ('mlp', 1., .5), ('unit', 1., 1.)]


def old_pool(stream):
    # Reconstruct the whole candidate pool, not just repositories giving packed windows.
    old = set(); counts = [0, 0, 0]; sessions = 0
    for line in stream:
        obj = json.loads(line)
        if not obj.get('resolved'):
            continue
        snips = R.extract_snippets_from_session(obj.get('text') or '')
        if not snips:
            continue
        repo = str(obj.get('repo_key') or obj.get('repo') or 'unknown')
        old.add(repo)
        bucket = zlib.crc32(repo.encode()) % 20
        counts[0 if bucket < 14 else 1 if bucket < 17 else 2] += len(snips)
        sessions += 1
        if sessions >= 320 and min(counts[1:]) >= 90:
            return old
    raise RuntimeError('could not reconstruct original pool')


def pack(tok, text, call, span, n=96):
    start = max(0, call[0] - 900)
    snip = text[start:call[1]]
    ids = tok.encode(snip)
    off = tok.token_offsets(snip)
    a, b = span[0] - start, span[1] - start
    keep = max(0, len(ids) - n + 1)
    if keep >= len(ids) or off[keep, 0] > a:
        return None  # full argument must survive left truncation
    mask = score.model_output_mask(snip, off, [(a, b)])
    pos = np.flatnonzero(mask[keep:]) + 1
    if len(pos) < 4:
        return None
    arr = np.full(n, tok.eos_id, dtype=np.int64)
    arr[0] = tok.bos_id; arr[1:1+len(ids)-keep] = ids[keep:]
    return (arr, 1+len(ids)-keep, pos), score.span_bytes(snip, [(a, b)])


def prepare(skip_panels=0, include_span_bytes=False):
    saved = []
    fit = R.fit_tiktok_from_texts
    def capture(*args, **kw):
        tok = fit(*args, **kw); saved.append(tok); return tok
    with patch.object(R, 'fit_tiktok_from_texts', capture):
        spec, lens, train, _, _ = R.build_repo_disjoint_dataset()
    tok, = saved
    with gzip.open('/data/train/sessions.jsonl.gz', 'rt') as stream:
        old = old_pool(stream)
        for round_idx in range(skip_panels + 1):
            panels = [[], []]; counts = [Counter(), Counter()]; byte_counts = [0, 0]
            span_bytes = [[], []]
            for line in stream:
                obj = json.loads(line)
                repo = str(obj.get('repo_key') or obj.get('repo') or 'unknown')
                if not obj.get('resolved') or repo == 'unknown' or repo in old:
                    continue
                i = zlib.crc32(repo.encode()) % 2
                if len(panels[i]) >= 60 or counts[i][repo] >= 3:
                    continue
                text = obj['text']
                for call in score.tool_call_spans(text, score.assistant_spans(text)):
                    spans = score.tool_args_spans(text, [call])
                    if not spans:
                        continue
                    rec = pack(tok, text, call, spans[0])
                    if rec is None:
                        continue
                    w, nb = rec; panels[i].append(w); counts[i][repo] += 1; byte_counts[i] += nb
                    span_bytes[i].append(nb)
                    if len(panels[i]) >= 60 or counts[i][repo] >= 3:
                        break
                if min(map(len, panels)) >= 60:
                    break
            repos = counts[0].keys() | counts[1].keys()
            assert min(map(len, panels)) == 60 and not (counts[0].keys() & counts[1].keys())
            assert repos.isdisjoint(old)
            if round_idx < skip_panels:
                old.update(repos)
    scales = [sum(int(lens[arr[pos]].sum()) for arr, _, pos in panel) / nb for panel, nb in zip(panels, byte_counts)]
    audit = dict(excluded_repositories=len(old), panel_repositories=list(map(len,counts)), argument_bytes=byte_counts,
                 denominator_correction=scales, panel_tokens=[sum(len(pos) for _,_,pos in panel) for panel in panels])
    if include_span_bytes:
        audit['span_bytes'] = span_bytes
    return spec, lens, train, panels, scales, audit


def main():
    out = R.HERE / ('gains-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')); out.mkdir()
    print(out, flush=True)
    R.save(out/'protocol.json', dict(arms=ARMS, seeds=[4,5,6,7], steps=100, max_windows_per_repo=3,
        decision='A simplification must beat combined on all four seeds. Report all arms, no adaptive stopping.',
        labels='All arms have trainable per-channel scales; values differ only at initialization.',
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    spec, lens, train, panels, scales, audit = prepare()
    R.save(out/'panel.json', audit); print(audit, flush=True)
    results = {a:[] for a,_,_ in ARMS}
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        for i, seeds in enumerate(((4,5),(6,7))):
            for a, attn, mlp in ARMS:
                cfg = dict(layers=24, loop_num_passes=1, loop_end=21, n_layers_per_attn_res_block=6,
                           sublayer_scale=True, attn_out_scale_init=attn, mlp_out_scale_init=mlp)
                jobs = [pool.submit(R.run_arm_seed,a,cfg,sd,spec,lens,train,panels[i],100) for sd in seeds]
                for sd, job in zip(seeds,jobs):
                    row = job.result(); row['arg_span_bpb'] = row['swa_arg'] * scales[i]
                    results[a].append(row['arg_span_bpb']); R.save(out/f'{a}-{sd}.json',row)
    R.save(out/'final.json', dict(scores=results, deltas_vs_combined={a:[v-c for v,c in zip(x,results['combined'])] for a,x in results.items()}))


if __name__ == '__main__':
    main()
