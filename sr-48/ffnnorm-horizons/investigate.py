"""CPU-only #068b1d8; stdout is the reproducible aggregate result (no checkpoints)."""
import copy
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

if not sys.flags.isolated or not __debug__:
    raise SystemExit('requires python -I without -O')
os.environ.update(CUDA_VISIBLE_DEVICES='', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', RAYON_NUM_THREADS='1')
import numpy as np
import torch
import tokenizers
import tiktoken

CANDIDATE = Path(__file__).resolve().parents[1] / 'qwen15-ffnnorm'
MODEL_HASH = '02b23ed35f97b7e90a65d37c0800c848fdd1cf757d1db9c1f7cb64ab2a45287e'
assert hashlib.sha256((CANDIDATE / 'model.py').read_bytes()).hexdigest() == MODEL_HASH
sys.path[:0] = [str(CANDIDATE), '/task']
import model
from data import fit_copy_tokenizer, SourceDecoder, Windows
from nanotb import appl, bpb, score

TRAIN = Path('/data/train')
B, T = 2, 128


def keys(row):
    # Reject either repository alias and also collisions on task/session/content.
    return (row['repo_key'].strip().casefold(), row['repo'].strip().casefold(), row['instance_id'],
            row['id'], hashlib.sha256(row['text'].encode()).hexdigest())


def fixture(n):
    # Cover prefix smokes incl. verify.py's first 17; replay pilot.py's distinct-16 rule.
    # Also reconstruct the two older phrase buffer microbenchmarks' source indices.
    prior = set(range(64))
    for seed, count in [(48, 128), (4802, 272)]:
        prior.update(np.random.default_rng(seed).choice(n, count, replace=False).tolist())
    used = [set() for _ in range(5)]
    pilot = [set() for _ in range(3)]
    candidates = []
    with gzip.open(TRAIN / 'sessions.jsonl.gz', 'rb') as f:
        for idx, raw in enumerate(f):
            if idx > max(prior) and idx >= 256 and len(pilot[0]) == 16:
                break
            if idx not in prior and idx >= 256 and len(pilot[0]) == 16:
                continue
            row = json.loads(raw)
            k = keys(row)
            pilot_keys = k[2:]
            old_pilot = len(pilot[0]) < 16 and not any(v in s for v,s in zip(pilot_keys,pilot))
            if old_pilot:
                for v,s in zip(pilot_keys,pilot): s.add(v)
            if idx in prior or old_pilot:
                for v,s in zip(k,used): s.add(v)
            elif idx < 256:
                candidates.append((idx,k,row['text']))
    assert len(pilot[0]) == 16 and idx >= max(prior)
    old_counts = list(map(len,used))
    selected = []
    for idx,k,text in candidates:
        if not all(k) or any(v in s for v,s in zip(k,used)): continue
        for v,s in zip(k,used): s.add(v)
        selected.append((idx,k,text))
        if len(selected) == 24: break
    assert len(selected) == 24
    fit = [r for i,r in enumerate(selected) if i%3 != 2]
    held = selected[2::3]
    assert all(len({k[i] for _,k,_ in selected}) == 24 for i in range(5))
    return fit, held, dict(previous_distinct_repo_keys=old_counts[0], previous_sessions=old_counts[3],
                           split_sha256=hashlib.sha256(repr([(i,k) for i,k,_ in fit+held]).encode()).hexdigest())


def digest(ts):
    h = hashlib.sha256()
    for t in ts: h.update(t.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def held_data(tok, held):
    out = []
    for _,_,text in held:
        ids = tok.encode(text)
        assert tok.decode(ids) == text
        off = appl.decode_offsets(SimpleNamespace(detokenize=tok.decode), ids, text)
        assert off is not None and len(off) == len(ids)
        args = score.tool_args_spans(text, score.tool_call_spans(text, score.assistant_spans(text)))
        out.append((ids, score.model_output_mask(text,off,args), score.span_bytes(text,args)))
    return out


def train(base, batches, horizon):
    net = copy.deepcopy(base)
    assert digest([*net.parameters(), *net.buffers()]) == digest([*base.parameters(), *base.buffers()])
    opt = torch.optim.AdamW(net.parameters(), lr=.001, betas=(.9,.95), weight_decay=.05, fused=False)
    snaps = sorted({math.ceil(frac*horizon) for frac in (.80,.86,.92,.98,1.)})
    avg = None
    for step,(rows,picks) in enumerate(batches[:horizon],1):
        progress = (step-1)/horizon
        opt.param_groups[0]['lr'] = .001*min(step/16,1.)*max(.1,min(1.,(1-progress)/.25))
        opt.zero_grad(set_to_none=True)
        loss = net(rows,picks)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step in snaps:
            with torch.no_grad():
                if avg is None: avg = {k:p.detach().clone() for k,p in net.named_parameters()}
                else:
                    for k,p in net.named_parameters(): avg[k].lerp_(p,1/(1+snaps.index(step)))
    net.load_state_dict(avg)
    return net.eval(), snaps


@torch.no_grad()
def evaluate(net, tok, held):
    scorer = model.Scorer(net,tok,torch.device('cpu'),T)
    ids = held[0][0]
    assert bpb.causal_check(scorer,ids,'cpu',max_window=T)['ok']
    x = torch.tensor(ids[:T])[None]
    first = scorer.logits(x)
    scorer.logits(torch.tensor(held[-1][0][-T:])[None])
    assert torch.equal(first,scorer.logits(x))
    totals = []
    for ids,mask,nb in held:
        bits = bpb.token_bits(scorer,ids,'cpu',max_window=T)[mask]
        assert np.isfinite(bits).all()
        totals.append(float(bits.sum()))
    return totals


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    offs = np.load(TRAIN/'offsets.npy',allow_pickle=False)
    src = np.memmap(TRAIN/'tokens.bin',dtype=np.uint32,mode='r')
    fit, held, audit = fixture(len(offs))
    dec = SourceDecoder('/data/tokenizer/tokenizer.json')
    for i,_,text in fit+held:
        body,bos,_ = dec.decode_body(src,*offs[i])
        assert ('<|begin_of_text|>' if bos else '') + body == text
    tok = fit_copy_tokenizer(src,offs[[i for i,_,_ in fit]],dec,1024,16,0,slice_toks=512,max_mb=4)
    docs = [np.asarray(tok.encode(text)+[tok.eos_id],np.uint16) for _,_,text in fit]
    assert all(len(d) >= T+3 for d in docs)
    sampler = Windows(docs,tok,701)
    batches = [tuple(map(torch.from_numpy,sampler.batch(B,T))) for _ in range(128)]
    inputs_hash = digest(t for pair in batches for t in pair)
    held = held_data(tok,held)
    nbytes = [nb for _,_,nb in held]
    cfg = dict(dim=64,heads=4,inter=192,layers=2,context=T,vocab=tok.vocab_size)
    results = dict(issue='068b1d8#3', model_sha256=MODEL_HASH, configuration=cfg, fit_sessions=len(fit),
                   held_sessions=len(held), held_argument_bytes=sum(nbytes), bytes_by_session=nbytes,
                   argument_tokens_by_session=[int(mask.sum()) for _,mask,_ in held],
                   reproduce='python -IB /workspace/wt-ffnnorm-horizons/sr-48/ffnnorm-horizons/investigate.py',
                   versions=dict(python=sys.version.split()[0],torch=torch.__version__,numpy=np.__version__,
                                 tokenizers=tokenizers.__version__,tiktoken=tiktoken.__version__),
                   fixture_rule='First 24 eligible distinct train repositories among rows 0..255 in file order; every third held. No selection on score, length, or argument bytes.',
                   exclusions='Union of rows 0..63 (includes Qwen15 smoke rows 0..16), Qwen pilot first 16 distinct sessions/tasks/texts, and both phrase-buffer seeded source-index samples. Reject matching repo_key, repo, instance_id, id or text digest. Does not certify fixtures with unknown provenance.',
                   schedule='Separate from-scratch endpoint runs. Same 128 precomputed batches and target picks (64 uses prefix), initial tensors cloned per seed. Candidate LR warmup/cooldown in horizon-relative update units; mean post-update weights at first steps reaching 80/86/92/98 percent plus final. Thus 64 and 128 are not two measurements of one LR trajectory.',
                   metric='Full held TRAIN sessions; sliding 128-token CPU windows, harness-derived offsets and tool argument spans. Delta = postnorm minus control; pooled by argument bytes, not mean of session BPBs.',
                   limitations='One fixture, two seeds, short context, reduced FP32 CPU training, no dev or charged-wall/GPU evidence. No production changes.',
                   rows_and_picks_sha256=inputs_hash, **audit, pairs=[])
    for seed in (0,1):
        torch.manual_seed(seed)
        base = model.Net(cfg)
        for h in (64,128):
            pair = dict(seed=seed, updates=h, input_tokens=B*T*h,
                        initial_tensors_sha256=digest([*base.parameters(),*base.buffers()]))
            for key,post in [('control',False),('postnorm',True)]:
                model.POST_FFN_RMS = post
                net,snaps = train(base,batches,h)
                bits = evaluate(net,tok,held)
                pair[key] = dict(bits_by_session=bits,bpb=sum(bits)/sum(nbytes),swa_sha256=digest(net.parameters()))
            pair['swa_updates'] = snaps
            pair['delta_bpb'] = pair['postnorm']['bpb'] - pair['control']['bpb']
            pair['delta_bpb_by_session'] = [(b-a)/n if n else None for a,b,n in zip(
                pair['control']['bits_by_session'],pair['postnorm']['bits_by_session'],nbytes)]
            results['pairs'].append(pair)
    assert digest(t for pair in batches for t in pair) == inputs_hash
    print(json.dumps(results,indent=2,allow_nan=False))


if __name__ == '__main__': main()
