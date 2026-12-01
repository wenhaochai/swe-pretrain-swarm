"""Paired train-only ablation with a fixed layer-position budget (not equal H100 time).
Run: python -I -B matched_work.py /workspace/event-hourglass --seed 55
Reuses the paired_quality sampling and splits. Each arm uses a prefix of the same batch stream.
"""
import argparse
import gzip
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paired_quality as P
import numpy as np
import torch
from torch.nn import functional as F


def samples():
    rng = random.Random(3901)
    train, hold = [], []
    with gzip.open('/data/train/sessions.jsonl.gz', 'rt') as f:
        for i, line in enumerate(f):
            if i == 768:
                break
            r = json.loads(line)
            repo = r['repo_key']
            test = int.from_bytes(hashlib.sha256(repo.encode()).digest()[:2], 'little') % 5 == 0
            (hold if test else train).extend((repo, *s) for s in P.sample(r, rng))
    assert {r[0] for r in train}.isdisjoint(r[0] for r in hold)
    return train, rng.sample(hold, min(384, len(hold)))


def layer_work(ids, active):
    n = ids[:, :-1].numel()
    pos = torch.arange(P.T).expand(len(ids), -1)
    emit = pos % 4 == 0
    if active:
        x = ids[:, :-1]
        latest = lambda cond: torch.where(cond, pos, -1).cummax(1).values
        emit = emit | (latest(x == P.O) > latest((x == P.C) | (x == P.E)))
    slow = min(n, (int(emit.sum()) + 255) // 256 * 256)
    return 2 * n + 2 * slow


def batch(rows):
    ids = torch.tensor([r[1] for r in rows]); mask = torch.from_numpy(np.stack([r[2] for r in rows]))
    valid = torch.arange(P.T) < torch.tensor([r[3] for r in rows])[:, None]
    return ids, mask, valid


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source', type=Path); ap.add_argument('--seed', type=int, default=55)
    ap.add_argument('--bpe', action='store_true', help='fit a 2048-token BPE on train repos; score full argument tokens per UTF-8 byte')
    ap.add_argument('--equal-steps', action='store_true', help='match 240 updates rather than layer positions')
    ap.add_argument('--curve', action='store_true', help='evaluate event checkpoints against the same 240-step fixed baseline')
    ap.add_argument('--fresh',action='store_true',help='BPE replication: evaluate on later train rows with no repo in the original pool')
    ap.add_argument('--cross-route',action='store_true',help='At the end of each arm, score again with the other router and no update')
    ap.add_argument('--late-route',action='store_true',help='Add a third arm: first 120 updates fixed, then dense calls under the same layer-position cap')
    args = ap.parse_args()
    if args.late_route and (args.equal_steps or args.cross_route): ap.error('--late-route uses the position cap and native scoring')
    if args.fresh and not args.bpe: ap.error('--fresh requires --bpe')
    if args.curve and not args.equal_steps: ap.error('--curve needs --equal-steps')
    sys.path.insert(0, str(args.source.resolve())); import model as M
    torch.set_num_threads(1)
    if args.bpe:
        import bpe_crops
        train, hold, vocab = bpe_crops.samples(P, fresh=args.fresh)
    else:
        train, hold = samples(); vocab = 259
    cfg = dict(M.CONFIG, vocab=vocab, hidden=48, heads=2, kv_heads=2, head_dim=64, gate_groups=2, mlp_dim=96, layers=4, seq_len=P.T, eos_id=vocab+1, bos_id=vocab+2, eot_id=P.E, window_schedule=(64, -1))
    rope = M.rope_tables(P.T, 32, cfg['rope_theta'], 'cpu')
    def losses(net, ids):
        cu,mx,pos,keep = M.doc_boundaries_and_pos(ids[:,:-1],vocab+1)
        h = net.hidden(ids[:,:-1].reshape(-1), *(x[pos] for x in rope), keep, cu, mx)
        return F.cross_entropy(net.lm_head(h).float(), ids[:,1:].reshape(-1), reduction='none').view(-1,P.T)
    def evaluate(net):
        net.eval(); acc = {}
        with torch.no_grad():
            for j in range(0,len(hold),4):
                rows = hold[j:j+4]; ids,mask,_ = batch(rows)
                bits = (losses(net,ids)*mask).sum(1).double().numpy()/math.log(2)
                for q,r in enumerate(rows): acc.setdefault(r[0],np.zeros(2))[:] += (bits[q],r[4] if args.bpe else int(mask[q].sum()))
        net.train()
        return np.stack([acc[k] for k in sorted(acc)])
    # Two full-rate and two tile-padded middle layers; fixed routing does 240 steps.
    cap = 240 * (2 * 640 + 2 * 256)
    records, results = [], []
    arms = ["fixed", "event"] + (["late"] if args.late_route else [])
    for arm in arms:
        torch.manual_seed(args.seed); order = random.Random(args.seed)
        net = M.MHGAU(cfg)
        active = arm == "event"
        if active: net.c.update(call_open_id=P.O, call_close_id=P.C)
        opt = torch.optim.AdamW(net.parameters(), lr=.002)
        seen = []
        hooks = [b.register_forward_pre_hook(lambda _, a: seen.append(len(a[0]))) for b in net.layers]
        work = steps = 0
        start = time.monotonic()
        while True:
            if arm == "late" and steps == 120:
                active = True
                net.c.update(call_open_id=P.O, call_close_id=P.C)
            ids,mask,valid = batch(order.choices(train,k=4)); cost = layer_work(ids,active)
            if (steps >= 240 if args.equal_steps else work + cost > cap): break
            seen.clear(); weight = valid * (.2 + .8 * mask)
            opt.zero_grad(); loss = (losses(net,ids) * weight).sum() / weight.sum()
            assert len(seen)==4 and sum(seen)==cost, (seen,cost)
            loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step()
            work += cost; steps += 1
            if args.curve and active and steps in (192,200,208,216,224,232):
                arr = evaluate(net); baseline = results[0]; assert np.array_equal(arr[:,1],baseline[:,1])
                delta = arr[:,0] - baseline[:,0]; draws = np.random.default_rng(99).integers(len(arr),size=(2000,len(arr)))
                interval = np.quantile(delta[draws].sum(1)/arr[:,1][draws].sum(1), [.025,.975])
                print(json.dumps(dict(checkpoint=steps,delta=delta.sum()/arr[:,1].sum(),repo_bootstrap_ci=interval.tolist())),flush=True)
        secs = time.monotonic()-start
        for h in hooks: h.remove()
        arr = evaluate(net); total = arr.sum(0); results.append(arr)
        records.append(dict(arm=arm,active=active,steps=steps,positions=work,cap=None if args.equal_steps else cap,train_loop_cpu_wall_s=secs,bpb=total[0]/total[1],bytes=int(total[1])))
        print(json.dumps(records[-1]),flush=True)
        if args.cross_route:
            net.c.update(call_open_id=None if active else P.O, call_close_id=None if active else P.C)
            alt = evaluate(net)
            assert np.array_equal(arr[:,1],alt[:,1])
            den = arr[:,1]; delta = alt[:,0]-arr[:,0]
            draws = np.random.default_rng(99).integers(len(arr),size=(2000,len(arr)))
            ci = np.quantile(delta[draws].sum(1)/den[draws].sum(1), [.025,.975])
            print(json.dumps(dict(train_event=active,eval_event=not active,bpb=alt[:,0].sum()/den.sum(),
                                  switched_minus_native=delta.sum()/den.sum(),ci95=ci.tolist())),flush=True)
    for i,j in ([(0,1),(0,2),(1,2)] if args.late_route else [(0,1)]):
        a,b = results[i],results[j]; assert np.array_equal(a[:,1],b[:,1])
        draws = np.random.default_rng(99).integers(len(a),size=(2000,len(a)))
        diff = (b[:,0]-a[:,0])[draws].sum(1)/a[:,1][draws].sum(1)
        print(json.dumps(dict(seed=args.seed,comparison=f'{arms[j]} minus {arms[i]}',delta=records[j]['bpb']-records[i]['bpb'],repo_bootstrap_ci=np.quantile(diff,[.025,.975]).tolist())),flush=True)

if __name__ == '__main__': main()
