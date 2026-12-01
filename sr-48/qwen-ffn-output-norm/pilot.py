"""Run the fixed matched CPU experiment: python -I /absolute/path/to/pilot.py"""
import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

if not sys.flags.isolated:
    raise SystemExit('use python -I')
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

sys.path[:0] = [str(Path(__file__).resolve().parent), '/task']
from model import Model
from nanotb import bpb, score

SEED, STEPS, BATCH, CTX = 0, 128, 8, Model.context
# Escapes and numbered gutters, from bpe-hybrid-control (reduced vocabulary).
ISO_HOMO_COPY_BPE_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\]?\p{L}+|\p{N}{1,3}|'
    r' ?[^\s\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
)


def split():
    train, held = [], []
    seen = [set() for _ in range(3)]
    with gzip.open('/data/train/sessions.jsonl.gz', 'rt', encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            text = row['text']
            keys = [row['id'], row['instance_id'], hashlib.sha256(text.encode()).digest()]
            if any(k in s for k, s in zip(keys, seen)):
                continue
            for k, s in zip(keys, seen):
                s.add(k)
            (held if len(seen[0]) % 4 == 0 else train).append(text)
            if len(seen[0]) == 16:
                return train, held
    raise ValueError('not enough distinct training tasks')


def fit(train):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(ISO_HOMO_COPY_BPE_PAT), behavior='isolated'),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False, trim_offsets=False)])
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(train, trainers.BpeTrainer(vocab_size=1024, show_progress=False,
                            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    return tok


def encode(tok, text):
    e = tok.encode(text)
    assert tok.decode(e.ids, skip_special_tokens=False) == text
    offsets = np.asarray(e.offsets)
    assert (len(offsets) == len(e.ids) and offsets[0, 0] == 0 and offsets[-1, 1] == len(text)
            and np.all(offsets[1:, 0] <= offsets[:-1, 1]) and np.all(offsets[:, 1] > offsets[:, 0]))
    return torch.tensor(e.ids), offsets


def validation_data(tok, held):
    for text in held:
        ids, offsets = encode(tok, text)
        assistant = score.assistant_spans(text)
        calls = score.tool_call_spans(text, assistant)
        args = score.tool_args_spans(text, calls)
        mask = score.model_output_mask(text, offsets, args)
        yield ids, mask, score.span_bytes(text, args)


def sample(train):
    rng = random.Random(SEED)
    for _ in range(STEPS):
        windows = []
        for _ in range(BATCH):
            doc = rng.choice(train)
            lo = rng.randrange(len(doc) - (CTX + 3) + 1)
            windows.append(doc[lo:lo + CTX + 3])
        yield torch.stack(windows)


def digest(ts):
    h = hashlib.sha256()
    for t in ts:
        h.update(t.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def train_arm(m, batches):
    opt = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0.01, foreach=False)
    avg = torch.optim.swa_utils.AveragedModel(m)
    start = time.monotonic()
    for step, batch in enumerate(batches, 1):
        h = m.hidden(batch[:, :CTX])
        loss = 0.
        for k, (head, w) in enumerate(zip([m.head, *m.mtp], (1., .1, .1)), 1):
            loss += w * F.cross_entropy(head(h).flatten(0, 1), batch[:, k:k + CTX].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step == 1:
            for name, p in m.named_parameters():
                assert p.grad is not None and p.grad.abs().max() > 0, name
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step in (104, 112, 120, 128):
            avg.update_parameters(m)
    assert avg.n_averaged.item() == 4
    return avg.module.eval(), time.monotonic() - start


@torch.no_grad()
def check_score(m, held):
    saved = digest(m.state_dict().values())
    ids = held[0][0]
    check = bpb.causal_check(m, ids, 'cpu')
    assert check['ok']
    x = ids[:CTX].unsqueeze(0)
    y = m.logits(x)
    m.logits(held[-1][0][-CTX:].unsqueeze(0))
    assert torch.equal(m.logits(x), y) and torch.isfinite(y).all()
    bits = nbytes = ntokens = 0
    for ids, mask, nb in held:
        b = bpb.token_bits(m, ids.tolist(), 'cpu')
        assert np.isfinite(b).all()
        bits += float(b[mask].sum())
        nbytes += nb
        ntokens += int(mask.sum())
    assert digest(m.state_dict().values()) == saved and nbytes and ntokens
    return dict(bpb=bits / nbytes, bits=bits, argument_bytes=nbytes, argument_tokens=ntokens,
                causal_max_diff=check['max_diff'], final_sha256=saved)


def main():
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    train, held = split()
    tok = fit(train)
    vocab = tok.get_vocab_size()
    train_ids = [torch.cat((torch.tensor([vocab]), encode(tok, t)[0])) for t in train]
    batches = list(sample(train_ids))
    held_data = list(validation_data(tok, held))
    base = Model(vocab, False)
    init_hash = digest(base.state_dict().values())
    print(json.dumps(dict(seed=SEED, steps=STEPS, input_tokens=BATCH * CTX * STEPS,
                          n_fit=len(train), n_held=len(held), vocab=vocab,
                          parameters=sum(p.numel() for p in base.parameters()), init_sha256=init_hash,
                          batches_sha256=digest(batches))), flush=True)
    for norm in (False, True):
        m = copy.deepcopy(base)
        for layer in m.blocks:
            layer.normalize_output = norm
        assert digest(m.state_dict().values()) == init_hash
        m, wall = train_arm(m, batches)
        t = time.monotonic()
        result = check_score(m, held_data)
        print(json.dumps(dict(normalize_output=norm, update_seconds=wall, score_check_seconds=time.monotonic()-t,
                              **result)), flush=True)
    print(json.dumps(dict(pair_seconds=time.monotonic()-start)), flush=True)


if __name__ == '__main__':
    main()
