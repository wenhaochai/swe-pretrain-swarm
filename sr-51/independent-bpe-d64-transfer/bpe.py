"""TRAIN-only adapter for the sibling production CopyTikTok and U0/U7 recipes.

Pass offsets of *only* the selected documents, in frozen order. No data selection,
held text or evaluation mask enters fitting. No training/model module from this
recipe occupies the D64 donor's identically named import slots.
"""
import ast
import base64
import collections
import hashlib
import importlib.util
import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

RECIPE = Path(__file__).resolve().parents[1] / 'inkling2-unloop24-args8-60m' / 'recipe'
if '/task' not in sys.path:
    sys.path.append('/task')
from nanotb import appl, score


def _module(stem):
    spec = importlib.util.spec_from_file_location(f'_sr51_bpe_{stem}', RECIPE / f'{stem}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _extract(stem, names, env):
    """Load named, complete top-level definitions without executing CUDA trainer setup."""
    path = RECIPE / f'{stem}.py'
    body = []
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign):
            defined = {n.id for target in node.targets for n in ast.walk(target) if isinstance(n, ast.Name)}
        else:
            defined = {getattr(node, 'name', None)}
        if defined & names:
            body.append(node)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), 'exec'), env)
    if not names <= env.keys():
        raise RuntimeError(f'missing production definitions: {names - env.keys()}')
    return SimpleNamespace(**{k: env[k] for k in names})


@lru_cache(maxsize=1)
def _recipe():
    model = _extract('model', {'BOS_ID', 'EOS_ID', 'ISO_HOMO_COPY_BPE_PAT', 'CopyTikTok'},
                     dict(np=np, base64=base64, json=json, os=os))
    train = _extract('train', {'_bytes_to_unicode', 'SourceDecoder', 'CANONICAL_SPECIALS',
                               '_RE_REPO_PATH_STR', '_hash64_nonzero', '_extract_repo_hash_str',
                               'fit_copy_tokenizer'},
                     dict(M=model, np=np, re=re, json=json, collections=collections, hashlib=hashlib))
    return SimpleNamespace(train=train, marginal=_module('marginal'), args=_module('args_prior'))


def source_decoder(path='/data/tokenizer/tokenizer.json'):
    # This constructor locally imports source_bytes. Bind only that exact module
    # during construction rather than putting the production recipe on sys.path.
    ctor = _recipe().train.SourceDecoder
    saved = sys.modules.get('source_bytes')
    sys.modules['source_bytes'] = _module('source_bytes')
    try:
        return ctor(str(path))
    finally:
        if saved is None:
            del sys.modules['source_bytes']
        else:
            sys.modules['source_bytes'] = saved


def fit_tokenizer(src_tokens, selected_offsets, dec, target_vocab=32768):
    if len(selected_offsets) == 0:
        raise ValueError('empty fit document selection')
    return _recipe().train.fit_copy_tokenizer(
        src_tokens, selected_offsets, dec, target_vocab=target_vocab, fit_docs=2800,
        seed=0, slice_toks=4096, max_mb=48.0, tc_frac=0.10)


def encode_train(tok, src_tokens, selected_offsets, dec):
    """Same body isolation, encoding, and boundary restoration as retok_parallel."""
    docs = []
    for lo, hi in selected_offsets:
        text, bos, eos = dec.decode_body(src_tokens, int(lo), int(hi))
        ids = tok.encode(text)
        if tok.decode(ids) != text:
            raise ValueError('fit document failed CopyTikTok round trip')
        if bos:
            ids.insert(0, tok.bos_id)
        if eos:
            ids.append(tok.eos_id)
        docs.append(np.asarray(ids, dtype=np.uint16))
    ends = np.cumsum([0, *map(len, docs)], dtype=np.int64)
    return (np.concatenate(docs) if docs else np.empty(0, dtype=np.uint16),
            np.column_stack((ends[:-1], ends[1:])))


def held_text(src_tokens, offset, dec):
    """The export stores encode(text) + EOS; keep the literal BOS of text."""
    lo, hi = map(int, offset)
    text, bos, eos = dec.decode_body(src_tokens, lo, hi)
    if not eos:
        raise ValueError('missing exported document EOS')
    return ('<|begin_of_text|>' if bos else '') + text


def encode_held(tok, text):
    ids = tok.encode(text)
    if tok.decode(ids) != text:
        raise ValueError('held text failed CopyTikTok round trip')
    offsets = appl.decode_offsets(SimpleNamespace(detokenize=tok.decode), ids, text)
    if offsets is None or len(offsets) != len(ids):
        raise ValueError('judge could not reconstruct held token offsets')
    mo = score.assistant_spans(text)
    tc = score.tool_call_spans(text, mo)
    args = score.tool_args_spans(text, tc)
    mask = (score.model_output_mask(text, offsets, mo) & score.model_output_mask(text, offsets, tc)
            & score.model_output_mask(text, offsets, args))
    return np.asarray(ids, dtype=np.int64), mask, score.span_bytes(text, args)


def _all_counts(tok, tokens, offsets, seed):
    pairs = _recipe().marginal.sample_pairs(tokens, offsets, set(), tok.vocab_size, seed + 8301)
    return np.bincount(pairs % tok.vocab_size, minlength=tok.vocab_size)


def _args_counts(tok, tokens, offsets, seed):
    args = _recipe().args
    docs = args.fit_documents(len(offsets), set(), seed)
    return args.count_args(tokens, offsets, docs, tok)


def prior_counts(tok, tokens, offsets, seed=0):
    return _all_counts(tok, tokens, offsets, seed), _args_counts(tok, tokens, offsets, seed)


def _summary(counts):
    return dict(targets=int(counts.sum()), observed_ids=int(np.count_nonzero(counts)),
                count_sha256=hashlib.sha256(counts.astype('<i8', copy=False).tobytes()).hexdigest())


def prior_biases(tok, tokens, offsets):
    """Seed-specific sampled U0; the same complete <=1024 fit docs for both U7s."""
    if len(offsets) > 1024:
        raise ValueError('a shared U7 requires all documents to fit within the production cap')
    args = _args_counts(tok, tokens, offsets, seed=0)
    u7 = _recipe().args.assemble_prior(args)
    meta = {'all': {}, 'args8': _summary(args)}
    all_bias = {}
    for seed in (0, 1):
        meta['all'][str(seed)] = _summary(_all_counts(tok, tokens, offsets, seed))
        # Resample deterministically inside the unchanged production normalizer.
        all_bias[seed] = _recipe().marginal.fit_bias(tokens, offsets, tok.vocab_size, seed)
    return all_bias, u7, meta
