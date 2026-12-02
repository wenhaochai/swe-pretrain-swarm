"""Run once from direct primary TRAIN inputs. Refuses existing output; no resume/cache."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import proxy
import bpe
import selection
import numpy as np
import torch


def dump(out, name, value):
    path = out / name
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n'); tmp.replace(path)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(out):
    if not sys.flags.isolated or len(os.sched_getaffinity(0)) != 1 or os.nice(0) < 10:
        raise RuntimeError('use launch.sh: isolated interpreter, one core, nice >=10')
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    train_dir = Path('/data/train'); tokenizer = Path('/data/tokenizer/tokenizer.json')
    assert os.nice(0) in (10, 15)
    assert file_sha(tokenizer) == '881c9c36c359e1617afef6f7583403567931b7b4f43f6552d2b2155a131650a2'
    # The independent metadata-only selection command produces the tracked manifest.
    # Never select again in the model runner, and never replace unavailable rows.
    manifest_path = HERE/'panel.json'
    committed = subprocess.check_output(['git','-C',str(HERE),'show','HEAD:sr-51/independent-bpe-d64-transfer/panel.json'])
    assert committed == manifest_path.read_bytes()
    manifest = json.loads(committed)
    assert len(set(manifest['ids'])) == len(set(manifest['repo_keys'])) == 48
    print('PINNED_PANEL', file_sha(manifest_path), flush=True)
    print('PANEL_OK fitting production CopyTikTok', flush=True)
    fit = selection.fit_ids(train_dir)
    assert set(fit).isdisjoint(manifest['ids'])
    offsets = np.load(train_dir/'offsets.npy', allow_pickle=False)[fit]
    src = np.memmap(train_dir/'tokens.bin', mode='r',dtype=np.uint32)
    dec = bpe.source_decoder(tokenizer); tok = bpe.fit_tokenizer(src, offsets, dec)
    assert tok.vocab_size == proxy.CFG['vocab']
    tok.save(str(out/'fit-tokenizer.json'))
    print('TOKENIZER_OK', file_sha(out/'fit-tokenizer.json'), 'retokenizing fit docs', flush=True)
    tokens, off = bpe.encode_train(tok, src, offsets, dec)
    assert len(off)==1024 and (tokens[off[:,0]] == tok.bos_id).all() and (tokens[off[:,1]-1] == tok.eos_id).all()
    print('FIT_OK', len(tokens), 'computing priors', flush=True)
    all_bias, args_bias, meta = bpe.prior_biases(tok,tokens,off)
    batches = {s:proxy.train_rows(tokens,off,s) for s in (0,1)}
    assert all(m['targets']==2**22 for m in meta['all'].values()) and meta['args8']['targets']>0
    print('PRIORS_OK', meta, flush=True)
    held = {idx:row for idx,row in selection.load_sessions(manifest['ids'], train_dir)}
    assert list(held[i]['repo_key'] for i in manifest['ids']) == manifest['repo_keys']
    held_texts = [held[i]['text'] for i in manifest['ids']]
    panel = []; eval_hash = hashlib.sha256(); facts = []
    for idx,text in zip(manifest['ids'],held_texts,strict=True):
        ids, mask, nb = bpe.encode_held(tok,text)
        plan = list(proxy.windows(ids,mask)); n = sum(len(j) for _,_,j in plan)
        assert n == int(mask.sum())
        # Include document identity and complete window inputs, scored positions, true labels and byte denominator.
        fact = dict(doc=idx, arg_bytes=nb, targets=n, windows=len(plan), ids_sha256=proxy.sha(ids),
                    mask_sha256=proxy.sha(mask), text_sha256=hashlib.sha256(text.encode()).hexdigest())
        eval_hash.update(json.dumps(fact,sort_keys=True).encode())
        for lo,hi,j in plan:
            eval_hash.update(np.asarray([lo,hi,len(j)],np.int64).tobytes()); eval_hash.update(j.tobytes())
        facts.append(fact); panel.append((idx,ids,mask,nb))
    assert sum(r['arg_bytes'] for r in facts)>0
    inputs=dict(commit=subprocess.check_output(['git','-C',str(HERE),'rev-parse','HEAD'],text=True).strip(),
                panel_sha256=file_sha(HERE/'panel.json'), eval_sha256=eval_hash.hexdigest(),
                tokenizer_seed=0, tokenizer_sha256=file_sha(out/'fit-tokenizer.json'), priors=meta,
                fit_tokens=len(tokens), fit_tokens_sha256=proxy.sha(tokens), fit_offsets_sha256=proxy.sha(off),
                batch_sha256=[proxy.sha(batches[s]) for s in (0,1)], config=proxy.CFG, held=facts,
                versions={k:importlib.metadata.version(k) for k in ('tokenizers','tiktoken','pyarrow','numpy','torch')},
                python=sys.version, nice=os.nice(0), cpus=sorted(os.sched_getaffinity(0)))
    dump(out,'inputs.json',inputs); print('INPUTS_FROZEN', inputs['eval_sha256'], flush=True)
    seeds=[]
    for seed in (0,1):
        pair={}
        for arm,bias in [('U0',all_bias[seed]),('U7',args_bias)]:
            print('TRAIN', seed, arm, flush=True)
            net=proxy.fresh(seed); init=proxy.state_hash(net)
            if pair: assert init == pair['U0']['init_sha256']
            trained=proxy.train(net,batches[seed],bias,tok.eos_id)
            assert trained['batch_sha256']==inputs['batch_sha256'][seed]
            print('EVAL',seed,arm,flush=True)
            repos=proxy.evaluate(net,bias,tok.eos_id,panel)
            row=dict(seed=seed,arm=arm,init_sha256=init,final_sha256=proxy.state_hash(net),
                     eval_sha256=inputs['eval_sha256'],tokenizer_sha256=inputs['tokenizer_sha256'],
                     training=trained,repos=repos)
            dump(out,f'seed{seed}-{arm}.json',row); pair[arm]=row; del net
            print('ARM_DONE',seed,arm,flush=True)
        seeds.append(pair)
    report=proxy.report(seeds); dump(out,'paired.json',report); print('PAIRED_DONE',report,flush=True)


if __name__=='__main__':
    out=Path(sys.argv[1]).resolve(); out.mkdir(exist_ok=False)
    try:
        main(out)
    except BaseException:
        dump(out,'failed.json',dict(traceback=traceback.format_exc())); raise
