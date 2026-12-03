"""Read-only evidence and data gate for the fixed-only T384 replication.

setup() does not construct a model. If the original cache is absent, call only
historical study.prep in an isolated child and discard its temporary files.
An existing but inconsistent cache is an error, never a reason to regenerate.
"""
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = HERE.parent / 'inkling12-gains-ctx384'
CACHE = Path('/tmp/sr50-ctx384-out')
BRANCH = 'sr-50/inkling12-gains-ctx384'
REV = '4ed22ecf1e50dcec5b4d701b61402ac6794ae092'
ARMS = {'parent': ROOT/'sr-69/exp08-inkling-noloop-60m',
        'gain': HERE.parent/'inkling12-subscale-only/recipe'}
RECIPE_REVS = {'parent': 'd098e66c420d97d9fa1d03129243f38a32026c01',
               'gain': 'c217c828944c6db0240b63c0033e6d75b5c17aab'}
RECIPE_HASH = {'parent': 'cff74b521240c3d9e569d325fb6ca1b654b2b824d0cf49fff4e035ab4f2f2a18',
               'gain': '8f3416002d3d5e308d3380889047418c53470bd4ff20ae693551a89f667324e5'}
MODEL_HASH = {'parent': 'cfa4026c79a5cf92187aab612a3d4f24cbc0163665a16438a5a6479a59de9ba5',
              'gain': 'c0898b26c400a8f664f177fced64fcb18aad812ac616455fbdf60ac72d2ff883'}
OPT = 'faac6eb90c7efc1c603c6206da65bb8d28bf0bb8c00aefc741aaa0f47a217468'
BASE_FILES = {
    'results.json': '0f82b5ae58887b87de4c2a5c74474d8a9d6e25bf5d64bf9a26f39be52e09fe0d',
    'panel.json': '2a87ff0eb6d9943b6fb07e489ec50c2bd07765a66f739039cc639e2b0d355756',
    'run.py': 'd56a587ebf515fc02b73ea299df23ca93e92c2fffe7c9bd185b463e6f7a47064',
    'study.py': '8fbcfb9fd1b07041768bf91a3c485cb0de6b2ea5cec2a4add7bddfa9743c6a48',
    'gain_factors.py': 'd772bff2db98d9c0162bf4ec86542e87b13f61f8fe6946b32744418006c17d9e',
}
NPZ = '32ee7605aa3fa8f2e7a4487905556b57838ace8867ae251d331f0ebbc0e47304'
CORPUS = '64ef9c3b307219403a7b54921744d703206693993f5c915fb191b13221f47a39'
ARRAYS = {
    'v': '44f0f1c0728432666d783f7be51db3f7925c16b15a1b8d9354ec4139d901e3c8',
    'lens': 'f13e39fc438be75d774fb16b44e628173ca73e3cbdfb8f7b7ca921d0d763cce5',
    'train': '38788bc05cd7d57849654f37da78142878c84bdfc360c9415fd23ed51442f830',
    'trainmask': 'e07fb5daf96491c5f42fc55e04b1817df9ef81bf6e72a3a18dfb23fa2503c34e',
    'trainbytes': '61b2ba6e679981d0ad0fd3c1b3b2018faa9ada05cc1886eb9f06a6be24a7158e',
    'A': '11983d0f641e1eaf37f00001bf2ceeb68d0633b576bceba1fa2eebcee61288fb',
    'Amask': '1fb5636186b2758a127b058888925e99eae33f06519990ab63f633f565f2b2a9',
    'Abytes': '290119bcb54c49b3ec4c3ef9294f974055be194b63c5ea3e1b2d923e66369e90',
    'B': '7bafe00f17350daf0307e466a742e25d0793226a5aa5aa62b58679d515710551',
    'Bmask': 'fc5dd8aebeb90d3b3b2c375eadf9bc1b0748ac8a782df11f09b35c3b2c28e4d8',
    'Bbytes': '3e9009dc4e6f62d8f14adfcc3b46603463e00c34fdea8206bcce090acca84292',
}
SEEDS = (56, 57, 58, 59)
SUPERVISION = dict(zip(SEEDS, (
    '98dfeffc0adeb9cf9333440ec90b8b2dcd08cd67a4ea01f32b69b07b1d733e87',
    'f79df1e2be856221438b7b6c76697feac4363c5d1b189bdfbe1b09c7c7b2822f',
    'ea6eb630bf35ab2ff5e1df68160c3df54e61a4dadd07812f9aabe5b8cf06ed97',
    '6fdacec0897347639067b41bfa2ed16e4a2ac1fa8da226129140b6e70c7ed8c3')))
PARENT = (1.956052828839569, 1.923133048563223, 1.8392604781674842, 1.8869388453204687)
LEARNED = (1.9309440587272015, 1.9147749837832138, 1.8297045275107342, 1.8475785855932056)


def require(test, label):
    if not test:
        raise ValueError('T384 input verification failed: ' + str(label))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args])


def provenance():
    # Anchor in the immutable published commit, not its possibly moving branch tip.
    git('merge-base', '--is-ancestor', REV, 'HEAD')
    checked = {}
    for name, want in BASE_FILES.items():
        data = (BASE/name).read_bytes()
        require(digest(data) == want and data == git('show', REV+':'+BRANCH+'/'+name), name)
        checked[name] = data
    for arm, p in ARMS.items():
        rel = str(p.relative_to(ROOT)); rev = RECIPE_REVS[arm]
        git('merge-base', '--is-ancestor', rev, REV)
        h = hashlib.sha256()
        for f in sorted([*p.glob('*.py'), p/'budget.json']):
            data = f.read_bytes()
            require(data == git('show', f'{rev}:{rel}/{f.name}'), f)
            h.update(f.name.encode()+b'\0'+hashlib.sha256(data).digest())
        require(h.hexdigest() == RECIPE_HASH[arm], arm+' full recipe')
        require(digest((p/'model.py').read_bytes()) == MODEL_HASH[arm], arm+' model')
        require(digest((p/'optim_zero1.py').read_bytes()) == OPT, arm+' optimizer')
    # Historical scalar endpoints did not serialize initialization states or init seeds.
    # Report the actual seeded calls in the hash-verified executor, not invented receipts.
    init_calls = ['torch.manual_seed(1337 + seed)', 'm.init_weights(1337 + seed)',
                  'rng = np.random.RandomState(10000 + seed)']
    harness = checked['run.py'].decode().split('def run_arm_seed(', 1)[1].split('def readout(', 1)[0]
    require(all(harness.count(call) == 1 for call in init_calls), 'init/sampler seed source')
    info = dict(branch=BRANCH, commit=REV, files_sha256=BASE_FILES.copy(),
                model_sha256=MODEL_HASH.copy(), optimizer_sha256=OPT,
                recipe_sha256=RECIPE_HASH.copy(), recipe_commits=RECIPE_REVS.copy(),
                recipe_paths={arm:str(p.relative_to(ROOT)) for arm,p in ARMS.items()},
                ancestor_cpu_harness='sr-50/inkling2-value-lag-bank@fae827c3c2f484040cbea349f0a7fdedc3681388',
                init_seed_evidence=dict(source=BRANCH+'/run.py:run_arm_seed', calls=init_calls,
                                        historical_init_state_saved=False))
    return info, json.loads(checked['results.json']), checked['panel.json']


def prepare_temp(out):
    # prep fits the original train-only BPE, never model weights. No historical worker/main.
    with Path('/data/train/sessions.jsonl.gz').open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    require(h.hexdigest() == CORPUS, 'train corpus')
    for name, sha in [('appl.py', 'bdc41c3ef1f3c24884cea07de78ab176fcc408fbcbaf03c3aef26c05eb9c84b3'),
                      ('score.py', '818a91e8cc39be1da9935b0c72911442623cc14e46e7c56ead5b69ca885c0409')]:
        require(digest((Path('/task/nanotb')/name).read_bytes()) == sha, name)
    subprocess.run([sys.executable, '-I', '-B', '-c',
                    'import sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); '
                    'import study; study.prep(Path(sys.argv[2]))', str(BASE), str(out)],
                   cwd=out, check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))


def load_windows(folder, panel_bytes):
    require((folder/'panel.json').read_bytes() == panel_bytes, 'local panel manifest')
    manifest = json.loads(panel_bytes); sets = manifest['sets']
    fit = set(manifest['tokenizer_fit_repos']); tr, a, b = (set(sets[k]['repo_ids']) for k in ('train','A','B'))
    require(len(fit)==148 and len(tr)==88 and len(a)==len(b)==20 and tr<=fit
            and not ((a|b)&fit or a&b) and 'unknown' not in fit|a|b, 'repo split')
    require(manifest['prior_panel_replay_bytes']==[7071,6822] and manifest['excluded_repos']==1016,
            'prior pool exclusion receipt')
    # Verify then load *the same bytes*, not a second open of a mutable path.
    payload = (folder/'windows.npz').read_bytes(); require(digest(payload)==NPZ, 'windows.npz')
    with np.load(io.BytesIO(payload), allow_pickle=False) as z:
        require(sorted(z.files)==sorted(ARRAYS), 'archive array inventory')
        arrays = {k:z[k] for k in ARRAYS}
    for k, x in arrays.items():
        require(digest(x.tobytes()) == ARRAYS[k], k+' C-order payload')
        x.setflags(write=False)
    v, bos, eos = map(int, arrays['v']); lens = arrays['lens']
    require(arrays['v'].dtype=='<i8' and arrays['v'].shape==(3,) and (v,bos,eos)==(1024,1012,1013)
            and lens.shape==(v,) and lens.dtype=='<i4' and (lens>0).all(), 'tokenizer spec')
    rows = {}; descriptions = {}
    for tag,n,raw,covered,nt in [('train',640,74925,74309,30877), ('A',60,6586,6526,2824), ('B',60,7111,7051,2969)]:
        ids, mask, nb = (arrays[tag+s] for s in ('','mask','bytes')); m = sets[tag]
        require(ids.shape==mask.shape==(n,384) and ids.dtype=='<i8' and mask.dtype==bool
                and nb.shape==(n,) and nb.dtype=='<i8' and (nb>0).all(), tag+' shape/type')
        require((ids[:,0]==bos).all() and ids.min()>=0 and ids.max()<v and not mask[:,:289].any()
                and (mask.sum(1)>=4).all(), tag+' target mask')
        require((m['windows'],m['real_tokens_per_window'],m['bos_per_window'],m['pad'])==(n,383,1,0), tag+' length')
        first = np.argmax(mask,axis=1)-1
        require(m['first_argument_real_predecessors']==dict(min=int(first.min()),median=float(np.median(first)),
                                                          mean=float(first.mean()),max=int(first.max())), tag+' occupancy')
        require(int(mask.sum())==m['arg_tokens']==nt and int(nb.sum())==m['arg_bytes']==raw
                and int(lens[ids[mask]].sum())==covered, tag+' denominators')
        rows[tag]=[]
        for row,flags in zip(ids,mask):
            pos = np.flatnonzero(flags); pos.setflags(write=False); rows[tag].append((row,384,pos))
        descriptions[tag] = dict(**m, raw_arg_bytes=raw, covered_token_bytes=covered)
    return rows, SimpleNamespace(vocab_size=v,bos_id=bos,eos_id=eos), lens, descriptions


def replay(train, seed):
    rng = np.random.RandomState(10000+seed)
    sample, supervision = hashlib.sha256(), hashlib.sha256(); count=0
    for _ in range(100):
        idx = rng.randint(0,len(train),size=2); batch = [train[i] for i in idx]
        sample.update(np.concatenate([x for x,_,_ in batch]).astype('<i8').tobytes())
        sample.update(idx.astype('<i8').tobytes()); weights = np.full((2,383), .28, dtype='<f4')
        for i,(_,_,pos) in enumerate(batch):
            sample.update(pos.astype('<i8').tobytes()); count += len(pos); weights[i,pos-1] = 1.
        supervision.update(np.concatenate([x[1:n] for x,n,_ in batch]).astype('<i8').tobytes())
        supervision.update(weights.tobytes())
    require(supervision.hexdigest()==SUPERVISION[seed], f'full ordered supervision seed {seed}')
    return dict(sample_hash=sample.hexdigest(), supervision_hash=supervision.hexdigest(), sampled_arg_tokens=count,
                context_targets=76600-count, real_targets=76600, windows=200, steps=100,
                init_seed=1337+seed, sampler_seed=10000+seed)


def setup():
    provenance_info, results, panel_bytes = provenance()
    if (CACHE/'windows.npz').exists():
        rows,spec,lens,sets = load_windows(CACHE,panel_bytes)
    else:
        with tempfile.TemporaryDirectory(prefix='sr50-fixed384-prep-') as tmp:
            folder = Path(tmp); prepare_temp(folder); rows,spec,lens,sets = load_windows(folder,panel_bytes)
    require(results['sources']==MODEL_HASH and results['optimizer']==OPT and
            results['panel_file_sha256']==BASE_FILES['panel.json'], 'published sources')
    require((results['windows_per_arm'],results['input_slots_per_arm'],results['real_tokens_per_arm'])==
            (200,76800,76600), 'historical budget')
    pairs, endpoints = results['pairs'], results['per_arm']; streams={}
    require(len(pairs)==4 and len(endpoints)==len({r['pid'] for r in endpoints})==8,'historical fits')
    for i,seed in enumerate(SEEDS):
        tag = 'A' if seed<58 else 'B'; s=streams[str(seed)]=replay(rows['train'],seed); p=pairs[i]
        require((p['seed'],p['panel'],p['parent'],p['gain'],p['delta']) ==
                (seed,tag,PARENT[i],LEARNED[i],LEARNED[i]-PARENT[i]),'published pair '+str(seed))
        for arm in ARMS:
            r, = [x for x in endpoints if x['arm']==arm and x['seed']==seed]
            require(r['steps']==100 and r['n_params']==916736+(1536 if arm=='gain' else 0) and
                    r['sample_hash']==s['sample_hash'] and r['sampled_arg_tokens']==s['sampled_arg_tokens'],
                    f'{arm}-{seed} training stream')
            require(all(math.isfinite(r[k]) and r[k]>0 for k in ('train_s','eval_and_sync_s','total_s','swa_all','swa_arg','arg_bits'))
                    and 0<=r['causal_max_logit_diff']<=1e-3, f'{arm}-{seed} historical checks')
            require(r['raw_arg_bytes']==sets[tag]['raw_arg_bytes'] and
                    r['arg_bits']==r['swa_arg']*sets[tag]['covered_token_bytes'] and
                    r['span_bpb']==r['arg_bits']/r['raw_arg_bytes']==p[arm], f'{arm}-{seed} exact UTF-8 BPB')
    require(results['strict_wins']==sum(p['delta']<0 for p in pairs)==4 and results['four_win_criterion_met'] is True
            and results['mean_delta']==sum(p['delta'] for p in pairs)/4, 'historical aggregate')
    audit = dict(provenance=provenance_info, input_file_sha256=NPZ, arrays_sha256=ARRAYS.copy(),
                 panel_sha256=BASE_FILES['panel.json'], sets=sets, streams=streams, pairs=pairs,
                 repo_split=dict(fit=148,train=88,A=20,B=20,disjoint_eval=True,prior_pool_excluded_repos=1016),
                 supervision_encoding='per update: ordered B=2 x 383 next-token targets (little-endian int64), then their weights (little-endian float32)',
                 denominator='arg_bits = covered-token-byte BPB * covered token bytes; span_bpb = arg_bits / raw UTF-8 argument bytes')
    return rows['train'], {tag:rows[tag] for tag in ('A','B')}, spec,lens,audit
