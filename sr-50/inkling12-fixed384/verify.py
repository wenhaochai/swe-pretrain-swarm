"""Fail-closed checks for the CPU 12x64 fixed-gain ctx384 worker.

After normal R.run_arm_seed model construction/init_weights, before its optimizer:
    ref = freeze(m)                 # independent copies of the original vectors
    init_report = paired_init(m, seed)   # worker seed, NOT 1337 + seed
    probe = diagnostic(R, m, seed)  # once per study, optional for other workers
After constructing the original optimizer, after each real step, and after loading
SWA, call guard(m, opt, ref). Reports are JSON-ready; ref is not. The probe only
updates disposable models on synthetic IDs and never takes a dataset argument.
"""
import copy
import hashlib

import torch
import torch.nn.functional as F


_VALUES = {'post_attn_scale': 2., 'post_mlp_scale': .5}


def _check(ok, message):
    if not ok:
        raise AssertionError(message)


def _names(m):
    _check(len(m.layers) == 12 and m.c['hidden'] == 64, 'expected 12 layers of width 64')
    return {f'layers.{i}.{key}' for i in range(12) for key in _VALUES}


def _gains(mapping):
    return {k for k in mapping if k.rsplit('.', 1)[-1] in _VALUES}


def _equal(a, b, label):
    _check(a.dtype == b.dtype and a.device == b.device and torch.equal(a, b), label)


def freeze(m):
    """Convert exactly 24 normally initialized Parameters to same-name persistent buffers."""
    params = dict(m.named_parameters())
    names = _names(m)
    _check(_gains(params) == names and not _gains(dict(m.named_buffers())), 'unexpected gain layout')
    ref = {}
    for k in sorted(names):
        key = k.rsplit('.', 1)[1]
        p = params[k]
        _check(p.shape == (64,) and p.dtype == torch.float32 and p.requires_grad and p.grad is None, k)
        _equal(p, torch.full_like(p, _VALUES[key]), 'unexpected initial value: ' + k)
        ref[k] = p.detach().clone()
    for k in ref:
        path, key = k.rsplit('.', 1)
        layer = m.get_submodule(path)
        delattr(layer, key)
        layer.register_buffer(key, params[k].detach(), persistent=True)
    return ref


def guard(m, opt, ref):
    """Check exact persistent buffers, absence of grads, and actual optimizer exclusion."""
    names = _names(m)
    params, buffers = dict(m.named_parameters()), dict(m.named_buffers())
    _check(names == set(ref) == _gains(buffers) and not _gains(params), 'gain registration changed')
    for k in names:
        b = buffers[k]
        path, key = k.rsplit('.', 1)
        _check(key not in m.get_submodule(path)._non_persistent_buffers_set, 'not persistent: ' + k)
        _check(not b.requires_grad and b.grad is None, 'buffer has gradient: ' + k)
        _equal(b, ref[k], 'buffer changed: ' + k)
    _check(opt.model is m, 'optimizer bound to different model')
    adam_ids = [id(p) for p in opt.adam_params]
    all_ids = adam_ids + [id(p) for p in opt.muon_params] + [id(opt.head)]
    _check(len(all_ids) == len(params) and set(all_ids) == {id(p) for p in params.values()},
           'optimizer does not cover precisely the remaining parameters')
    group_ids = [id(p) for group in opt.adam.param_groups for p in group['params']]
    _check(sorted(group_ids) == sorted(adam_ids), 'actual Adam groups differ from registered parameters')
    _check({id(p) for p in opt.adam.state} <= set(adam_ids), 'unexpected Adam state owner')


def _learned(m, seed):
    # Original ctor consumes the CPU global RNG; init_weights uses a local seeded generator.
    _check(m.embed.weight.device.type == 'cpu', 'CPU proxy only')
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(1337 + seed)
        learned = type(m)(dict(m.c))
        learned.init_weights(1337 + seed)
    return learned


def _pair(m, learned, seed):
    a, b = m.state_dict(), learned.state_dict()
    names = _names(m)
    fp, lp = dict(m.named_parameters()), dict(learned.named_parameters())
    fb, lb = dict(m.named_buffers()), dict(learned.named_buffers())
    _check(a.keys() == b.keys() and names <= set(a), 'persistent state keys differ')
    _check(not (names & fp.keys()) and lp.keys() == fp.keys() | names, 'parameter split differs')
    _check(not (names & lb.keys()) and fb.keys() == lb.keys() | names, 'buffer split differs')
    h = hashlib.sha256()
    for k in sorted(a):
        _equal(a[k], b[k], 'seeded initialization differs: ' + k)
        h.update(k.encode() + b'\0' + str((a[k].dtype, tuple(a[k].shape))).encode() + b'\0')
        h.update(a[k].contiguous().numpy().tobytes())
    for k in fp:
        _check(fp[k].requires_grad == lp[k].requires_grad, 'trainability differs: ' + k)
    return dict(seed=seed, init_seed=1337 + seed, state_tensors=len(a), equal_state_sha256=h.hexdigest(),
                common_parameters=len(fp), gain_vectors=len(names), gain_elements=sum(a[k].numel() for k in names))


def paired_init(m, seed):
    """Independently reconstruct the learned model at worker seed; verify actual frozen init."""
    return _pair(m, _learned(m, seed), seed)


def diagnostic(R, m, seed):
    """One exact forward/backward comparison and real first update per arm on two made-up docs.

    Uses the worker model's full configuration and R's head readout (the original
    ctx384 gain arm has prior=None and capped=False). Never updates the worker.
    """
    with torch.random.fork_rng(devices=[]):
        return _probe(R, m, seed)


def _probe(R, m, seed):
    fixed, learned = copy.deepcopy(m), _learned(m, seed)
    report = _pair(fixed, learned, seed)
    names = _names(fixed)
    before = {k: v.clone() for k, v in learned.state_dict().items()}
    ref = {k: before[k] for k in names}
    T, V = fixed.c['seq_len'], fixed.c['vocab']
    _check(T == 384 and not fixed.emb_drop_p, 'unexpected ctx384 probe configuration')
    ids = torch.randint(V, (2*T,), generator=torch.Generator().manual_seed(20261203))
    ids[::T] = fixed.c['bos_id']
    cu = torch.tensor([0, T, 2*T], dtype=torch.int32)
    pos = torch.cat([torch.arange(T-1), T + torch.arange(T-1)])
    weights = torch.where(pos % T >= 288, 1., .28)

    def backward(model):
        model.train()
        opt = R.O.ShardedInklingMuonH(model, rank=0, world=1, mom_warm_steps=12)
        opt.zero_grads()
        h = model.hidden(ids, cu, T).float()
        head = opt.head_act_pad[:V].detach().float().requires_grad_(True)
        logits = R.readout(h.index_select(0, pos), head, None, False)
        loss = (F.cross_entropy(logits, ids[pos+1], reduction='none') * weights).sum() / weights.sum()
        _check(loss.isfinite().item(), 'nonfinite probe loss')
        loss.backward()
        return opt, h.detach(), logits.detach(), loss.detach(), head.grad

    fo, *fa = backward(fixed)
    lo, *la = backward(learned)
    guard(fixed, fo, ref)
    for label, a, b in zip(('hidden', 'logits', 'loss', 'detached head gradient'), fa, la):
        _equal(a, b, label + ' differs')
    fp, lp = dict(fixed.named_parameters()), dict(learned.named_parameters())
    compared = 0
    for k, p in fp.items():
        a, b = p.grad, lp[k].grad
        _check((a is None) == (b is None), 'grad presence differs: ' + k)
        if a is not None:
            _equal(a, b, 'common gradient differs: ' + k)
            compared += 1
    grad_max = {k: float(lp[k].grad.abs().max()) for k in sorted(names)}
    _check(all(0 < x < float('inf') for x in grad_max.values()), 'missing finite nonzero gain gradient')
    _check(fa[-1].abs().max().item() > 0, 'zero head gradient')
    for opt, head_grad in ((fo, fa[-1]), (lo, la[-1])):
        opt.step(.024 / 8, .008 / 8, head_grad, [], mom_cd_frac=0.)
        opt.sync_fp32_to_model()
        _check(opt.t == 1, 'expected one optimizer step')
    guard(fixed, fo, ref)
    movements = {}
    for arm, pmap in (('fixed', fp), ('learned', lp)):
        delta = {k: float((p.detach() - before[k]).abs().max()) for k, p in pmap.items()}
        _check(all(x < float('inf') for x in delta.values()), 'nonfinite weight movement')
        movements[arm] = {k: delta[k] for k in ('embed.weight', 'layers.0.o_proj.weight', 'lm_head.weight')}
        _check(min(movements[arm].values()) > 0, 'non-gain weights did not update: ' + arm)
        if arm == 'learned':
            gain_move = {k: delta[k] for k in sorted(names)}
            _check(min(gain_move.values()) > 0, 'learned gain failed to move')
    for k in names:
        state = lo.adam.state.get(lp[k], {})
        _check('exp_avg' in state and state['exp_avg'].abs().max().item() > 0, 'no learned Adam moment: ' + k)
    report.update(synthetic_documents=2, tokens_per_document=T, loss=float(fa[2]),
                  hidden_logits_loss_exact=True, common_gradient_tensors_exact=compared,
                  detached_head_gradient_exact=True, learned_gain_max_abs_grad=grad_max,
                  learned_gain_max_abs_update=gain_move, learned_gain_adam_state=len(names),
                  fixed_gain_gradients=0, fixed_gain_optimizer_state=0, fixed_gain_max_abs_update=0.,
                  other_max_abs_updates=movements)
    return report
