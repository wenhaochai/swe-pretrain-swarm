"""Local CPU horizon study only: keep the 2-step smoke corpus at 96 documents.
Run with python -I cpu_horizon.py NEW_EMPTY_OUTPUT_DIR [--seed ...].
The packaged trainer is not modified. No checkpoint from here is submitted.
"""
import sys
from pathlib import Path

recipe = Path(__file__).resolve().parent/'recipe'
source = (recipe/'train.py').read_text()
old = 'if 0 < args.max_steps <= 16 and args.seq_len < 8192:\n            n_use = min(n_total, max(96, args.max_steps * args.batch * 10))'
assert source.count(old)==2
source = source.replace(old,'if args.seq_len == 256:\n            n_use = min(n_total, 96)')
# Optional torch seed intervention leaves all explicit data, tokenizer and fit seeds alone.
if '--torch-seed' in sys.argv:
    i = sys.argv.index('--torch-seed'); init_seed = int(sys.argv[i+1]); del sys.argv[i:i+2]
    assert source.count('torch.manual_seed(args.seed)') == 1
    source = source.replace('torch.manual_seed(args.seed)',f'torch.manual_seed({init_seed})')
if '--trunk-seed' in sys.argv:
    i = sys.argv.index('--trunk-seed'); trunk_seed = int(sys.argv[i+1]); del sys.argv[i:i+2]
    assert source.count('model.reset_parameters(args.seed)') == 1
    source = source.replace('model.reset_parameters(args.seed)',f'model.reset_parameters({trunk_seed})')
if '--force-ema' in sys.argv:
    sys.argv.remove('--force-ema')
    old_choice = 'use_ema_win = bool(val_b > 0 and bpb_ema < bpb_raw - 1e-5)'
    assert source.count(old_choice)==1
    source = source.replace(old_choice,'use_ema_win = True')
if '--midpoint' in sys.argv:
    sys.argv.remove('--midpoint')
    snapshot = '                    row_nu_ema = opt.sync_fp32_to_model(use_ema=True)'
    finalize = '                    ema_info = {'
    assert source.count(snapshot)==source.count(finalize)==1
    source = source.replace(snapshot, '                    raw_state = {k:v.clone() for k,v in model.state_dict().items()}\n'+snapshot)
    # Both probes still run. Use the actual trajectory's endpoints, not diagnostic files.
    begin = source.index('                    if use_ema_win:',source.index(snapshot))
    end = source.index(finalize,begin)
    source = source[:begin]+'''                    assert not args.dyn_eval and device.type=='cpu'
                    for k,v in model.state_dict().items():
                        if v.is_floating_point(): v.copy_(torch.lerp(raw_state[k].float(),v.float(),.5).to(v.dtype))
                        else: assert torch.equal(raw_state[k],v)
                    model._ws_dirty = True
                    row_nu_final = row_nu_raw
                    use_ema_win = False  # Custom policy, neither endpoint deployed.
'''+source[end:]
    source = source.replace(finalize,finalize+'\n                        "deployed_policy": "midpoint",')
out = Path(sys.argv[1]); assert not out.exists() or not any(out.iterdir())
sys.argv = [str(recipe/'train.py'),'--data','/data','--out',str(out),'--seed','0','--max_steps','192','--seq_len','256','--batch','2','--layers','2','--hidden','64','--heads','4','--kv_heads','4','--mlp_dim','128','--target_vocab','1024','--tok_fit_docs','20','--tok_fit_slice_toks','512','--tok_fit_max_mb','1','--prog_3stage','0','--compile','0','--ctx_warmup','64','--window_schedule','128,-1','--ptr_steps','20','--log_every','32',*sys.argv[2:]]
__file__ = str(recipe/'train.py')
exec(compile(source,__file__,'exec'),globals())
