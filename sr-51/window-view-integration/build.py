"""Build only the clean training recipe, not the experiment harness."""
import hashlib,shutil,sys
from pathlib import Path
here=Path(__file__).resolve().parent
parent=here.parent/'inkling2-unloop24-args8-60m'/'recipe'
files='args_prior.py atomic_tagger.py budget.json cuda_kernels.py inkling_attn_fused.py inkling_attnres.py inkling_sconv.py marginal.py model.py optim_zero1.py source_bytes.py train.py'.split()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def build(out):
    out.mkdir();p=parent/'train.py';assert sha(p)=='a45341b38c702866e5618dd4e59d700274c4e9816ec581a32cd26f407c2b0664'
    for name in files:
        if name!='train.py':shutil.copyfile(parent/name,out/name)
    donor=here.parent/'two-window-args'/'pick.py';assert sha(donor)=='dd8502c08e115b02e023d966a80b8b70b0c15ee35daa3ec8f320a32b440aa69d';selector=donor.read_text().split('def choose',1)[1].split('\ndef test():',1)[0];text=p.read_text()
    for old,new,n in [
        ('def build_eval_aligned_bins(', 'def choose_args_window'+selector+'\ndef build_eval_aligned_bins(',1),
        ('    ap.add_argument("--one_win_per_sess"','    ap.add_argument("--two_window_args", type=int, choices=(0, 1), default=0)\n    ap.add_argument("--one_win_per_sess"',1),
        ('    epoch: int = 0,\n):\n    if sess_indices','    epoch: int = 0,\n    choice=None,\n):\n    if sess_indices',1),
        ('            w = (int(epoch) + hv) % n_win','            w = (int(epoch) + hv) % n_win\n            if choice is not None:\n                w = choose_args_window(w, n_win, slo, shi, T, warm, *choice)',1),
        ('    layer_windows=None,\n):\n    keep_mask','    layer_windows=None, choice=None,\n):\n    keep_mask',1),
        ('sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,','sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch, choice=choice,',2),
        ('        def pack_fn(T_stage: int, ep: int):','        choice = (np.asarray(cats_mmap), np.asarray(toks), ctok.eos_id) if args.two_window_args else None\n\n        def pack_fn(T_stage: int, ep: int):',1),
        ('                layer_windows=logical_windows,','                layer_windows=logical_windows, choice=choice,',1)]:
        assert text.count(old)==n,old;text=text.replace(old,new)
    compile(text,'train.py','exec');(out/'train.py').write_text(text);assert sorted(files)==sorted(x.name for x in out.iterdir())

if __name__=='__main__':build(Path(sys.argv[1]))
