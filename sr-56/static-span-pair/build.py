"""Build strict static-trunk arms from checked-in pinned sources into new directories."""
import ast
import hashlib
import json
from pathlib import Path
import sys
from textwrap import dedent,indent

here=Path(__file__).resolve().parent
arm,dst=sys.argv[1:]; assert arm in ('control','no_repeat'); dst=Path(dst).resolve(); dst.mkdir()
base=here.parent/'fasttag-safe-900'; hashes=json.loads((base/'archive.json').read_text())['members']
def source(name):
    raw=(base/'payload'/name).read_bytes(); assert hashlib.sha256(raw).hexdigest()==hashes[name]; return raw.decode()
def replace(s,a,b):
    assert s.count(a)==1,a; return s.replace(a,b)
for name in ('atomic_tagger.py','optim_zero1.py','cuda_kernels.py','triton_kernels.py'):
    (dst/name).write_text(source(name))
# Keep just the distributed pure-trunk validation function from the original fitter.
f=source('fit_pointer.py'); fn=f[f.index('@torch.no_grad()'):f.index('\ndef fit(')].rstrip(); assert 'pointer' not in fn
s=source('train.py'); s=replace(s,'import fit_pointer as FP\n',''); s=replace(s,'def probe_corpus_adaptation(',fn+'\n\n\ndef probe_corpus_adaptation('); s=s.replace('FP.eval_trunk_bpb','eval_trunk_bpb')
s=s[:s.index('                if args.ptr_enable:\n                    eff_ptr_steps')]+s[s.index('                finalized_in_clock = True'):]; s=replace(s,'--max_steps", type=int, default=0','--max_steps", type=int, default=3000')
s=replace(s,'--dyn_eval", type=int, default=0','--dyn_eval", type=int, choices=(0,), default=0'); s=replace(s,'--ptr_enable", type=int, default=1','--ptr_enable", type=int, choices=(0,), default=0')
for name in ('ptr_steps','ptr_force_save','ptr_fit_docs'):
    s=''.join(line for line in s.splitlines(keepends=True) if not line.startswith(f'    ap.add_argument("--{name}"'))
s=replace(s,'k_ptr_fit = int(args.ptr_fit_docs) if args.ptr_enable else 0','k_ptr_fit = 0'); s=replace(s,'k_ptr_fit = min(8, max(2, len(offs) // 16)) if args.ptr_enable else 0','k_ptr_fit = 0')
if arm=='no_repeat': s=replace(s,'--tok_fit_tc_frac", type=float, default=0.10','--tok_fit_tc_frac", type=float, default=0.00')
assert 'FP.' not in s; ast.parse(s); (dst/'train.py').write_text(s)
s=source('model.py'); i=s.index('        self.pointer = None'); j=s.index('    def tokenize(',i); s=s[:i]+'\n'+s[j:]; i=s.index('    def _apply_pointer_row'); j=s.index('    @torch.no_grad()\n    def logits',i); s=s[:i]+s[j:]; i=s.index('        ids_cpu = ids if',s.index('class _M:')); j=s.index('        ids = ids.to',i); s=s[:i]+s[j:]; i=s.index('        eta_sum =',i); j=s.index('            cu, _, pos_ids',i); k=s.index('            if need_mid:',j); m=s.index('                h = self.model.hidden(',k); n=s.index('                h_mid = None',m); o=s.index('            W =',n); q=s.index('            if need_mid and T > 0:',o); r=s.index('\ndef load(out_dir',q); s=s[:i]+indent(dedent(s[j:k]),'        ')+indent(dedent(s[m:n]),'        ')+indent(dedent(s[o:q]),'        ')+'        return out.view(B, T, -1)\n\n'+s[r:]; i=s.index('    ptr_path =',s.index('def load(out_dir')); s=s[:i]+'    return runner\n'; assert 'self.pointer' not in s and 'from pointer' not in s; ast.parse(s); (dst/'model.py').write_text(s)
