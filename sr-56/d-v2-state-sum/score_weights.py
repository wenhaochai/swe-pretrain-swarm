"""Research variant of the output-only kernel: read the three original norm vectors."""
import importlib.util
import sys
from pathlib import Path
from score_only import build


def unpacked(tmp):
    base=build(tmp);s=Path(base.__file__).read_text();i=s.index('    def _score_only_kernel(');j=s.index('    @triton.jit',i);k=s[i:j]
    old='ln_w = tl.load(W_ptr + pid_q * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)';assert k.count(old)==1
    k=k.replace('P_ptr, Q_ptr, W_ptr,','P_ptr, Q_ptr, W0, W1, W2,').replace(old,'w_ptr = tl.where(pid_q == 0, W0, tl.where(pid_q == 1, W1, W2))\n            ln_w = tl.load(w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)');s=s[:i]+k+s[j:];line='        w3 = torch.stack([q_ln_w, k_ln_w, v_ln_w], dim=0)\n';assert s.count(line)==1
    gate='if not torch.is_grad_enabled() and nb in (1,3) and q2.shape[0]==3:';assert s.count(gate)==1;s=s.replace(line,'').replace(gate,gate[:-1]+' and all(w.is_contiguous() and w.shape==(q2.shape[1],) and w.dtype==q_ln_w.dtype for w in (q_ln_w,k_ln_w,v_ln_w)):').replace('](p,q,w3,*_pad_block_ptrs','](p,q,q_ln_w,k_ln_w,v_ln_w,*_pad_block_ptrs');anchor='            y = _BlockAttnResNQFn.apply(partial, q2, w3';assert s.count(anchor)==1;s=s.replace(anchor,'    '+line+anchor)
    path=tmp/'ar_separate_weights.py';path.write_text(s);spec=importlib.util.spec_from_file_location('ar_separate_weights',path);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m
