"""Generate a source-only sparse-EB arm from the pinned args8 timed recipe, into a NEW directory.

No data files or pretrained state are inputs to this build step. All statistics are fitted by
train.py from its ephemeral tokenizer and retokenized TRAIN fit sample inside the official job.
"""
import ast
import hashlib
from pathlib import Path
import shutil
import sys
HERE=Path(__file__).resolve().parent
PINS=dict(train='a45341b38c702866e5618dd4e59d700274c4e9816ec581a32cd26f407c2b0664',model='51191c0489c2f6cf8ea77a74dea39a3714c20aca42432d9c3b427dce35b99c22',args_prior='29e3c4216a424db1666c6d6e544d2fafa0b0a73b69cb202b17d1fdc691d57a4b',cuda_kernels='9961577a834eafa7f59242d3ac6dc47caf70f12a6b395560279de48ae4953d6a')


def make(src,dst):
    for k,h in PINS.items():assert hashlib.sha256((src/(k+'.py')).read_bytes()).hexdigest()==h
    dst.mkdir(exist_ok=False)
    for p in sorted(src.iterdir()):
        if p.is_file() and (p.suffix=='.py' or p.name=='budget.json'):shutil.copyfile(p,dst/p.name)
    shutil.copyfile(HERE/'assemble.py',dst/'eb_assemble.py');shutil.copyfile(HERE/'kernel.py',dst/'eb_kernel.py')
    def change(k,edits):
        p=dst/(k+'.py');s=p.read_text()
        for a,b in edits:
            assert s.count(a)==1,(k,a);s=s.replace(a,b)
        ast.parse(s);p.write_text(s)
    change('args_prior',[
        ('def count_args(tokens, offsets, docs, tok):','def count_args(tokens, offsets, docs, tok):'),
        ('    counts = np.zeros(tok.vocab_size, dtype=np.int64)','    pairs = []'),
        ('        np.add.at(counts, np.asarray(ids, dtype=np.int64)[mask], 1)\n    return counts','''        pos = np.flatnonzero(mask)
        pos = pos[pos > 0]  # zero has no preceding token in this document
        vocab_ids = np.asarray(ids, dtype=np.int64)
        pairs.append(vocab_ids[pos-1]*tok.vocab_size + vocab_ids[pos])
    return np.concatenate(pairs) if pairs else np.empty(0, np.int64)'''),
        ('    buf = torch.from_numpy(counts).to(device)'+(src/'args_prior.py').read_text().split('    buf = torch.from_numpy(counts).to(device)')[1],'''    from eb_assemble import build
    return build(counts, tok.vocab_size, device)
''')])
    change('model',[
        ('def head_logits(raw, marginal_bias):\n    return 23.0 * torch.sigmoid((raw.float() + 5.0) / 7.5) + marginal_bias','''def head_logits(raw, marginal_bias, left, labels, bonuses):
    z = 23.0 * torch.sigmoid((raw.float() + 5.0) / 7.5) + marginal_bias
    return z.scatter_add_(1, labels[left].long(), bonuses[left])'''),
        ('self.model.marginal_bias)\n        return out.view','self.model.marginal_bias, ids.reshape(-1)[i:i+1024], self.model.eb_labels, self.model.eb_bonuses)\n        return out.view'),
        ('    model.eval()\n    return _M','''    table = torch.load(os.path.join(out_dir, "eb.pt"), map_location=dev, weights_only=True)
    model.eb_labels = table['labels']; model.eb_bonuses = table['bonuses']
    assert model.eb_labels.shape == model.eb_bonuses.shape == (model.c['vocab'],32)
    assert model.eb_labels.dtype == torch.int32 and model.eb_bonuses.dtype == torch.float32
    model.eval()
    return _M''')])
    change('cuda_kernels',[
        ('def _ensure_cuda_include_dirs():','''from eb_kernel import build as _build_sparse_ce
_DENSE_CE_ONLINE_BF16_INPLACE_SOURCE = _build_sparse_ce(_DENSE_CE_ONLINE_BF16_INPLACE_SOURCE)

def _ensure_cuda_include_dirs():'''),
        ('        conj_tgt=None, beta_conj: float = 0.0, compute_wgrad: bool = True,','        conj_tgt, beta_conj: float, compute_wgrad: bool, left, labels, bonuses,'),
        ('                        buf_c, ws.bias,','                        buf_c, ws.bias, left[i:i+m], labels, bonuses,'),
        ('                logp = F.log_softmax(23.0 * sig + ws.bias, dim=-1)','''                rows = left[i:i+m]
                z = (23.0 * sig + ws.bias).scatter_add_(1, labels[rows].long(), bonuses[rows])
                logp = F.log_softmax(z, dim=-1)'''),
        ('            None, None, None, None, None, None, None,\n        )\n\n\ndef verify_dense','            None, None, None, None, None, None, None, None, None, None,\n        )\n\n\ndef verify_dense'),
        ('    for beta_conj in (0.0, 0.10):','''    labels = ((torch.arange(vocab,device=device)[:,None] + torch.arange(32,device=device)) % vocab).int().contiguous()
    bonuses = torch.rand((vocab,32),device=device,generator=gen) * 3
    left = torch.randint(vocab,(N,),device=device,generator=gen)
    tgt[:N//2] = labels[left[:N//2],0].long()
    conj[N//2:] = labels[left[N//2:],1].long()
    for beta_conj in (0.0, 0.10):'''),
        ('            conj if beta_conj > 0.0 else None, beta_conj, True,','            conj if beta_conj > 0.0 else None, beta_conj, True, left, labels, bonuses,'),
        ('        logp2 = F.log_softmax(logits2, dim=-1)','        logp2 = F.log_softmax(logits2.scatter_add(1,labels[left].long(),bonuses[left]),dim=-1)')])
    change('train',[
        ('choices=("all", "args8"), default="args8"','choices=("args8",), default="args8"'),
        ('model.marginal_bias.copy_(distributed_prior(toks, offs, holdout_set, ctok, args.seed, device, rank, world))','''bias, model.eb_labels, model.eb_bonuses = distributed_prior(toks, offs, holdout_set, ctok, args.seed, device, rank, world)
            model.marginal_bias.copy_(bias)'''),
        ('W_bf16), mdl.marginal_bias)','W_bf16), mdl.marginal_bias, ids_1d[pred_idx[i:i+1024]], mdl.eb_labels, mdl.eb_bonuses)'),
        ('    loss_pf = CK.FusedDenseBF16CE.apply(','''    labels_pf = torch.zeros((V_pf,32),device=device,dtype=torch.int32)
    bonus_pf = torch.zeros((V_pf,32),device=device)
    loss_pf = CK.FusedDenseBF16CE.apply('''),
        ('ce_ws_pf, None, None, None, None, 0.0, True','ce_ws_pf, None, None, None, None, 0.0, True, ids_pf.reshape(-1), labels_pf, bonus_pf'),
        ('                conj_tgt, beta_conj_cur, True,','                conj_tgt, beta_conj_cur, True, ids, model.eb_labels, model.eb_bonuses,'),
        ('None, 0.0, False,\n                    )\n                    total_loss = total_loss + lam2_cur','None, 0.0, False, tgt.index_select(0,idx2), model.eb_labels, model.eb_bonuses,\n                    )\n                    total_loss = total_loss + lam2_cur'),
        ('None, 0.0, False,\n                    )\n                    total_loss = total_loss + lam3_cur','None, 0.0, False, tgt.index_select(0,idx3+1), model.eb_labels, model.eb_bonuses,\n                    )\n                    total_loss = total_loss + lam3_cur'),
        ('            torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))','''            torch.save({'labels':model.eb_labels.cpu(), 'bonuses':model.eb_bonuses.cpu()},os.path.join(args.out,'eb.pt'))
            torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))''')])

if __name__=='__main__':make(*map(Path,sys.argv[1:3]))
