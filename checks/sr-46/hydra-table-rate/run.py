"""Train the fixed-table × quiet projection cell and replay the unit-rate control."""
import hashlib
from pathlib import Path

rate_script = Path('/workspace/hydra-projrate46/run.py')
rate_hash = hashlib.sha256(rate_script.read_bytes()).hexdigest()
assert rate_hash == '28c78350f929bb28cd082534d612ddd29cdb5a75c68b0c3c25c7f449ac384dab'
text = rate_script.read_text()
marker = "\nread='''"
assert text.count(marker) == 1
exec(compile(text.split(marker)[0], str(rate_script), 'exec'))

# The inherited setup creates a fresh model, groups and update schedule, not a checkpoint.
m.memory.tables.requires_grad_(False)
entries = list(m.memory.tables.parameters())
assert len(entries) == 4 and sum(v.numel() for v in entries) == 653440
assert proj.requires_grad and not opt.state

def table_hashes():
    return [hashlib.sha256(v.detach().numpy().tobytes()).hexdigest() for v in entries]

fixed_ref = Path('/workspace/hydra-fixedtable46') / f'{seed}.json'
assert digest(fixed_ref) == {46211:'d9013af7b819ca31cad4d32061f4c794a866571ab246c50a7e37b5bd1394a724',46212:'07c9e6a881d1a49b4a77412d0debea33f49774ceabb3b64016284f491ebc4fed'}[seed]
fixed = json.loads(fixed_ref.read_bytes())
assert table_hashes() == fixed['table_init_sha'] and r['per_repo_bytes'] == fixed['per_repo_bytes']
r.update(table_mode='fixed', table_init_sha=table_hashes(), rate_source_sha=rate_hash, fixed_ref_sha=digest(fixed_ref))
for step, batch in enumerate(schedule, 1):
    m.train(); loss=F.cross_entropy(logits(m,x[batch]).transpose(1,2),y[batch],reduction='none'); weights=weight[batch]; opt.zero_grad(); ((weights*loss).sum()/weights.sum()).backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step()
    if step not in (32,96,256): continue
    assert table_hashes() == r['table_init_sha'] and all(v.grad is None and v not in opt.state for v in entries)
    m.eval(); native = readout(); key = str(step)
    if arm == 'unit': assert native == fixed['runs'][key]['native']
    r['runs'][key] = native; r['projection_norms'][key] = float(proj.detach().norm()); save()
    print(seed,arm,step,sum(native['arg_bits'])/3924,flush=True)
assert not s._DEV_EVENTS
r['seconds'] = time.monotonic()-t0; save()
