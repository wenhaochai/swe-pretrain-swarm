"""Post hoc descriptive sensitivity, using only the committed training-proxy rows."""
import json
from pathlib import Path
from statistics import fmean, median

HERE = Path(__file__).resolve().parent


def load(p):
    return json.loads(p.read_text())


def summarize(rows, omitted=None):
    eq, pooled = [], []
    for repos in rows.values():
        selected = [(delta, size) for repo, (delta, size) in repos.items() if repo != omitted]
        eq.append(fmean(v for v, _ in selected))
        pooled.append(sum(v*w for v, w in selected) / sum(w for _, w in selected))
    return {'equal_repo': fmean(eq), 'pooled_byte': fmean(pooled)}


def main():
    manifest = load(HERE/'manifest.json'); published = load(HERE/'results.json')
    rows, stats = {}, {}
    for seed, fold in manifest['folds'].items():
        base, fresh = [load(HERE/'aggregate_rows'/f'{seed}-{arm}.json') for arm in ('native','fresh')]
        assert base['panel_sha256'] == fresh['panel_sha256'] == fold['panel_sha256']
        cov = {r['repo']:r['arg_bytes'] for r in fold['coverage'] if r['windows']}
        assert set(base['repo_bpb']) == set(fresh['repo_bpb']) == set(cov)
        diffs = {k:(fresh['repo_bpb'][k]-base['repo_bpb'][k], w) for k,w in cov.items()}
        rows[seed] = diffs
        vals = [x for x,_ in diffs.values()]
        stats[seed] = dict(repos=len(vals), improved=sum(x<0 for x in vals), median_delta=median(vals),
                           arg_target_delta=fresh['trace']['arg_targets']-base['trace']['arg_targets'],
                           unique_sequence_delta=fresh['trace']['unique_sequences']-base['trace']['unique_sequences'])
    full = summarize(rows)
    assert all(abs(v-published['mean_delta'][k]) < 1e-10 for k,v in full.items())
    # Remove every occurrence of an identity, not just one occurrence in one fold.
    identities = set().union(*rows.values())
    loo = [summarize(rows, omitted=k) for k in sorted(identities)]
    out = dict(scope='post hoc; folds overlap, not significance or causal attribution', by_seed=stats,
               distinct_repos=len(identities), full=full,
               leave_one_repository_out_range={k:[min(r[k] for r in loo),max(r[k] for r in loo)] for k in full})
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
