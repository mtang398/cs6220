"""Combine only the newly measured seven-count grid, preserving both campaigns."""
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/course-project/column-supplement'
END=ROOT/'results/course-project/column-supplement-endpoints'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    paths=[OUT/'summary.json',END/'summary.json']
    summaries=[json.loads(p.read_text()) for p in paths]
    assert all(s['status']=='complete' and s['sources_unchanged'] and s['original_evidence_unchanged'] for s in summaries)
    assert len({s['input_sha256'] for s in summaries})==1
    groups=sorted([g for s in summaries for g in s['groups']],key=lambda g:(g['case'],g['method'],g['rank']))
    keys={(g['case'],g['regime'],g['n'],g['method'],g['rank']) for g in groups}
    assert len(keys)==len(groups)==28
    counts=[128,256,512,768,1024,1536,2048]
    for case in ['broad','narrow']:
        for method in ['schur','nystrom']:
            assert sorted(g['rank'] for g in groups if g['case']==case and g['method']==method)==counts
    checks=[c for s in summaries for c in s['coefficient_checks']]
    full=dict(status='complete',scheduled=sum(s['scheduled'] for s in summaries),observed=sum(s['observed'] for s in summaries),groups=groups,counts=counts,coefficient_checks=checks,controls=[c for s in summaries for c in s['controls']],input_sha256=summaries[0]['input_sha256'],sources_unchanged=True,original_evidence_unchanged=True,max_independent_residual=max(s['max_independent_residual'] for s in summaries),max_coefficient_error_converged=max(s['max_coefficient_error_converged'] for s in summaries),aggregation='Arithmetic mean and raw min/max of two complete timings per configuration; repeat2 reverses method/count order within each bandwidth and campaign.',timing='All seven counts were measured in adjacent supplemental campaigns with the unchanged solver, same original inputs, primary regularization, same selection seed, one BLAS thread, and no wall-time or iteration limit.',historical_values_included=False,baseline='Cholesky was not remeasured; no historical baseline times are included in these groups.',source_summaries=[dict(path=str(p.relative_to(ROOT)),sha256=digest(p)) for p in paths],source_provenance=[str(p.parent.relative_to(ROOT)/'provenance.json') for p in paths],source_raw_records=[dict(path=str(p.parent.relative_to(ROOT)/'runs.jsonl'),sha256=digest(p.parent/'runs.jsonl')) for p in paths])
    (OUT/'full-grid-summary.json').write_text(json.dumps(full,indent=2,allow_nan=False)+'\n')
    print('groups',len(groups),'solves',full['observed'],'maxres',full['max_independent_residual'],'maxcoef',full['max_coefficient_error_converged'])
    for g in groups:print(g['case'],g['method'],g['rank'],g['complete'],round(g.get('total_seconds',float('nan')),3),g.get('iterations'))
if __name__=='__main__':main()
