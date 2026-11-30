"""Validate additional counts and compare the historical timing control."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/course-project/column-supplement'
BASE = ROOT / 'results/course-project/scaling'
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
def main():
    manifest=json.loads((OUT/'manifest.json').read_text())
    assert manifest['status']=='complete'
    cfg=manifest['config']
    provenance=json.loads((OUT/'provenance.json').read_text())
    wrapper = 'run_course_column_endpoints.py' if OUT.name.endswith('endpoints') else 'run_course_column_supplement.py'
    assert digest(ROOT/'scripts'/wrapper)==provenance['wrapper_sha256']
    for path, expected in provenance['preserved_files'].items():
        assert digest(ROOT/path)==expected, path
    for path, expected in manifest['sources'].items():
        assert digest(ROOT/path)==expected, path
    schedule=json.loads((OUT/'schedule.json').read_text())
    rows=[json.loads(line) for line in (OUT/'runs.jsonl').read_text().splitlines()]
    planned={r['id']:r for r in schedule}
    lookup={r['id']:r for r in rows}
    assert len(rows)==len(lookup)==len(planned) and len(planned)>0
    assert set(lookup)==set(planned)
    old_rows={r['id']:r for r in [json.loads(line) for line in (BASE/'runs.jsonl').read_text().splitlines()]}
    comparisons=[]
    selection_matches=[]
    for row in rows:
        assert all(row[key]==value for key,value in planned[row['id']].items())
        if row['status']!='converged':
            continue
        assert row['true_relative_residual']<=cfg['rtol']
        assert row['independent_relative_residual']<=cfg['rtol']
        assert np.isclose(row['setup_seconds']+row['solve_seconds'],row['total_seconds'])
        assert row['selected_count']==row['rank']
        paired=row['id'].replace('-'+row['method']+'-', '-'+('nystrom' if row['method']=='schur' else 'schur')+'-')
        assert row['selected_indices_sha256']==lookup[paired]['selected_indices_sha256']
        if row['rank'] in provenance['control_counts']:
            assert row['selected_indices_sha256']==old_rows[row['id']]['selected_indices_sha256']
        refid=f"{row['case']}-primary-n16384-direct-m0-r{row['repeat']}"
        assert old_rows[refid]['status']=='converged'
        ref=np.load(BASE/'solutions'/f'{refid}.npy')
        solution=np.load(OUT/'solutions'/f"{row['id']}.npy")
        comparisons.append(dict(id=row['id'],reference_id=refid,reference_path=str((BASE/'solutions'/f'{refid}.npy').relative_to(ROOT)),reference_sha256=digest(BASE/'solutions'/f'{refid}.npy'),solution_path=str((OUT/'solutions'/f"{row['id']}.npy").relative_to(ROOT)),solution_sha256=digest(OUT/'solutions'/f"{row['id']}.npy"),relative_coefficient_error=float(np.linalg.norm(solution-ref)/np.linalg.norm(ref))))
        selection_matches.append(dict(id=row['id'],paired_id=paired,match=True))
    grouped=defaultdict(list)
    for row in rows:
        grouped[(row['case'],row['regime'],row['n'],row['method'],row['rank'])].append(row)
    fields=['total_seconds','setup_seconds','solve_seconds','kernel_seconds','selection_seconds','factor_seconds','iterations','worker_peak_rss_mib']
    groups=[]
    for key, records in sorted(grouped.items()):
        case,regime,n,method,rank=key
        good=[r for r in records if r['status']=='converged']
        group=dict(case=case,regime=regime,n=n,method=method,rank=rank,repeats=len(records),converged=len(good),statuses=dict(Counter(r['status'] for r in records)),complete=len(good)==len(records)==cfg['repetitions'])
        if good:
            for field in fields:
                values=[r[field] for r in good]
                group[field]=float(np.mean(values))
                group[field+'_min']=float(min(values))
                group[field+'_max']=float(max(values))
        groups.append(group)
    old_groups=json.loads((BASE/'summary.json').read_text())['groups']
    controls=[]
    for group in groups:
        if group['rank'] not in provenance['control_counts'] or not group['complete']:continue
        historical=next(r for r in old_groups if r['case']==group['case'] and r['regime']==group['regime'] and r['n']==group['n'] and r['method']==group['method'] and r['rank']==group['rank'])
        result=dict(case=group['case'],method=group['method'],rank=group['rank'],new=group,historical=historical)
        result['timing_ratio_new_over_historical']=group['total_seconds']/historical['total_seconds']
        result['timing_change_percent']=100*(result['timing_ratio_new_over_historical']-1)
        result['raw_timing_ranges_overlap']=max(group['total_seconds_min'],historical['total_seconds_min'])<=min(group['total_seconds_max'],historical['total_seconds_max'])
        result['iterations_equal']=group['iterations']==historical['iterations']
        controls.append(result)
    summary=dict(status=manifest['status'],scheduled=len(schedule),observed=len(rows),statuses=dict(Counter(r['status'] for r in rows)),groups=groups,coefficient_checks=comparisons,paired_selection_checks=selection_matches,controls=controls,aggregation=cfg['aggregation'],input_sha256=manifest['input_sha256'],sources_unchanged=True,original_evidence_unchanged=True,max_independent_residual=max((r['independent_relative_residual'] for r in rows if r['status']=='converged'),default=None),max_coefficient_error_converged=max((r['relative_coefficient_error'] for r in comparisons),default=None),provenance_path='results/course-project/column-supplement/provenance.json')
    save(OUT/'summary.json',summary)
    columns=['case','regime','n','method','rank','repeats','converged','complete']+sum(([field,field+'_min',field+'_max'] for field in fields),[])
    with (OUT/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');writer.writeheader();writer.writerows(groups)
    print(json.dumps({key:summary[key] for key in ['observed','statuses','max_independent_residual','max_coefficient_error_converged']},indent=2))
    for control in controls:
        print(control['case'],control['method'],'m'+str(control['rank'])+' historical',round(control['historical']['total_seconds'],3),'new',round(control['new']['total_seconds'],3),'change%',round(control['timing_change_percent'],1),'iterations_equal',control['iterations_equal'],'ranges_overlap',control['raw_timing_ranges_overlap'])
    for group in groups:
        print(group['case'],group['method'],group['rank'],group['statuses'],round(group.get('total_seconds',float('nan')),3),group.get('iterations'))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--directory',choices=['column-supplement','column-supplement-endpoints'],default='column-supplement')
    args=parser.parse_args()
    OUT=ROOT/'results/course-project'/args.directory
    main()
