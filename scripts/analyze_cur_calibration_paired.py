"""Analyze frozen same-session calibration timings, collapsing timing repeats."""
import json
from collections import defaultdict
import numpy as np
from run_cur_calibration_paired import ROOT, OUT, digest, read_rows, FIELDS


def distribution(values):
    x=np.asarray(values,dtype=float)
    if not len(x): return None
    return dict(n=len(x),minimum=float(x.min()),q25=float(np.quantile(x,.25)),
                median=float(np.median(x)),q75=float(np.quantile(x,.75)),maximum=float(x.max()))


def summarize(trials):
    good=[t for t in trials if t['both_verified']]
    result=dict(configurations=len(trials),mutually_verified=len(good),
                ratio_definition='quadratic / chernoff; values above 1 favor Chernoff',
                seconds={},ratios={},paired_seconds_saved={},repeat_relative_range={})
    for metric in ['construction','including_audit']:
        result['ratios'][metric]=distribution([t['times']['quadratic'][metric]/t['times']['chernoff'][metric] for t in good])
        result['paired_seconds_saved'][metric]=distribution([t['times']['quadratic'][metric]-t['times']['chernoff'][metric] for t in good])
        result['seconds'][metric]={m:distribution([t['times'][m][metric] for t in good]) for m in ['quadratic','chernoff']}
        result['repeat_relative_range'][metric]={m:distribution([t['repeat_relative_range'][m][metric] for t in good]) for m in ['quadratic','chernoff']}
    return result


def main():
    manifest=json.loads((OUT/'manifest.json').read_text())
    for name,h in {**manifest['sources'],**manifest['references']}.items():
        assert digest(ROOT/name)==h, f'Provenance mismatch: {name}'
    rows=read_rows(OUT/'runs.jsonl')
    assert len(rows)==len({r['key'] for r in rows})==1280, 'Expected complete unique campaign'
    reference={r['key']:r for r in read_rows(ROOT/'results/iterativecur/stopping/runs.jsonl') if r['method']=='certified'}
    candidate={r['reference_key']:r for r in read_rows(ROOT/'results/iterativecur/calibrated-stopping/runs.jsonl')}
    grouped=defaultdict(list)
    for r in rows: grouped[r['config']].append(r)
    assert len(grouped)==320
    trials=[]; prefixes=0; historical_mismatches=[]
    for config,rr in grouped.items():
        lookup={(r['method'],r['repeat']):r for r in rr}
        assert set(lookup)=={(m,k) for m in ['quadratic','chernoff'] for k in range(2)}
        base=reference[rr[0]['reference_key']]
        for r in rr:
            assert all(r[f]==base[f] for f in FIELDS+['matrix_sha256'])
            assert r['order_position']==(0 if (r['method']=='quadratic')==((r['seed']+r['repeat'])%2==0) else 1)
            if r['status']=='exception': continue
            for field,value in [('monitor_rows',128),('delta',.05),('validation_seed',10000+r['seed']),('horizon',min(r['shape']))]:
                assert r[field]==value
            old=base if r['method']=='quadratic' else candidate[r['reference_key']]
            if r['status']!=old['status'] or r['rank']!=old['rank'] or not np.isclose(r['exact_error'],old['exact_error'],rtol=1e-12,atol=1e-15):
                historical_mismatches.append(r['key'])
        for repeat in range(2):
            q,c=lookup['quadratic',repeat],lookup['chernoff',repeat]
            if 'exception' in [q['status'],c['status']]: continue
            assert c['test_count']<=q['test_count']
            assert c['rows']==q['rows'][:c['rank']] and c['columns']==q['columns'][:c['rank']]
            for x,y in zip(c['history'],q['history']):
                assert x['rank']==y['rank'] and x['core_rank']==y['core_rank']
                np.testing.assert_allclose(x['estimated_relative_error'],y['estimated_relative_error'],rtol=1e-12,atol=1e-15)
            np.testing.assert_allclose(c['monitor_history'],q['monitor_history'][:c['test_count']],rtol=1e-12,atol=1e-15)
            prefixes+=1
        complete=all(r['status']!='exception' for r in rr)
        t=dict(config=config,family=base['family'],both_verified=all(r['verified'] for r in rr),
               saved_steps=None,times={},repeat_relative_range={})
        if complete:
            savings=[lookup['quadratic',k]['test_count']-lookup['chernoff',k]['test_count'] for k in range(2)]
            assert savings[0]==savings[1]
            t['saved_steps']=savings[0]
            for method in ['quadratic','chernoff']:
                a,b=lookup[method,0],lookup[method,1]
                assert a['rows']==b['rows'] and a['columns']==b['columns']
                np.testing.assert_allclose(a['monitor_history'],b['monitor_history'],rtol=1e-12,atol=1e-15)
                t['times'][method]={};t['repeat_relative_range'][method]={}
                for metric,values in [('construction',[a['timings']['total_seconds'],b['timings']['total_seconds']]),
                                      ('including_audit',[a['verified_total_seconds'],b['verified_total_seconds']])]:
                    median=float(np.median(values))
                    t['times'][method][metric]=median
                    t['repeat_relative_range'][method][metric]=(max(values)-min(values))/median
        trials.append(t)
    counts={m:{s:sum(r['method']==m and r['status']==s for r in rows)
                   for s in sorted({r['status'] for r in rows})} for m in ['quadratic','chernoff']}
    report=dict(aggregation='Median of two timing repeats per fixed configuration, then distributions across configurations. Repeats are not independent trials.',
                stratification='Saved-step versus unchanged-step strata are defined by observed deterministic stopping outcomes, not randomized subgroups.',
                variability='Repeat relative range is (maximum-minimum)/median across two repeats; quartiles across configurations are descriptive, not confidence intervals.',
                outcomes=counts,overall=summarize(trials),
                strata={label:summarize([t for t in trials if predicate(t)]) for label,predicate in
                        [('saved_steps',lambda t:t['saved_steps'] is not None and t['saved_steps']>0),
                         ('unchanged_steps',lambda t:t['saved_steps']==0)]},
                families={f:summarize([t for t in trials if t['family']==f]) for f in sorted({t['family'] for t in trials})},
                checks=dict(prefix_pairs=prefixes,historical_outcome_mismatches=historical_mismatches,
                            raw_sha256=digest(OUT/'runs.jsonl'),manifest_sha256=digest(OUT/'manifest.json')),
                trials=trials)
    (OUT/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['trials','families']},indent=2))

if __name__=='__main__': main()
