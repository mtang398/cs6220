"""Same-session quadratic/Chernoff timing comparison; frozen solver implementations."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from nystrom_project.calibrated_cur import calibrated_cur
from nystrom_project.iterative_cur_validated import iterative_cur_validated
from nystrom_project.iterative_cur import relative_frobenius_error
from run_iterative_cur_study import make_matrix, clean

OUT = ROOT/'results/iterativecur/calibration-paired'
METHODS = {'quadratic': iterative_cur_validated, 'chernoff': calibrated_cur}
FIELDS = ['family','n','shape','data_seed','seed','block_size','tolerance']

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read_rows(p):
    return [json.loads(s) for s in p.read_text().splitlines()] if p.exists() else []

def main():
    base_dir = ROOT/'results/iterativecur/stopping'
    cand_dir = ROOT/'results/iterativecur/calibrated-stopping'
    refs = {r['key']:r for r in read_rows(base_dir/'runs.jsonl') if r['method']=='certified'}
    candidates = {r['reference_key']:r for r in read_rows(cand_dir/'runs.jsonl')}
    assert len(refs)==len(candidates)==320 and set(refs)==set(candidates)
    sources = {str(Path(__file__).relative_to(ROOT)):digest(Path(__file__))}
    for d in [base_dir,cand_dir]:
        for p,h in json.loads((d/'manifest.json').read_text())['sources'].items():
            assert digest(ROOT/p)==h, f'Frozen source changed: {p}'
            sources[p]=h
    manifest = dict(scheduled=1280, configurations=320, repeats=2, methods=list(METHODS),
        threads=1, monitor_rows=128, delta=.05, horizon='min(A.shape)',
        validation_seed='10000+seed', max_rank=None, wall_time_limit=None,
        order='quadratic first for even seed, chernoff first for odd seed; reverse repeat 1',
        sources=sources, numpy=np.__version__,
        references={str((d/f).relative_to(ROOT)):digest(d/f) for d in [base_dir,cand_dir]
                    for f in ['manifest.json','runs.jsonl']})
    OUT.mkdir(parents=True,exist_ok=True)
    mp=OUT/'manifest.json'
    if mp.exists():
        assert json.loads(mp.read_text())==manifest, 'Configuration/source change: use a new campaign'
    else: mp.write_text(json.dumps(manifest,indent=2)+'\n')
    raw=OUT/'runs.jsonl'
    previous=read_rows(raw)
    done={r['key'] for r in previous}
    assert len(done)==len(previous), 'Duplicate raw records'
    matrix_key=None
    with threadpool_limits(limits=1):
        for reference_key,base in refs.items():
            assert base['monitor_rows']==128 and base['delta']==.05 and base['adjusted']
            config=reference_key.rsplit('/',2)[0]
            for repeat in range(2):
                order=list(METHODS)
                if (base['seed']+repeat)%2: order.reverse()
                for position,method in enumerate(order):
                    key=f'{config}/{repeat}/{method}'
                    if key in done: continue
                    mk=(base['n'],base['family'],base['data_seed'])
                    if mk!=matrix_key:
                        started=perf_counter()
                        A,metadata=make_matrix(*mk,scaling=False)
                        generation=perf_counter()-started
                        matrix_hash=hashlib.sha256(A.tobytes()).hexdigest()
                        matrix_key=mk
                    assert matrix_hash==base['matrix_sha256']==candidates[reference_key]['matrix_sha256']
                    row={k:base[k] for k in FIELDS}
                    row.update(key=key,config=config,repeat=repeat,method=method,order_position=position,
                        reference_key=reference_key,candidate_reference_key=candidates[reference_key]['key'],
                        matrix_sha256=matrix_hash,generation_seconds=generation)
                    started=perf_counter()
                    try:
                        result=METHODS[method](A,base['tolerance'],base['block_size'],seed=base['seed'],
                            validation_seed=10000+base['seed'],monitor_rows=128,delta=.05)
                        audit_start=perf_counter()
                        error=relative_frobenius_error(A,result)
                        audit=perf_counter()-audit_start
                        verified=bool(np.isfinite(error) and error<=base['tolerance'])
                        accepted=result.status in ['independent_tolerance','zero_matrix']
                        row.update(status='verified_tolerance' if verified else 'false_stop' if accepted else result.status,
                            verified=verified,algorithm_status=result.status,exact_error=error,
                            estimate=result.estimated_relative_error,rank=result.rank,
                            rows=result.rows.tolist(),columns=result.columns.tolist(),
                            history=[asdict(s) for s in result.history],timings=result.timings,
                            validation_seconds=audit,verified_total_seconds=result.timings['total_seconds']+audit,
                            full_matrix_sketch_applications=result.full_matrix_sketch_applications,
                            sketch_rows=result.sketch_rows)
                        for attr in ['monitor_rows','monitor_error','monitor_history','test_count','delta',
                                     'horizon','threshold','threshold_factor','adjusted','validation_seed']:
                            row[attr]=getattr(result,attr)
                    except Exception as exc:
                        row.update(status='exception',verified=False,exception=repr(exc),elapsed_seconds=perf_counter()-started)
                    with raw.open('a') as stream: stream.write(json.dumps(clean(row),allow_nan=False)+'\n')
                    done.add(key)
                    print(key,row['status'],row.get('rank'),flush=True)
    rows=read_rows(raw)
    summary=dict(scheduled=1280,observed=len(rows),verified=sum(r['verified'] for r in rows),
                 outcomes={m:{s:sum(r['method']==m and r['status']==s for r in rows)
                     for s in sorted({r['status'] for r in rows})} for m in METHODS})
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)

if __name__=='__main__': main()
