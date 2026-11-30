"""Validate and summarize existing Section 5.2 Bayer01 CSVs; no solver calls."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'results/iterativecur/paper/bayer01-fixed-rank'
OUTPUT = ROOT/'results/iterativecur/paper/bayer01-comparison.json'
RANKS = list(range(500,4001,500))
METHODS = {'SVDSketch':('svd','svds'), 's-LUPP':('curslu','LUPP_sketch_cur'),
           'IterativeCUR':('iterative_curlu','LUPP_iterative_cur')}
FIELDS = ['sample','time','n_cols','n_rows','left_accuracy','right_accuracy',
          'overall_accuracy','method','threshold','mat_label']
NUMERIC = ['time','n_cols','n_rows','left_accuracy','right_accuracy','overall_accuracy']


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def validate_manifest(path, rank):
    raw=path.read_bytes()
    m=json.loads(raw);c=m['configuration']
    expected=dict(section='5.2',matrix='bayer01',shape=[57735,57735],nnz=275094,
                  tolerance=2e-7,block_size=250,runs_per_method=5,requested_rank=rank,
                  maxit_parameter=rank//250,threads=8,rng_seed=3,rng_algorithm='twister',
                  oversampling_rows=0,paper_rank_grid=RANKS,wall_time_limit=None)
    for key,value in expected.items():
        if c.get(key)!=value: raise ValueError(f'{path}: unexpected {key}')
    if m['upstream_commit']!='847cdff7eed5968ebd499d14da68bdc2b91cd6de':
        raise ValueError(f'{path}: unexpected author source commit')
    d=m['dataset']
    if d['shape']!=[57735,57735] or d['nnz']!=275094 or d['git_blob_sha1']!='a661b5797e795c01546bf0f554704ec1716ed60a':
        raise ValueError(f'{path}: unexpected dataset identity')
    working=path.parent/'build/author'
    # Archive-only analysis remains possible after disposable build removal.
    if working.exists():
        for entry in m['copies']:
            if digest((working/entry['path']).read_bytes())!=entry['working_sha256']:
                raise ValueError(f'{path}: changed prepared source {entry["path"]}')
        if digest((working/d['path']).read_bytes())!=d['sha256']:
            raise ValueError(f'{path}: changed dataset')
        if digest((working/'src/run_case.m').read_bytes())!=m['driver_sha256']:
            raise ValueError(f'{path}: changed driver')
    return m,digest(raw)


def validate_csv(raw,path,expected_method):
    reader=csv.DictReader(raw.decode('utf-8-sig').splitlines())
    if reader.fieldnames!=FIELDS:
        raise ValueError(f'{path}: unexpected author CSV schema')
    rows=list(reader)
    if len(rows)!=5 or any(None in row or any(v is None for v in row.values()) for row in rows):
        raise ValueError(f'{path}: expected five complete rows')
    samples=[float(row['sample']) for row in rows]
    if sorted(samples)!=[1,2,3,4,5]:
        raise ValueError(f'{path}: sample identifiers must be exactly 1..5')
    values={k:[float(row[k]) for row in rows] for k in NUMERIC}
    if any(not math.isfinite(v) or v<0 for a in values.values() for v in a):
        raise ValueError(f'{path}: nonfinite or negative time, error or count')
    for k in ['n_cols','n_rows']:
        if any(not v.is_integer() or v>57735 for v in values[k]):
            raise ValueError(f'{path}: invalid matrix dimension count')
    if any(row['method']!=expected_method or row['mat_label']!='bayer01' or
           float(row['threshold'])!=2e-7 for row in rows):
        raise ValueError(f'{path}: method, matrix or tolerance differs')
    return rows,values


def main():
    report=dict(experiment='IterativeCUR v2, Section 5.2, Bayer01',requested_ranks=RANKS,
        author_recorded_ranks=[500,1000,2000,3000,4000],threshold=2e-7,runs_per_method=5,
        timing='Author construction timer; full postconstruction error evaluations excluded.',
        comparison='Method batches are unpaired; no cross-method sample pairing is assumed.',
        svd_randomness='Installed MATLAB R2023b svdsketch creates local Threefry seed 0 each call; repetitions measure timing variation of the same random realization.',
        rank_interpretation='Requested count is a cap for SVDSketch. s-LUPP uses the first SVDSketch output count. Actual returned counts and tolerance attainment are reported separately.',
        cases={},missing=[],completed_tables=0,expected_tables=24)
    for rank in RANKS:
        directory=BASE/f'rank-{rank}'
        mp=directory/'preparation-manifest.json'
        case=dict(requested_rank=rank,methods={},missing_methods=[])
        if not mp.exists():
            case['preparation_status']='missing manifest'
            for method in METHODS:
                case['missing_methods'].append(method)
                report['missing'].append(dict(requested_rank=rank,method=method,reason='missing preparation manifest'))
        else:
            m,mhash=validate_manifest(mp,rank)
            case.update(preparation_manifest=str(mp.relative_to(ROOT)),preparation_manifest_sha256=mhash,
                        configuration=m['configuration'],dataset_sha256=m['dataset']['sha256'])
            for method,(prefix,tag) in METHODS.items():
                filename=f'{prefix}_bayer01_57735_250_0_{rank//250}.csv'
                working=directory/'build/author/src/csvs'/filename
                archive=directory/'raw'/filename
                path=working if working.is_file() else archive
                if not path.is_file():
                    case['missing_methods'].append(method)
                    report['missing'].append(dict(requested_rank=rank,method=method,expected_source=str(working.relative_to(ROOT))))
                    continue
                raw=path.read_bytes()
                rows,values=validate_csv(raw,path,tag)
                if archive.exists():
                    if archive.read_bytes()!=raw:
                        raise ValueError(f'Existing archived evidence differs: {archive}')
                else:
                    archive.parent.mkdir(parents=True,exist_ok=True)
                    with archive.open('xb') as stream: stream.write(raw)
                summaries={k:dict(median=median(v),minimum=min(v),maximum=max(v)) for k,v in values.items()}
                summaries.update(requested_rank=rank,targets_met=sum(v<=2e-7 for v in values['overall_accuracy']),
                    calls=5,calls_at_requested_count=sum(a==rank and b==rank for a,b in zip(values['n_cols'],values['n_rows'])),
                    trials=rows,source=str(path.relative_to(ROOT)),expected_working_source=str(working.relative_to(ROOT)),
                    archive=str(archive.relative_to(ROOT)),sha256=digest(raw))
                case['methods'][method]=summaries
                report['completed_tables']+=1
        case['all_method_tables_available']=not case['missing_methods']
        report['cases'][str(rank)]=case
    report['all_expected_tables_available']=not report['missing']
    report['analysis_script_sha256']=digest(Path(__file__).read_bytes())
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    temporary=OUTPUT.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report,indent=2)+'\n')
    temporary.replace(OUTPUT)
    print(json.dumps(dict(completed_tables=report['completed_tables'],expected_tables=24,
        missing_tables=len(report['missing']),all_expected_tables_available=report['all_expected_tables_available'],
        output=str(OUTPUT.relative_to(ROOT))),indent=2))


if __name__=='__main__':
    main()
