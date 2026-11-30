"""Prepare (do not execute) the published Section 5.2 Bayer01 rank grid.

Preserves upstream algorithms and evaluation functions. The sole upstream
source transformation moves the unchanged local-function block in
rigorous_test.m to the end for MATLAB R2023b script compatibility.
"""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
UPSTREAM=ROOT/'literature/IterativeCUR_code'
OUT=ROOT/'results/iterativecur/paper/bayer01-fixed-rank'
PAPER_RANKS=list(range(500,4001,500))
AUTHOR_CSV_RANKS=[500,1000,2000,3000,4000]
COMMIT='847cdff7eed5968ebd499d14da68bdc2b91cd6de'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_same_or_new(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=data:
            raise RuntimeError(f'Existing prepared file differs: {path}')
    else:
        path.write_bytes(data)


def prepare_rank(requested_rank):
    source_manifest=json.loads((UPSTREAM/'provenance.json').read_text())
    datasets=json.loads((UPSTREAM/'dataset-provenance.json').read_text())
    assert source_manifest['commit']==datasets['commit']==COMMIT
    out=OUT/f'rank-{requested_rank}'
    working=out/'build/author'
    copies=[]
    for entry in source_manifest['files']:
        p=UPSTREAM/entry['path'];raw=p.read_bytes()
        assert sha(raw)==entry['sha256'],p
        transformed=raw
        transform=None
        if entry['path']=='src/rigorous_test.m':
            start=raw.index(b'% define wrapper functions to have similar outputs')
            end=raw.index(b'% Intialize empty filename and dataset vectors')
            prefix,block,suffix=raw[:start],raw[start:end],raw[end:]
            assert block.count(b'\nfunction ')==7
            transformed=prefix+suffix+b'\n'+block
            assert transformed[:len(prefix)]==prefix
            assert transformed[len(prefix):len(prefix)+len(suffix)]==suffix
            assert transformed[-len(block):]==block
            transform=dict(operation='Move unchanged contiguous local-function block to end of script',
                           start_byte=start,end_byte_exclusive=end,block_sha256=sha(block),
                           inserted_separator='one newline before relocated block',
                           reason='MATLAB R2023b requires script local functions after all script statements')
        write_same_or_new(working/entry['path'],transformed)
        copies.append(dict(path=entry['path'],upstream_sha256=sha(raw),working_sha256=sha(transformed),transformation=transform))
    entry=next(x for x in datasets['files'] if x['path'].endswith('/bayer01.mat'))
    assert entry['shape']==[57735,57735] and entry['nnz']==275094
    raw=(UPSTREAM/entry['path']).read_bytes()
    assert sha(raw)==entry['sha256']
    write_same_or_new(working/entry['path'],raw)
    (working/'src/csvs').mkdir(parents=True,exist_ok=True)
    # The cell-string input matches the upstream low_rank_tester.sh invocation.
    # n and ran are ignored for bayer01 by mat_gen; n records its published size.
    driver='''% Published Section 5.2, bayer01; preparation does not launch this script.
% All algorithm and error-evaluation functions are the pinned author source.
diary('execution.log');
fprintf('MATLAB version: %s\\n', version);
fprintf('SVDSketch: %s\\n', which('svdsketch'));
mat_lab = {'bayer01'};
n = 57735;
ran = 0; % Unused by the bayer01 branch of author mat_gen.
n_samples = 5;
C = Test_Constants;
C.epsilon = 2e-7;
C.block_size = 250;
C.over_sample = 0;
C.maxit = 0;
try
    rigorous_test;
catch execution_error
    fprintf(2, '%s\\n', getReport(execution_error, 'extended'));
    diary off;
    rethrow(execution_error);
end
diary off;
'''
    driver=driver.replace('C.maxit = 0;', f'C.maxit = {requested_rank//250};')
    write_same_or_new(working/'src/run_case.m',driver.encode())
    configuration=dict(paper='arXiv:2509.21963v2',section='5.2',matrix='bayer01',
        shape=[57735,57735],nnz=275094,tolerance=2e-7,block_size=250,runs_per_method=5,
        methods=['MATLAB SVDSketch','author s-LUPP','author IterativeCUR-LUPP'],
        method_order='SVDSketch, s-LUPP, IterativeCUR; unchanged rigorous_test.m',
        baseline_rank='first SVDSketch returned column count; unchanged rigorous_test.m',
        threads=8,rng_seed=3,rng_algorithm='twister',oversampling_rows=0,maxit_parameter=requested_rank//250,
        requested_rank=requested_rank,paper_rank_grid=PAPER_RANKS,author_recorded_rank_grid=AUTHOR_CSV_RANKS,
        tolerance_provenance="Author Bayer01 raw CSV threshold fields: 2e-7 at all five recorded counts, all three methods, five runs each",
        tolerance_example_url="https://github.com/nathanielpritchard/IterativeCUR_code/blob/847cdff7eed5968ebd499d14da68bdc2b91cd6de/src/csvs/svd_bayer01_57735_250_0_16.csv",
        grid_provenance="All eight counts follow paper Section5.2; pinned author records contain only500,1000,2000,3000,4000. No author records found for1500,2500,3500.",
        attainment="Requested rank is not asserted attained. SVDSketch may stop at tolerance; author s-LUPP follows its first returned count unchanged.",
        iteration_limit='Explicit author maxit=requested_rank/250; SVDSketch MaxSubspaceDimension=maxit*250; original stopping behavior preserved',
        wall_time_limit=None,evaluation='unchanged decomp_test.m and BigNorm*.m',
        published_matlab='2025a',available_matlab='R2023b Update 6',
        runtime_difference='Different MATLAB release/hardware; no solver substitution',
        status='prepared; not launched')
    manifest=dict(configuration=configuration,upstream_commit=COMMIT,copies=copies,dataset=entry,
        driver_sha256=sha(driver.encode()),preparation_script_sha256=sha(Path(__file__).read_bytes()),
        source_manifest_sha256=sha((UPSTREAM/'provenance.json').read_bytes()))
    write_same_or_new(out/'preparation-manifest.json',(json.dumps(manifest,indent=2)+'\n').encode())
    windows=str((working/'src/run_case.m').resolve()).replace('/mnt/c/','C:/',1)
    command='"C:\\Program Files\\MATLAB\\R2023b\\bin\\matlab.exe" -batch "run(\''+windows+'\')"'
    write_same_or_new(out/'RUN.txt',(command+'\n\nPrepared only. No time cap. MATLAB release differs from paper2025a.\n').encode())
    print('Prepared rank',requested_rank,':',out)
    print('Source transformation verified by exact byte slices; no MATLAB experiment launched.')


def main():
    for requested_rank in PAPER_RANKS:
        prepare_rank(requested_rank)


if __name__=='__main__':
    main()
