"""Prepare (do not execute) the published Section 5.1 c-67 experiment.

Preserves upstream algorithms and evaluation functions. The sole upstream
source transformation moves the unchanged local-function block in
rigorous_test.m to the end for MATLAB R2023b script compatibility.
"""
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]
UPSTREAM=ROOT/'literature/IterativeCUR_code'
OUT=ROOT/'results/iterativecur/paper/c67'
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


def main():
    source_manifest=json.loads((UPSTREAM/'provenance.json').read_text())
    datasets=json.loads((UPSTREAM/'dataset-provenance.json').read_text())
    assert source_manifest['commit']==datasets['commit']==COMMIT
    working=OUT/'build/author'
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
    entry=next(x for x in datasets['files'] if x['path'].endswith('/c-67.mat'))
    assert entry['shape']==[57975,57975] and entry['nnz']==530229
    raw=(UPSTREAM/entry['path']).read_bytes()
    assert sha(raw)==entry['sha256']
    write_same_or_new(working/entry['path'],raw)
    (working/'src/csvs').mkdir(parents=True,exist_ok=True)
    # The cell-string input matches the upstream low_rank_tester.sh invocation.
    # n and ran are ignored for c-67 by mat_gen; n records its published size.
    driver='''% Published Section 5.1, c-67; preparation does not launch this script.
% All algorithm and error-evaluation functions are the pinned author source.
diary('execution.log');
fprintf('MATLAB version: %s\\n', version);
fprintf('SVDSketch: %s\\n', which('svdsketch'));
mat_lab = {'c-67'};
n = 57975;
ran = 0; % Unused by the c-67 branch of author mat_gen.
n_samples = 10;
C = Test_Constants;
C.epsilon = 1e-2;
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
    write_same_or_new(working/'src/run_case.m',driver.encode())
    configuration=dict(paper='arXiv:2509.21963v2',section='5.1',matrix='c-67',
        shape=[57975,57975],nnz=530229,tolerance=1e-2,block_size=250,runs_per_method=10,
        methods=['MATLAB SVDSketch','author s-LUPP','author IterativeCUR-LUPP'],
        method_order='SVDSketch, s-LUPP, IterativeCUR; unchanged rigorous_test.m',
        baseline_rank='first SVDSketch returned column count; unchanged rigorous_test.m',
        threads=8,rng_seed=3,rng_algorithm='twister',oversampling_rows=0,maxit_parameter=0,
        iteration_limit='author default floor(min(shape)/(3*block_size)); not overridden',
        wall_time_limit=None,evaluation='unchanged decomp_test.m and BigNorm*.m',
        published_matlab='2025a',available_matlab='R2023b Update 6',
        runtime_difference='Different MATLAB release/hardware; no solver substitution',
        status='prepared; not launched')
    manifest=dict(configuration=configuration,upstream_commit=COMMIT,copies=copies,dataset=entry,
        driver_sha256=sha(driver.encode()),preparation_script_sha256=sha(Path(__file__).read_bytes()),
        source_manifest_sha256=sha((UPSTREAM/'provenance.json').read_bytes()))
    write_same_or_new(OUT/'preparation-manifest.json',(json.dumps(manifest,indent=2)+'\n').encode())
    windows=str((working/'src/run_case.m').resolve()).replace('/mnt/c/','C:/',1)
    command='"C:\\Program Files\\MATLAB\\R2023b\\bin\\matlab.exe" -batch "run(\''+windows+'\')"'
    write_same_or_new(OUT/'RUN.txt',(command+'\n\nPrepared only. No time cap. MATLAB release differs from paper2025a.\n').encode())
    print(json.dumps(configuration,indent=2))
    print('Prepared:',OUT)
    print('Source transformation verified by exact byte slices; no MATLAB experiment launched.')


if __name__=='__main__':
    main()
