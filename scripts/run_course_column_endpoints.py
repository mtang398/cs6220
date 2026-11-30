"""Additional column counts using the original isolated scaling-study workers."""
import hashlib
import importlib.util
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/course-project/scaling'
OUT = ROOT / 'results/course-project/column-supplement-endpoints'
CFG = ROOT / 'configs/course-project-column-endpoints.json'
spec = importlib.util.spec_from_file_location('original_scaling_runner', ROOT / 'scripts/run_course_scaling.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
original_jobs = runner.jobs

def supplemental_jobs(cfg):
    return [job for job in original_jobs(cfg) if job['method'] in ['schur', 'nystrom']]

def main():
    OUT.mkdir(exist_ok=True)
    original = json.loads((BASE / 'manifest.json').read_text())
    for path, expected in original['sources'].items():
        assert runner.digest(ROOT / path) == expected, f'Original method or protocol changed: {path}'
    assert runner.digest(BASE / 'inputs.npz') == original['input_sha256']
    inputs = OUT / 'inputs.npz'
    if not inputs.exists():
        inputs.symlink_to(Path('../scaling/inputs.npz'))
    cfg = json.loads(CFG.read_text())
    assert len(supplemental_jobs(cfg)) == 16
    frozen = [BASE / name for name in ['inputs.npz', 'runs.jsonl', 'summary.json', 'manifest.json', 'schedule.json']]
    provenance = dict(
        purpose='Same-session original endpoint remeasurements for consistent runtime curves after observed m512 timing drift.',
        original_sources=original['sources'],
        preserved_files={str(p.relative_to(ROOT)):runner.digest(p) for p in frozen},
        wrapper_sha256=runner.digest(Path(__file__)),
        config_sha256=runner.digest(CFG),
        new_counts=[], control_counts=[128,2048],
        coefficient_reference='Original matching case/primary/n16384/direct/repeat solution, computed outside supplemental timing.',
        timing='Original complete solve timer; independent blocked residual and coefficient comparisons excluded.',
        wall_time_limit=None, iteration_limit=None)
    pp = OUT / 'provenance.json'
    if pp.exists():
        assert json.loads(pp.read_text()) == provenance, 'Supplement provenance changed'
    else:
        runner.save(pp, provenance)
    runner.OUT = OUT
    runner.CFG = CFG
    runner.jobs = supplemental_jobs
    runner.main()
    for path, expected in provenance['preserved_files'].items():
        assert runner.digest(ROOT / path) == expected, f'Original evidence changed: {path}'

if __name__ == '__main__':
    main()
