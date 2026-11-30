"""Portable, opt-in execution of frozen experiment configurations (Python stdlib).

No arguments lists tasks. --task prepares only; --execute explicitly runs MATLAB.
Each invocation uses a new output directory; historical measurements are untouched.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / 'literature/IterativeCUR_code'
CATALOG = ROOT / 'research/iterativecur/tasks.json'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_verified(path, expected):
    raw = path.read_bytes()
    if sha(raw) != expected:
        raise ValueError(f'Source checksum mismatch: {path}')
    return raw


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


def prepare(task, spec, destination):
    manifest_path = ROOT / spec['manifest']
    manifest_raw = manifest_path.read_bytes()
    manifest = json.loads(manifest_raw)
    author = destination / 'build/author'
    entries = manifest.get('copies', manifest.get('author_sources'))
    for entry in entries:
        raw = read_verified(UPSTREAM / entry['path'],
                            entry.get('upstream_sha256', entry.get('sha256')))
        transform = entry.get('transformation')
        if transform:
            a, b = transform['start_byte'], transform['end_byte_exclusive']
            block = raw[a:b]
            if sha(block) != transform['block_sha256']:
                raise ValueError('Local function block checksum mismatch')
            raw = raw[:a] + raw[b:] + b'\n' + block
        if sha(raw) != entry.get('working_sha256', entry.get('sha256')):
            raise ValueError(f'Prepared checksum mismatch: {entry["path"]}')
        target = author / entry['path']
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    dataset = manifest['dataset']
    target = author / dataset['path']
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(read_verified(UPSTREAM / dataset['path'], dataset['sha256']))
    for key in ('candidate', 'joint'):
        if key + '_source' in manifest:
            source = ROOT / manifest[key + '_source']
            (author / 'src' / source.name).write_bytes(
                read_verified(source, manifest[key + '_sha256']))
    for entry in manifest.get('extra_sources', []):
        source = ROOT / entry['path']
        (author / 'src' / source.name).write_bytes(read_verified(source, entry['sha256']))
    driver = author / 'src' / spec['driver_name']
    driver.write_bytes(read_verified(ROOT / spec['driver'],
                      manifest.get('driver_sha256', manifest.get('wrapper_driver_sha256'))))
    (author / 'src/csvs').mkdir(exist_ok=True)
    (destination / 'preparation-manifest.json').write_bytes(manifest_raw)
    save(destination / 'environment.json', dict(
        task=task, host=platform.node(), platform=platform.platform(),
        python=platform.python_version(), cpu_count=os.cpu_count(),
        prepared_utc=datetime.now(timezone.utc).isoformat(),
        source_manifest_sha256=sha(manifest_raw),
        timing='Author construction timer; postconstruction error evaluation excluded',
        hardware_note='New host results must be compared within this host, not pooled with old timings.'))
    return driver


def collect(destination, manifest):
    files = sorted((destination / 'build/author/src').glob(manifest.get('result_glob', 'csvs/*.csv')))
    candidate = 'candidate_source' in manifest
    expected = 1 if candidate else 3
    n = manifest['configuration'].get('runs_per_method',
                                     manifest['configuration'].get('runs', 10))
    evidence = []
    for path in files:
        raw = path.read_bytes()
        rows = list(csv.DictReader(raw.decode('utf-8-sig').splitlines()))
        archive = destination / 'raw'
        archive.mkdir(exist_ok=True)
        (archive / path.name).write_bytes(raw)
        evidence.append(dict(file=path.name, sha256=sha(raw), rows=rows))
    complete = len(files) == expected and all(
        len(x['rows']) == n and sorted(float(row['sample']) for row in x['rows']) == list(range(1, n+1))
        for x in evidence)
    save(destination / 'results.json', dict(
        expected_tables=expected, expected_trials_per_table=n,
        tables_complete=complete, tables=evidence))
    if not complete:
        raise RuntimeError('MATLAB returned without all expected result rows; inspect logs.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', action='append', help='Task ID; repeat to run sequentially')
    parser.add_argument('--output', type=Path, help='New output directory, required with --task')
    parser.add_argument('--matlab', default='matlab', help='MATLAB executable path or command')
    parser.add_argument('--execute', action='store_true', help='Actually launch MATLAB (no time cap)')
    args = parser.parse_args()
    tasks = json.loads(CATALOG.read_text())['tasks']
    if not args.task:
        if args.execute or args.output:
            parser.error('Select at least one --task explicitly; the default queue is empty.')
        print('Default queue: empty. Available optional tasks:')
        print('\n'.join(tasks))
        return
    if args.output is None or len(set(args.task)) != len(args.task):
        parser.error('Supply --output and unique task IDs.')
    if any(task not in tasks for task in args.task):
        parser.error('Unknown task ID; run without arguments to list tasks.')
    output = args.output.resolve()
    if output.exists():
        parser.error('Output already exists; use a fresh directory to preserve evidence.')
    executable = shutil.which(args.matlab) if args.execute else None
    if args.execute and executable is None:
        parser.error('MATLAB executable not found; pass --matlab with its path.')
    if args.execute:
        for task in args.task:
            manifest = json.loads((ROOT / tasks[task]['manifest']).read_text())
            prerequisite = manifest.get('validation_prerequisite')
            if prerequisite:
                validation = json.loads((ROOT / prerequisite).read_text())
                source_name = Path(manifest['candidate_source']).name
                if (validation.get('status') != 'passed' or
                        validation.get('source_sha256', {}).get(source_name)
                        != manifest['candidate_sha256']):
                    raise RuntimeError(f'{task}: frozen-source validation has not passed')
    output.mkdir(parents=True)
    for task in args.task:
        destination = output / task
        destination.mkdir()
        driver = prepare(task, tasks[task], destination)
        state = dict(status='prepared', task=task, wall_time_limit=None)
        save(destination / 'execution-state.json', state)
        print(f'{task}: source and driver hashes verified; prepared at {destination}', flush=True)
        if not args.execute:
            continue
        state.update(status='running', started_utc=datetime.now(timezone.utc).isoformat())
        save(destination / 'execution-state.json', state)
        # Startup scripts may change MATLAB's current directory. Resolve the
        # driver explicitly, including WSL-to-Windows executable launches.
        matlab_driver = str(driver)
        if platform.system() == 'Linux' and executable.lower().endswith('.exe'):
            matlab_driver = subprocess.check_output(
                ['wslpath', '-w', str(driver)], text=True).strip()
        command = [executable, '-batch',
                   "run('" + matlab_driver.replace("'", "''") + "')"]
        started = time.monotonic()
        with (destination / 'launcher.log').open('wb') as log:
            try:
                process = subprocess.Popen(
                    command, cwd=driver.parent, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=(os.name != 'nt'))
            except OSError as error:
                state.update(status='launch_failed', error=str(error),
                             wall_seconds=time.monotonic()-started)
                save(destination / 'execution-state.json', state)
                raise
            state['pid'] = process.pid
            save(destination / 'execution-state.json', state)
            try:
                code = process.wait()
            except KeyboardInterrupt:
                if os.name == 'nt':
                    subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], check=False)
                else:
                    # MATLAB can be started through a shell launcher. Stop its
                    # entire process group, not only that launcher. This grace
                    # period starts only after the user requests interruption.
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    if os.name == 'nt':
                        process.kill()
                    else:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    process.wait()
                if os.name != 'nt':
                    # The launcher may exit before a child that ignores TERM.
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                state.update(status='interrupted_by_user', wall_seconds=time.monotonic()-started)
                save(destination / 'execution-state.json', state)
                raise
        state.update(exit_code=code, wall_seconds=time.monotonic()-started,
                     finished_utc=datetime.now(timezone.utc).isoformat(),
                     status='completed' if code == 0 else 'failed')
        save(destination / 'execution-state.json', state)
        if code:
            raise RuntimeError(f'{task}: MATLAB exited {code}; see launcher.log')
        try:
            collect(destination, json.loads((destination / 'preparation-manifest.json').read_text()))
        except Exception:
            state['status'] = 'output_validation_failed'
            save(destination / 'execution-state.json', state)
            raise
        print(f'{task}: complete; raw CSVs and result rows archived.', flush=True)


if __name__ == '__main__':
    main()
