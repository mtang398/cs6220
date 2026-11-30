"""Summarize completed author-format c-67 tables; never execute a method."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/iterativecur/paper'
TABLES = {
    'SVDSketch': BASE / 'c67/build/author/src/csvs/svd_c-67_57975_250_0_0.csv',
    's-LUPP': BASE / 'c67/build/author/src/csvs/curslu_c-67_57975_250_0_0.csv',
    'IterativeCUR': BASE / 'c67/build/author/src/csvs/iterative_curlu_c-67_57975_250_0_0.csv',
    'candidate': BASE / 'c67-candidate/build/author/src/csvs/residual_objective_c-67_57975_250_0_0.csv',
    'joint candidate': BASE / 'c67-joint-candidate/build/author/src/csvs/joint_replacement_c-67_57975_250_0_0.csv',
}


def main():
    report = {
        'experiment': 'IterativeCUR v2, Section 5.1, c-67',
        'threshold': 0.01,
        'runs_per_method': 10,
        'timing': 'author construction timer; error calculations outside timer',
        'comparison': 'method summaries, not paired random trials',
        'methods': {},
        'missing': [],
    }
    for method, path in TABLES.items():
        archive = path.parents[4] / 'raw' / path.name
        if not path.is_file() and archive.is_file():
            path = archive
        if not path.is_file():
            report['missing'].append(method)
            continue
        raw = path.read_bytes()
        rows = list(csv.DictReader(raw.decode('utf-8-sig').splitlines()))
        if len(rows) != 10:
            raise ValueError(f'{path}: expected ten completed trials, found {len(rows)}')
        if sorted(int(row['sample']) for row in rows) != list(range(1, 11)):
            raise ValueError(f'{path}: invalid trial identifiers')
        values = {key: [float(row[key]) for row in rows]
                  for key in ('time', 'n_cols', 'n_rows', 'overall_accuracy')}
        if any(not math.isfinite(x) or x < 0 for series in values.values() for x in series):
            raise ValueError(f'{path}: nonfinite or negative recorded quantity')
        if any(float(row['threshold']) != 0.01 for row in rows):
            raise ValueError(f'{path}: tolerance differs from published c-67 setting')
        summaries = {
            key: {'median': median(series), 'minimum': min(series), 'maximum': max(series)}
            for key, series in values.items()
        }
        summaries['targets_met'] = sum(x <= 0.01 for x in values['overall_accuracy'])
        summaries['trials'] = rows
        summaries['source'] = str(path.relative_to(ROOT))
        summaries['sha256'] = hashlib.sha256(raw).hexdigest()
        report['methods'][method] = summaries
        # Retain completed raw outputs outside the disposable working-copy tree.
        archive.parent.mkdir(exist_ok=True)
        if archive.exists() and archive.read_bytes() != raw:
            raise ValueError(f'Existing archived evidence differs: {archive}')
        archive.write_bytes(raw)
    report['complete_comparison'] = not report['missing']
    output = BASE / 'c67-comparison.json'
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'available': list(report['methods']), 'missing': report['missing'],
                      'summary': str(output.relative_to(ROOT))}, indent=2))


if __name__ == '__main__':
    main()
