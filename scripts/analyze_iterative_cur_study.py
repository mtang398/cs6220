"""Aggregate stochastic trials without treating timing repeats as new seeds."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ('family', 'n', 'data_seed', 'block_size', 'tolerance', 'seed')


def aggregate(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in FIELDS) + (row['method'],)].append(row)
    trials = []
    for key, repeats in sorted(groups.items()):
        assert len({r['repeat'] for r in repeats}) == len(repeats)
        assert len({r['matrix_sha256'] for r in repeats}) == 1
        trial = dict(zip((*FIELDS, 'method'), key))
        trial.update(repeats=len(repeats), verified=all(r['verified'] for r in repeats),
                     false_stop=any(r['status'] == 'false_stop' for r in repeats),
                     repeat_consistency=len({(r['status'], r.get('rank')) for r in repeats}) == 1,
                     matrix_sha256=repeats[0]['matrix_sha256'])
        for field in ('rank', 'exact_error', 'estimate', 'sketch_rows', 'factor_bytes',
                      'full_matrix_sketch_applications', 'verified_total_seconds', 'validation_seconds'):
            values = [r[field] for r in repeats if r.get(field) is not None]
            if len(values) == len(repeats):
                trial[field] = statistics.median(values)
        values = [r['timings']['total_seconds'] for r in repeats if 'timings' in r]
        if len(values) == len(repeats):
            trial['algorithm_seconds'] = statistics.median(values)
        trials.append(trial)
    return trials


def describe(values):
    values = sorted(values)
    if not values:
        return {'count': 0}
    import numpy as np
    return dict(count=len(values), median=statistics.median(values),
                q25=float(np.quantile(values, .25)), q75=float(np.quantile(values, .75)),
                minimum=values[0], maximum=values[-1])


def summarize(trials):
    summaries = []
    for family in ['all', *sorted({r['family'] for r in trials})]:
        for method in sorted({r['method'] for r in trials}):
            group = [r for r in trials if r['method'] == method and
                     (family == 'all' or r['family'] == family)]
            summaries.append(dict(family=family, method=method, trials=len(group),
                                  verified=sum(r['verified'] for r in group),
                                  false_stops=sum(r['false_stop'] for r in group),
                                  inconsistent_repeats=sum(not r['repeat_consistency'] for r in group),
                                  error_over_target=describe([r['exact_error']/r['tolerance']
                                      for r in group if 'exact_error' in r])))
    pairs = defaultdict(dict)
    for trial in trials:
        pairs[tuple(trial[k] for k in FIELDS)][trial['method']] = trial
    comparisons = []
    methods = sorted({r['method'] for r in trials} - {'recycled'})
    for family in ['all', *sorted({r['family'] for r in trials})]:
        for other in methods:
            eligible = [p for key, p in pairs.items() if 'recycled' in p and other in p
                        and (family == 'all' or key[0] == family)]
            matched = [p for p in eligible if p['recycled']['verified'] and p[other]['verified']]
            for p in matched:
                assert p['recycled']['matrix_sha256'] == p[other]['matrix_sha256']
            comparisons.append(dict(family=family, comparison=f'{other}/recycled',
                                    eligible_pairs=len(eligible), both_verified=len(matched),
                                    algorithm_time_ratio=describe([p[other]['algorithm_seconds']/
                                        p['recycled']['algorithm_seconds'] for p in matched]),
                                    audited_time_ratio=describe([p[other]['verified_total_seconds']/
                                        p['recycled']['verified_total_seconds'] for p in matched])))
    return dict(aggregation='Median timing across repeats; one trial per data/sketch seed and configuration. Ratios use only pairs meeting the same independently checked tolerance; failures remain in method summaries.',
                methods=summaries, matched_comparisons=comparisons)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('profile', choices=['paired', 'stopping', 'scaling'])
    args = parser.parse_args()
    directory = ROOT/'results/iterativecur'/args.profile
    trials = aggregate(directory/'runs.jsonl')
    (directory/'trials.json').write_text(json.dumps(trials, indent=2)+'\n')
    summary = summarize(trials)
    (directory/'analysis.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps({key: [r for r in value if r['family'] == 'all']
                      for key, value in summary.items() if isinstance(value, list)}, indent=2))
