"""Reproduce calibration comparisons and figures from immutable paired records."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'results/iterativecur/stopping'
CAND = ROOT/'results/iterativecur/calibrated-stopping'
FIG = ROOT/'results/iterativecur/figures'
FAMILIES = ['gap', 'decay', 'kernel_h1', 'kernel_h035']
LABELS = ['Spectral gap', 'Gradual decay', r'Gaussian, $h=h_0$', r'Gaussian, $h=0.35h_0$']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifests = [json.loads((d/'manifest.json').read_text()) for d in (BASE, CAND)]
    for manifest in manifests:
        for name, expected in manifest['sources'].items():
            assert digest(ROOT/name) == expected, f'Source hash mismatch: {name}'
    assert digest(BASE/'runs.jsonl') == manifests[1]['reference_raw_sha256']
    assert digest(BASE/'manifest.json') == manifests[1]['reference_manifest_sha256']
    for name, expected in manifests[0]['sources'].items():
        assert manifests[1]['sources'][name] == expected
    old_rows = [json.loads(s) for s in (BASE/'runs.jsonl').read_text().splitlines()]
    old = {r['key']:r for r in old_rows if r['method']=='certified'}
    new = [json.loads(s) for s in (CAND/'runs.jsonl').read_text().splitlines()]
    assert len(old) == len(new) == len({r['key'] for r in new}) == 320
    assert {r['reference_key'] for r in new} == set(old)
    trials = []
    exact_history_count = 0
    same_monitor_count = 0
    config_fields = ['family','n','shape','data_seed','seed','repeat','block_size',
                     'tolerance','matrix_sha256','matrix_metadata','monitor_rows',
                     'delta','horizon','adjusted','sketch_rows','full_matrix_sketch_applications']
    for r in new:
        b = old[r['reference_key']]
        for field in config_fields:
            assert r[field] == b[field], (r['key'], field)
        assert r['monitor_rows']==128 and r['delta']==.05 and r['adjusted']
        assert r['validation_seed']==10000+r['seed']
        assert r['threshold_factor'] > b['threshold_factor']
        assert np.isclose(r['threshold'],r['threshold_factor']*r['tolerance'])
        assert r['test_count']==len(r['history'])==len(r['monitor_history'])
        assert b['test_count']==len(b['history'])
        assert r['rank']==r['history'][-1]['rank']
        assert r['test_count'] <= b['test_count']
        prefix = b['history'][:r['test_count']]
        for x,y in zip(r['history'],prefix):
            assert x['rank']==y['rank'] and x['core_rank']==y['core_rank']
            np.testing.assert_allclose(x['estimated_relative_error'],y['estimated_relative_error'],
                                       rtol=1e-12,atol=1e-15)
        exact_history_count += r['history']==prefix
        assert r['verified']==bool(r['exact_error']<=r['tolerance'])
        if r['test_count']==b['test_count']:
            np.testing.assert_allclose(r['monitor_error'],b['monitor_error'],rtol=1e-12,atol=1e-15)
            np.testing.assert_allclose(r['exact_error'],b['exact_error'],rtol=1e-12,atol=1e-15)
            same_monitor_count += 1
        trials.append(dict(family=r['family'],key=r['key'],reference_key=b['key'],
                           old_rank=b['rank'],new_rank=r['rank'],
                           saved_steps=b['test_count']-r['test_count'],
                           saved_rank=b['rank']-r['rank'],actual_error=r['exact_error'],
                           tolerance=r['tolerance'],
                           time_ratio=b['timings']['total_seconds']/r['timings']['total_seconds']))
    summary = dict(trials=len(trials),verified=sum(r['verified'] for r in new),
                   saved_steps_cases=sum(t['saved_steps']>0 for t in trials),
                   same_steps_cases=sum(t['saved_steps']==0 for t in trials),
                   increased_steps_cases=sum(t['saved_steps']<0 for t in trials),
                   total_saved_steps=sum(t['saved_steps'] for t in trials),
                   max_saved_steps=max(t['saved_steps'] for t in trials),
                   max_saved_rank=max(t['saved_rank'] for t in trials),
                   max_error_over_target=max(t['actual_error']/t['tolerance'] for t in trials),
                   timing_note='Historical reference timings; not a same-session paired timing comparison.',
                   families={})
    table = []
    for family in FAMILIES:
        v = [t for t in trials if t['family']==family]
        counts = dict(cases=len(v),saved_steps_cases=sum(t['saved_steps']>0 for t in v),
                      same_steps_cases=sum(t['saved_steps']==0 for t in v),
                      increased_steps_cases=sum(t['saved_steps']<0 for t in v),
                      one_step_saved=sum(t['saved_steps']==1 for t in v),
                      two_steps_saved=sum(t['saved_steps']==2 for t in v),
                      total_saved_steps=sum(t['saved_steps'] for t in v),
                      verified=sum(t['actual_error']<=t['tolerance'] for t in v))
        summary['families'][family]=counts
        table.append(dict(family=family,**counts))
    checks = dict(source_hashes_verified=True,matrix_and_configuration_pairs_verified=320,
                  rank_and_estimate_prefixes_verified=320,bitwise_equal_history_prefixes=exact_history_count,
                  equal_step_final_monitor_and_error_pairs_verified=same_monitor_count,
                  limitation='Reference raw records lack row/column indices and intermediate monitor values; those identities cannot be checked from these records.',
                  selection_rng='seed',monitor_rng='SeedSequence([seed,10000+seed,622031])',
                  raw_sha256={str((d/'runs.jsonl').relative_to(ROOT)):digest(d/'runs.jsonl') for d in (BASE,CAND)},
                  analysis_sha256=digest(Path(__file__)))
    (CAND/'comparison.json').write_text(json.dumps(dict(summary=summary,trials=trials,checks=checks),indent=2)+'\n')
    with (CAND/'comparison-counts.csv').open('w') as out:
        writer=csv.DictWriter(out,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    markdown=['| Matrix family | Cases | Same steps | One saved | Two saved | More steps | Verified |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for row,label in zip(table,['Spectral gap','Gradual decay','Gaussian h=h0','Gaussian h=0.35h0']):
        markdown.append(f"| {label} | {row['cases']} | {row['same_steps_cases']} | {row['one_step_saved']} | {row['two_steps_saved']} | {row['increased_steps_cases']} | {row['verified']} |")
    totals=[sum(r[k] for r in table) for k in ['cases','same_steps_cases','one_step_saved','two_steps_saved','increased_steps_cases','verified']]
    markdown.append('| **Total** | ' + ' | '.join(f'**{v}**' for v in totals) + ' |')
    (CAND/'comparison-counts.md').write_text('\n'.join(markdown)+'\n')
    FIG.mkdir(exist_ok=True)
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False}):
        fig, ax=plt.subplots(figsize=(9.2,4.4))
        fig.subplots_adjust(left=.24,right=.97,bottom=.20,top=.77)
        y=np.arange(4)
        saved=np.array([r['saved_steps_cases'] for r in table])
        same=np.array([r['same_steps_cases'] for r in table])
        ax.barh(y,saved,height=.54,color='#176c72',label='Fewer steps')
        ax.barh(y,same,left=saved,height=.54,color='#dce3e7',label='Same steps')
        for i,(a,b) in enumerate(zip(saved,same)):
            if a:ax.text(a/2,i,str(a),ha='center',va='center',color='white',fontweight='bold')
            ax.text(a+b/2,i,str(b),ha='center',va='center',color='#243442')
        ax.set(yticks=y,yticklabels=LABELS,xlim=(0,80),xticks=[0,20,40,60,80],
               xlabel='Configurations (80 per matrix family)')
        ax.invert_yaxis();ax.spines[['left','bottom']].set_visible(False)
        ax.tick_params(axis='both',length=0,pad=8)
        ax.xaxis.grid(True,color='#edf0f2',linewidth=.8);ax.set_axisbelow(True)
        ax.legend(loc='lower left',bbox_to_anchor=(0,1.04),frameon=False,ncol=2)
        fig.text(.24,.94,f"{summary['saved_steps_cases']} of {summary['trials']} configurations stop earlier",fontsize=17,fontweight='bold',color='#203341')
        fig.text(.24,.875,f"Chernoff vs quadratic threshold · {summary['same_steps_cases']} unchanged · {summary['increased_steps_cases']} need more",fontsize=10.5,color='#526574')
        fig.text(.24,.035,f"One step saved in {totals[2]} cases; two in {totals[3]}. {totals[5]}/{totals[0]} meet the exact error target.",fontsize=10,color='#526574')
        fig.savefig(FIG/'calibration-steps.pdf')
        fig.savefig(FIG/'calibration-steps.png',dpi=200)
        plt.close(fig)
    print(json.dumps(summary,indent=2));print(json.dumps(checks,indent=2))


if __name__=='__main__':main()
