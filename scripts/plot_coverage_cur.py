"""Presentation figures from the completed coverage-CUR trial; no new runs."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
from scipy.io import loadmat
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/iterativecur/coverage-figures'
OUT.mkdir(parents=True, exist_ok=True)
RUN = ROOT / 'results/iterativecur/single-seed/coverage-projection-launch2/c67-coverage-projection-single'
CERT = RUN / 'raw/candidate-certificate.mat'
CSV = RUN / 'raw/candidate-result.csv'
info = loadmat(CERT, simplify_cells=True)['info']
row = next(csv.DictReader(CSV.open()))
navy, teal, orange, gray = '#19344B', '#007F78', '#C87531', '#60717C'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 18,
    'text.color': navy, 'axes.labelcolor': navy, 'axes.edgecolor': '#B7C4CB',
    'xtick.color': gray, 'ytick.color': gray, 'pdf.fonttype': 42,
    'axes.spines.top': False, 'axes.spines.right': False,
    'figure.facecolor': 'white', 'savefig.facecolor': 'white'})

def save(fig, name):
    fig.savefig(OUT / (name + '.pdf'), bbox_inches='tight')
    fig.savefig(OUT / (name + '.png'), bbox_inches='tight', dpi=180)
    plt.close(fig)

# Diagram: reordered blocks are schematic, not a sampled matrix heat map.
fig, ax = plt.subplots(figsize=(12, 3.65))
ax.set(xlim=(0, 12.5), ylim=(-.2, 3.4)); ax.axis('off')
for x, title, mode in [(0.3, r'$A$  original', 'input'),
                        (4.55, r'$M$  covered', 'mask'),
                        (8.8, r'$E$  remaining', 'error')]:
    w, h, split = 3.15, 2.25, .85
    ax.text(x + w / 2, 2.95, title, ha='center', fontsize=23)
    cells = [(0, h-split, split, split, r'$A_{11}$', True),
             (split, h-split, w-split, split, r'$A_{12}$', True),
             (0, 0, split, h-split, r'$A_{21}$', True),
             (split, 0, w-split, h-split, r'$A_{22}$', False)]
    for dx, dy, cw, ch, label, covered in cells:
        present = mode == 'input' or (mode == 'mask' and covered) or (mode == 'error' and not covered)
        color = ('#DCEEEB' if covered else '#F6E6D7') if present else '#F8FAFB'
        ax.add_patch(Rectangle((x+dx, dy), cw, ch, facecolor=color, edgecolor='#AABBC5', lw=1.3))
        ax.text(x+dx+cw/2, dy+ch/2, label if present else '0',
                ha='center', va='center', fontsize=21, color=navy if present else gray)
    if mode == 'input':
        ax.text(x+.42, 2.4, r'$q$ cols', ha='center', fontsize=13, color=gray)
        ax.text(x-.13, h-split/2, r'$p$', ha='right', va='center', fontsize=16)
ax.text(3.98, 1.13, '=', ha='center', va='center', fontsize=30)
ax.text(8.23, 1.13, '+', ha='center', va='center', fontsize=30)
save(fig, 'coverage-blocks')

counts = np.array([h['count'] for h in info['history']])
bounds = np.array([h['relative_bound'] for h in info['history']])
actual, target = float(row['overall_accuracy']), float(info['relative_tolerance'])
fig, ax = plt.subplots(figsize=(12, 3.4), layout='constrained')
ax.semilogy(counts, bounds, '-o', color=teal, lw=2.8, ms=7)
ax.axhline(target, color=orange, lw=1.8, linestyle=(0, (5, 4)))
ax.scatter([counts[-1]], [actual], color=navy, marker='D', s=65, zorder=4)
ax.annotate('Computed bound', (750, bounds[2]), xytext=(720, .64), fontsize=17, color=teal)
ax.text(260, target*1.2, 'Target 0.01', color=orange, fontsize=17)
ax.annotate('Actual error: 0.000514', (1500, actual), xytext=(880, .00029),
            fontsize=16, color=navy, arrowprops={'arrowstyle': '-', 'color': gray, 'lw': 1})
ax.set(xlim=(210, 1570), ylim=(.0002, 1.05),
       xticks=[250, 500, 750, 1000, 1250, 1500],
       yticks=[1, .1, .01, .001], xlabel='Selected rows and columns', ylabel='Relative Frobenius error')
ax.set_yticklabels(['1', '0.1', '0.01', '0.001'])
ax.minorticks_off(); ax.grid(axis='y', color='#E4EAEE', lw=.8)
save(fig, 'coverage-progress')
with (OUT / 'coverage-progress.csv').open('w', newline='') as f:
    writer = csv.writer(f); writer.writerow(['selected_count', 'computed_relative_bound'])
    writer.writerows(zip(counts, bounds))
(OUT / 'provenance.json').write_text(json.dumps({
    'sources': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (CERT, CSV)},
    'coverage-blocks': 'Schematic reordered partition: first p covered rows and q covered columns. Block sizes are not empirical. A=M+E exactly.',
    'coverage-progress': 'Six saved completed-block bounds, lines connect checks; one final independently evaluated error. Logarithmic y axis; no timing data or synthetic samples.',
    'actual_error': actual, 'target': target,
}, indent=2) + '\n')
