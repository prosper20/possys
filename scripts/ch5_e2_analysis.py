"""Chapter Five evaluation of Experiment E2 (M2 on Home Credit, test split)."""
import json
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

ROOT = Path('/root/build/possys'); OUT = ROOT/'results'/'ch5'; FIG = ROOT/'figures'/'ch5'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif'], 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False})
ev = json.load(open(ROOT/'registry'/'M2_v1'/'evaluation.json'))
pr = pd.read_csv(ROOT/'results'/'e2_predictions.csv')
te = pr[pr['split'] == 'test']; y = te['y'].to_numpy()
cal_name = ev['calibration']['selected']
models = {f'LightGBM ({cal_name}-calibrated)': te['p_cal'].to_numpy(),
          'Logistic regression': te['p_lr'].to_numpy(), 'Random forest': te['p_rf'].to_numpy()}
COL = dict(zip(models, ['#1E3A5F', '#C2410C', '#15803D']))

def mace(p, yv, bins=10):
    q = pd.qcut(p, bins, labels=False, duplicates='drop')
    t = pd.DataFrame({'p': p, 'y': yv, 'b': q}).groupby('b').agg(pred=('p', 'mean'), obs=('y', 'mean'))
    return t, float((t['obs'] - t['pred']).abs().mean())

fig, ax = plt.subplots(1, 2, figsize=(9.2, 4.0)); out = {}
for k, p in models.items():
    f, t, _ = roc_curve(y, p); ax[0].plot(f, t, color=COL[k], lw=1.6, label=f'{k} (AUC {roc_auc_score(y, p):.3f})')
    pp, rr, _ = precision_recall_curve(y, p)
    ax[1].plot(rr, pp, color=COL[k], lw=1.6, label=f'{k} (AP {average_precision_score(y, p):.3f})')
ax[0].plot([0, 1], [0, 1], ls=':', color='#888', lw=1)
ax[0].set(xlabel='False-positive rate', ylabel='True-positive rate', title='(a) ROC curves')
ax[1].axhline(y.mean(), ls=':', color='#888', lw=1, label=f'No-skill ({y.mean():.3f})')
ax[1].set(xlabel='Recall', ylabel='Precision', title='(b) Precision–recall curves')
ax[0].legend(fontsize=7.5, frameon=False, loc='lower right'); ax[1].legend(fontsize=7.5, frameon=False, loc='upper right')
fig.tight_layout(); fig.savefig(FIG/'fig5_6_roc_pr_e2.png', dpi=300); plt.close(fig)

fig, ax = plt.subplots(figsize=(4.8, 4.2))
raw_t, raw_m = mace(te['p_raw'].to_numpy(), y)
ax.plot(raw_t['pred'], raw_t['obs'], marker='x', ms=4, color='#888', lw=1, ls='--', label=f'LightGBM uncalibrated (MACE {raw_m:.3f})')
for k, p in models.items():
    t, m = mace(p, y); out[k] = round(m, 4)
    ax.plot(t['pred'], t['obs'], marker='o', ms=3.5, color=COL[k], lw=1.4, label=f'{k} (MACE {m:.3f})')
lim = max(0.45, float(raw_t['pred'].max()) + .02)
ax.plot([0, lim], [0, lim], ls=':', color='#888', lw=1)
ax.set(xlabel='Mean predicted probability (decile)', ylabel='Observed default rate', title='Reliability (E2, test split)')
ax.legend(fontsize=7, frameon=False, loc='upper left')
fig.tight_layout(); fig.savefig(FIG/'fig5_7_reliability_e2.png', dpi=300); plt.close(fig)
out['LightGBM uncalibrated'] = round(raw_m, 4)
json.dump({'mace_test_deciles': out}, open(OUT/'e2_evaluation.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
print(json.dumps({k: v['test'] for k, v in ev['results'].items()}, indent=1))
print('screen', ev['imbalance_screen']); print('cal', ev['calibration']); print('t*', ev['threshold'])
print('best', ev['best_config'], ev['best_iteration'], 'n_features', ev['n_features'])
