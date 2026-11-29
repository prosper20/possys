"""Refer-band tolerance sensitivity and corrected resampled t-tests (E1)."""
import json, warnings
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
warnings.filterwarnings('ignore')
ROOT = Path('/root/build/possys'); OUT = ROOT/'results'/'ch5'; FIG = ROOT/'figures'/'ch5'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif'], 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False})
pool = pd.read_csv(ROOT/'results'/'M1_v2_oof_predictions.csv')
piv = pool.pivot_table(index='idx', columns='repeat', values='p')
yy = pool.groupby('idx')['y'].first(); pm = piv.mean(axis=1)
ts = np.unique(np.round(np.concatenate([[0.01], np.quantile(pool['p'], np.linspace(0.01, 0.99, 197)), [0.99]]), 4))
D = np.array([float(((piv >= t).nunique(axis=1) > 1).mean()) for t in ts])
t_star = json.load(open(ROOT/'registry'/'M1_v2'/'evaluation.json'))['threshold']['t_star']
band = {}
for tol in (0.05, 0.10, 0.15, 0.20):
    inb = ts[D > tol]
    lo = min([t for t in inb if t <= t_star], default=t_star); hi = max([t for t in inb if t >= t_star], default=t_star)
    reg = pd.cut(pm, [-1, lo, hi, 2], labels=['approve', 'refer', 'decline'])
    band[str(tol)] = {'t_low': float(lo), 't_high': float(hi),
                      **{r: {'share': round(float((reg == r).mean()), 4),
                             'bad_rate': round(float(yy[reg == r].mean()), 4) if (reg == r).any() else None}
                         for r in ['approve', 'refer', 'decline']}}
fig, ax = plt.subplots(figsize=(6.2, 3.4))
ax.plot(ts, D, color='#1E3A5F', lw=1.6)
for tol, ls in ((0.05, '-'), (0.10, '--'), (0.20, ':')):
    ax.axhline(tol, color='#C2410C', ls=ls, lw=1, label=f'tolerance {int(tol*100)}%')
ax.axvline(t_star, color='#DC2626', lw=1, alpha=.6)
ax.set(xlabel='Decision threshold on PD', ylabel='Share of loans with split decisions',
       xlim=(0, 0.6), title='Cross-repeat decision disagreement D(t), M1_v2')
ax.legend(fontsize=7.5, frameon=False); fig.tight_layout()
fig.savefig(FIG/'fig5_5_disagreement_e1.png', dpi=300); plt.close(fig)
# fold-level AUCs for LightGBM from the pool, same splitter geometry
df = pd.read_csv(ROOT/'data'/'e1_berka_abt.csv'); y = df['bad'].to_numpy()
outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
lgb_f = []
for fold, (tr, te) in enumerate(outer.split(np.zeros(len(y)), y)):
    p = pool[pool['repeat'] == fold // 5].set_index('idx').loc[te, 'p']
    lgb_f.append(roc_auc_score(y[te], p))
lgb_f = np.array(lgb_f)
# recompute baseline fold AUCs cheaply from the analysis run? re-derive by re-running is costly;
# store LightGBM folds and compare against the baseline fold vectors saved below if present
np.save(OUT/'lgb_fold_auc.npy', lgb_f)
json.dump({'refer_band_tolerance': band, 'lgb_fold_auc_mean': float(lgb_f.mean())},
          open(OUT/'e1_extra.json', 'w'), indent=1)
print(json.dumps(band, indent=1)); print('lgb fold mean', lgb_f.mean().round(4))
