"""Chapter Five evaluation of Experiment E1 (M1 on Berka).

1. Re-runs the two baselines through the identical 5x5 outer CV (seed 42) to
   recover their out-of-fold predictions for curves, and checks the recomputed
   metrics against the registered evaluation report (NFR-04 evidence).
2. Discrimination/calibration figures: ROC, PR, reliability (M1_v2 vs LR vs RF).
3. Operating-point analysis: confusion matrix at t*, decision-region shares,
   cost-ratio sensitivity (3:1, 5:1, 10:1).
4. Calibration error (NFR-09: mean |obs - pred| across deciles <= 0.05).
5. Global SHAP importance of the nine contract features (NFR-05 watchlist).
6. Anti-gaming spike-flag false-positive rate on genuine Berka histories.
7. Affordability sensitivity on the demonstration personas.
Outputs: results/ch5/*.json, figures/ch5/*.png
"""
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
ROOT = Path('/root/build/possys')
sys.path.insert(0, str(ROOT / 'src'))
from features.contract import CONTRACT_FEATURES
from models import registry

OUT = ROOT / 'results' / 'ch5'
FIG = ROOT / 'figures' / 'ch5'
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
SEED = 42
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'Times New Roman'],
                     'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
COL = {'LightGBM (M1_v2)': '#1E3A5F', 'Logistic regression': '#C2410C', 'Random forest': '#15803D'}

df = pd.read_csv(ROOT / 'data' / 'e1_berka_abt.csv')
X, y = df[CONTRACT_FEATURES].to_numpy(), df['bad'].to_numpy()
ev = json.load(open(ROOT / 'registry' / 'M1_v2' / 'evaluation.json'))
ev1 = json.load(open(ROOT / 'registry' / 'M1_v1' / 'evaluation.json'))
res = {}

# ---------------- 1. baseline OOF (identical CV geometry) ----------------
def oof(make):
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    rows, folds = [], []
    for fold, (tr, te) in enumerate(outer.split(X, y)):
        m = CalibratedClassifierCV(make(), method='sigmoid', cv=3).fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        folds.append(roc_auc_score(y[te], p))
        rows += [{'idx': int(i), 'repeat': fold // 5, 'p': float(q), 'y': int(y[i])} for i, q in zip(te, p)]
    return pd.DataFrame(rows), np.array(folds)

lr_pool, lr_f = oof(lambda: Pipeline([('sc', StandardScaler()), ('lr', LogisticRegression(
    class_weight='balanced', max_iter=5000, random_state=SEED))]))
rf_pool, rf_f = oof(lambda: RandomForestClassifier(n_estimators=500, min_samples_leaf=5,
                    class_weight='balanced_subsample', random_state=SEED, n_jobs=2))
res['reproducibility'] = {
    'LR_auc_recomputed': [round(lr_f.mean(), 4), round(lr_f.std(), 4)],
    'LR_auc_registered': [round(ev['baselines']['LogisticRegression']['auc']['mean'], 4),
                          round(ev['baselines']['LogisticRegression']['auc']['sd'], 4)],
    'RF_auc_recomputed': [round(rf_f.mean(), 4), round(rf_f.std(), 4)],
    'RF_auc_registered': [round(ev['baselines']['RandomForest']['auc']['mean'], 4),
                          round(ev['baselines']['RandomForest']['auc']['sd'], 4)],
    'LR_v1_run_vs_v2_run': [ev1['baselines']['LogisticRegression']['auc']['mean'],
                            ev['baselines']['LogisticRegression']['auc']['mean']],
}
print('reproducibility:', res['reproducibility'], flush=True)

lgb_pool = pd.read_csv(ROOT / 'results' / 'M1_v2_oof_predictions.csv')
pools = {'LightGBM (M1_v2)': lgb_pool, 'Logistic regression': lr_pool, 'Random forest': rf_pool}
# per-instance mean over the five repeats (each loan scored once per repeat)
mean_p = {k: v.groupby('idx')['p'].mean() for k, v in pools.items()}
yy = lgb_pool.groupby('idx')['y'].first()

# ---------------- 2. figures ----------------
fig, ax = plt.subplots(1, 2, figsize=(9.2, 4.0))
for k, p in mean_p.items():
    fpr, tpr, _ = roc_curve(yy, p.loc[yy.index])
    ax[0].plot(fpr, tpr, color=COL[k], lw=1.8, label=f'{k} (AUC {roc_auc_score(yy, p.loc[yy.index]):.3f})')
    pr, rc, _ = precision_recall_curve(yy, p.loc[yy.index])
    ax[1].plot(rc, pr, color=COL[k], lw=1.8, label=f'{k} (AP {average_precision_score(yy, p.loc[yy.index]):.3f})')
ax[0].plot([0, 1], [0, 1], ls=':', color='#888', lw=1)
ax[0].set(xlabel='False-positive rate', ylabel='True-positive rate', title='(a) ROC curves')
ax[1].axhline(y.mean(), ls=':', color='#888', lw=1, label=f'No-skill ({y.mean():.3f})')
ax[1].set(xlabel='Recall', ylabel='Precision', title='(b) Precision–recall curves')
for a in ax:
    a.legend(fontsize=8, frameon=False, loc='lower right' if a is ax[0] else 'upper right')
fig.tight_layout(); fig.savefig(FIG / 'fig5_1_roc_pr_e1.png', dpi=300); plt.close(fig)

def reliability(p, yv, bins=10):
    q = pd.qcut(p, bins, labels=False, duplicates='drop')
    t = pd.DataFrame({'p': p, 'y': yv, 'b': q}).groupby('b').agg(pred=('p', 'mean'), obs=('y', 'mean'), n=('y', 'size'))
    return t, float((t['obs'] - t['pred']).abs().mean())

fig, ax = plt.subplots(figsize=(4.8, 4.2))
cal = {}
for k, p in mean_p.items():
    t, mace = reliability(p.loc[yy.index].to_numpy(), yy.to_numpy())
    cal[k] = round(mace, 4)
    ax.plot(t['pred'], t['obs'], marker='o', ms=4, color=COL[k], lw=1.5, label=f'{k} (MACE {mace:.3f})')
ax.plot([0, 0.5], [0, 0.5], ls=':', color='#888', lw=1)
ax.set(xlabel='Mean predicted probability (decile)', ylabel='Observed default rate', title='Reliability (E1, out-of-fold)')
ax.legend(fontsize=7.5, frameon=False, loc='upper left')
fig.tight_layout(); fig.savefig(FIG / 'fig5_2_reliability_e1.png', dpi=300); plt.close(fig)
res['calibration_mace_deciles'] = cal

# ---------------- 3. operating point ----------------
th = ev['threshold']; t_star, t_lo, t_hi = th['t_star'], th['t_low'], th['t_high']
pm = mean_p['LightGBM (M1_v2)'].loc[yy.index]
def confusion(p, yv, t):
    pred = (p >= t).astype(int)
    tp = int(((pred == 1) & (yv == 1)).sum()); fp = int(((pred == 1) & (yv == 0)).sum())
    fn = int(((pred == 0) & (yv == 1)).sum()); tn = int(((pred == 0) & (yv == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn)
    return {'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp, 'precision': round(prec, 4), 'recall': round(rec, 4),
            'f1': round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0}
res['confusion_at_tstar'] = {k: confusion(mean_p[k].loc[yy.index], yy, t_star) for k in mean_p}
regions = pd.cut(pm, [-1, t_lo, t_hi, 2], labels=['approve', 'refer', 'decline'])
res['decision_regions'] = {
    r: {'n': int((regions == r).sum()), 'share': round(float((regions == r).mean()), 4),
        'bad_rate': round(float(yy[regions == r].mean()), 4) if (regions == r).any() else None}
    for r in ['approve', 'refer', 'decline']}

# cost-ratio sensitivity, same procedure as train_e1.threshold_procedure
ts = np.unique(np.round(np.concatenate([[0.01], np.quantile(lgb_pool['p'], np.linspace(0.01, 0.99, 197)), [0.99]]), 4))
sens = {}
for ratio in (3.0, 5.0, 10.0):
    costs = [ratio * ((pm < t) & (yy == 1)).sum() + ((pm >= t) & (yy == 0)).sum() for t in ts]
    t_r = float(ts[int(np.argmin(costs))])
    c = confusion(pm, yy, t_r)
    sens[f'{int(ratio)}:1'] = {'t_star': round(t_r, 4), **c,
                               'flagged_share': round(float((pm >= t_r).mean()), 4)}
res['cost_ratio_sensitivity'] = sens

fig, ax = plt.subplots(figsize=(6.2, 3.6))
for ratio, ls in ((3.0, '--'), (5.0, '-'), (10.0, ':')):
    costs = np.array([ratio * ((pm < t) & (yy == 1)).sum() + ((pm >= t) & (yy == 0)).sum() for t in ts])
    ax.plot(ts, costs / len(yy), ls=ls, color='#1E3A5F', lw=1.6, label=f'cost ratio {int(ratio)}:1')
ax.axvspan(t_lo, t_hi, color='#FBBF24', alpha=0.18, label='refer band (5:1 model)')
ax.axvline(t_star, color='#DC2626', lw=1.2, label=f't* = {t_star:.3f}')
ax.set(xlabel='Decision threshold on PD', ylabel='Expected cost per applicant', xlim=(0, 0.6),
       title='Expected misclassification cost by threshold (E1)')
ax.legend(fontsize=7.5, frameon=False)
fig.tight_layout(); fig.savefig(FIG / 'fig5_3_cost_threshold_e1.png', dpi=300); plt.close(fig)

# ---------------- 5. global SHAP importance (M1_v2) ----------------
from explain.reasons import shap_for
h = registry.load('M1_v2')
sv = np.array([shap_for(h, dict(zip(CONTRACT_FEATURES, row))).to_numpy() for row in X])
imp = pd.Series(np.abs(sv).mean(axis=0), index=CONTRACT_FEATURES).sort_values()
res['global_shap_importance'] = imp.round(4).sort_values(ascending=False).to_dict()
fig, ax = plt.subplots(figsize=(6.0, 3.6))
ax.barh(imp.index, imp.values, color='#1E3A5F')
ax.set(xlabel='Mean |SHAP value| (log-odds margin)', title='Global feature importance, M1_v2 on Berka')
fig.tight_layout(); fig.savefig(FIG / 'fig5_4_shap_importance_e1.png', dpi=300); plt.close(fig)

# ---------------- 6. spike-flag false positives on genuine Berka histories ----------------
from ingest.berka import load_berka
loans, trans = load_berka()
cred = trans[trans['direction'] == 'credit']
fp = {1.5: 0, 2.0: 0, 3.0: 0}; n = 0
for lo in loans.itertuples():
    t = cred[(cred['account_id'] == lo.account_id) & (cred['ts'] < lo.grant_date) &
             (cred['ts'] >= lo.grant_date - pd.DateOffset(months=12))]
    m = t.groupby(t['ts'].dt.to_period('M'))['amount'].sum().sort_index()
    if len(m) < 4:
        continue
    n += 1
    last, med = m.iloc[-1], np.median(m.iloc[:-1])
    for k in fp:
        fp[k] += int(med > 0 and last > k * med)
res['spike_flag_false_positive_berka'] = {'n_histories': n, **{f'x{k}': round(v / n, 4) for k, v in fp.items()}}

# ---------------- 7. affordability sensitivity on personas ----------------
from ingest.posfile import load_pos_csv
from affordability.engine import monthly_net_sales
def limit(s_tilde, a, b, n_, r):
    L = min(b * a * s_tilde * (1 - (1 + r) ** (-n_)) / r, s_tilde)
    return 0 if L < 50000 else int(np.floor(L / 1000) * 1000)
aff = {}
for f in ['healthy_fashion_lagos', 'declining_electronics_kano', 'micro_kiosk_ibadan']:
    d, _ = load_pos_csv(ROOT / 'data' / 'demo' / f'{f}.csv')
    s = monthly_net_sales(d); app = d['ts'].max().to_period('M')
    st_ = float(np.median(s[s.index < app]))
    aff[f] = {'s_tilde': round(st_), 'base': limit(st_, .15, .5, 6, .025),
              'alpha_0.10': limit(st_, .10, .5, 6, .025), 'alpha_0.20': limit(st_, .20, .5, 6, .025),
              'beta_0.40': limit(st_, .15, .4, 6, .025), 'beta_0.60': limit(st_, .15, .6, 6, .025),
              'n_3': limit(st_, .15, .5, 3, .025), 'n_12': limit(st_, .15, .5, 12, .025),
              'r_0.035': limit(st_, .15, .5, 6, .035)}
res['affordability_sensitivity'] = aff

res['v1_vs_v2'] = {'v1': {k: [round(v['mean'], 4), round(v['sd'], 4)] for k, v in ev1['nested_cv'].items()},
                   'v2': {k: [round(v['mean'], 4), round(v['sd'], 4)] for k, v in ev['nested_cv'].items()},
                   'v1_threshold': ev1['threshold'], 'v2_threshold': ev['threshold'],
                   'v1_treatment': ev1['imbalance_treatment'], 'v2_treatment': ev['imbalance_treatment']}
json.dump(res, open(OUT / 'e1_evaluation.json', 'w'), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
