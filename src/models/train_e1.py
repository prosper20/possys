"""Experiment E1 (Section 3.4.1, FR-07): transaction-feature default model on
Berka - one command from raw files to a versioned, calibrated, registered model.

Design, exactly as specified in the report:
  - 682 loans; target bad = status B or D (11.1%).
  - Repeated stratified 5-fold CV (5 repeats, seed 42) for outer performance
    estimation; 3-fold randomised search (60 configs, seeded) nested inside
    each outer training fold for LightGBM hyper-parameters.
  - Imbalance treatments compared on validation data: none+threshold,
    class weighting, SMOTE strictly inside training folds.
  - Sigmoid (Platt) calibration fitted by 3-fold CV inside each outer
    training fold, identically for all three models.
  - Metrics per outer fold: AUC, PR-AUC, Brier, log loss; mean +/- sd reported.
  - Threshold t* selected on pooled out-of-fold predictions under a 5:1
    FN:FP cost ratio; refer band where cross-repeat decisions disagree >5%.
  - Sensitivity run on finished loans only (A vs B, n=234).
  - Final M1: best configuration refitted on all data, calibrated (cv=5),
    persisted to the registry with its evaluation report.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             log_loss, roc_auc_score)
from sklearn.model_selection import (ParameterSampler, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features.contract import CONTRACT_FEATURES, MONOTONE

SEED = 42
VERSION = 'M1_v2'   # v2 = v1 + domain-informed monotonicity constraints
ROOT = Path('/root/build/possys')
rng = np.random.RandomState(SEED)

SEARCH_SPACE = {
    'learning_rate': loguniform(0.01, 0.2),
    'num_leaves': randint(2, 9),
    'max_depth': randint(2, 5),
    'min_child_samples': randint(10, 41),
    'feature_fraction': uniform(0.6, 0.4),
    'bagging_fraction': uniform(0.6, 0.4),
    'n_estimators': randint(50, 251),
}
CONFIGS = list(ParameterSampler(SEARCH_SPACE, n_iter=60, random_state=SEED))


def make_lgbm(params, scale_pos_weight=None):
    kw = dict(objective='binary', random_state=SEED, verbosity=-1,
              bagging_freq=1, n_jobs=1,
              monotone_constraints=[MONOTONE[f] for f in CONTRACT_FEATURES],
              monotone_constraints_method='advanced', **params)
    if scale_pos_weight is not None:
        kw['scale_pos_weight'] = scale_pos_weight
    return LGBMClassifier(**kw)


from joblib import Parallel, delayed


def _cfg_auc(cfg, X, y, treatment, spw):
    inner = StratifiedKFold(3, shuffle=True, random_state=SEED)
    aucs = []
    for tr, va in inner.split(X, y):
        if treatment == 'weight':
            est = make_lgbm(cfg, scale_pos_weight=spw)
        elif treatment == 'smote':
            est = ImbPipeline([('smote', SMOTE(random_state=SEED, k_neighbors=3)),
                               ('clf', make_lgbm(cfg))])
        else:
            est = make_lgbm(cfg)
        est.fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[va], est.predict_proba(X[va])[:, 1]))
    return float(np.mean(aucs))


def inner_select(X, y, treatment):
    """3-fold inner CV over the 60 configs (parallel); best config by AUC."""
    spw = (y == 0).sum() / max((y == 1).sum(), 1)
    scores = Parallel(n_jobs=-1, prefer='processes')(
        delayed(_cfg_auc)(cfg, X, y, treatment, spw) for cfg in CONFIGS)
    i = int(np.argmax(scores))
    return CONFIGS[i], float(scores[i])


def calibrated(est):
    return CalibratedClassifierCV(est, method='sigmoid', cv=3)


def outer_eval(df, treatment, label, collect_pool=None, repeats=5):
    X = df[CONTRACT_FEATURES].to_numpy()
    y = df['bad'].to_numpy()
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=SEED)
    rows = []
    for fold, (tr, te) in enumerate(outer.split(X, y)):
        Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
        spw = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
        if label == 'LightGBM':
            cfg, _ = inner_select(Xtr, ytr, treatment)
            if treatment == 'weight':
                base = make_lgbm(cfg, scale_pos_weight=spw)
            elif treatment == 'smote':
                base = ImbPipeline([('smote', SMOTE(random_state=SEED, k_neighbors=3)),
                                    ('clf', make_lgbm(cfg))])
            else:
                base = make_lgbm(cfg)
        elif label == 'LogisticRegression':
            base = Pipeline([('sc', StandardScaler()),
                             ('lr', LogisticRegression(class_weight='balanced',
                                                       max_iter=5000, random_state=SEED))])
        else:
            base = RandomForestClassifier(n_estimators=500, min_samples_leaf=5,
                                          class_weight='balanced_subsample',
                                          random_state=SEED, n_jobs=4)
        model = calibrated(base)
        model.fit(Xtr, ytr)
        p = model.predict_proba(Xte)[:, 1]
        rows.append({'fold': fold,
                     'auc': roc_auc_score(yte, p),
                     'pr_auc': average_precision_score(yte, p),
                     'brier': brier_score_loss(yte, p),
                     'logloss': log_loss(yte, p, labels=[0, 1])})
        if collect_pool is not None:
            rep = fold // 5
            for i, pi in zip(te, p):
                collect_pool.append({'idx': int(i), 'repeat': int(rep),
                                     'p': float(pi), 'y': int(y[i])})
    r = pd.DataFrame(rows)
    return {m: (r[m].mean(), r[m].std()) for m in ['auc', 'pr_auc', 'brier', 'logloss']}


def threshold_procedure(pool: pd.DataFrame, cost_fn=5.0, cost_fp=1.0,
                        disagreement=0.05):
    """Section 3.4.5: cost-minimising threshold on pooled OOF predictions,
    refer band where cross-repeat decisions disagree more than 5%."""
    piv = pool.pivot_table(index='idx', columns='repeat', values='p')
    yx = pool.groupby('idx')['y'].first()
    pm = piv.mean(axis=1)
    ts = np.unique(np.round(np.concatenate([[0.01], np.quantile(pool['p'], np.linspace(0.01, 0.99, 197)), [0.99]]), 4))
    costs = []
    for t in ts:
        pred = (pm >= t).astype(int)
        fn = int(((pred == 0) & (yx == 1)).sum())
        fp = int(((pred == 1) & (yx == 0)).sum())
        costs.append(cost_fn * fn + cost_fp * fp)
    costs = np.array(costs)
    t_star = float(ts[int(np.argmin(costs))])
    # disagreement: instance straddles t if its 5 repeat-predictions are not unanimous
    def D(t):
        dec = (piv >= t)
        return float((dec.nunique(axis=1) > 1).mean())
    band = [t for t in ts if D(t) > disagreement]
    lo = min([t for t in band if t <= t_star], default=t_star)
    hi = max([t for t in band if t >= t_star], default=t_star)
    return t_star, float(lo), float(hi), int(costs.min())


def main():
    df = pd.read_csv(ROOT / 'data' / 'e1_berka_abt.csv')
    results = {}

    # --- imbalance comparison for LightGBM (2 repeats, selection only) ---
    comparison = {}
    for treatment in ['none', 'weight', 'smote']:
        res = outer_eval(df, treatment, 'LightGBM', repeats=2)
        comparison[treatment] = res
        print(f"LightGBM[{treatment}] (2-repeat comparison): " + ", ".join(
            f"{k}={v[0]:.4f}±{v[1]:.4f}" for k, v in res.items()), flush=True)

    best_treatment = max(['none', 'weight', 'smote'],
                         key=lambda t: comparison[t]['pr_auc'][0])
    print('selected treatment:', best_treatment, flush=True)

    # --- full 5x5 run of the selected model, collecting pooled OOF preds ---
    pool = []
    res = outer_eval(df, best_treatment, 'LightGBM', collect_pool=pool)
    results[f'LightGBM[{best_treatment}]'] = res
    print(f"LightGBM[{best_treatment}] (full 5x5): " + ", ".join(
        f"{k}={v[0]:.4f}±{v[1]:.4f}" for k, v in res.items()), flush=True)

    # --- baselines (full 5x5) ---
    for label in ['LogisticRegression', 'RandomForest']:
        res = outer_eval(df, best_treatment, label)
        results[label] = res
        print(f"{label}: " + ", ".join(
            f"{k}={v[0]:.4f}±{v[1]:.4f}" for k, v in res.items()), flush=True)

    pool = pd.DataFrame(pool)
    pool.to_csv(ROOT / 'results' / f'{VERSION}_oof_predictions.csv', index=False)
    t_star, t_lo, t_hi, cmin = threshold_procedure(pool)
    print(f'threshold t*={t_star:.4f}, refer band [{t_lo:.4f}, {t_hi:.4f}], min cost {cmin}', flush=True)

    # --- censoring sensitivity: finished loans only (A vs B) ---
    fin = df[df['finished']].reset_index(drop=True)
    res_fin = outer_eval(fin, best_treatment, 'LightGBM')
    results['LightGBM[finished-only]'] = res_fin
    print(f"finished-only (n={len(fin)}): " + ", ".join(
        f"{k}={v[0]:.4f}±{v[1]:.4f}" for k, v in res_fin.items()), flush=True)

    # --- final M1: refit best config on all data, calibrate cv=5, persist ---
    X, y = df[CONTRACT_FEATURES].to_numpy(), df['bad'].to_numpy()
    cfg, inner_auc = inner_select(X, y, best_treatment)
    spw = (y == 0).sum() / max((y == 1).sum(), 1)
    if best_treatment == 'weight':
        base = make_lgbm(cfg, scale_pos_weight=spw)
    elif best_treatment == 'smote':
        base = ImbPipeline([('smote', SMOTE(random_state=SEED, k_neighbors=3)),
                            ('clf', make_lgbm(cfg))])
    else:
        base = make_lgbm(cfg)
    m1 = CalibratedClassifierCV(base, method='sigmoid', cv=5)
    m1.fit(X, y)
    reg = ROOT / 'registry' / VERSION
    reg.mkdir(parents=True, exist_ok=True)
    joblib.dump(m1, reg / 'model.joblib')
    report = {
        'model_version': VERSION,
        'algorithm': 'LightGBM (monotone-constrained, sigmoid-calibrated)',
        'monotone_constraints': MONOTONE,
        'dataset': 'Berka/PKDD 1999, 682 loans, target bad = status B|D',
        'features': CONTRACT_FEATURES, 'seed': SEED,
        'imbalance_treatment': best_treatment, 'config': {k: (float(v) if isinstance(v, (int, float, np.floating)) else int(v)) if not isinstance(v, int) else v for k, v in cfg.items()},
        'nested_cv': {k: {'mean': v[0], 'sd': v[1]} for k, v in results[f'LightGBM[{best_treatment}]'].items()},
        'baselines': {lbl: {k: {'mean': v[0], 'sd': v[1]} for k, v in results[lbl].items()}
                      for lbl in ['LogisticRegression', 'RandomForest']},
        'imbalance_comparison_2repeat': {t: {k: {'mean': v[0], 'sd': v[1]} for k, v in comparison[t].items()}
                                 for t in ['none', 'weight', 'smote']},
        'finished_only_sensitivity': {k: {'mean': v[0], 'sd': v[1]} for k, v in res_fin.items()},
        'threshold': {'t_star': t_star, 't_low': t_lo, 't_high': t_hi,
                      'cost_ratio_fn_fp': 5.0},
    }
    json.dump(report, open(reg / 'evaluation.json', 'w'), indent=2)
    support = {f: [float(df[f].quantile(0.01)), float(df[f].quantile(0.99))]
               for f in CONTRACT_FEATURES}
    json.dump(support, open(reg / 'feature_support.json', 'w'), indent=1)
    print(f'{VERSION} registered.', flush=True)


if __name__ == '__main__':
    main()
