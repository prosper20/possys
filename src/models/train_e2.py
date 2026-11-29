"""Experiment E2 (Section 3.4.1): benchmark model M2 on the Home Credit corpus.

Per the specification:
  - 307,511 applications; stratified 70/15/15 train/validation/test split at
    the applicant level, seed 42; the test split is touched once.
  - Predictors: application table + behavioural aggregates (homecredit.py).
  - LightGBM consumes categoricals and missing values natively; the random
    forest consumes the median-imputed one-hot matrix; the logistic baseline receives
    median imputation, one-hot and standardisation fitted on training data.
  - Imbalance treatments screened on validation PR-AUC (none / class weight /
    SMOTE inside the training set only), then the winner tuned by seeded
    randomised search over 60 configurations with early stopping (100 rounds)
    on validation AUC.
  - Calibration on validation: Platt and isotonic fitted, better Brier kept.
  - Operating threshold: 5:1 FN:FP cost minimised on calibrated validation
    probabilities. Test metrics reported once for all three models.
  - M2_v1 registered with its evaluation report and prediction exports.
"""
import json
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import ParameterSampler, train_test_split
from sklearn.preprocessing import StandardScaler

import warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', message='.*eval_set.*')

SEED = 42
ROOT = Path('/root/build/possys')
VERSION = 'M2_v1'
PROTECTED = ['CODE_GENDER', 'DAYS_BIRTH', 'NAME_FAMILY_STATUS',
             'CNT_CHILDREN', 'CNT_FAM_MEMBERS']


def metrics(y, p, thr=None):
    out = {'auc': roc_auc_score(y, p), 'pr_auc': average_precision_score(y, p),
           'brier': brier_score_loss(y, p), 'logloss': log_loss(y, p)}
    if thr is not None:
        pred = (p >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
        out.update({'threshold': thr,
                    'precision': precision_score(y, pred, zero_division=0),
                    'recall': recall_score(y, pred, zero_division=0),
                    'f1': f1_score(y, pred, zero_division=0),
                    'confusion': {'tn': int(tn), 'fp': int(fp),
                                  'fn': int(fn), 'tp': int(tp)}})
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in out.items()}


def cost_threshold(y, p, cost_fn=5.0, cost_fp=1.0):
    ts = np.quantile(p, np.linspace(0.005, 0.995, 199))
    costs = [(cost_fn * ((p < t) & (y == 1)).sum()
              + cost_fp * ((p >= t) & (y == 0)).sum()) for t in ts]
    return float(ts[int(np.argmin(costs))])


def fit_lgbm(params, Xtr, ytr, Xv, yv, spw=None):
    m = lgb.LGBMClassifier(objective='binary', random_state=SEED, verbosity=-1,
                           n_estimators=4000, n_jobs=2,
                           **({'scale_pos_weight': spw} if spw else {}), **params)
    m.fit(Xtr, ytr, eval_set=[(Xv, yv)], eval_metric='auc',
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


def main():
    abt = pd.read_parquet(ROOT / 'data' / 'e2_homecredit_abt.parquet')
    y = abt['TARGET'].to_numpy()
    # NFR-05: protected attributes and their direct equivalents are excluded
    # from every model - gender, age, marital and family status.
    X = abt.drop(columns=['TARGET', 'SK_ID_CURR'] + PROTECTED)
    cat_cols = list(X.select_dtypes(include='category').columns)

    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
    va, te = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=SEED)
    print(f'split: train {len(tr)}, val {len(va)}, test {len(te)}; '
          f'bad rates {y[tr].mean():.4f}/{y[va].mean():.4f}/{y[te].mean():.4f}', flush=True)

    Xtr, Xva, Xte = X.iloc[tr], X.iloc[va], X.iloc[te]
    ytr, yva, yte = y[tr], y[va], y[te]
    spw = float((ytr == 0).sum() / (ytr == 1).sum())

    # one-hot representation for the baselines and for SMOTE
    Xoh = pd.get_dummies(X, columns=cat_cols, dummy_na=True, dtype='float32')
    oh_tr, oh_va, oh_te = (Xoh.iloc[s].to_numpy('float32') for s in (tr, va, te))
    imp = SimpleImputer(strategy='median').fit(oh_tr)
    i_tr, i_va, i_te = imp.transform(oh_tr), imp.transform(oh_va), imp.transform(oh_te)

    # Checkpointing: every completed step is saved, so a container restart
    # resumes the experiment instead of repeating it. All steps are seeded and
    # deterministic, so resumed and uninterrupted runs give identical results.
    ck = ROOT / 'results' / 'e2_ckpt'
    ck.mkdir(parents=True, exist_ok=True)

    # --- imbalance screen (fixed moderate config, validation PR-AUC) ---
    base_cfg = dict(learning_rate=0.05, num_leaves=31, max_depth=-1,
                    min_child_samples=100, feature_fraction=0.9,
                    bagging_fraction=0.9, bagging_freq=1)
    if (ck / 'screen.json').exists():
        screen = json.load(open(ck / 'screen.json'))
    else:
        screen = {}
        m = fit_lgbm(base_cfg, Xtr, ytr, Xva, yva)
        screen['none'] = metrics(yva, m.predict_proba(Xva)[:, 1])
        m = fit_lgbm(base_cfg, Xtr, ytr, Xva, yva, spw=spw)
        screen['weight'] = metrics(yva, m.predict_proba(Xva)[:, 1])
        sm_X, sm_y = SMOTE(random_state=SEED).fit_resample(i_tr, ytr)
        m = fit_lgbm(base_cfg, pd.DataFrame(sm_X), sm_y, pd.DataFrame(i_va), yva)
        screen['smote'] = metrics(yva, m.predict_proba(pd.DataFrame(i_va))[:, 1])
        json.dump(screen, open(ck / 'screen.json', 'w'), indent=1)
    for t, r in screen.items():
        print(f"screen[{t}]: pr_auc={r['pr_auc']:.4f} auc={r['auc']:.4f} brier={r['brier']:.4f}", flush=True)
    treatment = max(screen, key=lambda t: screen[t]['pr_auc'])
    print('selected treatment:', treatment, flush=True)
    if treatment == 'smote':
        sm_X, sm_y = SMOTE(random_state=SEED).fit_resample(i_tr, ytr)

    # --- randomised search, 60 seeded configs, early stopping on validation ---
    space = {'learning_rate': loguniform(0.01, 0.2),
             'num_leaves': randint(16, 257), 'max_depth': randint(3, 13),
             'min_child_samples': randint(20, 201),
             'feature_fraction': uniform(0.6, 0.4),
             'bagging_fraction': uniform(0.6, 0.4)}

    def run_cfg(cfg):
        if treatment == 'smote':
            m = fit_lgbm(cfg, pd.DataFrame(sm_X), sm_y, pd.DataFrame(i_va), yva)
            return m, m.predict_proba(pd.DataFrame(i_va))[:, 1]
        m = fit_lgbm(cfg, Xtr, ytr, Xva, yva,
                     **({'spw': spw} if treatment == 'weight' else {}))
        return m, m.predict_proba(Xva)[:, 1]

    configs = list(ParameterSampler(space, n_iter=60, random_state=SEED))
    search = []
    for k, cfg in enumerate(configs):
        cfg['bagging_freq'] = 1
        f = ck / f'cfg_{k:02d}.json'
        if f.exists():
            rec = json.load(open(f))
        else:
            m, p = run_cfg(cfg)
            rec = {'k': k, 'val_auc': float(roc_auc_score(yva, p)),
                   'best_iteration': int(m.best_iteration_ or 0),
                   'cfg': {a: (float(b) if isinstance(b, float) else int(b)) for a, b in cfg.items()}}
            json.dump(rec, open(f, 'w'))
        search.append(rec)
        print(f"[{k:02d}] val AUC {rec['val_auc']:.4f} (iter {rec['best_iteration']}); "
              f"best so far {max(r['val_auc'] for r in search):.4f}", flush=True)
    kbest = max(range(len(search)), key=lambda i: search[i]['val_auc'])
    best, best_auc = configs[kbest], search[kbest]['val_auc']
    best_model, _ = run_cfg(best)            # deterministic refit of the winner
    print(f'search done; best config #{kbest}, val AUC {best_auc:.4f}', flush=True)

    use_oh = (treatment == 'smote')
    V = pd.DataFrame(i_va) if use_oh else Xva
    T = pd.DataFrame(i_te) if use_oh else Xte
    p_va = best_model.predict_proba(V)[:, 1]
    p_te = best_model.predict_proba(T)[:, 1]

    # --- calibration on validation: Platt vs isotonic, better Brier kept ---
    platt = LogisticRegression(max_iter=1000).fit(p_va.reshape(-1, 1), yva)
    iso = IsotonicRegression(out_of_bounds='clip').fit(p_va, yva)
    b_platt = brier_score_loss(yva, platt.predict_proba(p_va.reshape(-1, 1))[:, 1])
    b_iso = brier_score_loss(yva, iso.predict(p_va))
    cal_kind = 'isotonic' if b_iso <= b_platt else 'platt'
    cal = (lambda p: iso.predict(p)) if cal_kind == 'isotonic' else \
          (lambda p: platt.predict_proba(p.reshape(-1, 1))[:, 1])
    print(f'calibration: platt brier {b_platt:.5f} vs isotonic {b_iso:.5f} -> {cal_kind}', flush=True)
    c_va, c_te = cal(p_va), cal(p_te)
    t_star = cost_threshold(yva, c_va)

    results = {'LightGBM[raw]': {'val': metrics(yva, p_va), 'test': metrics(yte, p_te)},
               f'LightGBM[{cal_kind}]': {'val': metrics(yva, c_va, t_star),
                                         'test': metrics(yte, c_te, t_star)}}

    # --- baselines ---
    if (ck / 'lr.npz').exists():
        z = np.load(ck / 'lr.npz'); p_lr_va, p_lr_te = z['va'], z['te']
    else:
        sc = StandardScaler().fit(i_tr)
        lr = LogisticRegression(class_weight='balanced', max_iter=2000, random_state=SEED)
        lr.fit(sc.transform(i_tr), ytr)
        p_lr_va = lr.predict_proba(sc.transform(i_va))[:, 1]
        p_lr_te = lr.predict_proba(sc.transform(i_te))[:, 1]
        np.savez(ck / 'lr.npz', va=p_lr_va, te=p_lr_te)
    results['LogisticRegression'] = {
        'val': metrics(yva, p_lr_va),
        'test': metrics(yte, p_lr_te, cost_threshold(yva, p_lr_va))}
    print('LR test:', results['LogisticRegression']['test'], flush=True)

    if (ck / 'rf.npz').exists():
        z = np.load(ck / 'rf.npz'); p_rf_va, p_rf_te = z['va'], z['te']
    else:
        # sklearn RF needs finite inputs: median-imputed one-hot matrix
        rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=5,
                                    class_weight='balanced_subsample',
                                    random_state=SEED, n_jobs=2)
        rf.fit(i_tr, ytr)
        p_rf_va = rf.predict_proba(i_va)[:, 1]
        p_rf_te = rf.predict_proba(i_te)[:, 1]
        np.savez(ck / 'rf.npz', va=p_rf_va, te=p_rf_te)
        del rf
    results['RandomForest'] = {
        'val': metrics(yva, p_rf_va),
        'test': metrics(yte, p_rf_te, cost_threshold(yva, p_rf_va))}
    print('RF test:', results['RandomForest']['test'], flush=True)

    # --- persist registry entry, predictions for Chapter Five figures ---
    reg = ROOT / 'registry' / VERSION
    reg.mkdir(parents=True, exist_ok=True)
    joblib.dump({'model': best_model, 'calibrator_kind': cal_kind,
                 'platt': platt, 'iso': iso, 'imputer': imp if use_oh else None,
                 'features': list(X.columns), 'cat_cols': cat_cols,
                 'uses_onehot': use_oh}, reg / 'model.joblib')
    pd.DataFrame({'split': ['val'] * len(va) + ['test'] * len(te),
                  'y': np.r_[yva, yte], 'p_raw': np.r_[p_va, p_te],
                  'p_cal': np.r_[c_va, c_te],
                  'p_lr': np.r_[p_lr_va, p_lr_te],
                  'p_rf': np.r_[p_rf_va, p_rf_te]}).to_csv(
        ROOT / 'results' / 'e2_predictions.csv', index=False)
    report = {
        'model_version': VERSION,
        'algorithm': f'LightGBM ({cal_kind}-calibrated)',
        'dataset': 'Home Credit Default Risk, 307,511 applications, 8.07% default',
        'split': '70/15/15 stratified, seed 42; test touched once',
        'n_features': X.shape[1], 'excluded_protected': PROTECTED,
        'treatment': treatment,
        'imbalance_screen': screen, 'best_config': {k: (float(v) if isinstance(v, float) else int(v)) for k, v in best.items()},
        'best_iteration': int(best_model.best_iteration_ or 0),
        'calibration': {'platt_brier': float(b_platt), 'isotonic_brier': float(b_iso),
                        'selected': cal_kind},
        'threshold': {'t_star': t_star, 'cost_ratio_fn_fp': 5.0},
        'results': results,
    }
    json.dump(report, open(reg / 'evaluation.json', 'w'), indent=2)
    print(f'{VERSION} registered.', flush=True)
    print('LightGBM test:', results[f'LightGBM[{cal_kind}]']['test'], flush=True)


if __name__ == '__main__':
    main()
