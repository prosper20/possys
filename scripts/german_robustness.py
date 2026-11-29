"""Robustness check on the German Credit data (Hofmann, 1994; ten-attribute
version distributed with dalex). Protected attributes (sex, age) excluded per
NFR-05. Same geometry as E1: 5x5 repeated stratified CV (seed 42), LightGBM
tuned by 3-fold inner randomised search over 60 configs, all three models
sigmoid-calibrated (cv=3); corrected resampled t-tests."""
import json, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from scipy import stats
from scipy.stats import loguniform, randint, uniform
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import ParameterSampler, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')
SEED = 42
d = pd.read_csv('data/german_credit.csv')
y = (d['risk'] == 0).astype(int).to_numpy()            # bad = 1 (30%)
X = pd.get_dummies(d.drop(columns=['risk', 'sex', 'age']), dummy_na=True, dtype=float).to_numpy()
CONFIGS = list(ParameterSampler({'learning_rate': loguniform(0.01, 0.2), 'num_leaves': randint(4, 32),
    'max_depth': randint(2, 7), 'min_child_samples': randint(10, 61), 'feature_fraction': uniform(0.6, 0.4),
    'bagging_fraction': uniform(0.6, 0.4), 'n_estimators': randint(50, 401)}, n_iter=60, random_state=SEED))
def lgbm(c): return LGBMClassifier(objective='binary', random_state=SEED, verbosity=-1, bagging_freq=1, n_jobs=1, **c)
def cfg_auc(c, Xt, yt):
    return np.mean([roc_auc_score(yt[v], lgbm(c).fit(Xt[t], yt[t]).predict_proba(Xt[v])[:, 1])
                    for t, v in StratifiedKFold(3, shuffle=True, random_state=SEED).split(Xt, yt)])
outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
res = {k: {'auc': [], 'pr': [], 'brier': []} for k in ('LightGBM', 'LR', 'RF')}
for tr, te in outer.split(X, y):
    sc = Parallel(n_jobs=-1)(delayed(cfg_auc)(c, X[tr], y[tr]) for c in CONFIGS)
    models = {'LightGBM': lgbm(CONFIGS[int(np.argmax(sc))]),
              'LR': Pipeline([('s', StandardScaler()), ('l', LogisticRegression(class_weight='balanced', max_iter=5000))]),
              'RF': RandomForestClassifier(500, min_samples_leaf=5, class_weight='balanced_subsample', random_state=SEED, n_jobs=2)}
    for k, m in models.items():
        p = CalibratedClassifierCV(m, method='sigmoid', cv=3).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        res[k]['auc'].append(roc_auc_score(y[te], p)); res[k]['pr'].append(average_precision_score(y[te], p))
        res[k]['brier'].append(brier_score_loss(y[te], p))
def ct(a, b):
    dd = np.array(a) - np.array(b); t = dd.mean() / np.sqrt((1/25 + 0.25) * dd.var(ddof=1))
    return {'diff': round(dd.mean(), 4), 't': round(t, 3), 'p': round(2 * stats.t.sf(abs(t), 24), 4)}
out = {'n': int(len(y)), 'bad_rate': round(float(y.mean()), 4), 'n_features_onehot': int(X.shape[1]),
       'summary': {k: {m: [round(np.mean(v), 4), round(np.std(v, ddof=1), 4)] for m, v in r.items()} for k, r in res.items()},
       'tests': {'LGB-LR': ct(res['LightGBM']['auc'], res['LR']['auc']), 'LGB-RF': ct(res['LightGBM']['auc'], res['RF']['auc']),
                 'RF-LR': ct(res['RF']['auc'], res['LR']['auc'])}}
json.dump(out, open('results/ch5/german_robustness.json', 'w'), indent=1); print(json.dumps(out, indent=1))
