"""Model registry (FR-08): immutable, versioned storage and retrieval of
scoring models. A model version is a folder registry/<version>/ holding
model.joblib, evaluation.json and feature_support.json; the version used is
recorded on every decision, so any past decision can be re-derived.
"""
import json
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / 'registry'


class ModelHandle:
    def __init__(self, version: str):
        self.version = version
        folder = REGISTRY / version
        if not (folder / 'model.joblib').exists():
            raise FileNotFoundError(f'model version {version} not in registry')
        self.model = joblib.load(folder / 'model.joblib')
        self.evaluation = json.load(open(folder / 'evaluation.json'))
        self.features = self.evaluation['features']
        th = self.evaluation['threshold']
        self.t_star, self.t_low, self.t_high = th['t_star'], th['t_low'], th['t_high']
        sup = folder / 'feature_support.json'
        self.support = json.load(open(sup)) if sup.exists() else None

    def clip(self, feats: dict) -> tuple[dict, list]:
        """Support guardrail: clamp each feature to the training p1-p99 range,
        reporting which were clamped. Tree models extrapolate flat outside the
        training support, so out-of-range inputs are scored at the boundary and
        the clamping is surfaced with the decision (illustrative-score caveat)."""
        if not self.support:
            return dict(feats), []
        out, clipped = {}, []
        for f in self.features:
            lo, hi = self.support[f]
            v = float(feats[f])
            cv = min(max(v, lo), hi)
            if cv != v:
                clipped.append(f)
            out[f] = cv
        return out, clipped

    def score(self, feats: dict) -> float:
        """Calibrated probability of default from a contract-feature dict."""
        x, _ = self.clip(feats)
        arr = np.array([[x[f] for f in self.features]])
        return float(self.model.predict_proba(arr)[0, 1])

    def base_estimators(self):
        """The fitted pre-calibration LightGBM models (for SHAP)."""
        ests = []
        for cc in self.model.calibrated_classifiers_:
            est = cc.estimator
            if hasattr(est, 'named_steps'):      # imblearn pipeline (smote case)
                est = est.named_steps['clf']
            ests.append(est)
        return ests


def list_versions(family: str = 'M1') -> list[str]:
    """Registered versions of one model family. Only family M1 (the feature-
    contract model) may score POS inputs; M2 (Home Credit) is benchmark-only
    and is never returned for scoring (Section 3.3.3)."""
    if not REGISTRY.exists():
        return []
    return sorted(p.name for p in REGISTRY.iterdir()
                  if p.name.startswith(family + '_') and (p / 'model.joblib').exists())


def load(version: str | None = None) -> ModelHandle:
    if version is None:
        versions = list_versions('M1')
        if not versions:
            raise FileNotFoundError('no M1 model registered - run train_e1.py first')
        version = versions[-1]
    if not version.startswith('M1_'):
        raise ValueError(f'{version} is not an M1 model; only M1 may score POS inputs')
    return ModelHandle(version)
