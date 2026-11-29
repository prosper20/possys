"""Explanation layer (FR-11, Section 3.4.6): SHAP values on the pre-calibration
LightGBM margin, averaged over the calibration ensemble, grouped into reason
families and mapped to plain-language templates. The dictionary is fixed and
auditable - the model never generates free text.
"""
import warnings

import numpy as np
import pandas as pd
import shap

warnings.filterwarnings('ignore', message='LightGBM binary classifier with TreeExplainer.*')

# reason families (Section 3.4.6)
GROUPS = {
    'sales_level':    ['log_monthly_net_inflow', 'log_mean_ticket'],
    'trading_rhythm': ['active_days_per_month', 'txn_per_month', 'max_gap_days'],
    'stability':      ['inflow_cv', 'trend_3m'],
    'track_record':   ['tenure_months'],
    'flow_balance':   ['inflow_outflow_ratio'],
}

TEMPLATES = {
    ('sales_level', 'up'):      'The level of monthly card sales is low for the requested facility.',
    ('sales_level', 'down'):    'Monthly card-sales volume supports the assessment.',
    ('trading_rhythm', 'up'):   'Trading is irregular: few active days or long gaps between sales.',
    ('trading_rhythm', 'down'): 'The business trades consistently, with sales on most days.',
    ('stability', 'up'):        'Sales are volatile or declining over recent months.',
    ('stability', 'down'):      'Sales are stable or growing over recent months.',
    ('track_record', 'up'):     'The transaction history is short, so there is limited track record.',
    ('track_record', 'down'):   'A long transaction history strengthens the application.',
    ('flow_balance', 'up'):     'Outflows are high relative to card-sales inflows.',
    ('flow_balance', 'down'):   'Inflows comfortably exceed outflows.',
}


def shap_for(handle, feats: dict) -> pd.Series:
    """Mean SHAP contribution per feature across the calibration ensemble,
    computed on the support-clamped vector (the input the model actually saw)."""
    xc, _ = handle.clip(feats)
    x = np.array([[xc[f] for f in handle.features]])
    vals = []
    for est in handle.base_estimators():
        ex = shap.TreeExplainer(est)
        sv = ex.shap_values(x)
        sv = sv[1] if isinstance(sv, list) else sv   # binary: class-1 margin
        vals.append(np.asarray(sv).reshape(-1))
    return pd.Series(np.mean(vals, axis=0), index=handle.features)


DIFFUSE_SHARE = 0.20   # no family above this share of total |SHAP| => diffuse


def family_contributions(handle, feats: dict) -> dict:
    sv = shap_for(handle, feats)
    return {family: float(sv[members].sum()) for family, members in GROUPS.items()}


def grouped_reasons(handle, feats: dict, top_k: int = 3) -> list[dict]:
    """Section 3.4.6 / FR-11: the top-k reason families in EACH direction,
    ranked by absolute grouped SHAP contribution, rendered from the fixed
    template dictionary. Risk-raising reasons ('against') come first, then
    risk-reducing ones ('for'), so an approval discloses its weaknesses and a
    decline its strengths. Diffuse attributions are stated plainly."""
    fam = family_contributions(handle, feats)
    rows = [{'family': f, 'contribution': c, 'direction': 'up' if c > 0 else 'down'}
            for f, c in fam.items() if c != 0.0]
    against = sorted([r for r in rows if r['direction'] == 'up'],
                     key=lambda r: abs(r['contribution']), reverse=True)[:top_k]
    in_favour = sorted([r for r in rows if r['direction'] == 'down'],
                       key=lambda r: abs(r['contribution']), reverse=True)[:top_k]
    out = [{**r, 'text': TEMPLATES[(r['family'], r['direction'])]}
           for r in against + in_favour]
    total = sum(abs(c) for c in fam.values())
    if total > 0 and max(abs(c) for c in fam.values()) / total < DIFFUSE_SHARE:
        out.append({'family': 'diffuse', 'contribution': 0.0, 'direction': 'none',
                    'text': 'No single factor dominates: the estimate reflects many '
                            'small effects of similar size.'})
    return out
