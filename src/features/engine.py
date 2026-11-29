"""POS feature engine (FR-03..FR-06): stream classification, data sufficiency,
contract features, anti-gaming flags. Reuses the shared contract module so the
deployment features are byte-identical in definition to the training features.
"""
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features.contract import compute_contract_features, CONTRACT_FEATURES

CFG = yaml.safe_load(open(Path(__file__).resolve().parents[2] / 'config' / 'config.yaml'))


@dataclass
class EngineResult:
    status: str                      # 'ok' | 'insufficient' | 'agent_pattern'
    detail: str = ''
    confidence: str = ''             # 'full' | 'reduced'
    features: dict = field(default_factory=dict)
    flags: list = field(default_factory=list)
    descriptives: dict = field(default_factory=dict)


def classify_stream(df: pd.DataFrame) -> tuple[bool, str]:
    """FR-04: agent-pattern gate — withdrawals+transfers share of successful activity."""
    ok = df[df['status'] == 'success']
    if not len(ok):
        return False, 'no successful transactions'
    nonsales = ok['kind'].isin(['withdrawal', 'transfer', 'deposit', 'bill'])
    share_n = nonsales.mean()
    share_v = ok.loc[nonsales, 'amount'].sum() / max(ok['amount'].sum(), 1e-9)
    thr = CFG['agent_gate']['max_nonsales_share']
    if share_n > thr or share_v > thr:
        return True, (f'agency-banking pattern: non-sales transactions are '
                      f'{share_n:.0%} of count and {share_v:.0%} of value (limit {thr:.0%})')
    return False, ''


def check_sufficiency(df: pd.DataFrame) -> tuple[str, str, str]:
    """FR-03: returns (status, confidence, detail)."""
    s = CFG['sufficiency']
    ok = df[(df['status'] == 'success') & (df['kind'] == 'sale')]
    if not len(ok):
        return 'insufficient', '', 'no successful sales in the history'
    span = (df['ts'].max() - df['ts'].min()).days
    months = max(span / 30.44, 1 / 30.44)
    active = ok['ts'].dt.normalize().nunique() / months
    sales_pm = len(ok) / months
    if span < s['min_history_days']:
        return 'insufficient', '', (f'history spans {span} days; minimum is '
                                    f"{s['min_history_days']} days")
    if active < s['min_active_days_per_month']:
        return 'insufficient', '', (f'average {active:.1f} active days/month; '
                                    f"minimum is {s['min_active_days_per_month']}")
    if sales_pm < s['min_sales_per_month']:
        return 'insufficient', '', (f'average {sales_pm:.0f} sales/month; '
                                    f"minimum is {s['min_sales_per_month']}")
    conf = 'full' if span >= s['full_confidence_days'] else 'reduced'
    return 'ok', conf, f'history spans {span} days'


def anti_gaming_flags(df: pd.DataFrame) -> list[dict]:
    """FR-06: application-month spike, round-number concentration, self-transfers."""
    g = CFG['anti_gaming']
    flags = []
    sales = df[(df['status'] == 'success') & (df['kind'] == 'sale')]
    if len(sales):
        by_m = sales.groupby(sales['ts'].dt.to_period('M'))['amount'].sum().sort_index()
        if len(by_m) >= 3:
            last, prior = by_m.iloc[-1], by_m.iloc[:-1]
            med = float(np.median(prior))
            if med > 0 and last > g['spike_multiple'] * med:
                flags.append({'flag': 'volume_spike', 'critical': True,
                              'evidence': f'application-month sales ₦{last:,.0f} are '
                                          f'{last/med:.1f}× the median of prior months (₦{med:,.0f})'})
        rnd = (sales['amount'] % 1000 == 0)
        if len(by_m) >= 3:
            cur = sales['ts'].dt.to_period('M') == by_m.index[-1]
            hist_share = rnd[~cur].mean() if (~cur).any() else 0.0
            cur_share = rnd[cur].mean() if cur.any() else 0.0
            if hist_share > 0 and cur_share > g['round_share_multiple'] * hist_share and cur_share > 0.5:
                flags.append({'flag': 'round_number_concentration', 'critical': False,
                              'evidence': f'round-amount share rose from {hist_share:.0%} to {cur_share:.0%}'})
    # self-transfer pattern: equal-amount credit/debit pairs within the window
    ok = df[df['status'] == 'success'].sort_values('ts')
    win = pd.Timedelta(minutes=g['self_transfer_window_minutes'])
    cr = ok[ok['direction'] == 'credit'][['ts', 'amount']].to_numpy()
    db = ok[ok['direction'] == 'debit'][['ts', 'amount']].to_numpy()
    pairs = 0
    j = 0
    for ts_c, amt_c in cr:
        for ts_d, amt_d in db:
            if abs(amt_c - amt_d) < 0.01 and abs(ts_c - ts_d) <= win:
                pairs += 1
                break
    if pairs >= 5:
        flags.append({'flag': 'self_transfer_pattern', 'critical': True,
                      'evidence': f'{pairs} equal-amount credit–debit pairs within '
                                  f"{g['self_transfer_window_minutes']} minutes of each other"})
    return flags


def run_engine(df: pd.DataFrame) -> EngineResult:
    is_agent, why = classify_stream(df)
    if is_agent:
        return EngineResult('agent_pattern', why)
    status, conf, detail = check_sufficiency(df)
    if status != 'ok':
        return EngineResult('insufficient', detail)
    window_end = df['ts'].max().normalize() + pd.Timedelta(days=1)
    feats = compute_contract_features(df, window_end=window_end,
                                      window_months=12, first_txn_ts=df['ts'].min())
    flags = anti_gaming_flags(df)
    sales = df[(df['status'] == 'success') & (df['kind'] == 'sale')]
    desc = {
        'span_days': int((df['ts'].max() - df['ts'].min()).days),
        'n_sales': int(len(sales)),
        'weekday_share': float((sales['ts'].dt.dayofweek < 5).mean()) if len(sales) else 0.0,
        'peak_hour': int(sales['ts'].dt.hour.mode()[0]) if len(sales) else -1,
    }
    return EngineResult('ok', detail, conf, feats, flags, desc)
