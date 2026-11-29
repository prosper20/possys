"""Affordability engine (FR-10, Section 3.4.4).

L = A * (1 - (1+r)^-n) / r  with  A = beta * alpha * S_tilde,
where S_tilde is the median completed-month net sales excluding the
application month. Floor NGN 50,000 (below -> not viable), cap L <= S_tilde,
round down to NGN 1,000.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CFG = yaml.safe_load(open(Path(__file__).resolve().parents[2] / 'config' / 'config.yaml'))['affordability']


@dataclass
class Affordability:
    eligible: bool
    limit_ngn: float
    s_tilde: float
    y_hat: float
    a_capacity: float
    months_used: int
    detail: str


def monthly_net_sales(df: pd.DataFrame) -> pd.Series:
    """S_m = successful sales - reversals/refunds - fees, by calendar month."""
    ok = df[df['status'] == 'success']
    m = ok['ts'].dt.to_period('M')
    sales = ok[ok['kind'] == 'sale'].groupby(m[ok['kind'] == 'sale'])['amount'].sum()
    neg = ok[ok['kind'].isin(['reversal', 'refund', 'fee'])]
    negs = neg.groupby(neg['ts'].dt.to_period('M'))['amount'].sum()
    months = sales.index.union(negs.index)
    return (sales.reindex(months, fill_value=0.0)
            - negs.reindex(months, fill_value=0.0)).sort_index()


def assess(df: pd.DataFrame, application_ts: pd.Timestamp | None = None) -> Affordability:
    s_m = monthly_net_sales(df)
    if application_ts is None:
        application_ts = df['ts'].max()
    app_month = pd.Timestamp(application_ts).to_period('M')
    # completed months only, excluding the application month (anti-spike)
    hist = s_m[s_m.index < app_month]
    if len(hist) < 3:
        return Affordability(False, 0.0, 0.0, 0.0, 0.0, len(hist),
                             'fewer than three completed months of sales history')
    s_tilde = float(np.median(hist))
    y_hat = CFG['alpha'] * s_tilde                      # proxy monthly surplus
    a_cap = CFG['beta'] * y_hat                         # affordable instalment
    r, n = CFG['monthly_rate'], CFG['tenor_months']
    annuity = (1 - (1 + r) ** (-n)) / r
    limit = a_cap * annuity
    limit = min(limit, s_tilde)                         # cap at one median month
    limit = np.floor(limit / CFG['round_down_to']) * CFG['round_down_to']
    if limit < CFG['min_limit_ngn']:
        return Affordability(False, float(limit), s_tilde, y_hat, a_cap, len(hist),
                             f"supportable limit NGN {limit:,.0f} is below the "
                             f"NGN {CFG['min_limit_ngn']:,} minimum viable loan")
    return Affordability(True, float(limit), s_tilde, y_hat, a_cap, len(hist),
                         f'median completed-month net sales NGN {s_tilde:,.0f} '
                         f'over {len(hist)} months')
