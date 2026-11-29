"""Shared M1 feature contract (Table 3.4 of the report).

One implementation computes the contract features from ANY transaction frame,
so the Berka training adapter and the Nigerian POS scoring engine cannot drift
apart. Input frame columns (normalised by the adapters):
    ts (datetime64), amount (float, positive), direction ('credit'|'debit'),
    kind ('sale'|'reversal'|'refund'|'transfer'|'withdrawal'|'deposit'|'bill'|'fee'|'other'),
    status ('success'|'failed'|'pending')
The window is [window_start, window_end) — for training, the 12 months before
the loan grant date; for scoring, the submitted history excluding the
application month for level features (anti-spike, Section 3.4.4).
"""
import numpy as np
import pandas as pd

CONTRACT_FEATURES = [
    'log_monthly_net_inflow',   # log1p of median monthly net credit inflow
    'active_days_per_month',    # mean days with >=1 successful credit
    'txn_per_month',            # mean monthly count of successful credits
    'log_mean_ticket',          # log1p of mean successful credit amount
    'inflow_cv',                # CV of monthly net inflow
    'trend_3m',                 # slope of 3-month MA of monthly inflow / mean
    'max_gap_days',             # longest run of consecutive days without a credit
    'tenure_months',            # months from first observed txn to window end
    'inflow_outflow_ratio',     # successful credit value / debit value (capped)
]

# Domain-informed monotonicity priors (standard practice in regulated credit
# scorecards): the direction each feature is allowed to move default risk.
# +1 risk rises with the feature, -1 risk falls, 0 unconstrained.
MONOTONE = {
    'log_monthly_net_inflow': -1,   # more income -> less risk
    'active_days_per_month':  -1,   # steadier trading -> less risk
    'txn_per_month':          -1,
    'log_mean_ticket':         0,   # no clear prior
    'inflow_cv':              +1,   # volatility -> more risk
    'trend_3m':               -1,   # growth -> less risk
    'max_gap_days':           +1,   # long silences -> more risk
    'tenure_months':          -1,   # track record -> less risk
    'inflow_outflow_ratio':   -1,   # inflow cover -> less risk
}


def _monthly_net_inflow(cred: pd.DataFrame, months: pd.PeriodIndex) -> pd.Series:
    by_m = cred.groupby(cred['ts'].dt.to_period('M'))['amount'].sum()
    return by_m.reindex(months, fill_value=0.0)


def compute_contract_features(tx: pd.DataFrame, window_end: pd.Timestamp,
                              window_months: int = 12,
                              first_txn_ts: pd.Timestamp | None = None) -> dict:
    """Compute the nine M1 contract features over the window."""
    end = pd.Timestamp(window_end)
    start = end - pd.DateOffset(months=window_months)
    ok = tx[(tx['status'] == 'success') & (tx['ts'] >= start) & (tx['ts'] < end)].copy()
    cred = ok[ok['direction'] == 'credit']
    # net inflow: credits minus reversal/refund credits counted negative on the
    # merchant side are supplied as kind-tagged debits by the adapters, so the
    # netting is: credit sales minus reversal/refund amounts.
    rev = ok[ok['kind'].isin(['reversal', 'refund'])]['amount'].sum()
    deb = ok[ok['direction'] == 'debit']

    months = pd.period_range(start=start, end=end - pd.Timedelta(days=1), freq='M')
    m_inflow = _monthly_net_inflow(cred, months)
    if rev:
        m_inflow = m_inflow - rev / max(len(months), 1)

    med_inflow = float(np.median(m_inflow)) if len(m_inflow) else 0.0
    mean_inflow = float(m_inflow.mean()) if len(m_inflow) else 0.0

    # active days / txn counts per month
    if len(cred):
        days = cred['ts'].dt.normalize()
        active_by_m = days.groupby(cred['ts'].dt.to_period('M')).nunique().reindex(months, fill_value=0)
        count_by_m = cred.groupby(cred['ts'].dt.to_period('M')).size().reindex(months, fill_value=0)
        active_days = float(active_by_m.mean())
        txn_pm = float(count_by_m.mean())
        mean_ticket = float(cred['amount'].mean())
        # max gap in days between consecutive credit days, within window
        uniq = np.sort(days.unique())
        if len(uniq) >= 2:
            gaps = np.diff(uniq).astype('timedelta64[D]').astype(int)
            lead = int((uniq[0] - np.datetime64(start)) / np.timedelta64(1, 'D'))
            tail = int((np.datetime64(end) - uniq[-1]) / np.timedelta64(1, 'D'))
            max_gap = int(max(gaps.max(), lead, tail))
        else:
            max_gap = int((end - start).days)
    else:
        active_days, txn_pm, mean_ticket = 0.0, 0.0, 0.0
        max_gap = int((end - start).days)

    cv = float(m_inflow.std(ddof=0) / mean_inflow) if mean_inflow > 0 else 0.0

    # trend: slope of the 3-month moving average, as a share of mean inflow
    ma = m_inflow.rolling(3, min_periods=1).mean().to_numpy()
    if len(ma) >= 2 and mean_inflow > 0:
        x = np.arange(len(ma))
        slope = float(np.polyfit(x, ma, 1)[0])
        trend = slope / mean_inflow
    else:
        trend = 0.0

    first = first_txn_ts if first_txn_ts is not None else (tx['ts'].min() if len(tx) else end)
    tenure = max(0.0, (end - pd.Timestamp(first)).days / 30.44)

    cred_val = float(cred['amount'].sum())
    deb_val = float(deb['amount'].sum())
    ratio = cred_val / deb_val if deb_val > 0 else 10.0
    ratio = float(min(ratio, 10.0))

    return {
        'log_monthly_net_inflow': float(np.log1p(max(med_inflow, 0.0))),
        'active_days_per_month': active_days,
        'txn_per_month': txn_pm,
        'log_mean_ticket': float(np.log1p(max(mean_ticket, 0.0))),
        'inflow_cv': cv,
        'trend_3m': trend,
        'max_gap_days': float(max_gap),
        'tenure_months': float(tenure),
        'inflow_outflow_ratio': ratio,
    }
