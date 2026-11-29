"""FR-05 acceptance: contract features reproduce hand-worked values.

Fixture: two sales of NGN 10,000 on the 5th and 20th of every month of 2025,
window [2025-01-01, 2026-01-01). Hand-worked expectations:
  monthly net inflow 20,000 every month -> median 20,000 -> log1p = 9.9035
  active days 2/month, 2 txn/month, mean ticket 10,000 -> log1p = 9.2103
  cv 0, trend 0
  longest silence: 20th -> 5th across a 31-day month = 16 days
  tenure: 2025-01-05 12:00 .. 2026-01-01 00:00 = 360 full days = 11.83 months
  no debits -> inflow/outflow ratio capped at 10
"""
import numpy as np
import pandas as pd
import pytest

from features.contract import compute_contract_features


def _frame():
    rows = []
    for m in range(1, 13):
        for d in (5, 20):
            rows.append({'ts': pd.Timestamp(2025, m, d, 12), 'amount': 10000.0,
                         'direction': 'credit', 'kind': 'sale',
                         'status': 'success', 'terminal_id': 'T1'})
    return pd.DataFrame(rows)


def test_hand_worked_features():
    f = compute_contract_features(_frame(), window_end=pd.Timestamp('2026-01-01'))
    assert f['log_monthly_net_inflow'] == pytest.approx(np.log1p(20000), abs=1e-6)
    assert f['active_days_per_month'] == pytest.approx(2.0)
    assert f['txn_per_month'] == pytest.approx(2.0)
    assert f['log_mean_ticket'] == pytest.approx(np.log1p(10000), abs=1e-6)
    assert f['inflow_cv'] == pytest.approx(0.0, abs=1e-9)
    assert f['trend_3m'] == pytest.approx(0.0, abs=1e-9)
    assert f['max_gap_days'] == 16.0
    assert f['tenure_months'] == pytest.approx(360 / 30.44, abs=1e-6)
    assert f['inflow_outflow_ratio'] == 10.0


def test_refunds_reduce_net_inflow():
    df = _frame()
    refund = pd.DataFrame([{'ts': pd.Timestamp(2025, 6, 10), 'amount': 12000.0,
                            'direction': 'debit', 'kind': 'refund',
                            'status': 'success', 'terminal_id': 'T1'}])
    f = compute_contract_features(pd.concat([df, refund]),
                                  window_end=pd.Timestamp('2026-01-01'))
    # 12,000 of refunds spread over 12 months -> median monthly inflow 19,000
    assert f['log_monthly_net_inflow'] == pytest.approx(np.log1p(19000), abs=1e-6)


def test_failed_transactions_ignored():
    df = _frame()
    noise = df.copy()
    noise['status'] = 'failed'
    noise['amount'] = 999999.0
    f = compute_contract_features(pd.concat([df, noise]),
                                  window_end=pd.Timestamp('2026-01-01'))
    assert f['log_monthly_net_inflow'] == pytest.approx(np.log1p(20000), abs=1e-6)


def test_window_excludes_transactions_outside():
    df = _frame()
    old = pd.DataFrame([{'ts': pd.Timestamp(2024, 6, 1), 'amount': 1e9,
                         'direction': 'credit', 'kind': 'sale',
                         'status': 'success', 'terminal_id': 'T1'}])
    f = compute_contract_features(pd.concat([old, df]),
                                  window_end=pd.Timestamp('2026-01-01'))
    assert f['log_monthly_net_inflow'] == pytest.approx(np.log1p(20000), abs=1e-6)
    # ...but tenure sees the account's true first transaction
    assert f['tenure_months'] == pytest.approx(
        (pd.Timestamp('2026-01-01') - pd.Timestamp('2024-06-01')).days / 30.44, abs=1e-6)
