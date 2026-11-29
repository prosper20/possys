"""FR-10 acceptance: affordability reproduces the hand-worked Section 3.4.4 example.

Hand-worked: S~ = 800,000 (median of completed months); Y^ = 0.15 x 800,000
= 120,000; A = 0.5 x 120,000 = 60,000; annuity factor (1 - 1.025^-6)/0.025
= 5.5081252; L = 330,487.5 -> capped at S~ (no-op) -> rounded down to NGN 330,000.
"""
import pandas as pd
import pytest

from affordability.engine import assess, monthly_net_sales


def month_of_sales(year, month, total, n=10, kind='sale', direction='credit'):
    rows = []
    for i in range(n):
        rows.append({'ts': pd.Timestamp(year, month, 2 + i * 2, 11),
                     'amount': total / n, 'direction': direction, 'kind': kind,
                     'status': 'success', 'terminal_id': 'T1'})
    return rows


def _history():
    rows = []
    for m, total in [(3, 700_000), (4, 800_000), (5, 800_000), (6, 900_000)]:
        rows += month_of_sales(2026, m, total)
    rows += month_of_sales(2026, 7, 300_000, n=4)   # application month (partial)
    return pd.DataFrame(rows)


def test_hand_worked_limit():
    a = assess(_history(), application_ts=pd.Timestamp('2026-07-10'))
    assert a.s_tilde == pytest.approx(800_000)
    assert a.y_hat == pytest.approx(120_000)
    assert a.a_capacity == pytest.approx(60_000)
    assert a.eligible
    assert a.limit_ngn == 330_000.0          # floor(330,487.5 / 1000) * 1000


def test_application_month_excluded():
    """The partial application month must not drag the median down."""
    a = assess(_history(), application_ts=pd.Timestamp('2026-07-10'))
    assert a.months_used == 4                 # Mar..Jun only


def test_below_minimum_is_ineligible():
    rows = []
    for m in (3, 4, 5, 6):
        rows += month_of_sales(2026, m, 100_000)
    a = assess(pd.DataFrame(rows), application_ts=pd.Timestamp('2026-07-01'))
    # L = 0.075 x 100,000 x 5.5081 = 41,311 -> 41,000 < 50,000 minimum
    assert not a.eligible and a.limit_ngn == 41_000.0


def test_too_few_completed_months():
    rows = month_of_sales(2026, 5, 500_000) + month_of_sales(2026, 6, 500_000)
    a = assess(pd.DataFrame(rows), application_ts=pd.Timestamp('2026-07-01'))
    assert not a.eligible and 'three completed months' in a.detail


def test_refunds_and_fees_net_off():
    rows = []
    for m in (3, 4, 5, 6):
        rows += month_of_sales(2026, m, 800_000)
        rows += month_of_sales(2026, m, 50_000, n=2, kind='refund', direction='debit')
        rows += month_of_sales(2026, m, 10_000, n=2, kind='fee', direction='debit')
    s = monthly_net_sales(pd.DataFrame(rows))
    assert s.iloc[0] == pytest.approx(740_000)   # 800k - 50k - 10k
