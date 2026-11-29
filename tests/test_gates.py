"""FR-03/FR-04/FR-06 acceptance: sufficiency gate, agent gate, anti-gaming flags."""
import numpy as np
import pandas as pd

from features.engine import classify_stream, check_sufficiency, anti_gaming_flags, run_engine


def mk(ts, amount, direction='credit', kind='sale', status='success'):
    return {'ts': pd.Timestamp(ts), 'amount': float(amount), 'direction': direction,
            'kind': kind, 'status': status, 'terminal_id': 'T1'}


def daily_sales(start, days, per_day=3, amount=5000):
    rows = []
    for d in pd.date_range(start, periods=days, freq='D'):
        for i in range(per_day):
            rows.append(mk(d + pd.Timedelta(hours=10 + i), amount))
    return rows


def test_short_history_fails_sufficiency():
    df = pd.DataFrame(daily_sales('2026-06-01', 60))
    status, conf, detail = check_sufficiency(df)
    assert status == 'insufficient' and '90' in detail


def test_long_history_full_confidence():
    df = pd.DataFrame(daily_sales('2026-01-01', 200))
    status, conf, detail = check_sufficiency(df)
    assert status == 'ok' and conf == 'full'


def test_between_90_and_180_days_reduced_confidence():
    df = pd.DataFrame(daily_sales('2026-04-01', 120))
    status, conf, _ = check_sufficiency(df)
    assert status == 'ok' and conf == 'reduced'


def test_sparse_trading_fails_sufficiency():
    # one sale a day = 30/month sales but on too few days? invert: 2 days/month only
    rows = []
    for m in range(1, 7):
        for d in (5, 20):
            for i in range(20):   # plenty of sales, but only 2 active days/month
                rows.append(mk(pd.Timestamp(2026, m, d, 9) + pd.Timedelta(minutes=i), 4000))
    status, _, detail = check_sufficiency(pd.DataFrame(rows))
    assert status == 'insufficient' and 'active days' in detail


def test_agent_gate_fires_on_cashout_share():
    sales = daily_sales('2026-01-01', 120, per_day=2)
    cashout = [mk(r['ts'] + pd.Timedelta(minutes=7), 10000, 'debit', 'withdrawal')
               for r in sales for _ in range(2)]   # 2 withdrawals per sale
    hit, why = classify_stream(pd.DataFrame(sales + cashout))
    assert hit and 'agency-banking' in why


def test_merchant_stream_passes_agent_gate():
    df = pd.DataFrame(daily_sales('2026-01-01', 120))
    hit, _ = classify_stream(df)
    assert not hit


def test_volume_spike_flagged():
    rows = daily_sales('2026-02-01', 150, per_day=2, amount=5000)     # ~Feb-Jun
    rows += daily_sales('2026-07-01', 30, per_day=8, amount=5000)     # spike month
    flags = anti_gaming_flags(pd.DataFrame(rows))
    names = [f['flag'] for f in flags]
    assert 'volume_spike' in names
    assert [f for f in flags if f['flag'] == 'volume_spike'][0]['critical']


def test_self_transfer_pairs_flagged():
    rows = daily_sales('2026-01-01', 120)
    for d in pd.date_range('2026-03-01', periods=6, freq='D'):
        t = d + pd.Timedelta(hours=20)
        rows.append(mk(t, 150000, 'credit', 'deposit'))
        rows.append(mk(t + pd.Timedelta(minutes=10), 150000, 'debit', 'transfer'))
    flags = anti_gaming_flags(pd.DataFrame(rows))
    assert 'self_transfer_pattern' in [f['flag'] for f in flags]


def test_steady_merchant_has_no_flags():
    flags = anti_gaming_flags(pd.DataFrame(daily_sales('2026-01-01', 200)))
    assert flags == []


def test_run_engine_routes_agent_before_features():
    sales = daily_sales('2026-01-01', 100, per_day=1)
    cashout = [mk(r['ts'] + pd.Timedelta(minutes=3), 20000, 'debit', 'withdrawal')
               for r in sales for _ in range(3)]
    res = run_engine(pd.DataFrame(sales + cashout))
    assert res.status == 'agent_pattern' and res.features == {}
