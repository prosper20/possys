"""Generate five synthetic Nigerian merchant POS histories for the demo and
acceptance tests (Section 3.5.2 test plan). Deterministic (seed 42).
Personas: healthy boutique, declining electronics shop, thin-file new stall,
agency-banking terminal, and a gamed application-month spike.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / 'data' / 'demo'
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)
APP_END = pd.Timestamp('2026-08-15')   # application date


def day_times(day, n):
    hours = rng.choice(range(8, 20), size=n, p=_hour_p())
    mins = rng.integers(0, 60, n)
    return [day + pd.Timedelta(hours=int(h), minutes=int(m)) for h, m in zip(hours, mins)]


def _hour_p():
    w = np.array([1, 2, 3, 4, 4, 4, 5, 5, 5, 4, 3, 2], dtype=float)  # 8..19h
    return w / w.sum()


def sales_rows(start, end, daily_rate, mean_ticket, sd_ticket, growth_m=0.0,
               weekend_factor=0.6, terminal='T1'):
    rows = []
    for day in pd.date_range(start, end, freq='D'):
        m_idx = (day.year - start.year) * 12 + day.month - start.month
        rate = daily_rate * (1 + growth_m) ** m_idx
        if day.dayofweek >= 5:
            rate *= weekend_factor
        n = rng.poisson(rate)
        for ts in day_times(day, n):
            amt = max(500.0, rng.normal(mean_ticket, sd_ticket))
            rows.append((ts, round(amt, 2), 'credit', 'sale', 'success', terminal))
    return rows


def sprinkle(rows, kind, direction, share, mean, terminal='T1'):
    extra = []
    take = rng.choice(len(rows), size=max(1, int(share * len(rows))), replace=False)
    for i in take:
        ts = rows[i][0] + pd.Timedelta(minutes=int(rng.integers(5, 120)))
        extra.append((ts, round(float(rng.exponential(mean)), 2), direction, kind, 'success', terminal))
    return extra


def to_csv(rows, name, malformed=False):
    df = pd.DataFrame(rows, columns=['timestamp', 'amount', 'direction', 'type', 'status', 'terminal_id'])
    df = df.sort_values('timestamp')
    df['timestamp'] = df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
    if malformed:   # rows the validator must reject + one duplicate (FR-01/FR-02)
        bad = pd.DataFrame([
            {'timestamp': 'not-a-date', 'amount': '1200', 'direction': 'credit',
             'type': 'sale', 'status': 'success', 'terminal_id': 'T1'},
            {'timestamp': '2026-05-04 11:00:00', 'amount': '-500', 'direction': 'credit',
             'type': 'sale', 'status': 'success', 'terminal_id': 'T1'},
            {'timestamp': '2026-05-04 11:05:00', 'amount': '800', 'direction': 'sideways',
             'type': 'sale', 'status': 'success', 'terminal_id': 'T1'},
            df.iloc[100].to_dict(),   # duplicate of a real row
        ])
        df = pd.concat([df, bad], ignore_index=True)
    df.to_csv(OUT / name, index=False)
    print(f'{name}: {len(df)} rows')


# 1. healthy boutique, Lagos - 9 months, stable, slight growth
rows = sales_rows(pd.Timestamp('2025-08-01'), APP_END, daily_rate=7.5,
                  mean_ticket=24000, sd_ticket=9000, growth_m=0.02)
rows += sprinkle(rows, 'refund', 'debit', 0.01, 20000)
rows += sprinkle(rows, 'fee', 'debit', 0.02, 250)
to_csv(rows, 'healthy_fashion_lagos.csv', malformed=True)

# 2. declining electronics shop, Kano - 9 months, -10%/month
rows = sales_rows(pd.Timestamp('2025-08-01'), APP_END, daily_rate=6.0,
                  mean_ticket=52000, sd_ticket=30000, growth_m=-0.15)
rows += sprinkle(rows, 'refund', 'debit', 0.03, 45000)
rows += sprinkle(rows, 'fee', 'debit', 0.02, 300)
to_csv(rows, 'declining_electronics_kano.csv')

# 3. thin file - only ~7 weeks of history (fails FR-03)
rows = sales_rows(APP_END - pd.Timedelta(days=50), APP_END, daily_rate=4.0,
                  mean_ticket=8000, sd_ticket=3000)
to_csv(rows, 'thin_file_new_stall.csv')

# 4. agency-banking terminal, Abuja - cash-out dominates (FR-04)
rows = sales_rows(pd.Timestamp('2025-08-01'), APP_END, daily_rate=3.0,
                  mean_ticket=6000, sd_ticket=2000)
agent = []
for day in pd.date_range('2025-08-01', APP_END, freq='D'):
    for ts in day_times(day, rng.poisson(9)):
        kind = 'withdrawal' if rng.random() < 0.7 else 'transfer'
        agent.append((ts, round(float(rng.choice([5000, 10000, 20000, 50000])), 2),
                      'debit', kind, 'success', 'T1'))
to_csv(rows + agent, 'agent_terminal_abuja.csv')

# 5. gamed spike - ordinary history, then application-month sales x3,
#    round amounts, and equal-amount self-transfer pairs (FR-06)
rows = sales_rows(pd.Timestamp('2025-08-01'), pd.Timestamp('2026-07-31'),
                  daily_rate=5.0, mean_ticket=15000, sd_ticket=6000)
spike = []
for day in pd.date_range('2026-08-01', APP_END, freq='D'):
    for ts in day_times(day, rng.poisson(16)):
        amt = float(rng.choice([10000, 20000, 25000, 50000]))   # suspiciously round
        spike.append((ts, amt, 'credit', 'sale', 'success', 'T1'))
pairs = []
for day in pd.date_range('2026-08-02', '2026-08-13', freq='D'):
    amt = float(rng.choice([100000, 150000, 200000]))
    t0 = day + pd.Timedelta(hours=20)
    pairs.append((t0, amt, 'credit', 'deposit', 'success', 'T1'))
    pairs.append((t0 + pd.Timedelta(minutes=12), amt, 'debit', 'transfer', 'success', 'T1'))
to_csv(rows + spike + pairs, 'gamed_spike_lagos.csv')

# 6. micro kiosk, Ibadan - genuine but tiny: passes every gate, yet median
#    sales cannot support the NGN 50,000 minimum viable loan (FR-10 floor)
rows = sales_rows(pd.Timestamp('2025-12-01'), APP_END, daily_rate=1.6,
                  mean_ticket=1800, sd_ticket=600, weekend_factor=0.9)
to_csv(rows, 'micro_kiosk_ibadan.csv')
