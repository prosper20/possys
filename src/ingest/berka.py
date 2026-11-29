"""Berka/PKDD 1999 adapter: loads the .asc files and builds the E1 analytics
base table — one row per loan, M1 contract features computed strictly from the
12 months of account transactions BEFORE the loan grant date (Section 3.4.1).
Target: bad = 1 for loan status B (finished, defaulted) or D (running, in debt).
"""
import numpy as np
import pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features.contract import compute_contract_features, CONTRACT_FEATURES

BERKA = Path('/root/build/data/berka')


def _dt(yymmdd: pd.Series) -> pd.Series:
    s = yymmdd.astype(str).str.zfill(6)
    return pd.to_datetime('19' + s, format='%Y%m%d')


def load_berka():
    loans = pd.read_csv(BERKA / 'loan.asc', sep=';')
    trans = pd.read_csv(BERKA / 'trans.asc', sep=';', low_memory=False)
    loans['grant_date'] = _dt(loans['date'])
    trans['ts'] = _dt(trans['date'])
    # Normalise to the shared transaction schema of the feature contract.
    trans['direction'] = np.where(trans['type'].str.upper().str.startswith('PRIJEM'), 'credit', 'debit')
    trans['status'] = 'success'
    trans['kind'] = 'other'
    trans['amount'] = trans['amount'].astype(float)
    return loans, trans


def build_e1_table(window_months: int = 12) -> pd.DataFrame:
    loans, trans = load_berka()
    first_txn = trans.groupby('account_id')['ts'].min()
    rows = []
    for lo in loans.itertuples():
        tx = trans[trans['account_id'] == lo.account_id]
        feats = compute_contract_features(
            tx, window_end=lo.grant_date, window_months=window_months,
            first_txn_ts=first_txn.get(lo.account_id))
        feats['loan_id'] = lo.loan_id
        feats['account_id'] = lo.account_id
        feats['status'] = lo.status
        feats['bad'] = 1 if lo.status in ('B', 'D') else 0
        feats['finished'] = lo.status in ('A', 'B')
        rows.append(feats)
    df = pd.DataFrame(rows)
    return df[['loan_id', 'account_id', 'status', 'bad', 'finished'] + CONTRACT_FEATURES]


if __name__ == '__main__':
    df = build_e1_table()
    out = Path('/root/build/possys/data/e1_berka_abt.csv')
    df.to_csv(out, index=False)
    print(f'E1 ABT: {len(df)} loans, bad rate {df.bad.mean():.4f}')
    print(df.groupby("status").size().to_dict())
    print(df[CONTRACT_FEATURES].describe().round(3).to_string())
