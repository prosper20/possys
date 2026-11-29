"""Merchant POS file ingestion and validation (FR-01, FR-02).

Input schema (CSV): timestamp, amount, direction, type, status, terminal_id.
Returns (clean_frame, rejects) where rejects carries row-level messages.
"""
import hashlib
import pandas as pd

REQUIRED = ['timestamp', 'amount', 'direction', 'type', 'status', 'terminal_id']
DIRECTIONS = {'credit', 'debit'}
KINDS = {'sale', 'reversal', 'refund', 'transfer', 'withdrawal', 'deposit', 'bill', 'fee', 'other'}
STATUSES = {'success', 'failed', 'pending'}


def load_pos_csv(path) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(path, dtype=str)
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError(f'missing required columns: {missing}')
    rejects = []

    def reject(ix, reason):
        rejects.append({'row': int(ix) + 2, 'reason': reason})  # +2: header + 1-base

    ts = pd.to_datetime(raw['timestamp'], errors='coerce', format='mixed')
    amt = pd.to_numeric(raw['amount'], errors='coerce')
    ok = pd.Series(True, index=raw.index)
    for ix in raw.index[ts.isna()]:
        reject(ix, 'unparseable timestamp'); ok[ix] = False
    for ix in raw.index[amt.isna() | (amt <= 0)]:
        if ok[ix]: reject(ix, 'missing or non-positive amount'); ok[ix] = False
    d = raw['direction'].str.strip().str.lower()
    k = raw['type'].str.strip().str.lower()
    s = raw['status'].str.strip().str.lower()
    for ix in raw.index[~d.isin(DIRECTIONS)]:
        if ok[ix]: reject(ix, f'unknown direction {raw.direction[ix]!r}'); ok[ix] = False
    for ix in raw.index[~k.isin(KINDS)]:
        if ok[ix]: reject(ix, f'unknown type {raw.type[ix]!r}'); ok[ix] = False
    for ix in raw.index[~s.isin(STATUSES)]:
        if ok[ix]: reject(ix, f'unknown status {raw.status[ix]!r}'); ok[ix] = False

    df = pd.DataFrame({'ts': ts, 'amount': amt, 'direction': d, 'kind': k,
                       'status': s, 'terminal_id': raw['terminal_id'].str.strip()})[ok]
    # idempotency key: duplicate rows are the same physical transaction (FR-02)
    key = df.apply(lambda r: hashlib.sha256(
        f"{r.ts.isoformat()}|{r.amount}|{r.direction}|{r.kind}|{r.terminal_id}".encode()).hexdigest(), axis=1)
    dup = key.duplicated()
    for ix in df.index[dup]:
        reject(ix, 'duplicate transaction (idempotency key)')
    df = df[~dup].sort_values('ts').reset_index(drop=True)
    return df, pd.DataFrame(rejects, columns=['row', 'reason'])
