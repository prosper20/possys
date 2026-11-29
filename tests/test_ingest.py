"""FR-01/FR-02 acceptance: validation rejects malformed rows with row numbers;
duplicate submissions are idempotent."""
import io

import pandas as pd
import pytest

from ingest.posfile import load_pos_csv

GOOD = """timestamp,amount,direction,type,status,terminal_id
2026-01-05 10:00:00,1200,credit,sale,success,T1
2026-01-05 11:00:00,500,debit,fee,success,T1
2026-01-06 09:30:00,2500,credit,sale,success,T1
"""


def test_clean_file_passes():
    df, rej = load_pos_csv(io.StringIO(GOOD))
    assert len(df) == 3 and len(rej) == 0
    assert list(df.columns) == ['ts', 'amount', 'direction', 'kind', 'status', 'terminal_id']
    assert df['ts'].is_monotonic_increasing


def test_malformed_rows_rejected_with_row_numbers():
    bad = GOOD + (
        "not-a-date,100,credit,sale,success,T1\n"        # row 5: bad timestamp
        "2026-01-07 10:00:00,-50,credit,sale,success,T1\n"  # row 6: negative amount
        "2026-01-07 11:00:00,100,sideways,sale,success,T1\n"  # row 7: bad direction
        "2026-01-07 12:00:00,100,credit,lottery,success,T1\n"  # row 8: bad type
    )
    df, rej = load_pos_csv(io.StringIO(bad))
    assert len(df) == 3
    assert sorted(rej['row']) == [5, 6, 7, 8]
    reasons = ' | '.join(rej['reason'])
    assert 'timestamp' in reasons and 'amount' in reasons
    assert 'direction' in reasons and 'type' in reasons


def test_duplicate_rows_are_idempotent():
    dup = GOOD + "2026-01-05 10:00:00,1200,credit,sale,success,T1\n"  # repeat of row 2
    df, rej = load_pos_csv(io.StringIO(dup))
    assert len(df) == 3
    assert list(rej['reason']) == ['duplicate transaction (idempotency key)']


def test_missing_column_raises():
    with pytest.raises(ValueError, match='missing required columns'):
        load_pos_csv(io.StringIO('timestamp,amount\n2026-01-01,5\n'))
