"""SQLite persistence (Table 3.5 data dictionary): decisions and audit_events.
The audit table is append-only; every pipeline stage writes an event, so a
decision can be reconstructed end to end (FR-13).
"""
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB = Path(__file__).resolve().parents[2] / 'data' / 'possys.db'

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
  decision_id   TEXT PRIMARY KEY,
  created_utc   TEXT NOT NULL,
  merchant_ref  TEXT NOT NULL,
  consent_ref   TEXT NOT NULL DEFAULT '',
  input_hash    TEXT NOT NULL,
  outcome       TEXT NOT NULL,
  limit_ngn     REAL NOT NULL,
  pd_score      REAL,
  model_version TEXT,
  confidence    TEXT,
  reasons_json  TEXT NOT NULL,
  flags_json    TEXT NOT NULL,
  features_json TEXT NOT NULL,
  affordability_json TEXT NOT NULL,
  detail        TEXT
);
CREATE TABLE IF NOT EXISTS audit_events (
  event_id    INTEGER PRIMARY KEY AUTOINCREMENT,
  decision_id TEXT NOT NULL,
  at_utc      TEXT NOT NULL,
  stage       TEXT NOT NULL,
  detail      TEXT
);
"""


def _conn():
    DB.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB)
    c.executescript(SCHEMA)
    return c


def audit(decision_id: str, stage: str, detail: str = ''):
    with _conn() as c:
        c.execute('INSERT INTO audit_events (decision_id, at_utc, stage, detail) VALUES (?,?,?,?)',
                  (decision_id, datetime.now(timezone.utc).isoformat(timespec='seconds'), stage, detail))


def save_decision(d):
    with _conn() as c:
        c.execute('''INSERT OR REPLACE INTO decisions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''', (
            d.decision_id, datetime.now(timezone.utc).isoformat(timespec='seconds'),
            d.merchant_ref, getattr(d, 'consent_ref', ''), d.input_hash,
            d.outcome, d.limit_ngn, d.pd_score,
            d.model_version, d.confidence, json.dumps(d.reasons), json.dumps(d.flags),
            json.dumps({'values': d.features,
                        'clipped_outside_support': getattr(d, 'clipped', [])}),
            json.dumps(d.affordability, default=float), d.detail))


def decisions_frame():
    import pandas as pd
    with _conn() as c:
        return pd.read_sql_query('SELECT * FROM decisions ORDER BY created_utc DESC', c)


def audit_trail(decision_id: str):
    import pandas as pd
    with _conn() as c:
        return pd.read_sql_query(
            'SELECT at_utc, stage, detail FROM audit_events WHERE decision_id=? ORDER BY event_id',
            c, params=(decision_id,))
