"""Identity and consent store (NFR-02; Section 3.3.4; Table 3.5 APPLICANT and
CONSENT_RECORD).

Identity verification itself (that an applicant is who she claims, against the
BVN/NIN infrastructure) is an institutional act performed by the lender; this
module performs identifier MATCHING only. It stores keyed one-way hashes
(HMAC-SHA256 under a per-deployment secret salt) of the verified BVN and NIN:
enough to recognise the same person across submissions, useless for recovering
the identifiers if the database is copied. A plain unsalted SHA-256 would not
suffice: an 11-digit BVN has only 10^11 possible values, so an attacker could
hash every one of them in hours; without the secret salt that table cannot be
built. Raw identifiers are never written anywhere.

Consent is recorded with scope, grant time and expiry. Every scoring request
must cite a consent reference that exists, is in scope, has not expired and
has not been withdrawn; withdrawal stops all new processing while completed
decisions and audit rows are retained (Section 3.3.4).
"""
import hashlib
import hmac
import os
import re
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import store.db as sdb

SALT_FILE = Path(__file__).resolve().parents[2] / 'data' / '.identity_salt'
SCOPE = 'credit_assessment'

SCHEMA = """
CREATE TABLE IF NOT EXISTS applicants (
  applicant_id     TEXT PRIMARY KEY,
  bvn_hash         TEXT NOT NULL,
  nin_hash         TEXT NOT NULL,
  verification_ref TEXT NOT NULL,
  created_utc      TEXT NOT NULL,
  UNIQUE (bvn_hash, nin_hash)
);
CREATE TABLE IF NOT EXISTS consent_records (
  consent_id    TEXT PRIMARY KEY,
  applicant_id  TEXT NOT NULL REFERENCES applicants(applicant_id),
  scope         TEXT NOT NULL,
  granted_utc   TEXT NOT NULL,
  expires_utc   TEXT NOT NULL,
  withdrawn_utc TEXT
);
"""


def _now():
    return datetime.now(timezone.utc)


def _iso(t):
    return t.isoformat(timespec='seconds')


def _conn():
    c = sdb._conn()
    c.executescript(SCHEMA)
    return c


def _salt() -> bytes:
    """Per-deployment secret, created on first use and kept outside the
    database (in production it would live in a key vault)."""
    if not SALT_FILE.exists():
        SALT_FILE.parent.mkdir(parents=True, exist_ok=True)
        SALT_FILE.write_bytes(secrets.token_bytes(32))
        try:
            os.chmod(SALT_FILE, 0o600)
        except OSError:
            pass
    return SALT_FILE.read_bytes()


def _validate(kind: str, value: str) -> str:
    v = re.sub(r'\s', '', str(value))
    if not re.fullmatch(r'\d{11}', v):
        raise ValueError(f'{kind} must be exactly 11 digits')
    return v


def identifier_hash(kind: str, value: str) -> str:
    v = _validate(kind, value)
    return hmac.new(_salt(), f'{kind}:{v}'.encode(), hashlib.sha256).hexdigest()


def register_applicant(bvn: str, nin: str, verification_ref: str) -> str:
    """Return the applicant id for a verified BVN/NIN pair, creating it if new
    (idempotent: the same person always maps to the same applicant)."""
    if not str(verification_ref).strip():
        raise ValueError('a verification reference is required (identity must be '
                         'verified by the lender before registration)')
    bh, nh = identifier_hash('BVN', bvn), identifier_hash('NIN', nin)
    with _conn() as c:
        row = c.execute('SELECT applicant_id FROM applicants WHERE bvn_hash=? AND nin_hash=?',
                        (bh, nh)).fetchone()
        if row:
            return row[0]
        if c.execute('SELECT 1 FROM applicants WHERE bvn_hash=?', (bh,)).fetchone():
            raise ValueError('this BVN is already registered with a different NIN')
        aid = 'APP-' + uuid.uuid4().hex[:10].upper()
        c.execute('INSERT INTO applicants VALUES (?,?,?,?,?)',
                  (aid, bh, nh, str(verification_ref).strip(), _iso(_now())))
    sdb.audit(aid, 'applicant_registered', f'verification {verification_ref}')
    return aid


def grant_consent(applicant_id: str, days: int = 90, scope: str = SCOPE,
                  consent_id: str | None = None) -> str:
    cid = consent_id or ('CNS-' + _now().strftime('%Y') + '-' + uuid.uuid4().hex[:6].upper())
    now = _now()
    with _conn() as c:
        if not c.execute('SELECT 1 FROM applicants WHERE applicant_id=?', (applicant_id,)).fetchone():
            raise ValueError(f'unknown applicant {applicant_id}')
        c.execute('INSERT INTO consent_records VALUES (?,?,?,?,?,NULL)',
                  (cid, applicant_id, scope, _iso(now), _iso(now + timedelta(days=days))))
    sdb.audit(cid, 'consent_granted', f'{applicant_id}; scope {scope}; {days} days')
    return cid


def withdraw_consent(consent_id: str) -> None:
    with _conn() as c:
        n = c.execute('UPDATE consent_records SET withdrawn_utc=? '
                      'WHERE consent_id=? AND withdrawn_utc IS NULL',
                      (_iso(_now()), consent_id)).rowcount
    if not n:
        raise ValueError(f'{consent_id} is unknown or already withdrawn')
    sdb.audit(consent_id, 'consent_withdrawn', 'new processing stopped; past decisions retained')


def check_consent(consent_id: str, scope: str = SCOPE) -> tuple[bool, str]:
    """(valid, reason). Valid only if the record exists, is in scope, has not
    expired and has not been withdrawn."""
    cid = str(consent_id or '').strip()
    if not cid:
        return False, 'no consent reference supplied'
    with _conn() as c:
        row = c.execute('SELECT applicant_id, scope, expires_utc, withdrawn_utc '
                        'FROM consent_records WHERE consent_id=?', (cid,)).fetchone()
    if row is None:
        return False, f'consent reference {cid} is not on record'
    applicant_id, sc, exp, wd = row
    if wd:
        return False, f'consent {cid} was withdrawn on {wd[:10]}'
    if sc != scope:
        return False, f'consent {cid} does not cover {scope}'
    if datetime.fromisoformat(exp) < _now():
        return False, f'consent {cid} expired on {exp[:10]}'
    return True, f'valid consent for applicant {applicant_id} until {exp[:10]}'


def consents_frame():
    import pandas as pd
    with _conn() as c:
        return pd.read_sql_query(
            'SELECT r.consent_id, r.applicant_id, substr(a.bvn_hash,1,12) AS bvn_hash_prefix, '
            'a.verification_ref, r.scope, r.granted_utc, r.expires_utc, r.withdrawn_utc '
            'FROM consent_records r JOIN applicants a USING (applicant_id) '
            'ORDER BY r.granted_utc DESC', c)


# ---- demonstration seed: clearly synthetic identifiers (prefix 999) ----
DEMO_CONSENTS = {
    'CNS-2026-0101': ('99900000001', '99910000001'),
    'CNS-2026-0102': ('99900000002', '99910000002'),
    'CNS-2026-0103': ('99900000003', '99910000003'),
    'CNS-DEMO-0001': ('99900000011', '99910000011'),
    'CNS-DEMO-0002': ('99900000012', '99910000012'),
    'CNS-DEMO-0003': ('99900000013', '99910000013'),
    'CNS-DEMO-0004': ('99900000014', '99910000014'),
    'CNS-DEMO-0005': ('99900000015', '99910000015'),
    'CNS-DEMO-0006': ('99900000016', '99910000016'),
}


def ensure_demo_consents(days: int = 3650) -> None:
    """Seed synthetic applicants and consents for the demonstration and
    usability files, so the demo works while consent is enforced for real."""
    with _conn() as c:
        have = {r[0] for r in c.execute('SELECT consent_id FROM consent_records')}
    for cid, (bvn, nin) in DEMO_CONSENTS.items():
        if cid not in have:
            aid = register_applicant(bvn, nin, 'DEMO-SYNTHETIC')
            grant_consent(aid, days=days, consent_id=cid)
