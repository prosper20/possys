"""NFR-02 acceptance: no raw identifier storage; processing only against a
valid consent reference; expiry and withdrawal stop new processing."""
from pathlib import Path

import pytest

import identity.consent as ic
import store.db as sdb
from decide.engine import decide
from ingest.posfile import load_pos_csv

DEMO = Path(__file__).resolve().parents[1] / 'data' / 'demo'
BVN, NIN = '22212345678', '45698712301'


@pytest.fixture(autouse=True)
def tmp_store(tmp_path):
    old, old_salt = sdb.DB, ic.SALT_FILE
    sdb.DB, ic.SALT_FILE = tmp_path / 'test.db', tmp_path / '.salt'
    yield tmp_path
    sdb.DB, ic.SALT_FILE = old, old_salt


def test_raw_identifiers_never_stored(tmp_store):
    aid = ic.register_applicant(BVN, NIN, 'VER-001')
    ic.grant_consent(aid)
    raw = (tmp_store / 'test.db').read_bytes()
    assert BVN.encode() not in raw and NIN.encode() not in raw
    assert len(ic.identifier_hash('BVN', BVN)) == 64


def test_hash_is_salted_per_deployment(tmp_store):
    h1 = ic.identifier_hash('BVN', BVN)
    ic.SALT_FILE = tmp_store / '.other_salt'
    h2 = ic.identifier_hash('BVN', BVN)
    assert h1 != h2                     # a different deployment cannot match it
    assert ic.identifier_hash('BVN', BVN) == h2   # stable within a deployment


def test_registration_is_idempotent_and_validated():
    a1 = ic.register_applicant(BVN, NIN, 'VER-001')
    assert ic.register_applicant(BVN, NIN, 'VER-002') == a1
    with pytest.raises(ValueError):
        ic.register_applicant(BVN, '99999999999', 'VER-003')   # same BVN, other NIN
    with pytest.raises(ValueError):
        ic.register_applicant('12345', NIN, 'VER-004')          # malformed BVN
    with pytest.raises(ValueError):
        ic.register_applicant('22200000009', '33300000009', '  ')  # unverified


def test_consent_states():
    aid = ic.register_applicant(BVN, NIN, 'VER-001')
    good = ic.grant_consent(aid, days=30)
    assert ic.check_consent(good)[0]
    assert not ic.check_consent('CNS-NOPE')[0]
    expired = ic.grant_consent(aid, days=-1)
    ok, why = ic.check_consent(expired)
    assert not ok and 'expired' in why
    other = ic.grant_consent(aid, scope='marketing')
    ok, why = ic.check_consent(other)
    assert not ok and 'does not cover' in why
    ic.withdraw_consent(good)
    ok, why = ic.check_consent(good)
    assert not ok and 'withdrawn' in why
    with pytest.raises(ValueError):
        ic.withdraw_consent(good)                               # already withdrawn


def test_withdrawal_stops_new_processing_but_keeps_past_decisions():
    aid = ic.register_applicant(BVN, NIN, 'VER-001')
    cid = ic.grant_consent(aid)
    df, _ = load_pos_csv(DEMO / 'healthy_fashion_lagos.csv')
    first = decide(df, 'healthy', consent_ref=cid)
    assert first.outcome == 'approve'
    ic.withdraw_consent(cid)
    second = decide(df, 'healthy', consent_ref=cid)
    assert second.outcome == 'not_processed' and second.pd_score is None
    assert 'withdrawn' in second.detail
    log = sdb.decisions_frame()
    assert first.decision_id in set(log['decision_id'])        # retained
    assert any('consent_withdrawn' == s for s in sdb.audit_trail(cid)['stage'])
