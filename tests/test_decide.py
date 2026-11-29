"""End-to-end decision tests on the five demo personas (Section 3.5.2 cases),
plus persistence and audit-trail checks (FR-13)."""
from pathlib import Path

import pandas as pd
import pytest

import store.db as sdb
from decide.engine import decide
from ingest.posfile import load_pos_csv

DEMO = Path(__file__).resolve().parents[1] / 'data' / 'demo'


@pytest.fixture(autouse=True)
def tmp_db(tmp_path):
    import identity.consent as ic
    old, old_salt = sdb.DB, ic.SALT_FILE
    sdb.DB, ic.SALT_FILE = tmp_path / 'test.db', tmp_path / '.salt'
    aid = ic.register_applicant('22200000001', '33300000001', 'VER-TEST')
    ic.grant_consent(aid, consent_id='CNS-TEST-0001')
    ic.grant_consent(aid, consent_id='CNS-2026-7777')
    yield
    sdb.DB, ic.SALT_FILE = old, old_salt


def _run(name, consent='CNS-TEST-0001'):
    df, _ = load_pos_csv(DEMO / name)
    return decide(df, merchant_ref=name, consent_ref=consent)


def test_fr11_reasons_match_grouped_shap_on_ten_decisions():
    """FR-11 acceptance: for ten test decisions the rendered reasons correspond
    one-to-one to the top absolute grouped SHAP contributions, per direction."""
    from features.contract import CONTRACT_FEATURES
    from models import registry
    from explain.reasons import grouped_reasons, family_contributions, TEMPLATES
    abt = pd.read_csv(DEMO.parents[0] / 'e1_berka_abt.csv')
    h = registry.load()
    rows = abt.sample(10, random_state=42)
    for _, row in rows.iterrows():
        feats = {f: float(row[f]) for f in CONTRACT_FEATURES}
        fam = family_contributions(h, feats)
        exp_up = [f for f, c in sorted(fam.items(), key=lambda kv: -abs(kv[1])) if c > 0][:3]
        exp_dn = [f for f, c in sorted(fam.items(), key=lambda kv: -abs(kv[1])) if c < 0][:3]
        got = grouped_reasons(h, feats)
        assert [r['family'] for r in got if r['direction'] == 'up'] == exp_up
        assert [r['family'] for r in got if r['direction'] == 'down'] == exp_dn
        for r in got:
            if r['direction'] in ('up', 'down'):
                assert r['text'] == TEMPLATES[(r['family'], r['direction'])]


def test_only_m1_models_can_score_pos_inputs():
    """Section 3.3.3: M2 (Home Credit) is benchmark-only and never scores POS
    inputs, even when it is the most recently registered model."""
    from models import registry
    assert registry.load().version.startswith('M1_')
    with pytest.raises(ValueError):
        registry.load('M2_v1')


def test_missing_consent_is_not_processed():
    """NFR-02 / FR-01: no consent reference, no assessment."""
    d = _run('healthy_fashion_lagos.csv', consent='  ')
    assert d.outcome == 'not_processed' and d.pd_score is None
    trail = sdb.audit_trail(d.decision_id)
    assert 'REJECTED - no consent reference supplied' in ' '.join(trail['detail'])


def test_consent_reference_recorded_in_audit(tmp_path):
    d = _run('healthy_fashion_lagos.csv', consent='CNS-2026-7777')
    assert d.consent_ref == 'CNS-2026-7777'
    log = sdb.decisions_frame()
    assert log.loc[log['decision_id'] == d.decision_id, 'consent_ref'].iloc[0] == 'CNS-2026-7777'
    trail = sdb.audit_trail(d.decision_id)
    assert any('CNS-2026-7777' in str(x) for x in trail['detail'])


def test_decision_rederivable_from_stored_artefacts():
    """FR-08: the stored model version re-produces the stored score from the
    stored feature vector."""
    import json
    from models import registry
    d = _run('declining_electronics_kano.csv')
    log = sdb.decisions_frame()
    row = log[log['decision_id'] == d.decision_id].iloc[0]
    stored = json.loads(row['features_json'])['values']
    handle = registry.load(row['model_version'])
    assert handle.score(stored) == pytest.approx(row['pd_score'], abs=1e-12)


def test_agent_terminal_is_out_of_scope():
    d = _run('agent_terminal_abuja.csv')
    assert d.outcome == 'out_of_scope' and d.pd_score is None


def test_thin_file_is_insufficient():
    d = _run('thin_file_new_stall.csv')
    assert d.outcome == 'insufficient_data'
    assert 'history' in d.reasons[0]['text']


def test_gamed_spike_goes_to_manual_review():
    d = _run('gamed_spike_lagos.csv')
    assert d.outcome == 'refer'
    texts = ' '.join(r['text'] for r in d.reasons)
    assert 'volume spike' in texts and 'self transfer' in texts
    assert d.limit_ngn == 0.0                 # no limit while under review


def test_healthy_merchant_gets_scored_with_limit():
    d = _run('healthy_fashion_lagos.csv')
    assert d.outcome in ('approve', 'refer')
    assert 0.0 <= d.pd_score <= 1.0
    assert d.limit_ngn >= 50_000
    assert d.confidence == 'full'
    assert len(d.reasons) >= 3                # explainability is mandatory (FR-11)


def test_declining_merchant_not_safer_than_healthy():
    h = _run('healthy_fashion_lagos.csv')
    dec = _run('declining_electronics_kano.csv')
    assert dec.pd_score >= h.pd_score


def test_decisions_and_audit_are_persisted():
    d = _run('healthy_fashion_lagos.csv')
    log = sdb.decisions_frame()
    assert d.decision_id in set(log['decision_id'])
    trail = sdb.audit_trail(d.decision_id)
    stages = list(trail['stage'])
    assert stages[0] == 'received' and stages[-1] == 'decided'
    assert 'scored' in stages and 'features' in stages


def test_identical_input_produces_identical_hash_and_score():
    a = _run('healthy_fashion_lagos.csv')
    b = _run('healthy_fashion_lagos.csv')
    assert a.input_hash == b.input_hash
    assert a.pd_score == pytest.approx(b.pd_score)
