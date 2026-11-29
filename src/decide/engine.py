"""Decision layer (FR-09, decision policy of Section 3.4.5 / Table 3.7) and the
end-to-end pipeline: consent check -> gates/features -> calibrated PD ->
affordability -> decision. Every decision is persisted with its inputs,
consent reference and model version (FR-08, FR-13).
"""
import hashlib
import json
import sys
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features.engine import run_engine
from affordability.engine import assess
from explain.reasons import grouped_reasons
from models import registry
from store.db import save_decision, audit
from identity.consent import check_consent

CFG = yaml.safe_load(open(Path(__file__).resolve().parents[2] / 'config' / 'config.yaml'))


@dataclass
class Decision:
    decision_id: str
    merchant_ref: str
    outcome: str  # approve | refer | decline | insufficient_data | out_of_scope | not_processed
    consent_ref: str
    limit_ngn: float
    pd_score: float | None
    model_version: str | None
    confidence: str
    reasons: list = field(default_factory=list)
    flags: list = field(default_factory=list)
    affordability: dict = field(default_factory=dict)
    features: dict = field(default_factory=dict)
    clipped: list = field(default_factory=list)
    detail: str = ''
    input_hash: str = ''


def _hash_frame(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()[:16]


def decide(df: pd.DataFrame, merchant_ref: str, consent_ref: str = '',
           model_version: str | None = None, persist: bool = True) -> Decision:
    d = Decision(decision_id=str(uuid.uuid4())[:8], merchant_ref=merchant_ref,
                 outcome='', consent_ref=consent_ref.strip(), limit_ngn=0.0,
                 pd_score=None, model_version=None, confidence='',
                 input_hash=_hash_frame(df))
    audit(d.decision_id, 'received', f'{len(df)} transactions, hash {d.input_hash}')

    # consent validation (NFR-02): the reference must exist in the consent
    # store, be in scope, unexpired and not withdrawn - otherwise no assessment
    ok, why = check_consent(d.consent_ref)
    if not ok:
        d.outcome = 'not_processed'
        d.detail = why
        d.reasons = [{'family': 'consent', 'text':
                      f'The application cannot be assessed: {why} (FR-01, NFR-02).'}]
        audit(d.decision_id, 'consent', f'REJECTED - {why}')
        return _finish(d, persist)
    audit(d.decision_id, 'consent', f'consent {d.consent_ref} verified: {why}')

    eng = run_engine(df)
    d.flags = eng.flags
    if eng.status == 'agent_pattern':
        d.outcome, d.detail = 'out_of_scope', eng.detail
        d.reasons = [{'family': 'eligibility', 'text':
                      'The terminal shows an agency-banking pattern; merchant sales '
                      'lending does not apply. ' + eng.detail}]
        return _finish(d, persist)
    if eng.status == 'insufficient':
        d.outcome, d.detail = 'insufficient_data', eng.detail
        d.reasons = [{'family': 'eligibility', 'text':
                      'Not enough transaction history to assess the business yet. '
                      + eng.detail}]
        return _finish(d, persist)

    d.confidence, d.features = eng.confidence, eng.features
    audit(d.decision_id, 'features', json.dumps({k: round(v, 4) for k, v in eng.features.items()}))

    handle = registry.load(model_version)
    d.model_version = handle.version
    _, d.clipped = handle.clip(eng.features)
    d.pd_score = handle.score(eng.features)
    audit(d.decision_id, 'scored',
          f'PD={d.pd_score:.4f} by {handle.version} (illustrative)'
          + (f'; {len(d.clipped)} features clamped to training support: '
             + ', '.join(d.clipped) if d.clipped else ''))

    aff = assess(df)
    d.affordability = asdict(aff)

    critical = [f for f in eng.flags if f.get('critical')]
    if critical:
        d.outcome = 'refer'
        d.detail = 'integrity flags require manual review'
        d.reasons = [{'family': 'integrity', 'text':
                      f"Review needed: {f['flag'].replace('_', ' ')} - {f['evidence']}"}
                     for f in critical]
    elif not aff.eligible:
        # Design refinement of Table 3.7 (documented in Section 4.4.9): a
        # supportable limit below the minimum viable loan is declined for
        # capacity rather than referred - no officer judgement on risk can
        # make a sub-minimum facility viable under the stated assumptions.
        d.outcome, d.detail = 'decline', aff.detail
        d.reasons = [{'family': 'affordability', 'text':
                      'Current sales cannot support the minimum viable loan. ' + aff.detail}]
    elif d.pd_score > handle.t_high:
        d.outcome = 'decline'
        d.reasons = grouped_reasons(handle, eng.features)
    elif d.pd_score >= handle.t_low:
        d.outcome, d.limit_ngn = 'refer', aff.limit_ngn
        d.detail = ('risk estimate falls in the refer band '
                    f'[{handle.t_low:.3f}, {handle.t_high:.3f}]')
        d.reasons = grouped_reasons(handle, eng.features)
    else:
        d.outcome, d.limit_ngn = 'approve', aff.limit_ngn
        d.reasons = grouped_reasons(handle, eng.features)
    # non-critical flags ride along as cautions
    for f in eng.flags:
        if not f.get('critical'):
            d.reasons.append({'family': 'integrity', 'text': 'Caution: ' + f['evidence']})
    if d.clipped:
        d.reasons.append({'family': 'model_scope', 'text':
                          f'{len(d.clipped)} input feature(s) exceeded the training range '
                          f"and were clamped ({', '.join(d.clipped)}); the risk estimate "
                          'is indicative only.'})
    return _finish(d, persist)


def _finish(d: Decision, persist: bool) -> Decision:
    audit(d.decision_id, 'decided', f'{d.outcome}'
          + (f', limit NGN {d.limit_ngn:,.0f}' if d.limit_ngn else ''))
    if persist:
        save_decision(d)
    return d
