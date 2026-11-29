"""Streamlit front end (Section 3.3.6 UI design): upload or pick a merchant
POS history, watch it pass through validation, gates, features, the calibrated
risk model (illustrative on POS data), affordability and the decision policy;
inspect model performance; browse the decision log and per-decision audit trail.

Visual conventions (decision boxes, risk gauge, driver bars, performance tab)
adapted from two MIT-licensed open-source credit dashboards reviewed during
implementation - Shawdfi's credit-scoring-xai and Thumma's
credit-risk-predictor (see Chapter 4) - re-implemented here around this
system's own decision policy (cost-based threshold with a refer band).

Run:  streamlit run src/ui/app.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from ingest.posfile import load_pos_csv
from decide.engine import decide
from models import registry
from explain.reasons import shap_for, GROUPS
from store.db import decisions_frame, audit_trail
from identity.consent import (register_applicant, grant_consent, withdraw_consent,
                              consents_frame, ensure_demo_consents, check_consent)

ROOT = SRC.parent
DEMO = ROOT / 'data' / 'demo'

st.set_page_config(page_title='MSME POS Credit Scoring', page_icon='🏪', layout='wide')

st.markdown("""
<style>
[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,0.25);
    border-radius: 10px;
    padding: 0.9rem 1.1rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.07);
}
.box-approve { background:#D1FAE5; border:none; border-radius:12px; padding:1.1rem 1.4rem; color:#065F46 !important; }
.box-refer   { background:#FEF3C7; border:none; border-radius:12px; padding:1.1rem 1.4rem; color:#78350F !important; }
.box-decline { background:#FEE2E2; border:none; border-radius:12px; padding:1.1rem 1.4rem; color:#991B1B !important; }
.box-neutral { background:#E5E7EB; border:none; border-radius:12px; padding:1.1rem 1.4rem; color:#1F2937 !important; }
.box-approve *, .box-refer *, .box-decline *, .box-neutral * { color: inherit !important; }
.limit-big { font-size: 2.1rem; font-weight: 800; margin: 0.2rem 0 0 0; }
</style>
""", unsafe_allow_html=True)

OUTCOME_BOX = {
    'approve': ('✅ APPROVED', 'box-approve'),
    'refer': ('🟡 REFER TO LOAN OFFICER', 'box-refer'),
    'decline': ('🔴 DECLINED', 'box-decline'),
    'insufficient_data': ('⚪ INSUFFICIENT DATA', 'box-neutral'),
    'out_of_scope': ('⚪ OUT OF SCOPE — AGENT TERMINAL', 'box-neutral'),
    'not_processed': ('⚪ NOT PROCESSED — CONSENT MISSING', 'box-neutral'),
}
FAMILY_LABEL = {'sales_level': 'Sales level', 'trading_rhythm': 'Trading rhythm',
                'stability': 'Stability & trend', 'track_record': 'Track record',
                'flow_balance': 'Flow balance'}


def pd_gauge(p, t_low, t_high):
    """PD gauge with colour steps bound to the decision policy's refer band."""
    hi = max(0.5, t_high * 1.3)
    fig = go.Figure(go.Indicator(
        mode='gauge+number', value=p * 100,
        number={'suffix': '%', 'font': {'size': 30}},
        title={'text': 'Probability of default (illustrative)', 'font': {'size': 13}},
        gauge={
            'axis': {'range': [0, hi * 100]},
            'bar': {'color': '#1E3A5F'},
            'steps': [
                # saturated tones so the policy bands stay visible in dark mode
                {'range': [0, t_low * 100], 'color': '#34D399'},
                {'range': [t_low * 100, t_high * 100], 'color': '#FBBF24'},
                {'range': [t_high * 100, hi * 100], 'color': '#F87171'},
            ],
            'threshold': {'line': {'color': '#DC2626', 'width': 3},
                          'thickness': 0.8, 'value': p * 100},
        }))
    fig.update_layout(height=230, margin=dict(t=40, b=8, l=24, r=24),
                      paper_bgcolor='rgba(0,0,0,0)')
    return fig


def driver_bars(handle, feats):
    sv = shap_for(handle, feats)
    fam = {FAMILY_LABEL[f]: float(sv[m].sum()) for f, m in GROUPS.items()}
    names, vals = list(fam.keys()), list(fam.values())
    colors = ['#DC2626' if v > 0 else '#059669' for v in vals]
    fig = go.Figure(go.Bar(
        x=vals, y=names, orientation='h', marker_color=colors,
        text=[f'{v:+.3f}' for v in vals], textposition='auto',
        insidetextanchor='middle', cliponaxis=False))
    lim = max(abs(v) for v in vals) * 1.15 or 1.0
    fig.update_layout(xaxis_title='Contribution to default risk (grouped SHAP, model margin)',
                      xaxis={'range': [-lim, lim]},
                      yaxis={'categoryorder': 'total ascending'}, height=300,
                      margin=dict(l=10, r=40, t=20, b=40), showlegend=False,
                      paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    fig.add_vline(x=0, line_width=1, line_color='#888')
    return fig


# ---------------- sidebar: model card ----------------
handle = registry.load()
ev = handle.evaluation
with st.sidebar:
    st.title('🏪 POS Credit Scoring')
    st.caption('AI credit scoring for Nigerian MSMEs from POS transaction data')
    st.subheader('Model card')
    st.markdown(f"""
**Version** `{handle.version}` · {ev['algorithm']}

**Trained on** {ev['dataset']}

**Nested-CV performance (validated)**
- AUC **{ev['nested_cv']['auc']['mean']:.3f}** ± {ev['nested_cv']['auc']['sd']:.3f}
- PR-AUC {ev['nested_cv']['pr_auc']['mean']:.3f} · Brier {ev['nested_cv']['brier']['mean']:.3f}

**Decision policy** t\\* = {handle.t_star:.3f}, refer band
[{handle.t_low:.3f}, {handle.t_high:.3f}] at a 5:1 FN:FP cost ratio
""")

ensure_demo_consents()   # synthetic applicants for the demo and usability files

tab_score, tab_perf, tab_log, tab_consent = st.tabs(
    ['Score a merchant', 'Model performance', 'Decision log & audit', 'Applicants & consent'])

# ---------------- tab 1: score ----------------
with tab_score:
    left, right = st.columns([1, 2])
    with left:
        st.subheader('1 · Transaction history')
        up = st.file_uploader('Upload POS CSV', type='csv',
                              help='columns: timestamp, amount, direction, type, status, terminal_id')
        demo_files = sorted(p.name for p in DEMO.glob('*.csv')) if DEMO.exists() else []
        pick = st.selectbox('…or pick a demo merchant', ['—'] + demo_files)
        source = up if up is not None else (DEMO / pick if pick != '—' else None)
        name = (up.name if up is not None else pick) if source is not None else None
        consent = st.text_input(
            'Consent reference (FR-01, NFR-02)',
            value=(f'CNS-DEMO-{demo_files.index(pick) + 1:04d}' if pick != '—' and up is None else ''),
            placeholder='e.g. CNS-2026-1A2B3C',
            help='Issued in the "Applicants & consent" tab. Assessments are processed only '
                 'against a consent on record that is in scope, unexpired and not withdrawn.')
        if consent.strip():
            c_ok, c_why = check_consent(consent)
            (st.caption if c_ok else st.error)(('✓ ' if c_ok else '') + c_why)

    if source is None:
        with right:
            st.subheader('2 · Assessment')
            c1, c2, c3 = st.columns(3)
            c1.info(f"**AUC {ev['nested_cv']['auc']['mean']:.3f}**\n\nnested CV on 682 Berka loans")
            c2.info('**SHAP reason codes**\n\nevery decision explained')
            c3.info('**Gate → score → afford**\n\napprove / refer / decline')
            st.info('Upload a CSV or pick a demo merchant to begin.')
        st.stop()

    df, rejects = load_pos_csv(source)
    with left:
        st.metric('Valid transactions', f'{len(df):,}',
                  f'-{len(rejects)} rejected' if len(rejects) else 'all rows valid',
                  delta_color='inverse' if len(rejects) else 'off')
        if len(rejects):
            with st.expander(f'⚠️ {len(rejects)} rejected rows (FR-01/FR-02)'):
                st.dataframe(rejects, hide_index=True, use_container_width=True)
        st.caption(f"{df['ts'].min():%d %b %Y} → {df['ts'].max():%d %b %Y}")
        monthly = (df[(df['status'] == 'success') & (df['kind'] == 'sale')]
                   .set_index('ts').resample('MS')['amount'].sum() / 1e6)
        st.bar_chart(monthly.rename('₦m sales/month'), height=180)

    with right:
        st.subheader('2 · Assessment')
        if st.button('Run credit assessment', type='primary'):
            with st.spinner('Scoring…'):
                d = decide(df, merchant_ref=name, consent_ref=consent)
            label, box = OUTCOME_BOX[d.outcome]

            bl, br = st.columns([1.2, 1])
            with bl:
                limit_html = (f'<p class="limit-big">₦{d.limit_ngn:,.0f}</p>'
                              '<p>recommended facility · 6 months · 2.5%/month'
                              + (' · subject to loan-officer review</p>' if d.outcome == 'refer'
                                 else '</p>')) if d.limit_ngn else ''
                st.markdown(f'<div class="{box}"><h3>{label}</h3>{limit_html}'
                            + (f'<p>{d.detail}</p>' if d.detail else '')
                            + '</div>', unsafe_allow_html=True)
            with br:
                if d.pd_score is not None:
                    st.plotly_chart(pd_gauge(d.pd_score, handle.t_low, handle.t_high),
                                    use_container_width=True)
                    st.caption('Green: approve · amber: refer band (cross-repeat '
                               'decisions unstable) · red: decline')
            c1, c2, c3 = st.columns(3)
            c1.metric('Risk score (PD)',
                      f'{d.pd_score:.1%}' if d.pd_score is not None else '—',
                      'illustrative', delta_color='off')
            c2.metric('History confidence', d.confidence or '—')
            c3.metric('Model version', d.model_version or '—')
            if d.pd_score is not None:
                band = ('below the refer band (approve region)'
                        if d.pd_score < handle.t_low else
                        'within the refer band' if d.pd_score <= handle.t_high
                        else 'above the refer band (decline region)')
                st.caption(f'PD = {d.pd_score:.4f} (FR-09, 4 d.p.) · score band: {band} '
                           f'· consent {d.consent_ref} · decision id {d.decision_id}')

            st.markdown('**Why (reason codes, FR-11):**')
            against = [r for r in d.reasons if r.get('direction') == 'up']
            favour = [r for r in d.reasons if r.get('direction') == 'down']
            other = [r for r in d.reasons if r.get('direction') not in ('up', 'down')]
            if against or favour:
                ca, cf = st.columns(2)
                with ca:
                    st.markdown('*Working against the application*')
                    for r in against or [{'text': 'None identified by the model.'}]:
                        st.markdown(f"- {r['text']}")
                with cf:
                    st.markdown('*Working in favour*')
                    for r in favour or [{'text': 'None identified by the model.'}]:
                        st.markdown(f"- {r['text']}")
            for r in other:
                st.markdown(f"- {r['text']}")

            if d.features:
                st.markdown('**Risk drivers (grouped SHAP):**')
                st.plotly_chart(driver_bars(handle, d.features), use_container_width=True)
                st.caption('Red pushes the risk estimate up · green pulls it down')
                with st.expander('Contract features (Table 3.4)'):
                    st.dataframe(pd.Series(d.features).round(3).rename('value'),
                                 use_container_width=True)
            if d.affordability:
                a = d.affordability
                with st.expander('Affordability working (FR-10, Section 3.4.4)'):
                    st.markdown(f"""
| step | value |
|---|---|
| S̃ median completed-month net sales | ₦{a['s_tilde']:,.0f} ({a['months_used']} months) |
| Ŷ = α·S̃ (α = 0.15) | ₦{a['y_hat']:,.0f} |
| A = β·Ŷ (β = 0.50) | ₦{a['a_capacity']:,.0f} |
| L = A·(1−(1+r)⁻ⁿ)/r, r = 2.5%, n = 6 | **₦{a['limit_ngn']:,.0f}** (floored ₦50k, capped at S̃, rounded ↓ ₦1k) |
""")

# ---------------- tab 2: model performance (real E1 numbers) ----------------
with tab_perf:
    st.subheader('Experiment E1 — repeated nested cross-validation (Section 3.4.1)')
    rows = [('LightGBM (selected)', ev['nested_cv'])]
    rows += [(lbl, ev['baselines'][lbl]) for lbl in ev.get('baselines', {})]
    perf = pd.DataFrame([{'Model': lbl,
                          'AUC': f"{m['auc']['mean']:.3f} ± {m['auc']['sd']:.3f}",
                          'PR-AUC': f"{m['pr_auc']['mean']:.3f} ± {m['pr_auc']['sd']:.3f}",
                          'Brier': f"{m['brier']['mean']:.4f}",
                          'Log loss': f"{m['logloss']['mean']:.4f}"}
                         for lbl, m in rows])
    st.dataframe(perf, hide_index=True, use_container_width=True)
    st.caption('5×5 repeated stratified CV on 682 Berka loans (11.1% bad); '
               'LightGBM is monotone-constrained and sigmoid-calibrated; the '
               'acceptance criterion of Table 3.2 is AUC ≥ 0.75.')

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('**Class-imbalance comparison (2-repeat screen)**')
        comp = ev.get('imbalance_comparison_2repeat', {})
        if comp:
            st.dataframe(pd.DataFrame([
                {'Treatment': t, 'AUC': f"{m['auc']['mean']:.3f}",
                 'PR-AUC': f"{m['pr_auc']['mean']:.3f}"} for t, m in comp.items()]),
                hide_index=True, use_container_width=True)
            st.caption(f"Selected: **{ev['imbalance_treatment']}** (best PR-AUC)")
    with c2:
        st.markdown('**Censoring sensitivity**')
        fin = ev.get('finished_only_sensitivity', {})
        if fin:
            st.metric('Finished loans only (n=234), AUC',
                      f"{fin['auc']['mean']:.3f} ± {fin['auc']['sd']:.3f}")
            st.caption('Restricting to loans whose outcome is final (A vs B) '
                       'leaves discrimination consistent with the full design.')
    st.markdown('**Decision thresholds**')
    st.markdown(f"Cost-minimising threshold **t\\* = {handle.t_star:.3f}** under a 5:1 "
                f"FN:FP cost ratio on pooled out-of-fold predictions; applications with "
                f"PD inside **[{handle.t_low:.3f}, {handle.t_high:.3f}]** are referred to a "
                f"loan officer because repeat-level decisions there disagree in more than "
                f"5% of instances — the model's evidence is too unstable for an automatic "
                f"answer at this sample size.")
    st.markdown('**Fairness note.** The feature contract contains no demographic '
                'attributes by design (data minimisation): decisions depend only on '
                'trading behaviour. A group-fairness audit requires labelled Nigerian '
                'repayment outcomes and is future work (Chapter 6).')

# ---------------- tab 3: log ----------------
with tab_log:
    st.subheader('Decision log (FR-13)')
    log = decisions_frame()
    if not len(log):
        st.info('No decisions recorded yet.')
    else:
        show = log[['decision_id', 'created_utc', 'merchant_ref', 'consent_ref',
                    'outcome', 'limit_ngn', 'pd_score', 'model_version', 'confidence']]
        st.dataframe(show, hide_index=True, use_container_width=True)
        pick_id = st.selectbox('Audit trail for decision', log['decision_id'])
        st.dataframe(audit_trail(pick_id), hide_index=True, use_container_width=True)
        row = log[log['decision_id'] == pick_id].iloc[0]
        st.markdown('**Stored reasons:** ' + ' · '.join(
            r['text'] for r in json.loads(row['reasons_json'])))


# ---------------- tab 4: applicants & consent (NFR-02) ----------------
with tab_consent:
    st.subheader('Register an applicant and record consent (NFR-02)')
    st.caption('Identity is verified by the lender against BVN/NIN records before this step. '
               'The system stores only salted one-way hashes of the identifiers - never the '
               'numbers themselves - and issues a consent reference that every assessment must cite.')
    with st.form('register', clear_on_submit=True):
        c1, c2 = st.columns(2)
        bvn = c1.text_input('BVN (11 digits)', type='password')
        nin = c2.text_input('NIN (11 digits)', type='password')
        c3, c4 = st.columns(2)
        ver = c3.text_input('Verification reference', placeholder='e.g. VER-2026-0042')
        days = c4.number_input('Consent valid for (days)', min_value=1, max_value=365, value=90)
        if st.form_submit_button('Register applicant and record consent', type='primary'):
            try:
                aid = register_applicant(bvn, nin, ver)
                cid = grant_consent(aid, days=int(days))
                st.success(f'Consent recorded: **{cid}** for applicant {aid}. '
                           'Use this reference on the "Score a merchant" tab.')
            except ValueError as e:
                st.error(str(e))
    st.subheader('Consent records')
    cf = consents_frame()
    st.dataframe(cf, hide_index=True, use_container_width=True)
    active = cf[cf['withdrawn_utc'].isna()]['consent_id'].tolist()
    if active:
        wc1, wc2 = st.columns([3, 1])
        to_withdraw = wc1.selectbox('Withdraw a consent', active)
        if wc2.button('Withdraw consent'):
            withdraw_consent(to_withdraw)
            st.warning(f'{to_withdraw} withdrawn: no new assessments can use it; '
                       'past decisions and audit records are retained.')
            st.rerun()
