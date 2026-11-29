"""Home Credit adapter (Experiment E2, Section 3.4.1): application-table
predictors plus behavioural aggregates engineered from the six relational
tables of prior credit conduct -> one ABT row per current application.
Memory-lean for a small container: selective columns, float32 aggregates.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HC = Path('/root/build/data/home-credit')
OUT = Path('/root/build/possys/data/e2_homecredit_abt.parquet')


def _agg_bureau():
    b = pd.read_csv(HC / 'bureau.csv', usecols=[
        'SK_ID_CURR', 'SK_ID_BUREAU', 'CREDIT_ACTIVE', 'DAYS_CREDIT',
        'AMT_CREDIT_MAX_OVERDUE', 'AMT_CREDIT_SUM', 'AMT_CREDIT_SUM_DEBT',
        'CNT_CREDIT_PROLONG'])
    g = b.groupby('SK_ID_CURR')
    out = pd.DataFrame({
        'bureau_count': g.size(),
        'bureau_active_share': g['CREDIT_ACTIVE'].apply(lambda s: (s == 'Active').mean()),
        'bureau_days_credit_mean': g['DAYS_CREDIT'].mean(),
        'bureau_overdue_max': g['AMT_CREDIT_MAX_OVERDUE'].max(),
        'bureau_debt_sum': g['AMT_CREDIT_SUM_DEBT'].sum(min_count=1),
        'bureau_credit_sum': g['AMT_CREDIT_SUM'].sum(min_count=1),
        'bureau_prolong_sum': g['CNT_CREDIT_PROLONG'].sum(),
    })
    out['bureau_debt_ratio'] = (out['bureau_debt_sum']
                                / out['bureau_credit_sum'].replace(0, np.nan))
    # bureau_balance: monthly statuses per bureau loan; 1..5 = days past due
    bb = pd.read_csv(HC / 'bureau_balance.csv')
    bb['dpd'] = bb['STATUS'].isin(list('12345')).astype('float32')
    per_loan = bb.groupby('SK_ID_BUREAU').agg(bb_months=('STATUS', 'size'),
                                              bb_dpd_share=('dpd', 'mean'))
    link = b[['SK_ID_CURR', 'SK_ID_BUREAU']].merge(per_loan, on='SK_ID_BUREAU')
    g2 = link.groupby('SK_ID_CURR')
    out['bb_months_sum'] = g2['bb_months'].sum()
    out['bb_dpd_share_mean'] = g2['bb_dpd_share'].mean()
    return out


def _agg_previous():
    p = pd.read_csv(HC / 'previous_application.csv', usecols=[
        'SK_ID_CURR', 'NAME_CONTRACT_STATUS', 'AMT_APPLICATION', 'AMT_CREDIT',
        'DAYS_DECISION'])
    p['granted_ratio'] = p['AMT_CREDIT'] / p['AMT_APPLICATION'].replace(0, np.nan)
    g = p.groupby('SK_ID_CURR')
    return pd.DataFrame({
        'prev_count': g.size(),
        'prev_approved_share': g['NAME_CONTRACT_STATUS'].apply(lambda s: (s == 'Approved').mean()),
        'prev_refused_share': g['NAME_CONTRACT_STATUS'].apply(lambda s: (s == 'Refused').mean()),
        'prev_granted_ratio_mean': g['granted_ratio'].mean(),
        'prev_days_decision_mean': g['DAYS_DECISION'].mean(),
    })


def _agg_installments():
    ins = pd.read_csv(HC / 'installments_payments.csv', usecols=[
        'SK_ID_CURR', 'DAYS_INSTALMENT', 'DAYS_ENTRY_PAYMENT',
        'AMT_INSTALMENT', 'AMT_PAYMENT'],
        dtype={'DAYS_INSTALMENT': 'float32', 'DAYS_ENTRY_PAYMENT': 'float32',
               'AMT_INSTALMENT': 'float32', 'AMT_PAYMENT': 'float32'})
    ins['late'] = (ins['DAYS_ENTRY_PAYMENT'] > ins['DAYS_INSTALMENT']).astype('float32')
    ins['pay_ratio'] = ins['AMT_PAYMENT'] / ins['AMT_INSTALMENT'].replace(0, np.nan)
    g = ins.groupby('SK_ID_CURR')
    return pd.DataFrame({
        'inst_count': g.size(),
        'inst_late_share': g['late'].mean(),
        'inst_pay_ratio_mean': g['pay_ratio'].mean(),
        'inst_pay_ratio_min': g['pay_ratio'].min(),
    })


def _agg_pos():
    pos = pd.read_csv(HC / 'POS_CASH_balance.csv',
                      usecols=['SK_ID_CURR', 'SK_DPD'], dtype={'SK_DPD': 'float32'})
    g = pos.groupby('SK_ID_CURR')['SK_DPD']
    return pd.DataFrame({'pos_months': g.size(), 'pos_dpd_mean': g.mean(),
                         'pos_dpd_max': g.max()})


def _agg_cc():
    cc = pd.read_csv(HC / 'credit_card_balance.csv', usecols=[
        'SK_ID_CURR', 'AMT_BALANCE', 'AMT_CREDIT_LIMIT_ACTUAL', 'SK_DPD'],
        dtype={'AMT_BALANCE': 'float32', 'AMT_CREDIT_LIMIT_ACTUAL': 'float32',
               'SK_DPD': 'float32'})
    cc['util'] = cc['AMT_BALANCE'] / cc['AMT_CREDIT_LIMIT_ACTUAL'].replace(0, np.nan)
    g = cc.groupby('SK_ID_CURR')
    return pd.DataFrame({'cc_months': g.size(), 'cc_util_mean': g['util'].mean(),
                         'cc_dpd_max': g['SK_DPD'].max()})


def build_abt() -> pd.DataFrame:
    app = pd.read_csv(HC / 'application_train.csv')
    assert app['SK_ID_CURR'].is_unique, 'duplicate current applications'
    # documented cleaning: sentinel employment days; XNA gender
    app.loc[app['DAYS_EMPLOYED'] == 365243, 'DAYS_EMPLOYED'] = np.nan
    app.loc[app['CODE_GENDER'] == 'XNA', 'CODE_GENDER'] = np.nan
    for agg in (_agg_bureau(), _agg_previous(), _agg_installments(),
                _agg_pos(), _agg_cc()):
        app = app.merge(agg.astype('float32'), how='left',
                        left_on='SK_ID_CURR', right_index=True)
        print('merged', list(agg.columns)[:2], '...', flush=True)
    for c in app.select_dtypes(include='object').columns:
        app[c] = app[c].astype('category')
    for c in app.select_dtypes(include='float64').columns:
        app[c] = app[c].astype('float32')
    return app


if __name__ == '__main__':
    abt = build_abt()
    abt.to_parquet(OUT)
    n_agg = sum(1 for c in abt.columns if c.split('_')[0] in
                ('bureau', 'bb', 'prev', 'inst', 'pos', 'cc'))
    print(f'E2 ABT: {abt.shape[0]} rows x {abt.shape[1]} cols '
          f'({n_agg} behavioural aggregates), default rate {abt.TARGET.mean():.4f}')
