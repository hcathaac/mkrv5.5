import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from datetime import date
import numpy as np,pandas as pd,pytest
from scrooge import compare,discovery
from ita_comparative import prepare,compare as ita_compare,DESIGNS

def row(**kw):
    return dict(journal='Synthetic test journal',issn='1234-567X',route='standard',quartile='Q2',rank_system='SCImago SJR',rank_year=2025,rank_category='Economics',rank_url='https://example.org/ranking',publisher_url='https://example.org/journal',fees_url='https://example.org/fees',deadline_url='https://example.org/cfp',identity_reviewed=True,peer_review_checked=True,all_fees_confirmed=True,apc_eur=0,other_eur=0,tax_eur=0,deadline_type='rolling',deadline='',scope_fit=4,reviewed_date='2026-12-03')|kw

def test_scrooge_filters():
    rows=pd.DataFrame([row(),row(journal='Missing fee',apc_eur=''),row(journal='Too costly',apc_eur=2100),row(journal='Expired',deadline_type='fixed',deadline='2026-12-01'),row(journal='Unknown rank',quartile=''),row(journal='Unverified',identity_reviewed=False),row(journal='Within dates',deadline_type='fixed',deadline='2027-01-03',apc_eur=1000)])
    r=compare(rows,2000,date(2026,12,3),date(2027,2,1),today=date(2026,12,3)).set_index('journal')
    assert r.loc['Synthetic test journal','pareto'] and pd.isna(r.loc['Synthetic test journal','benefit_per_1000_eur']); assert r.status.str.startswith('Eligible').sum()==2
    assert 'Over budget' in r.loc['Too costly','reason'] and 'Deadline outside' in r.loc['Expired','reason']

def test_search_mock():
    class Resp:
        status_code=200
        def __init__(self,j):self.j=j
        def raise_for_status(self):pass
        def json(self):return self.j
    class S:
        def get(self,url,**kwargs):
            if 'doaj.org' in url:return Resp({'results':[]})
            if 'crossref' in url:return Resp({'message':{'items':[{'container-title':['Test'], 'ISSN':['1234-567X'],'publisher':'Test publisher'}]}})
            assert kwargs['headers']['X-Subscription-Token']=='dummy';return Resp({'web':{'results':[{'title':'Test','description':'claimed Q1','url':'https://example.org'}]}})
    leads,c,e,n=discovery('economics','dummy',1,S()); assert n==3 and len(leads)==3 and c.iloc[0].quartile=='' and not c.iloc[0].identity_reviewed and not e

def projects():
    f=pd.DataFrame({'id':list('abcdef'),'call':['A']*6,'beneficiary':['B','B','C','C','D','D'],'cost':[10,12,7,9,13,8],'eligible':[1,1,1,1,1,0],'need':[1,0,1,0,1,1],'score1':[9,3,7,6,8,10],'score2':[2,10,7,6,3,10]})
    return prepare(f,'id','call','beneficiary','cost',['score1','score2'],'eligible','need')

def test_all_ita_and_determinism():
    p=projects(); kw=dict(weights=[.5,.5],budgets={'A':25},caps={'B':15},rounds=3,draws=10,stress_draws=10,seed=5,minimum_stress_feasibility=0)
    a=ita_compare(p,**kw);b=ita_compare(p,**kw); assert len(a['summary'])==len(DESIGNS)==15;assert a['summary'].status.eq('computed').all();pd.testing.assert_frame_equal(a['portfolios'],b['portfolios']); assert not a['portfolios'].query("project_id=='f'").selected.any();assert len(a['pairwise'])==105;assert a['summary'].query('pareto').original_feasible.all(); assert a['rounds'].query("method=='M14'").score_probability.notna().any();assert a['stress'].query('feasible').regret_if_feasible.ge(0).all()

def test_missing_budgets():
    with pytest.raises(ValueError): ita_compare(projects(),[1,1],{})
