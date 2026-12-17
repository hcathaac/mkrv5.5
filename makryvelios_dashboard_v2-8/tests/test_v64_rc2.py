import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
import ita_advanced as ia
from ita_certification import flip_bound,holdout_certificate,equity
from ita_numerical_qa import permutation_audit
from test_v64_ita import fixture

def test_pointwise_certification():
    assert flip_bound(0,59)<.05<flip_bound(0,58)
    assert flip_bound(1,59)>flip_bound(0,59)
    x=np.tile([1,0],(59,1));x[0,1]=1
    assert holdout_certificate([1,0],x,independent=True)['class']==['B','C']
    assert holdout_certificate([1,0],x)['class']==['C','C']
    assert holdout_certificate([1,0],x)['upper_bounds']==[None,None]

def test_numerical_permutation():
    f,c,p=fixture();v=permutation_audit(f,c,3,12);assert v['objective_agreement'];assert len(v['solver_logs'])==3

def test_vote_bootstrap():
    f,c,p=fixture();m=ia.Model(f,c);r=ia.run_one(m,'V7',{'respondent_weights':{'A':[[.7,.3],[.6,.4]],'B':[[.3,.7],[.4,.6]]},'bootstrap_draws':4,'seed':12,'provenance':'synthetic fixture only'});d=r['details'];assert d['bootstrap']['respondents']==4; assert d['bootstrap']['draws']==4
    x=np.array(r['selected'],bool);assert x[np.array(d['project_details']['bootstrap_consensus_in'])].all();assert not x[np.array(d['project_details']['bootstrap_consensus_out'])].any()

def test_stage_families():
    f,c,p=fixture();m=ia.Model(f,c);r=ia.run_one(m,'V4',{'scenarios':[{'id':'low','params':dict(p['V4'],stage_fraction=.1)},{'id':'high','params':dict(p['V4'],stage_fraction=.3)}],'families':[['low','high'],['low']],'final':'low'});assert r['details']['state_rounds'][-1]['unresolved']==0;assert set(r['details']['project_details']['final_state'])<={0,1,2}

def test_bundle_optional_credit_and_ablation():
    f,c,p=fixture();m=ia.Model(f,c);par=dict(p['V10'],pairs=[{'a':'a','b':'c','benefit':100}],dependencies=[],per_project_cap=0);r=ia.run_one(m,'V10',par);assert r['metrics']['nominal_utility']==pytest.approx(m.s@m.solve());assert r['details']['pairs'][0]['synergy']==0
    r=ia.run_one(m,'V10',{'scenarios':[{'id':'zero','params':dict(p['V10'],strength=0)},{'id':'base','params':p['V10']}],'families':[['zero','base'],['base']],'final':'base'});assert 'ablation_independent' in r['details']

def test_matched_comparisons_and_equity():
    f,c,p=fixture();m=ia.Model(f,c);result=equity(m,m.solve(),np.array([1,1,2,2,3,3]),np.array(['A','A','B','B','C','C']));assert result['status']=='computed';assert 0<=result['gini_funding']<=1
    t,_=ia.execute(f,{'common':c,'methods':p,'excluded':{},'scope':'scoped_components','scope_note':'synthetic QA'});assert len(t['ITA matched baseline comparisons'])==12;assert len(t['ITA descriptive method consensus'])==6

def test_hybrid_distributions_and_split():
    f,c,p=fixture()
    for dist,kw in [('triangular',{}),('truncated_normal',{'error_sd':.5}),('correlated_uniform',{'error_correlation':.5})]:
        m=ia.Model(f,c);r=ia.run_one(m,'H',dict(p['H'],error_distribution=dist,**kw));assert r['details']['error_distribution']==dist;assert 'split_half_variance_shares' in r['details']

def test_integrated_permutation_budget():
    f,c,p=fixture();m=ia.Model(f,c);r=ia.run_one(m,'S1',{'permutation_repeats':3,'seed':1,'objective_tolerance':1e-7});assert len(r['solver_log'])==3;assert r['details']['objective_spread']<1e-7
    with pytest.raises(ValueError,match='resource budget'):ia.run_one(ia.Model(f,dict(c,max_solves=2)),'S1',{'permutation_repeats':3,'seed':1,'objective_tolerance':1e-7})

def test_forced_opposite_checks():
    f,c,p=fixture();m=ia.Model(f,c);r=ia.run_one(m,'S1',{'permutation_repeats':2,'seed':2,'objective_tolerance':1e-7,'alternative_optima_project_ids':['a','f']});checks=r['details']['alternative_optima_checks'];assert len(checks)==2;assert checks[1]['classification']=='opposite_infeasible'

def test_inverse_local_cost_grid():
    f,c,p=fixture();m=ia.Model(f,c);r=ia.run_one(m,'V2',{'project_ids':list('abcdef'),'local_radii':True,'budget_reduction_grid':[0,.3,.7],'round_thresholds':[1,.5,0]});d=r['details'];assert len(d['radius_rounds'])==3;g=np.array(d['project_details']['global_score_radius']);l=np.array(d['project_details']['local_score_radius']);v=np.isfinite(g)&np.isfinite(l);assert np.all(l[v]>=g[v]-1e-6)

def test_rc3_uniform():
    u=ia.shared_uniform(np.random.default_rng(42),(50000,1,2),.6)[:,0,:]
    assert np.abs(u).max()<=1 and abs(u.var()-1/3)<.01
    assert abs(np.corrcoef(u.T)[0,1]-.6)<.02

def test_rc3_all():
    f,c,p=fixture()
    f.loc[1,['c1','c2','cost']]=[9,2,10e6]
    opts=dict(permutation_repeats=2,seed=12,objective_tolerance=1e-7,alternative_optima_project_ids='all')
    d=ia.run_one(ia.Model(f,c),'S1',opts)['details']
    assert d['all_projects_checked'] and set(d['switchable_ids'])=={'a','b'}
    c['max_solves']=3
    with pytest.raises(ValueError): ia.run_one(ia.Model(f,c),'S1',opts)

def test_rc3_skip():
    import research_pipeline as rp
    s=dict(history=[dict(status='completed',gate=0)],revision=0,approvals=[],pending=None,next_gate=1)
    rp.check_sequence(s)
    with pytest.raises(ValueError): rp.check_sequence(dict(s,next_gate=4))
    with pytest.raises(ValueError): rp.check_sequence(dict(s,history=s['history']+[dict(status='completed',gate=1)]))
