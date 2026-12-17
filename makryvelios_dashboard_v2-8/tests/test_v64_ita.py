import sys,itertools,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,pytest
import ita_advanced as ia
import research_pipeline as rp


def fixture():
    f=pd.DataFrame({'id':list('abcdef'),'call':['A','A','A','B','B','B'],'ben':['X','X','Y','Y','Z','Z'],'cost':[10e6,12e6,7e6,9e6,13e6,8e6],'eligible':[1,1,1,1,1,0],'c1':[9,3,7,6,8,10],'c2':[2,10,7,6,3,10],'need':[1,0,1,0,1,1],'category':['M6','M3','M6','M3','M6','M6'],'risk':[.1,.2,.3,.2,.1,.4],'dev':[1,.5,.5,1,0,1],'stage':[1,0,1,0,1,0],'prob':[.7,.6,.7,.5,.8,.2],'ev':[5.,4,5,4,6,3],'v1':[3,8,4,6,7,2],'v2':[8,4,6,2,4,9],'m1':[9,3,7,6,8,10],'m2':[3,10,8,6,3,10],'target':[1,0,1,0,0,0],'random':[0,1,0,1,0,0],'timestamp':pd.date_range('2026-01-01',periods=6).astype(str),'tie':range(6),'committee':[6,5,8,5,6,2],'role':['calibration','calibration','test','test','test','other'],'pred':[6,7,8,5,6,5],'truth':[6,8,np.nan,np.nan,np.nan,np.nan],'low':[4]*6,'high':[8]*6})
    cfg={'id':'id','call':'call','beneficiary':'ben','cost':'cost','criteria':['c1','c2'],'eligible':'eligible','weights':[.5,.5],'budgets':{'A':20e6,'B':20e6},'caps':{'X':15e6,'Y':20e6,'Z':15e6},'score_floor':5.,'time_limit':10,'max_solves':500,'evidence_mode':'synthetic_fixture','approval_note':'Synthetic test only, all inputs declared.'}
    cross={'score_halfwidths':[.5,0],'weight_mixes':[0,1],'draws':2,'seed':42,'weight_vectors':'vertices','max_random_cells':1000}
    params={'PB':{'need_column':'c1','need_threshold':6.5,'category_column':'category','scenarios':[{'id':'base','lambda':0,'kind':'none','q':0},{'id':'policy','lambda':.2,'kind':'ratio','q':.3}],'families':[['base','policy'],['policy']],'final':'policy'},'H':cross,'V1':{'need_column':'c1','need_threshold':6.5,'risk_column':'risk','benefit_floor':.5,'equity_grid_eur':[0,5e6],'risk_grid_eur':[20e6],'augmentation':.001,'final_equity_eur':5e6,'final_risk_eur':20e6},'V2':{'project_ids':list('abcdef')},'V3':{'scenarios':[{'id':'low','budgets':{'A':15e6,'B':15e6}},{'id':'base','budgets':cfg['budgets']}],'families':[['low','base'],['base']],'final':'base'},'V4':{'option_column':'stage','continuation_probability_column':'prob','expected_continuation_value_column':'ev','stage_fraction':.1},'V5':{'quick_columns':['c1','c2'],'panel_columns':['c1','c2'],'full_columns':['c1','c2'],'quick_halfwidth':0,'panel_halfwidth':0,'interview_cost':2,'draws':2,'seed':12,'max_random_cells':1000},'V6':{'role_column':'role','prediction_column':'pred','calibration_truth_column':'truth','lower_threshold_column':'low','upper_threshold_column':'high','q':.05,'provenance':'Synthetic separate calibration; no inferential claim'},'V7':{'groups':{'g1':[.7,.3],'g2':[.3,.7]},'group_shares':[.5,.5]},'V8':{'scenario_value_columns':['v1','v2'],'rho':.5,'beta':.5,'provenance':'Synthetic scenarios'},'V9':{'manipulated_score_columns':['m1','m2'],'audit_target_column':'target','audit_random_column':'random','alternative_weights':[.6,.4],'penalty':'exclude'},'V10':{'pairs':[{'a':'a','b':'c','benefit':.1},{'a':'c','b':'d','benefit':.2}],'dependencies':[{'project':'d','requires':'c'}],'strength':1,'per_project_cap':.15},'S1':{},'S2':{},'S3':{'timestamp_column':'timestamp','tie_order':'tie'},'S4':{},'S5':{'weights':[.6,.4],'provenance':'Synthetic AHP weights'},'S6':cross,'S7':{'gamma':2,'deviation_column':'dev'},'S8':cross,'S9':cross,'S10':{'score_column':'committee','provenance':'Synthetic independent committee scores'}}
    return f,cfg,params


def test_22_components_and_pair_count():
    f,c,p=fixture();t,d=ia.execute(f,{'common':c,'methods':p,'scope':'scoped_components','excluded':{},'scope_note':'All components, NOT full protocols'}); assert len(t['ITA portfolio metrics'])==22;assert len(t['ITA pairwise comparison'])==231;assert t['ITA project selections and diagnostics']['project_id'].tolist()==list('abcdef');assert t['ITA portfolio metrics'].query("method != 'V4'").nominal_feasible.all(); assert set(t['ITA coverage register'].coverage)=={'component','implemented'}; assert (t['ITA project selections and diagnostics'].loc[5,list(p)]==0).all()

def test_milp_against_exhaustive():
    f,c,p=fixture();m=ia.Model(f,c);X=[np.array(x,bool) for x in itertools.product([0,1],repeat=m.n)];X=[x for x in X if not (x&~m.el).any() and np.all(m.A@x<=m.hi+1e-8)]; x=m.solve(); assert abs(m.s@x-max(m.s@z for z in X))<1e-8
    r=ia.run_one(m,'S7',p['S7']);dev=f.dev.to_numpy();obj=lambda x:m.s@x-np.sort(dev*x)[-2:].sum();assert abs(obj(np.array(r['selected'],bool))-max(obj(z) for z in X))<1e-8
    r=ia.run_one(m,'V8',p['V8']); V=f[['v1','v2']].to_numpy().T;obj=lambda x:.5*(V@x).mean()+.5*(V@x).min();assert abs(obj(np.array(r['selected'],bool))-max(obj(z) for z in X))<1e-8

def test_fail_closed():
    f,c,p=fixture();bad=dict(c,caps={'X':1});
    with pytest.raises(ValueError,match='exact coverage'):ia.Model(f,bad)
    with pytest.raises(ValueError,match='Full 22-method'):ia.execute(f,{'common':c,'methods':p,'scope':'full','excluded':{},'scope_note':'test'})
    with pytest.raises(ValueError,match='omitted method'):ia.execute(f,{'common':c,'methods':{'S1':{}},'scope':'scoped_components','excluded':{},'scope_note':'test'})
    with pytest.raises(ValueError,match='budget exhausted'):ia.run_one(ia.Model(f,dict(c,max_solves=1)),'V2',p['V2'])
    with pytest.raises(ValueError,match='FULL ITA'):rp.ita_profile_check({'profile':'ita_full'},{'analyses':[]})
    with pytest.raises(ValueError,match='requires exactly one'):rp.ita_profile_check({'profile':'ita_scoped'},{'analyses':[{'method':'descriptive'}]})

def test_native_scope_and_resume(tmp_path,monkeypatch):
    f,c,p=fixture();f=f.drop(columns=['truth']); w=tmp_path/'run';s=rp.new_run(w,[('projects.csv',f.to_csv(index=False).encode())],'Test fixture',profile='ita_scoped')
    def step(g,cfg):rp.approve(w,g,cfg,'Synthetic QA only');return rp.advance(w)
    step(1,{'cleaning':{'projects.csv':{'trim':False,'normalise_headers':False}},'integration':{'mode':'separate','sources':['projects.csv'],'reason':'Synthetic test'},'missingness_policy':'No missing model inputs','review_note':'QA'});step(2,{'research_questions':[{'id':'RQ1','group':'QA','question':'Optimisation test?','type':'scenario'}],'hypotheses':[],'source_notes':[],'gap':'Fixture','literature_limitations':'Not research'})
    method={'S1':{},'S2':{}};params={'common':c,'methods':method,'scope':'scoped_components','excluded':{k:'outside QA scope' for k in ia.REGISTRY if k not in method},'scope_note':'Synthetic QA, 2 benchmarks only'};cfg={'analyses':[{'id':'ITA','method':'ita_advanced','params':params,'rq_ids':['RQ1'],'reason':'QA','assumptions':'Fixture','figures':False}],'multiplicity':'not_applicable','scope_note':'Fixture'};rp.approve(w,3,cfg,'Synthetic QA only');real=ia.run_one
    def fail(m,k,p):
        if k=='S2':raise ValueError('injected interruption')
        return real(m,k,p)
    monkeypatch.setattr(ia,'run_one',fail)
    with pytest.raises(ValueError,match='injected'):rp.advance(w)
    s=rp.status(w);assert s['next_gate']==3 and not s['tables'];assert len([a for a in s['artifacts'] if a['kind']=='ita_progress'])==1
    archive=rp.checkpoint(w);w=tmp_path/'restored';rp.restore(w,archive)
    def resume(m,k,p):
        assert k=='S2','Previously completed S1 must not rerun';return real(m,k,p)
    monkeypatch.setattr(ia,'run_one',resume);s=rp.advance(w);assert s['next_gate']==4; assert len([a for a in s['artifacts'] if a['kind']=='ita_progress'])==2
