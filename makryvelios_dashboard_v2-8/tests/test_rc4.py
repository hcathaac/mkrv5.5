from test_v64_ita import fixture
import numpy as np,pytest,itertools,json,sys,os,subprocess
from scipy.optimize import linprog
import ita_advanced as ia
import research_pipeline as rp

@pytest.mark.parametrize('scale',[.95,1.,1.05])
def test_independent(monkeypatch,scale):
    f,c,p=fixture()
    f['cost']*=scale
    original=ia.milp
    counts={}
    def oracle(cost,*,integrality,bounds,constraints,options):
        result=original(cost,integrality=integrality,bounds=bounds,constraints=constraints,options=options)
        A=constraints.A.toarray()
        L,H=constraints.lb,constraints.ub
        integer=integrality==1
        binary=np.array(list(itertools.product([0.,1.],repeat=sum(integer))))
        binary=binary[((binary>=bounds.lb[integer])&(binary<=bounds.ub[integer])).all(axis=1)]
        vals=[]
        for x in binary:
            y=A[:,integer]@x
            v=cost[integer]@x
            if integer.all():
                if np.all(y>=L-1e-8) and np.all(y<=H+1e-8): vals.append(v)
            else:
                M=np.vstack((A,-A))[:,~integer]; b=np.r_[H-y,y-L]; ok=np.isfinite(b)
                z=linprog(cost[~integer],M[ok],b[ok],bounds=list(zip(bounds.lb[~integer],bounds.ub[~integer])))
                if z.success:vals.append(v+z.fun)
                else:assert z.status==2
        if vals:assert result.fun==pytest.approx(min(vals),abs=1e-7)
        else:assert result.status==2
        counts[key]+=1
        return result
    monkeypatch.setattr(ia,'milp',oracle)
    for key in p:
        counts[key]=0
        r=ia.run_one(ia.Model(f,c),key,p[key])
        if key in ['S2','S3','S4','S6']:
            from math import dist
            scores=[(a+b)/2 for a,b in zip(f.c1,f.c2)]
            if key=='S4':
                v=f[['c1','c2']].to_numpy(float)
                v/=np.sqrt((v**2).sum(0))
                rank=[dist(i,v.min(0))/(dist(i,v.min(0))+dist(i,v.max(0))) for i in v]
            elif key=='S6':rank=r['details']['first_probability']
            elif key=='S3':rank=list(range(6,0,-1))
            else:rank=scores
            selected=[0]*6; B=c['budgets'].copy();C=c['caps'].copy()
            for i in sorted(range(6),key=lambda j:(-rank[j],-scores[j] if key=='S6' else 0,f.id[j])):
                row=f.iloc[i]
                if row.eligible and (scores[i]>=5 or key=='S3') and row.cost<=min(B[row.call],C[row.ben]):
                    selected[i]=1;B[row.call]-=row.cost;C[row.ben]-=row.cost
            assert selected==r['selected']
        else:assert counts[key]>0
    assert len(counts)==22
    print(json.dumps(counts))

def test_extras():
    f,c,p=fixture()
    def run(k,q):return ia.run_one(ia.Model(f,c),k,q)['details']
    mo={k:v for k,v in p['V1'].items() if not k.endswith('_eur')}
    d=run('V1',dict(mo,grid_sizes=[3,5],choose='benefit'))
    assert len(d['payoff'])==3 and d['grids'][1]['front']
    assert len(run('V3',dict(p['V3'],paired_proportional=True))['equal_total_comparison'])==2
    sim=dict(draws=10,seed=12,category_column='category',failure_column='risk',delay_column='prob',partial=.2,delayed=.8,correlation=.5,max_random_cells=200)
    q=dict(simulation=sim,beta=.9,rho=.5,provenance='fixture')
    assert len(run('V8',q)['scenarios'])==10
    for k in ('V8','V9'):
        params=q if k=='V8' else p[k]
        other=dict(q,rho=.3) if k=='V8' else dict(params,penalty='restore')
        assert len(run(k,dict(scenarios=[dict(id='A',params=params),dict(id='B',params=other)],families=[['A','B'],['A']],final='A'))['state_rounds'])==2
    for k in ('V5','V6','V9'):
        a=p[k].copy()
        if k=='V6':a['holdout_truth_column']='c1'
        b=dict(a,**{'V5':{'seed':13},'V6':{'q':.1},'V9':{'penalty':'restore'}}[k])
        assert len(run(k,dict(replicates=[a,b],independent=False,final_index=0))['replicates'])==2

@pytest.mark.skipif(os.name!='posix',reason='POSIX locking')
def test_process_death(tmp_path):
    r=subprocess.run([sys.executable,'-c',"import research_pipeline as rp,os,sys; from pathlib import Path; ctx=rp.lock(Path(sys.argv[1]));ctx.__enter__();os._exit(42)",str(tmp_path)],cwd=rp.ROOT)
    assert r.returncode==42
    with rp.lock(tmp_path):
        with pytest.raises(ValueError):
            with rp.lock(tmp_path):pass

def test_missing_pair(monkeypatch):
    f,c,p=fixture(); comp=ia.comparison
    def damaged(*args):
        t,d=comp(*args);t['ITA pairwise comparison']=t['ITA pairwise comparison'].iloc[:-1];return t,d
    monkeypatch.setattr(ia,'comparison',damaged)
    with pytest.raises(ValueError,match='Pair omission'):ia.execute(f,dict(common=c,methods=p,scope='scoped_components',excluded={},scope_note='Synthetic'))

def test_cohort():
    import ita_source
    f,c,p=fixture();c['id']=ita_source.ID;f=f.rename(columns={'id':ita_source.ID})
    with pytest.raises(ValueError,match='Frozen cohort'):ia.execute(f,dict(common=c,methods=p,scope='scoped_components',excluded={},scope_note='Synthetic'))

def test_more():
    f,c,p=fixture()
    f['role']=['train','train','calibration','calibration','test','test']
    f['truth']=f.c1
    def run(k,q):return ia.run_one(ia.Model(f,c),k,q)['details']
    cp=p['V6'].copy();del cp['prediction_column']
    d=run('V6',dict(cp,training=dict(features=['c2'],seed=0)))
    assert d['training_rows']==2
    assert len(run('V4',dict(base=p['V4'],recycle=True,realised_score_columns=['v1','v2'],independent=False))['realised'])==2
    assert len(run('PB',dict(p['PB'],check_all_optima=True))['switchable_at_1e_7'])==2

def test_resume_all(tmp_path,monkeypatch):
    f,c,p=fixture();f['truth']=f['truth'].fillna(0); w=tmp_path/'run';s=rp.new_run(w,[('projects.csv',f.to_csv(index=False).encode())],'Test fixture',profile='ita_scoped')
    def step(g,cfg):rp.approve(w,g,cfg,'Synthetic QA only');return rp.advance(w)
    step(1,{'cleaning':{'projects.csv':{'trim':False,'normalise_headers':False}},'integration':{'mode':'separate','sources':['projects.csv'],'reason':'Synthetic test'},'missingness_policy':'No missing model inputs','review_note':'QA'});step(2,{'research_questions':[{'id':'RQ1','group':'QA','question':'Optimisation test?','type':'scenario'}],'hypotheses':[],'source_notes':[],'gap':'Fixture','literature_limitations':'Not research'})
    method=p;params={'common':c,'methods':method,'scope':'scoped_components','excluded':{k:'outside QA scope' for k in ia.REGISTRY if k not in method},'scope_note':'Synthetic QA, 22 synthetic routes'};cfg={'analyses':[{'id':'ITA','method':'ita_advanced','params':params,'rq_ids':['RQ1'],'reason':'QA','assumptions':'Fixture','figures':False}],'multiplicity':'not_applicable','scope_note':'Fixture'};rp.approve(w,3,cfg,'Synthetic QA only');real=ia.run_one
    def fail(m,k,p):
        if k=='V5':raise ValueError('injected interruption')
        return real(m,k,p)
    monkeypatch.setattr(ia,'run_one',fail)
    from ita_step import step as one_step
    with pytest.raises(ValueError,match='injected'):one_step(w,tmp_path/'interrupted.zip')
    s=rp.status(w);assert s['next_gate']==3 and not s['tables'];assert len([a for a in s['artifacts'] if a['kind']=='ita_progress'])>0
    done={rp.Path(a['path']).stem for a in s['artifacts'] if a['kind']=='ita_progress'};archive=(tmp_path/'interrupted.zip').read_bytes();w=tmp_path/'restored';rp.restore(w,archive)
    def resume(m,k,p):
        assert k not in done;return real(m,k,p)
    monkeypatch.setattr(ia,'run_one',resume);assert one_step(w,tmp_path/'recovered.zip')['gate']==3;s=rp.status(w);assert s['next_gate']==4; assert len([a for a in s['artifacts'] if a['kind']=='ita_progress'])==22

    assert rp.status(w)['next_gate']==4
    s['tables']={k:v for k,v in s['tables'].items() if v['name']!='ITA execution receipt'}
    rp.state_write(w,s)
    with pytest.raises(ValueError,match='Missing ITA evidence'):rp.checkpoint(w)

def test_freeze():
    f,c,p=fixture()
    for k in ('S8','S9'):
        r=ia.run_one(ia.Model(f,c),k,dict(p[k],freeze_unanimous=True))
        assert min(r['details']['project_details']['first_fixed_round'])>=1
    r=ia.run_one(ia.Model(f,c),'V3',dict(budget_rounds=[[.995,1.005,.001],[1,1,0]],seed=42,draws=4))
    assert r['details']['rounds'][-1]['fixed']==[6,6]

def test_no_approval(tmp_path):
    from ita_step import step
    w=tmp_path/'run'
    rp.new_run(w,[('projects.csv',fixture()[0].to_csv(index=False).encode())],'Approval test',profile='ita_scoped')
    with pytest.raises(ValueError,match='Human approval'):step(w,tmp_path/'no.zip')
    assert not (tmp_path/'no.zip').exists()
