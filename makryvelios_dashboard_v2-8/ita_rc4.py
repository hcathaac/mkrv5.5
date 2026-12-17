"""Explicit, scoped ITA experiments. All sub-solves share the parent budget."""
import numpy as np
from scipy.stats import t,norm
from itertools import combinations

def check(ok,msg):
    if not ok: raise ValueError(msg)

def interval(values):
    a=np.asarray(values,float)
    check(len(a)>1 and np.isfinite(a).all(),'Insufficient paired replicates')
    h=float(t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a)))
    return dict(n=len(a),mean=float(a.mean()),halfwidth95=h,interpretation='Conditional Monte Carlo t interval; independent replicates required')

def front(m,p):
    a=m.s
    b=m.cost*(m.col(p['need_column'])>=p['need_threshold'])
    c=m.cost*m.col(p['risk_column'],0,1)
    sizes=p['grid_sizes']
    check(len(sizes)>=2 and all(type(g)==int and g>=2 for g in sizes) and sizes==sorted(set(sizes)),'Increasing grid sizes required')
    check(0<=p['benefit_floor']<=1 and 0<p['augmentation']<1,'Invalid benefit floor or augmentation')
    best=float(a@m.solve())
    floor=[(a[None,:],best*p['benefit_floor'],np.inf)]
    def scores(x):return tuple(float(v@x) for v in (a,b,c))
    pay=[]
    for order in [(a,b,-c),(b,a,-c),(-c,a,b)]:
        rows=floor.copy()
        for v in order:
            x=m.solve(v,extra=rows)
            rows.append((v[None,:],v@x-1e-8,np.inf))
        pay.append(scores(x))
    lo=np.min(pay,axis=0);hi=np.max(pay,axis=0)
    rb,rc=(hi-lo)[1:]
    obj=a+p['augmentation']*best*((b/rb if rb>1e-9 else 0)-.001*(c/rc if rc>1e-9 else 0))
    rounds=[]; previous=set()
    for g in sizes:
        points={};skips=0
        for risk in np.linspace(hi[2],lo[2],g if rc>1e-9 else 1):
            attained=-np.inf
            for eq in np.linspace(lo[1],hi[1],g if rb>1e-9 else 1):
                if eq<=attained:
                    skips+=1
                    continue
                x=m.solve(obj,extra=floor+[(b[None,:],eq,np.inf),(c[None,:],-np.inf,risk)],allow_infeasible=True)
                if x is None:break
                attained=b@x
                points[scores(x)]=x
        def dominates(u,v):
            return u!=v and u[0]>=v[0] and u[1]>=v[1] and u[2]<=v[2]
        nd={v for v in points if not any(dominates(u,v) for u in points)}
        check(nd,'No efficient solution')
        rounds.append(dict(size=g,front=sorted(nd),new_points=len(nd-previous),lost_points=len(previous-nd),bypassed=skips))
        previous=nd
    j=p['choose']
    check(j in ('benefit','equity','risk'),'Specify final front objective')
    choice=max(nd,key=lambda z:((z[0],z[1],-z[2])[['benefit','equity','risk'].index(j)],z[0],z[1],-z[2]))
    return points[choice],dict(payoff=pay,grids=rounds,chosen=choice,units=['utility','need EUR millions','risk EUR millions'],certification='AUGMECON2 with eliminated slacks and bypass; efficient relative to computed final grid only')

def risk(m,p):
    check(m.mode in ('synthetic_fixture','assumption_based'),'Generated risk requires explicit simulation label')
    n=p['draws'];rho=p['correlation']
    check(type(n)==int and n>=2 and 3*n*m.n<=p['max_random_cells'] and 0<=rho<=1,'Invalid scenario resource request')
    cat=m.f[p['category_column']]
    check(not cat.isna().any(),'Missing risk group')
    import pandas as pd
    idx=pd.factorize(pd.MultiIndex.from_arrays([cat,m.cidx]))[0]
    rng=np.random.default_rng(p['seed'])
    z=np.sqrt(rho)*rng.normal(size=(n,idx.max()+1))[:,idx]+np.sqrt(1-rho)*rng.normal(size=(n,m.n))
    fail=norm.cdf(z)<m.col(p['failure_column'],0,1)
    delay=rng.random(z.shape)<m.col(p['delay_column'],0,1)
    check(0<=p['partial']<=1 and 0<=p['delayed']<=1,'Invalid recovery values')
    return m.s*np.where(fail,p['partial'],np.where(delay,p['delayed'],1.))

def repeat(m,key,p,run):
    reps=p['replicates'];check(isinstance(reps,list) and len(reps)>=2 and type(p['final_index'])==int and 0<=p['final_index']<len(reps),'Explicit replicate list and chosen index required')
    import json
    check(len(set(json.dumps(r,sort_keys=True) for r in reps))==len(reps),'Repeated identical settings')
    rows=[];xs=[];details=[]
    for r in reps:
        check('replicates' not in r,'Nested replication disallowed')
        q=r.copy()
        if key=='V6':
            truth=q.pop('holdout_truth_column')
            check(truth!=q.get('prediction_column') and truth not in q.get('training',{}).get('features',[]),'Prediction cannot be holdout truth')
        out=run(m,key,q); d=out['details'];xs.append(np.asarray(out['selected'],bool));details.append(d)
        if key=='V5':
            v={a['arm']:a['agreement_with_full'] for a in d['arms']}
            rows.append(dict(vs_random=v['ITA_eval']-v['random_equal_cost'],vs_margin=v['ITA_eval']-v['margin_equal_cost'],false_freezes=d['false_freeze_green']+d['false_freeze_red']))
        elif key=='V9':
            v={a['remedy']:a for a in d['remedies']}
            rows.append({k:v['targeted'][k]-v['random'][k] for k in ('new_manipulator_entries','honest_displaced','nominal_utility')})
        else:
            te=m.f[q['role_column']].eq('test').to_numpy()
            y=m.f.loc[te,truth].to_numpy(float)
            check(np.isfinite(y).all() and (y>=0).all() and (y<=10).all(),'Missing test truth')
            g,b=[np.array(d['project_details'][k])[te] for k in ('green','red')]
            rows.append(dict(green_fdp=float((g&(y<=m.col(q['upper_threshold_column'])[te])).sum()/max(1,g.sum())),red_fdp=float((b&(y>=m.col(q['lower_threshold_column'])[te])).sum()/max(1,b.sum())),decisions=int((g|b).sum())))
    j=p['final_index']
    return xs[j],dict(replicates=rows,chosen_index=j,chosen_details=details[j],project_details={'replicate_frequency':np.mean(xs,axis=0).tolist()},summary={k:interval([r[k] for r in rows]) if p['independent'] is True else {'descriptive_mean':float(np.mean([r[k] for r in rows]))} for k in rows[0]},certification='Conditional replicate summaries only. No FDR or population guarantee.')

def verify(m,results,tables,methods):
    check(set(results)==set(methods),'Method omission')
    projects=tables['ITA project selections and diagnostics']
    check(projects.project_id.tolist()==m.ids.tolist(),'Cohort mismatch')
    pairs=tables['ITA pairwise comparison']
    expected=set(combinations(methods,2))
    check(len(pairs)==len(expected) and {(r.method_a,r.method_b) for r in pairs.itertuples()}==expected,'Pair omission')
    check(len(tables['ITA switching by call'])==len(expected)*m.nc and len(tables['ITA call allocations'])==len(methods)*m.nc,'Call omission')
    for k,r in results.items():
        x=np.asarray(r['selected'])
        check(x.shape==(m.n,) and np.isin(x,[0,1]).all() and np.array_equal(projects[k],x) and not x[~m.hard].any(),'Invalid selection '+k)
        check(r['metrics']==m.metrics(x.astype(bool)),'Unreconciled metrics '+k)
        check(r['metrics']['nominal_feasible'] or k=='V3','Budget or cap violation '+k)
    for row in pairs.itertuples():
        x,y=[projects[k].to_numpy(bool) for k in (row.method_a,row.method_b)]
        check((row.both,row.only_a,row.only_b,row.neither)==tuple(int(v.sum()) for v in (x&y,x&~y,~x&y,~x&~y)),'Pair mismatch')

def stage(m,p,run):
    base=p['base']
    check('stage_fraction' in base and type(p['recycle'])==bool,'Explicit base and recycling required')
    r=run(m,'V4',base)
    full=np.array(r['selected'],bool)
    option=np.array(r['details']['project_details']['stage_option'])
    gamma=base['stage_fraction']
    sunk=m.A@(full+gamma*option)
    check(np.all(sunk<=m.hi+1e-7),'Unfunded commitments')
    residual=np.maximum(m.hi-sunk,0)
    ordinary=m.solve()
    rows=[]
    for col in p['realised_score_columns']:
        score=m.col(col,0,10)
        allow=(score>=m.floor)&m.hard&~full&(option|p['recycle'])
        cost=m.cost*np.where(option,1-gamma,1.)
        mat=m.matrix(cost,m.cidx,m.bidx)
        add=m.solve(score,elig=allow,A=mat,hi=residual)
        y=full|add
        check(np.all(sunk+mat@add<=m.hi+1e-7),'Realised overspend')
        rows.append(dict(column=col,continued=int((option&add).sum()),recycled=int((add&~option).sum()),cost_eur=float(1e6*(m.cost@full+gamma*(m.cost@option)+cost@add)),gain=float(score@y-score@ordinary)))
    check(len(rows)==len(set(p['realised_score_columns']))>=2 and type(p['independent'])==bool,'Distinct paired realisations required')
    d=r['details'];d['realised']=rows;d['paired_gain']=interval([z['gain'] for z in rows]) if p['independent'] else float(np.mean([z['gain'] for z in rows]))
    d['certification']='Full commitments and sunk costs retained. Recourse assumes revealed scores before continuation.'
    return full,d

def train(m,p,run):
    from sklearn.ensemble import GradientBoostingRegressor
    from copy import copy
    q=p.copy();spec=q.pop('training')
    check(set(spec)=={'features','seed'} and 'prediction_column' not in q,'Explicit training specification')
    features=spec['features']
    check(features and len(set(features))==len(features) and not set(features)&{q['calibration_truth_column'],q['role_column'],q['lower_threshold_column'],q['upper_threshold_column']},'Potential target leakage')
    role=m.f[q['role_column']];fit=role.eq('train')
    check(fit.sum()>=2 and '__rc4_pred' not in m.f,'Training rows required')
    X=m.f[features].to_numpy(float);y=m.f.loc[fit,q['calibration_truth_column']].to_numpy(float)
    check(np.isfinite(X).all() and np.all((y>=0)&(y<=10)) and type(spec['seed'])==int,'Invalid training inputs')
    model=GradientBoostingRegressor(random_state=spec['seed']).fit(X[fit],y)
    z=copy(m);z.f=m.f.copy();z.f['__rc4_pred']=np.clip(model.predict(X),0,10)
    z.f.loc[fit,q['role_column']]='other'
    q['prediction_column']='__rc4_pred'
    r=run(z,'V6',q)
    r['details']['training_rows']=int(fit.sum())
    r['details']['project_details']['fitted_score']=z.f['__rc4_pred'].tolist()
    return np.array(r['selected'],bool),r['details']

def budgets(m,p):
    check(m.mode in ('assumption_based','synthetic_fixture') and type(p['seed'])==int and type(p['draws'])==int and p['draws']>=2,'Explicit budget simulation required')
    fam=p['budget_rounds']
    check(len(fam)>=2 and fam[-1]==[1,1,0] and all(len(r)==3 and 0<r[0]<=1<=r[1] and r[2]>=0 for r in fam),'Narrow to nominal')
    check(all(a[0]<=b[0] and a[1]>=b[1] and a[2]>=b[2] for a,b in zip(fam,fam[1:])),'Non-nested shock parameters')
    rng=np.random.default_rng(p['seed'])
    check(2*((len(fam)-1)*p['draws']+1)<=m.max_solves-len(m.logs),'Budget simulation exceeds solve allocation')
    fixed=[{},{}];rows=[];details={}
    for i,(lo,hi,sigma) in enumerate(fam):
        last=i==len(fam)-1
        counts=np.zeros((2,m.n),int);delta=[]
        n=1 if last else p['draws']
        for _ in range(n):
            factor=rng.uniform(lo,hi)
            B=m.B*np.clip(factor*np.exp(rng.normal(0,sigma,m.nc)),.9*lo,1.1*hi)
            X=[m.solve(hi=np.r_[v,m.C],force=fixed[j]) for j,v in enumerate([B,m.B*factor])]
            counts+=np.stack(X)
            delta.append(float(m.s@X[0]-m.s@X[1]))
        for j in range(2):
            for idx in np.flatnonzero((counts[j]==n)|(counts[j]==0)):
                fixed[j][int(idx)]=int(counts[j,idx]==n)
            details[f'r{i+1}_arm{j}_frequency']=(counts[j]/n).tolist()
        rows.append(dict(round=i+1,fixed=[len(x) for x in fixed],utility_gap=float(delta[0]) if last else interval(delta)))
    return X[0],dict(rounds=rows,project_details=details,certification='Paired common factor with call shocks. Frozen sample decisions are provisional. Infeasible commitments block the run.')
