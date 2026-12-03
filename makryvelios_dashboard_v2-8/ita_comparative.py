"""Common-input ITA experimental laboratory. Published mechanisms, not exact case-study replications."""
import time, itertools, json
import numpy as np
import pandas as pd
from ita import solve_portfolio, converging_weight_sets, normalise_call_code
PAGE='12A.1C ITA comparative laboratory'
# (name, score uncertainty, converging weights, cost reduction, policy, thresholds, freeze)
DESIGNS={
 'M00':('Deterministic weighted MILP comparator',False,False,False,False,1.,0.,False),
 'M01':('Conventional ITA – score uncertainty',True,False,False,False,1.,0.,True),
 'M02':('2021 mechanism – scores + grey budget reduction',True,False,True,False,.99,.01,True),
 'M03':('2023 mechanism – converging weights',False,True,False,False,1.,0.,True),
 'M04':('ITA-PB inspired – policy emphasis',False,False,False,True,1.,0.,False),
 'M05':('ITA-RW inspired – joint convergence',True,True,False,False,.95,.05,True),
 'M06':('Joint convergence + grey cost reduction',True,True,True,False,.95,.05,True),
 'M07':('Joint convergence + policy emphasis',True,True,False,True,.95,.05,True),
 'M08':('Score uncertainty + policy emphasis',True,False,False,True,1.,0.,True),
 'M09':('Weight convergence + policy emphasis',False,True,False,True,1.,0.,True),
 'M10':('Joint convergence – strict consensus',True,True,False,False,1.,0.,True),
 'M11':('Joint convergence – no freezing',True,True,False,False,1.,0.,False),
 'M12':('Joint convergence + cost reduction + policy',True,True,True,True,.95,.05,True),
 'M13':('Equal weights – deterministic sensitivity comparator',False,False,False,False,1.,0.,False),
 'M14':('Hybrid-ITA inspired – separate score/weight consensus',True,True,False,False,.95,.05,True),
}

def prepare(df,id_col,call_col,beneficiary_col,cost_col,criteria,eligible_col,need_col):
    ids=df[id_col].astype(str).str.strip(); calls=df[call_col].map(normalise_call_code); ben=df[beneficiary_col].astype(str).str.strip()
    if df[[id_col,call_col,beneficiary_col]].isna().any().any() or ids.duplicated().any() or (ids=='').any() or (calls=='').any() or (ben=='').any(): raise ValueError('IDs must be unique; identifiers, calls and beneficiaries must be complete.')
    def flags(col):
        vals=df[col].astype(str).str.strip().str.lower(); mapping={'true':True,'false':False,'1':True,'0':False,'1.0':True,'0.0':False,'yes':True,'no':False,'pass':True,'fail':False}
        if not vals.isin(mapping).all(): raise ValueError(f'{col}: explicit binary flags required, no missing values')
        return vals.map(mapping).to_numpy(bool)
    x=df[criteria].apply(pd.to_numeric,errors='coerce').to_numpy(float); cost=pd.to_numeric(df[cost_col],errors='coerce').to_numpy(float)
    if not np.isfinite(x).all() or (x<0).any() or (x>10).any() or not np.isfinite(cost).all() or (cost<=0).any(): raise ValueError('Complete finite scores in [0,10] and positive costs required; no silent cleaning.')
    p=pd.DataFrame({'project_id':ids.to_numpy(),'call':calls.to_numpy(),'beneficiary':ben.to_numpy(),'requested_budget':cost,'eligible':flags(eligible_col),'disadvantaged':flags(need_col)})
    for j in range(len(criteria)):p[f'C{j+1}']=x[:,j]
    return p

def compare(p,weights,budgets,caps=None,methods=None,rounds=3,draws=20,stress_draws=30,uncertainty=1.5,discount=.85,policy=.25,equity_floor=0,seed=42,minimum_stress_feasibility=.95,top_n=3):
    w=np.asarray(weights,float); n=len(p); methods=list(DESIGNS if methods is None else methods); caps=caps or {}; budgets={normalise_call_code(k):float(v) for k,v in budgets.items()}
    if not (2<=rounds<=6 and 10<=draws<=200 and 10<=stress_draws<=200 and 0<=uncertainty<=5 and 0<discount<=1 and 0<=policy<=1 and 0<=equity_floor<1 and 0<=minimum_stress_feasibility<=1 and 0<=seed<2**32 and 1<=top_n<=len(DESIGNS)): raise ValueError('Invalid settings')
    if not n or n>3000 or not methods or len(set(methods))!=len(methods) or not set(methods)<=set(DESIGNS): raise ValueError('Select unique methods, 1–3000 projects')
    if len(w)<2 or len(w)>12 or not np.isfinite(w).all() or (w<0).any() or w.sum()<=0:raise ValueError('2–12 non-negative weights with positive sum required')
    if not set(p.call)<=set(budgets) or not all(np.isfinite(v) and v>=0 for v in budgets.values()) or sum(budgets.values())<=0 or not all(np.isfinite(v) and v>0 for v in caps.values()) or not set(caps)<=set(p.beneficiary):raise ValueError('Explicit finite call budgets and positive known beneficiary caps required')
    if (rounds-1)*draws*n*len(w)>20_000_000 or stress_draws*n*len(w)>10_000_000: raise ValueError('Reduce draws, rounds or project count for memory safety.')
    w=w/w.sum(); x=p[[f'C{i+1}' for i in range(len(w))]].to_numpy(float); cost=p.requested_budget.to_numpy(float); eligible=p.eligible.to_numpy(bool); need=p.disadvantaged.to_numpy(bool)
    rng=np.random.default_rng(seed); noise=rng.uniform(-1,1,(rounds-1,draws,n,len(w))); choices=rng.integers(0,len(w),(rounds-1,draws)); srng=np.random.default_rng(seed+1); stress_noise=srng.uniform(-uncertainty,uncertainty,(stress_draws,n,len(w))); stress_weights=srng.dirichlet(np.maximum(w*40,.001),size=stress_draws); stress_cost=cost*srng.uniform(.9,1.1,(stress_draws,n)); stress_util=np.einsum('snk,sk->sn',np.clip(x[None]+stress_noise,0,10),stress_weights)
    def solve(u,c,fi=(),fo=()): return solve_portfolio(p,u,call_budgets=budgets,beneficiary_caps=caps,costs=c,fixed_in=fi,fixed_out=fo,equity_floor=equity_floor)[0].astype(bool)
    def feasible(z,c):
        if (z & ~eligible).any():return False
        for k,b in budgets.items():
            if c[z & (p.call.to_numpy()==k)].sum()>b+1e-6*max(1,b):return False
        for k,b in caps.items():
            if c[z & (p.beneficiary.to_numpy()==k)].sum()>b+1e-6*max(1,b):return False
        return c[z & need].sum()+1e-6>=equity_floor*c[z].sum()
    oracle=np.array([stress_util[i]@solve(stress_util[i],stress_cost[i]) for i in range(stress_draws)]); base=x@w
    summaries=[]; rounds_out=[]; selections={}; portfolio=[]; stress=[]
    for m in methods:
        name,sc,cw,cut,pol,green,red,freeze=DESIGNS[m]; t=time.perf_counter(); fi=set(); fo=set(np.flatnonzero(~eligible)); factors=np.ones(n); decision=np.zeros(n,int); solves=0
        try:
            method_rounds=4 if m=='M04' else rounds
            for r in range(method_rounds):
                last=r==method_rounds-1; progress=r/(method_rounds-1); finalw=np.ones_like(w)/len(w) if m=='M13' else w
                # Published 2023 convergence starts with single-criterion optima. Joint experiments sample those vectors.
                vectors=converging_weight_sets(finalw,r+1,rounds) if cw else np.array([finalw]); unresolved=np.array([i not in fi and i not in fo for i in range(n)])
                if cut:factors[unresolved]=1-(1-discount)*progress
                c=cost*factors
                def utility(mat,ww):
                    u=mat@ww
                    strength=policy*progress if m=='M04' else policy
                    return (1-strength)*u+strength*mat[:,0] if pol else u
                if last or not (sc or cw):
                    z=solve(utility(x,finalw),c,sorted(fi),sorted(fo)); solves+=1; prob=z.astype(float); actual_round=r+1
                    rounds_out.extend({'method':m,'round':actual_round,'project_id':pid,'probability':float(v),'class':'Green' if v else 'Red'} for pid,v in zip(p.project_id,prob))
                    if m=='M04' and not last: continue
                    break
                simulations=draws if sc else len(vectors); counts=np.zeros(n)
                for j in range(simulations):
                    mat=np.clip(x+noise[r,j]*uncertainty*(1-progress),0,10) if sc else x
                    vec=vectors[choices[r,j]] if sc and cw else vectors[j] if cw else vectors[0]
                    counts+=solve(utility(mat,vec),c,sorted(fi),sorted(fo)); solves+=1
                prob=counts/simulations
                if m=='M14':
                    # Freeze only when both marginal trichotomies agree; joint frequencies are retained separately.
                    a=np.zeros(n); b=np.zeros(n)
                    for j in range(draws):
                        mat=np.clip(x+noise[r,j]*uncertainty*(1-progress),0,10)
                        a+=solve(utility(mat,finalw),c,sorted(fi),sorted(fo)); solves+=1
                    for vec in vectors:
                        b+=solve(utility(x,vec),c,sorted(fi),sorted(fo)); solves+=1
                    a/=draws; b/=len(vectors)
                    greenmask=(a>=green)&(b>=green); redmask=(a<=red)&(b<=red)
                    rounds_out.extend({'method':m,'round':r+1,'project_id':pid,'probability':float(v),'class':'Green' if g else 'Red' if d else 'Gray','score_probability':float(aa),'weight_probability':float(bb)} for pid,v,g,d,aa,bb in zip(p.project_id,prob,greenmask,redmask,a,b))
                else:
                    greenmask=prob>=green; redmask=prob<=red
                ng=set(np.flatnonzero(unresolved & greenmask)); nr=set(np.flatnonzero(unresolved & redmask))
                if freeze:fi|=ng;fo|=nr
                if m!='M14': rounds_out.extend({'method':m,'round':r+1,'project_id':pid,'probability':float(v),'class':'Green' if v>=green else 'Red' if v<=red else 'Gray'} for pid,v in zip(p.project_id,prob))
            if not feasible(z,c): raise ValueError('Final assigned-cost portfolio infeasible')
            selections[m]=z; original_feasible=feasible(z,cost); fs=[]; regrets=[]
            for i in range(stress_draws):
                f=feasible(z,stress_cost[i]); u=float(stress_util[i]@z); regret=float(max(0,oracle[i]-u)) if f else np.nan; fs.append(f);regrets.append(regret);stress.append({'method':m,'scenario':i,'feasible':f,'utility':u,'oracle_utility':oracle[i],'regret_if_feasible':regret})
            total=float(cost@z); eq=float(cost[z & need].sum()/total) if total else 0.; avg=float(np.nanmean(regrets)) if any(fs) else np.nan
            summaries.append({'method':m,'design':name,'status':'computed','selected':int(z.sum()),'original_cost':total,'assigned_cost':float(c@z),'original_feasible':original_feasible,'base_utility':float(base@z),'equity_share':eq,'stress_feasibility':float(np.mean(fs)),'mean_feasible_regret':avg,'seconds':time.perf_counter()-t,'solver_calls':solves})
            portfolio.extend({'method':m,'project_id':pid,'selected':bool(v),'original_cost':float(a),'assigned_cost':float(b)} for pid,v,a,b in zip(p.project_id,z,cost,c))
        except Exception as e:summaries.append({'method':m,'design':name,'status':'blocked: '+str(e),'seconds':time.perf_counter()-t,'solver_calls':solves})
    table=pd.DataFrame(summaries); table['decision']='Excluded / blocked'; table['pareto']=False
    good=table.index[(table.status=='computed') & table.get('original_feasible',pd.Series(False,index=table.index)).eq(True) & table.get('stress_feasibility',pd.Series(0,index=table.index)).ge(minimum_stress_feasibility) & table.get('selected',pd.Series(0,index=table.index)).gt(0)]
    for i in good:
        a=table.loc[i]; dominates=lambda b: b.base_utility>=a.base_utility and b.equity_share>=a.equity_share and b.stress_feasibility>=a.stress_feasibility and b.mean_feasible_regret<=a.mean_feasible_regret and (b.base_utility>a.base_utility or b.equity_share>a.equity_share or b.stress_feasibility>a.stress_feasibility or b.mean_feasible_regret<a.mean_feasible_regret)
        table.loc[i,'pareto']=not any(dominates(table.loc[j]) for j in good if j!=i); table.loc[i,'decision']='Non-dominated' if table.loc[i,'pareto'] else 'Dominated'
    finalists=table[table.pareto].sort_values(['stress_feasibility','mean_feasible_regret','base_utility','equity_share','method'],ascending=[False,True,False,False,True]).head(top_n).method.tolist()
    table.loc[table.method.isin(finalists),'decision']='Shortlisted (declared tie-break priority)'
    pairs=[]
    for a,b in itertools.combinations(selections,2):
        za,zb=selections[a],selections[b]; union=(za|zb).sum(); pairs.append({'method_a':a,'method_b':b,'jaccard':float((za&zb).sum()/union) if union else 1.,'only_a':int((za&~zb).sum()),'only_b':int((zb&~za).sum()),'both':int((za&zb).sum()),'both_shortlisted':a in finalists and b in finalists,'base_utility_difference_a_minus_b':float(base@za-base@zb),'original_cost_difference_a_minus_b':float(cost@za-cost@zb),'stress_both_feasible':sum(feasible(za,stress_cost[i]) and feasible(zb,stress_cost[i]) for i in range(stress_draws)),'mean_stress_utility_difference_a_minus_b':float(np.mean(stress_util@za-stress_util@zb))})
    settings={'weights':w.tolist(),'budgets':budgets,'caps':caps,'methods':methods,'rounds':rounds,'draws':draws,'stress_draws':stress_draws,'uncertainty':uncertainty,'discount':discount,'policy':policy,'equity_floor':equity_floor,'seed':seed,'stress_seed':seed+1,'min_stress_feasibility':minimum_stress_feasibility,'top_n':top_n,'finalists':finalists,'stress_cost_multiplier':[.9,1.1],'stress_weight_dirichlet_concentration':40,'selection_priority':'stress feasibility, mean feasible regret, base utility, equity, stable ID','note':'Shared synthetic stress scenarios, not observed out-of-sample data. No universal superiority claim.'}
    return {'summary':table,'rounds':pd.DataFrame(rounds_out),'portfolios':pd.DataFrame(portfolio),'stress':pd.DataFrame(stress),'pairwise':pd.DataFrame(pairs),'settings':settings}
