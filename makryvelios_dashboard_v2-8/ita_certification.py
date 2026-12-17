"""Numerical stability and conservative evidence classes for ITA.
A fixed portfolio is not an all-optima certificate; alternative-optimum checks
are required. Statistical bounds require independently specified holdout draws.
"""
import numpy as np
from scipy.stats import beta, rankdata

def flip_bound(flips, trials, alpha=.05):
    if type(trials) is not int or type(flips) is not int or not 0<=flips<=trials or trials<=0 or not 0<alpha<1:raise ValueError('Valid independent trial counts and alpha required')
    return 1. if flips==trials else float(beta.ppf(1-alpha,flips+1,trials-flips))

def holdout_certificate(reference,holdout,alpha=.05,delta=.05,independent=False):
    r=np.asarray(reference);x=np.asarray(holdout)
    if r.ndim!=1 or x.ndim!=2 or x.shape[1]!=len(r) or len(x)==0 or not np.isin(r,[0,1]).all() or not np.isin(x,[0,1]).all() or not 0<delta<1:raise ValueError('Invalid fixed-reference holdout design')
    counts=(x!=r).sum(0); bounds=[flip_bound(int(k),len(x),alpha) for k in counts]
    return {'flips':counts.tolist(),'upper_bounds':bounds if independent else [None]*len(r),'class':['B' if independent and p<=delta else 'C' for p in bounds],'note':'Pointwise bounds only; reference fixed before independent holdout; no simultaneous guarantee.' if independent else 'No independence asserted; provisional only.'}

def gini(x):
    x=np.sort(np.asarray(x,float)); n=len(x)
    return float((2*np.arange(1,n+1)-n-1)@x/(n*x.sum())) if n and x.sum()>0 else None

def equity(m,x,need,category):
    requested=np.bincount(m.bidx,weights=m.cost,minlength=m.nb);funded=np.bincount(m.bidx,weights=m.cost*x,minlength=m.nb);rates=funded/requested
    # Beneficiary-level need must be consistent across project rows.
    bneed=[];bc=[]
    for i in range(m.nb):
        n=np.unique(need[m.bidx==i]);c=np.unique(category[m.bidx==i])
        if len(n)!=1 or len(c)!=1: return {'status':'not_computable','reason':'Need and category must each be constant per beneficiary; no silent aggregation'}
        bneed.append(n[0]);bc.append(c[0])
    bneed=np.array(bneed);bc=np.array(bc);mu=funded.mean();q=np.quantile(bneed,[.2,.8]);lo=float(rates[bneed<=q[0]].mean());hi=float(rates[bneed>=q[1]].mean());r=(rankdata(bneed,method='average')-.5)/m.nb
    if mu>0:
        y=funded/mu; positive=y>0; th=float((y[positive]*np.log(y[positive])).sum()/len(y));bt=0.
        for k in np.unique(bc):
            v=y[bc==k].mean()
            if v>0:bt+=float((bc==k).mean()*v*np.log(v))
        ci=float(2*np.mean((funded-mu)*(r-r.mean()))/mu)
    else:th=bt=ci=None
    return {'status':'computed','gini_funding':gini(funded),'gini_amount_success_rate':gini(rates),'concentration_index_need':ci,'top_need_success_rate':hi,'bottom_need_success_rate':lo,'top_bottom_ratio':hi/lo if lo>0 else None,'theil':th,'theil_between_category_share':bt/th if th is not None and th>0 else None,'zero_funding_beneficiaries':int((funded==0).sum()),'note':'Amount success rates, not project count or per-capita funding. Tied quintile boundaries may overlap.'}
