"""Independent repeat-solves by variable permutation; no inferred scientific input."""
import numpy as np
import ita_advanced as ia

def permutation_audit(frame, common, repetitions, seed, tolerance=1e-7):
    if type(repetitions) is not int or repetitions<2 or type(seed) is not int or not 0<=seed<2**32 or tolerance<=0:raise ValueError('Explicit repetitions, seed and positive tolerance required')
    rng=np.random.default_rng(seed); original=ia.Model(frame,common); n=original.n; selections=[]; objectives=[];logs=[]
    for i in range(repetitions):
        order=np.arange(n) if i==0 else rng.permutation(n);m=ia.Model(frame.iloc[order],common); x=m.solve(); y=np.zeros(n,bool);y[order]=x;selections.append(y);objectives.append(float(original.s@y));logs.append(m.logs[-1])
    X=np.stack(selections); spread=max(objectives)-min(objectives); noise=int((X!=X[0]).any(0).sum());return {'repetitions':repetitions,'seed':seed,'objective_tolerance':tolerance,'objective_spread':spread,'objective_agreement':spread<=tolerance,'decision_noise_projects':noise,'objectives':objectives,'solver_logs':logs,'note':'Repeat-solve diagnostic only; not a certificate of uniqueness or all-optima stability.'}
