import json, hashlib
import pandas as pd
import streamlit as st
from ita_comparative import DESIGNS,prepare,compare
from workbench_v6 import frame_hash,bundle

def ita_comparative_ui(df):
    st.header('ITA comparative laboratory'); st.caption('15 configurations, common native HiGHS solver, common inputs and stress scenarios. M01–M03 are generalised literature mechanisms, M04–M05 draft-inspired, other routes experimental controls. Not 15 published author methods.')
    st.markdown('References: [2013 ITA](https://doi.org/10.1504/IJMCDM.2013.052474) · [2021 score uncertainty](https://doi.org/10.1016/j.ejor.2020.09.051) · [2023 converging weights](https://doi.org/10.1007/s12351-023-00785-7).')
    if df.empty: st.info('Upload a project dataset first.');return
    cols=list(df.columns); select=lambda name:st.selectbox(name,[None]+cols,key='italab_'+name)
    idc=select('Unique project ID'); call=select('Call identifier'); ben=select('Beneficiary ID'); cost=select('Original requested cost'); elig=select('Eligibility flag (0/1)'); need=select('Disadvantage flag (0/1)'); crit=st.multiselect('Prevalidated criteria in order (C1 = need if policy variants used)',cols,key='italab_criteria',max_selections=12)
    if None in [idc,call,ben,cost,elig,need] or len(crit)<2:return
    if len(set([idc,call,ben,cost,elig,need,*crit]))!=6+len(crit):st.error('Use distinct mapped columns.');return
    weights=[st.number_input(f'Weight — {c}',min_value=0.,value=1.,key='italab_weight_'+str(i)) for i,c in enumerate(crit)]
    try:p=prepare(df,idc,call,ben,cost,crit,elig,need)
    except ValueError as e:st.error(str(e));return
    calls=sorted(p.call.unique()); initial=pd.DataFrame({'call':calls,'budget':[0.]*len(calls)}); bd=st.data_editor(initial,disabled=['call'],hide_index=True,key='italab_budgets'); caps_file=st.file_uploader('Optional beneficiary caps CSV: beneficiary,cap',type=['csv'],key='italab_caps');caps={}
    if caps_file:
        try:
            cap_df=pd.read_csv(caps_file,dtype={'beneficiary':str}); assert not cap_df.beneficiary.duplicated().any();caps=dict(zip(cap_df.beneficiary,cap_df.cap.astype(float)))
        except Exception:st.error('Invalid caps CSV');return
    methods=st.multiselect('Methods to compare',list(DESIGNS),default=list(DESIGNS),format_func=lambda m:m+' · '+DESIGNS[m][0]); rounds=st.slider('Rounds',2,6,3); draws=st.slider('Training simulations per round',10,200,20,10); stress=st.slider('Shared independent stress draws',10,200,30,10); u=st.slider('Initial score uncertainty (± points)',0.,5.,1.5,.1); discount=st.slider('Final grey budget factor (assigned / original)',.5,1.,.85,.01); policy=st.slider('C1 policy strength',0.,1.,.25,.05); floor=st.slider('Common minimum disadvantaged funding share',0.,.95,0.,.05); seed=st.number_input('Random seed',0,2**32-1,42); threshold=st.slider('Minimum stress feasibility for shortlist',0.,1.,.95,.05); top=st.slider('Maximum shortlisted methods',1,len(DESIGNS),3); st.caption('Common stress: independent uniform score perturbations; Dirichlet weights; costs ±10%; same original-cost test and oracle for all. Shortlist uses feasibility, Pareto dominance and declared tie-break order. This is not a proof of universal superiority.')
    config=dict(weights=weights,budgets=dict(zip(bd.call,bd.budget)),caps=caps,methods=methods,rounds=rounds,draws=draws,stress_draws=stress,uncertainty=u,discount=discount,policy=policy,equity_floor=floor,seed=int(seed),minimum_stress_feasibility=threshold,top_n=top); sig=hashlib.sha256((frame_hash(p)+json.dumps(config,sort_keys=True)).encode()).hexdigest()
    st.warning('Large portfolios can take substantial time: multiple exact MILP solves. Begin with a small subset and low draws; no hard solver timeout in the inherited native solver. Grey budget reductions require real authorisation and are separately checked against original costs.')
    confirm=st.checkbox('I approve the mappings, common budgets/caps, weight interpretation, uncertainty assumptions and selection rule',key='italab_approval')
    if st.button('Run comparative laboratory',disabled=not confirm or not methods):
        st.session_state.pop('italab_result',None)
        try:
            with st.spinner('Solving common portfolio experiments...'): result=compare(p,**config)
            st.session_state['italab_result']=(sig,result)
        except Exception as e:st.error(str(e))
    saved=st.session_state.get('italab_result')
    if not saved or saved[0]!=sig:return
    res=saved[1]; st.subheader('Common comparison and elimination'); st.dataframe(res['summary'],hide_index=True); st.write('Shortlist:',', '.join(res['settings']['finalists']) or 'None meets declared thresholds'); st.subheader('Pairwise portfolio overlap (including finalists)'); st.dataframe(res['pairwise'],hide_index=True); st.subheader('Round-by-round classifications');st.dataframe(res['rounds'],hide_index=True); st.subheader('Independent stress scenarios');st.dataframe(res['stress'],hide_index=True)
    if not res['summary'].empty and 'base_utility' in res['summary']:
        import plotly.express as px
        st.plotly_chart(px.scatter(res['summary'].query("status == 'computed'"),x='stress_feasibility',y='base_utility',color='decision',hover_name='method'),use_container_width=True)
    tables={k:v for k,v in res.items() if isinstance(v,pd.DataFrame)};tables['mapped_projects']=p
    st.download_button('Download comparison evidence ZIP (private)',bundle(tables,res['settings']|{'input_sha256':frame_hash(p),'criteria':crit}), 'ita_comparative_evidence.zip')
