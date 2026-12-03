from datetime import date,timedelta
import pandas as pd
import streamlit as st
from scrooge import discovery,compare,FIELDS
from workbench_v6 import bundle

def scrooge_ui():
    st.header('Scrooge — publication economics'); st.caption('Find journals and special issues, then compare evidence-reviewed publication routes. No automatic claims about indexing, legitimacy, acceptance or cost.')
    topic=st.text_input('Paper topic / economics research keywords',key='scrooge_topic'); key=st.text_input('Brave Search API key (session only)',type='password',key='scrooge_key')
    budget=st.slider('Total publication budget (€)',0,4000,2000,50); start=st.date_input('Earliest submission',date.today()); end=st.date_input('Latest submission',date.today()+timedelta(days=180)); qs=st.multiselect('Quartiles',['Q1','Q2','Q3','Q4'],default=['Q1','Q2','Q3','Q4']); system=st.selectbox('Ranking system',['SCImago SJR','JCR']); rolling=st.checkbox('Include continuous submissions',True); quality=st.slider('Quartile importance vs scope fit',0.,1.,.5,.05)
    category=st.text_input('Comparable ranking category (optional exact match)'); yr=st.selectbox('Ranking year',['Any recent year',*range(date.today().year,date.today().year-4,-1)])
    n=st.slider('Candidate journals per search',1,10,5); price=st.number_input('Your Brave tariff (USD per 1,000 requests)',min_value=0.,value=5.,step=.5); st.caption(f'At most {1+2*n} Brave requests; estimated gross charge ${(1+2*n)*price/1000:.3f}, before credits. Crossref discovery is separate. Only search terms are transmitted.')
    if st.button('Discover journal and submission leads',disabled=not topic.strip() or not key):
        st.session_state.pop('scrooge_result',None)
        try: st.session_state['scrooge_result']=discovery(topic,key,n)
        except Exception as e: st.error(f'Discovery failed ({type(e).__name__}); check key/network and try again.')
    result=st.session_state.get('scrooge_result'); blank=pd.DataFrame([{k:'' for k in FIELDS}])
    if result is not None:
        leads,blank,errors,count=result; st.caption(f'Planned Brave requests: {count}; supplemental DOAJ records are discovery signals;  verify leads against official sites. Search results are not authoritative evidence.'); st.dataframe(leads,hide_index=True,column_config={'url':st.column_config.LinkColumn('Open source')});
        for e in errors:st.warning(e)
    st.subheader('Evidence review and cost–benefit table'); st.write('Enter one row per publication route. Open the publisher, indexing and deadline links yourself. Use official all-in EUR fees including mandatory extras/taxes; enter zero only if confirmed. Use a single ranking system, category and year for meaningful comparison. Review date YYYY-MM-DD. Scope fit 0–5 is your assessment, not an acceptance probability.')
    file=st.file_uploader('Optional reviewed journal CSV',type=['csv'],key='scrooge_csv')
    if file:
        try: blank=pd.read_csv(file,dtype=str,keep_default_na=False).reindex(columns=FIELDS,fill_value='')
        except Exception as e: st.error('Invalid CSV');return
    blank=blank.fillna('').astype(str)
    st.download_button('Download evidence worksheet',blank.to_csv(index=False),'scrooge_evidence.csv')
    edited=st.data_editor(blank,num_rows='dynamic',hide_index=True,key='scrooge_editor',use_container_width=True)
    try: ranked=compare(edited[edited.journal.str.strip().ne('')],budget,start,end,qs,rolling,system,quality_weight=quality,category=category or None,ranking_year=None if yr=='Any recent year' else yr)
    except ValueError as e: st.error(str(e));return
    if ranked.empty: return
    st.dataframe(ranked,hide_index=True,use_container_width=True); eligible=ranked[ranked.status.eq('Eligible – researcher reviewed')]; st.metric('Within verified-by-researcher filters',len(eligible)); st.caption('Benefit = weighted quartile preference + researcher scope fit. Pareto-efficient routes minimise total cost and maximise benefit. Zero-cost routes have no finite cost ratio; inspect separately. Pareto dominance is calculated within the same ranking category and year only. No acceptance or publication guarantee.')
    if not eligible.empty:
        import plotly.express as px
        st.plotly_chart(px.scatter(eligible,x='total_eur',y='benefit_index',hover_name='journal',color='pareto',labels={'total_eur':'All-in publication cost (€)','benefit_index':'Preference index (0–100)'}),use_container_width=True)
    st.download_button('Download reviewed shortlist and assumptions',bundle({'reviewed_routes':ranked},{'budget_eur':budget,'start':str(start),'end':str(end),'quartiles':qs,'ranking_system':system,'rolling':rolling,'quality_weight':quality,'ranking_category':category,'ranking_year':yr}), 'scrooge_shortlist.zip')
