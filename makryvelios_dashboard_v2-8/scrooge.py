"""Journal discovery and evidence-gated cost/value comparison; no LLM or automatic submission."""
from datetime import date, datetime, timezone
import math, re
from urllib.parse import urlparse
import pandas as pd
import requests

PAGE='26. Scrooge / publication economics'
FIELDS=['journal','issn','route','quartile','rank_system','rank_year','rank_category','rank_url','publisher_url','fees_url','deadline_url','identity_reviewed','peer_review_checked','all_fees_confirmed','apc_eur','other_eur','tax_eur','deadline_type','deadline','scope_fit','reviewed_date','doaj_status','doaj_url']

def discovery(topic,key,max_journals=5,session=None):
    """Crossref candidate discovery and targeted Brave search. No snippet is a verified fact."""
    if not topic.strip() or not key or not 1<=max_journals<=10: raise ValueError('Enter topic, Brave key, and 1–10 candidates.')
    s=session or requests.Session()
    r=s.get('https://api.crossref.org/works',params={'query.bibliographic':topic,'filter':'type:journal-article','rows':min(100,max_journals*10),'select':'container-title,ISSN,publisher'},timeout=20); r.raise_for_status()
    journals={}
    for w in r.json()['message']['items']:
        name=next(iter(w.get('container-title') or []),''); issn=next(iter(w.get('ISSN') or []),'')
        if name: journals.setdefault((name,issn),w.get('publisher',''))
    queries=[(topic,'','topic CFP',topic+' journal special issue call for papers submission deadline publication fees')]
    for (name,issn),pub in list(journals.items())[:max_journals]:
        queries.extend([(name,issn,'fees and calls',f'"{name}" {pub} author fees APC publication charges submission deadline call for papers'),(name,issn,'indexing',f'"{name}" {issn} SCImago quartile journal ranking subject category')])
    leads=[]; errors=[]
    for name,issn,kind,q in queries:
        try:
            r=s.get('https://api.search.brave.com/res/v1/web/search',headers={'X-Subscription-Token':key,'Accept':'application/json'},params={'q':q,'count':10,'text_decorations':False},timeout=15,allow_redirects=False)
            if r.status_code>=400: errors.append(f'{name}: Brave HTTP {r.status_code}'); continue
            for x in r.json().get('web',{}).get('results',[]):
                leads.append({'journal_or_topic':name,'issn':issn,'search_type':kind,'title':x.get('title',''),'url':x.get('url',''),'snippet':x.get('description',''),'status':'Unverified lead','retrieved_utc':datetime.now(timezone.utc).isoformat()})
        except (requests.RequestException,ValueError,TypeError): errors.append(f'{name}: search unavailable')
    candidates=[]
    for name,issn in list(journals)[:max_journals]:
        entry=dict.fromkeys(FIELDS,'')|{'journal':name,'issn':issn,'route':'standard','identity_reviewed':False,'peer_review_checked':False,'all_fees_confirmed':False,'deadline_type':'unknown','doaj_status':'Not checked'}
        # DOAJ is a supplementary signal, not a proof of peer review or a requirement for hybrid journals.
        if re.fullmatch(r'\d{4}-\d{3}[\dXx]',issn):
            try:
                d=s.get('https://doaj.org/api/v4/search/journals/issn:'+issn,params={'pageSize':1},timeout=6); d.raise_for_status(); found=d.json().get('results',[])
                entry['doaj_status']='Record found for ISSN; verify title' if found else 'No DOAJ record found'; entry['doaj_url']='https://doaj.org/toc/'+issn if found else ''
            except (requests.RequestException,ValueError,TypeError,KeyError):entry['doaj_status']='Lookup unavailable'
        candidates.append(entry)
    return pd.DataFrame(leads,columns=['journal_or_topic','issn','search_type','title','url','snippet','status','retrieved_utc']),pd.DataFrame(candidates,columns=FIELDS),errors,len(queries)

def _url(v):
    p=urlparse(str(v)); return p.scheme in ('http','https') and bool(p.hostname) and not p.username and not p.password

def _yes(v): return str(v).strip().lower() in ('true','1','yes')
def _number(v):
    try:
        n=float(v); return n if math.isfinite(n) and n>=0 else None
    except (ValueError,TypeError): return None

def _date(v):
    try: return date.fromisoformat(str(v)[:10])
    except (ValueError,TypeError): return None

def compare(rows,budget=2000,start=None,end=None,quartiles=('Q1','Q2','Q3','Q4'),allow_rolling=True,rank_system='SCImago SJR',today=None,quality_weight=.5,category=None,ranking_year=None):
    today=today or date.today(); start=start or today; end=end or date(today.year+1,today.month,1)
    if not 0<=budget<=4000 or end<start or not 0<=quality_weight<=1: raise ValueError('Invalid budget, dates or preference.')
    out=[]
    for x in rows.to_dict('records'):
        r=dict(x); reasons=[]
        q=str(x.get('quartile','')).upper().strip(); r['quartile']=q
        yr=_number(x.get('rank_year')); fit=_number(x.get('scope_fit')); reviewed=_date(x.get('reviewed_date'))
        if not (_yes(x.get('identity_reviewed')) and _yes(x.get('peer_review_checked')) and _url(x.get('publisher_url')) and re.fullmatch(r'\d{4}-\d{3}[\dXx]',str(x.get('issn','')))): reasons.append('Identity/peer review evidence incomplete')
        if q not in ('Q1','Q2','Q3','Q4') or x.get('rank_system')!=rank_system or yr is None or yr!=int(yr) or not today.year-3<=yr<=today.year or not str(x.get('rank_category','')).strip() or not _url(x.get('rank_url')): reasons.append('Ranking evidence incomplete or incompatible')
        elif q not in quartiles: reasons.append('Quartile outside selection')
        if category and str(x.get('rank_category','')).strip().casefold()!=category.strip().casefold(): reasons.append('Ranking category outside selection')
        if ranking_year is not None and yr!=ranking_year: reasons.append('Ranking year outside selection')
        fees=[_number(x.get(k)) for k in ('apc_eur','other_eur','tax_eur')]; total=sum(fees) if all(v is not None for v in fees) else None
        if total is None or not _yes(x.get('all_fees_confirmed')) or not _url(x.get('fees_url')): reasons.append('Total fee not confirmed')
        elif total>budget: reasons.append('Over budget')
        dt=_date(x.get('deadline')); typ=x.get('deadline_type')
        if not _url(x.get('deadline_url')): reasons.append('Submission evidence incomplete')
        elif typ=='rolling':
            if not allow_rolling or end<today: reasons.append('Rolling submissions excluded')
        elif typ=='fixed' and dt:
            if not max(start,today)<=dt<=end: reasons.append('Deadline outside window')
        else: reasons.append('Deadline unknown')
        if not reviewed or not 0<=(today-reviewed).days<=90: reasons.append('Evidence review date missing/stale')
        if fit is None or fit>5: reasons.append('Scope fit missing (0–5)')
        benefit=(quality_weight*(5-int(q[1]))/4+(1-quality_weight)*fit/5)*100 if q in ('Q1','Q2','Q3','Q4') and fit is not None and fit<=5 else None
        r.update(total_eur=total,benefit_index=benefit,benefit_per_1000_eur=(benefit*1000/total if benefit is not None and total and not reasons else None),status='Eligible – researcher reviewed' if not reasons else 'Needs review / excluded',reason='; '.join(reasons),pareto=False)
        out.append(r)
    df=pd.DataFrame(out)
    if df.empty: return df
    ok=df.index[df.status.eq('Eligible – researcher reviewed')]
    for i in ok:
        a=df.loc[i]; df.loc[i,'pareto']=not any(df.loc[j,'total_eur']<=a.total_eur and df.loc[j,'benefit_index']>=a.benefit_index and (df.loc[j,'total_eur']<a.total_eur or df.loc[j,'benefit_index']>a.benefit_index) for j in ok if j!=i and str(df.loc[j,'rank_category']).strip().casefold()==str(a.rank_category).strip().casefold() and str(df.loc[j,'rank_year'])==str(a.rank_year))
    return df.sort_values(['pareto','benefit_index','total_eur'],ascending=[False,False,True],na_position='last')
