"""Frozen Makryvelios ITA dataset intake; no automatic research approvals."""
from pathlib import Path
import argparse, hashlib, json
import pandas as pd
import numpy as np

ID='Γραμμή αρχείου αιτήσεων'; BEN='Δικαιούχος για πλαφόν'; REG='Περιφέρεια'; CAT='Κατηγορία πλαφόν'; CALL='Πρόσκληση'; COST='Αιτούμενο ποσό €'; FLAG='Έλεγχος Φάσης Α'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read_source(folder):
    p=Path(folder); entries={}
    for line in (p/'SHA256SUMS.txt').read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():continue
        h,n=line.split(maxsplit=1); n=n.lstrip('*'); q=p/n
        if q.parent.resolve()!=p.resolve() or not q.is_file() or sha(q)!=h:raise ValueError('Checksum mismatch or unsafe source: '+n)
        if n in entries:raise ValueError('Duplicate manifest entry')
        entries[n]=h
    names=['ITA_MASTER_DATASET_v1.0.csv','ITA_BENEFICIARIES_v1.0.csv','ITA_CALL_BUDGETS_v1.0.csv','ITA_BENEFICIARY_CAPS_v1.0.csv','ITA_CRITERION_WEIGHTS_v1.0.csv']
    if not set(names)<=set(entries):raise ValueError('Missing required manifest records')
    f,b,c,k,w=[pd.read_csv(p/n,encoding='utf-8-sig') for n in names]
    if f[ID].isna().any() or f[ID].duplicated().any():raise ValueError('Invalid source project IDs')
    if b.duplicated(['Δικαιούχος',REG]).any() or k[CAT].duplicated().any() or c[CALL].duplicated().any():raise ValueError('Nonunique reference keys')
    candidate=f[[ID,BEN,REG,CAT,CALL,FLAG]].copy(); candidate['candidate_beneficiary_key']=candidate[BEN]+' | '+candidate[REG]
    ref=b[['Δικαιούχος',REG,CAT,'Πλαφόν €']].rename(columns={'Δικαιούχος':BEN,CAT:'reference_category','Πλαφόν €':'reference_cap_eur'})
    candidate=candidate.merge(ref,on=[BEN,REG],how='left',validate='many_to_one',sort=False)
    cap_map=k.set_index(CAT)['Πλαφόν €']; candidate['category_cap_eur']=candidate[CAT].map(cap_map)
    candidate['cap_resolved_candidate']=candidate['reference_cap_eur'].notna() & candidate['category_cap_eur'].notna() & (candidate['reference_category']==candidate[CAT]) & (candidate['reference_cap_eur']==candidate['category_cap_eur'])
    candidate['eligibility_approved']=pd.NA
    candidate['call_review_required']=candidate[FLAG].str.contains('Δεν αναγράφεται',na=False)
    candidate['historical_rejection_do_not_use']=candidate[FLAG].str.contains('Απόρριψη στο αρχείο',na=False)
    report={'source_manifest_entries':len(entries),'source_hashes':entries,'rows':len(f),'fields':len(f.columns),'unique_project_ids':int(f[ID].nunique()),'call_count':int(c[CALL].nunique()),'total_recorded_budget_eur':float(c['Προϋπολογισμός €'].sum()),'beneficiary_labels':int(f[BEN].nunique()),'candidate_region_keys':int(candidate['candidate_beneficiary_key'].nunique()),'candidate_cap_unresolved_projects':int((~candidate['cap_resolved_candidate']).sum()),'candidate_cap_unresolved_keys':int(candidate.loc[~candidate['cap_resolved_candidate'],'candidate_beneficiary_key'].nunique()),'historical_rejection_flags':int(candidate['historical_rejection_do_not_use'].sum()),'call_review_flags':int(candidate['call_review_required'].sum()),'ambiguous_names':b.loc[b['Δικαιούχος'].duplicated(keep=False),['Δικαιούχος',REG,CAT,'Πλαφόν €']].to_dict('records'),'source_active_weights':w['Ενεργό βάρος'].tolist(),'weight_sum':float(w['Ενεργό βάρος'].sum()),'status':'REVIEW_REQUIRED; no approved eligibility or cap identity inferred','source_limitations':['Reconstructed scores, not official assessments','209 aggregate respondents, not respondent microdata','2,929 rows vs 2,928 in draft articles','FIFO timestamps and independent committee evaluations absent','No verified legal caps or approved eligibility supplied']}
    return f,candidate,c,k,w,report

def review_template(candidate,calls,w,report):
    caps={}
    for key,g in candidate.groupby('candidate_beneficiary_key'):
        caps[str(key)]=float(g.reference_cap_eur.iloc[0]) if g.cap_resolved_candidate.all() and g.reference_cap_eur.nunique()==1 else None
    return {'master_sha256':report['source_hashes']['ITA_MASTER_DATASET_v1.0.csv'],'reviewer':'','review_note':'','confirm_candidate_region_keys':False,'cap_by_key':caps,'eligibility_by_project_id':{str(i):None for i in candidate[ID]},'call_review_by_project_id':{str(i):None for i in candidate.loc[candidate.call_review_required,ID]},'budgets':{str(k):float(v) for k,v in zip(calls[CALL],calls['Προϋπολογισμός €'])},'weights':w['Ενεργό βάρος'].tolist(),'score_floor':None,'time_limit':None,'max_solves':None,'evidence_mode':'reconstructed'}

def prepare_reviewed(folder,review):
    import ita_advanced as ia
    f,c,call,_,w,r=read_source(folder);t=review_template(c,call,w,r)
    ia.need(set(review)==set(t) and review['master_sha256']==t['master_sha256'],'Review must match exact frozen source and template fields')
    ia.need(review['confirm_candidate_region_keys'] is True and isinstance(review['reviewer'],str) and review['reviewer'].strip() and isinstance(review['review_note'],str) and review['review_note'].strip(),'Explicit reviewer and identity/scope decision required; this is not native Gate approval')
    eligible=review['eligibility_by_project_id']; caps=review['cap_by_key']; cr=review['call_review_by_project_id']
    ia.need(set(eligible)==set(t['eligibility_by_project_id']) and all(type(v) is int and v in (0,1) for v in eligible.values()),'Every original project needs explicit binary eligibility')
    ia.need(set(caps)==set(t['cap_by_key']),'Every candidate beneficiary key needs an explicit cap')
    ia.need(set(cr)==set(t['call_review_by_project_id']),'Explicit decisions for every flagged call mapping')
    ia.need(set(review['budgets'])==set(t['budgets']),'Every source call needs an explicit budget')
    out=f.merge(c[[ID,'candidate_beneficiary_key']],on=ID,how='left',validate='one_to_one',sort=False);out['reviewed_eligible']=out[ID].astype(str).map(eligible).astype(int);out['reviewed_call']=out[CALL]
    for pid,value in cr.items():
        mask=out[ID].astype(str)==pid
        if value is None:ia.need(eligible[pid]==0,'An unresolved call must be explicitly excluded from eligibility')
        else:ia.need(value in review['budgets'],'Reviewed call outside recorded call universe');out.loc[mask,'reviewed_call']=value
    # Null caps are not converted to zero silently. Reviewer may explicitly enter zero
    # only as an exclusion constraint with every affected project ineligible.
    for key,value in caps.items():
        ia.num(value,'reviewed cap',0)
        if t['cap_by_key'][key] is None and value==0:ia.need(not out.loc[out.candidate_beneficiary_key==key,'reviewed_eligible'].any(),'Unresolved zero cap requires explicit exclusion of every affected project')
    common={'id':ID,'call':'reviewed_call','beneficiary':'candidate_beneficiary_key','cost':COST,'criteria':['C'+str(i) for i in range(1,7)],'eligible':'reviewed_eligible','weights':review['weights'],'budgets':review['budgets'],'caps':caps,'score_floor':review['score_floor'],'time_limit':review['time_limit'],'max_solves':review['max_solves'],'evidence_mode':review['evidence_mode'],'approval_note':review['reviewer']+': '+review['review_note']+' | Reconstructed scores; never official committee assessments. Input review does not replace pipeline approval.'}
    ia.need(common['evidence_mode'] in ('reconstructed','assumption_based'),'Frozen source is reconstructed or assumption-based, not observed official assessment or synthetic');ia.Model(out,common)
    return out.drop(columns=[FLAG,"Πρωτόκολλο"],errors="ignore"),common

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('source_folder');a.add_argument('output_folder');a.add_argument('--review',help='Explicitly completed input review JSON; creates derived data, not a Gate approval');v=a.parse_args();out=Path(v.output_folder)
    _,candidate,calls,_,w,report=read_source(v.source_folder)
    if v.review:
        reviewed=json.loads(Path(v.review).read_text(encoding='utf-8-sig'));frame,common=prepare_reviewed(v.source_folder,reviewed);out.mkdir(parents=True,exist_ok=False);frame.to_csv(out/'reviewed_ita_projects.csv',index=False,encoding='utf-8-sig');(out/'common_mapping.json').write_text(json.dumps(common,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');(out/'review_record.json').write_text(json.dumps(reviewed,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');print('Derived input prepared. Native researcher approval still required; source unchanged.')
    else:
        out.mkdir(parents=True,exist_ok=False);candidate.to_csv(out/'review_required.csv',index=False,encoding='utf-8-sig');(out/'intake_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');(out/'input_review_template.json').write_text(json.dumps(review_template(candidate,calls,w,report),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');print(json.dumps({k:v for k,v in report.items() if k!='source_hashes'},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
