import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DOCS = {
'Authorization review': 'Fictional policy: verify prior authorization requirements for the service and payer before submission. Missing authorization requires manual review; do not assume retroactive approval.',
'Eligibility verification': 'Fictional policy: confirm active coverage on date of service and reconcile member identifiers before billing.',
'Coding review': 'Fictional policy: validate procedure and diagnosis consistency, modifiers and documentation with a qualified coder. Never change codes solely to obtain payment.',
'Timely filing': 'Fictional policy: check the applicable payer contract for filing deadlines. Escalate claims approaching the deadline.',
'Denial appeals': 'Fictional policy: review the remittance reason, applicable contract, documentation and appeal deadline before submitting an appeal.',
'Coordination of benefits': 'Fictional policy: verify primary and secondary payer order and retain supporting documentation.',
'Duplicate claims': 'Fictional policy: compare service date, procedure and claim identifiers before resubmitting a claim.',
'Payment reconciliation': 'Fictional policy: compare allowed amounts and remittance against contract terms; route discrepancies for review.'}
FEATURES=['payer','service','amount','missing_auth','eligibility_issue','coding_flag','days_to_submit','prior_denials']

def build(n=60000):
    r=np.random.default_rng(42)
    d=pd.DataFrame({'claim_id':[f'SYN-{i:06}' for i in range(n)],'date':pd.Timestamp('2024-01-01')+pd.to_timedelta(r.integers(0,730,n),unit='D'),'payer':r.choice(['Plan A','Plan B','Plan C','Plan D'],n),'service':r.choice(['Inpatient','Outpatient','Imaging','Emergency','Professional'],n),'amount':r.lognormal(7,1,n).round(2),'missing_auth':r.binomial(1,.12,n),'eligibility_issue':r.binomial(1,.07,n),'coding_flag':r.binomial(1,.15,n),'days_to_submit':r.integers(1,100,n),'prior_denials':r.poisson(.7,n)})
    z=-3.3+1.8*d.missing_auth+1.5*d.eligibility_issue+1.1*d.coding_flag+.019*d.days_to_submit+.25*d.prior_denials+.35*(d.payer=='Plan C')+.15*np.log(d.amount/1000)
    d['denied']=r.binomial(1,1/(1+np.exp(-z)))
    d['allowed']= (d.amount*.65).round(2); d['paid']=np.where(d.denied==1,0,d.allowed)
    d['reason']=np.where(d.denied==0,'None',np.select([d.missing_auth==1,d.eligibility_issue==1,d.coding_flag==1,d.days_to_submit>75],['Authorization','Eligibility','Coding','Timely filing'],default='Other'))
    train=d[d.date<'2025-07-01']; test=d[d.date>='2025-07-01'].copy()
    cat=['payer','service']; num=[x for x in FEATURES if x not in cat]
    model=make_pipeline(ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore'),cat),('num',StandardScaler(),num)]),LogisticRegression(max_iter=500))
    model.fit(train[FEATURES],train.denied); test['risk']=model.predict_proba(test[FEATURES])[:,1]
    metrics={'train':len(train),'test':len(test),'auc':roc_auc_score(test.denied,test.risk),'ap':average_precision_score(test.denied,test.risk),'brier':brier_score_loss(test.denied,test.risk),'baseline':brier_score_loss(test.denied,np.full(len(test),train.denied.mean()))}
    return d,test,metrics

def retrieve(q):
    v=TfidfVectorizer(stop_words='english'); x=v.fit_transform(list(DOCS.values())+list(DOCS.keys())); scores=cosine_similarity(v.transform([q]),x[:len(DOCS)])[0]; return [(k,DOCS[k],float(scores[i])) for i,k in sorted(enumerate(DOCS),key=lambda a:scores[a[0]],reverse=True)[:3] if scores[i]>0]

def analyze(q,d):
    q=q.lower(); group=next((g for words,g in [(['reason','why'],'reason'),(['payer','plan'],'payer'),(['service','department'],'service')] if any(w in q for w in words)),None)
    if 'month' in q or 'trend' in q: d=d.assign(month=d.date.dt.to_period('M').astype(str)); group='month'
    if group is None: return None
    return d.groupby(group).agg(claims=('denied','size'),denials=('denied','sum'),denial_rate=('denied','mean'),allowed=('allowed','sum'),paid=('paid','sum')).reset_index()
