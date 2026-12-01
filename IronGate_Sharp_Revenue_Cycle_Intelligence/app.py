import streamlit as st
import pandas as pd
from engine import build,retrieve,analyze
st.set_page_config(page_title='IronGate | Revenue Cycle Intelligence',layout='wide')
@st.cache_data
def load(): return build()
d,test,m=load()
st.title('Revenue Cycle Intelligence')
st.caption('Prepared for Sharp HealthCare | IronGate Data Solutions LLC | Independent demonstration')
st.info('Synthetic claims only. No Sharp patient data or live Snowflake connection. Cortex capabilities are simulated.')
page=st.sidebar.radio('Explore',['Executive Overview','Ask Your Data','Ask Your Knowledge','Predictive Intelligence','AI Revenue Cycle Copilot','Technology & Value'])
payers=st.sidebar.multiselect('Payers',sorted(d.payer.unique()),default=sorted(d.payer.unique()))
f=d[d.payer.isin(payers)]; t=test[test.payer.isin(payers)]
if f.empty: st.warning('Select at least one payer.'); st.stop()
def table(q):
    a=analyze(q,f)
    if a is None: st.warning('Supported topics: payer, service, denial reason, monthly trend.')
    else: st.dataframe(a.style.format({'denial_rate':'{:.1%}','allowed':'${:,.0f}','paid':'${:,.0f}'}),use_container_width=True)
def knowledge(q):
    hits=retrieve(q)
    if not hits: st.warning('No matching fictional policy found.')
    for title,body,score in hits: st.markdown(f'**{title}** · relevance {score:.2f}'); st.write(body)
if page=='Executive Overview':
    a,b,c,e=st.columns(4); a.metric('Claims',f'{len(f):,}'); b.metric('Denial rate',f'{f.denied.mean():.1%}'); c.metric('Paid',f'${f.paid.sum():,.0f}'); e.metric('Denied allowed amount',f'${f.loc[f.denied==1,"allowed"].sum():,.0f}')
    st.subheader('Monthly denial rate'); st.line_chart(f.groupby(f.date.dt.to_period('M').astype(str)).denied.mean()); st.subheader('Payer performance'); table('payer')
elif page=='Ask Your Data':
    q=st.text_input('Ask a question','Show denial rates by payer'); table(q)
elif page=='Ask Your Knowledge':
    q=st.text_input('Search fictional payer policies','missing authorization'); knowledge(q)
elif page=='Predictive Intelligence':
    st.subheader('Pre-submission denial risk | temporal holdout'); a,b,c=st.columns(3); a.metric('ROC AUC',f'{m["auc"]:.3f}'); b.metric('Average precision',f'{m["ap"]:.3f}'); c.metric('Brier score',f'{m["brier"]:.3f}'); st.caption(f'Trained on {m["train"]:,} earlier claims; evaluated on {m["test"]:,} later claims. Synthetic outcomes only.')
    threshold=st.slider('Risk threshold',0.,1.,.5,.05); flagged=t[t.risk>=threshold]; st.metric('Claims flagged for review',len(flagged)); st.metric('Observed denial rate among flagged',f'{flagged.denied.mean():.1%}' if len(flagged) else 'N/A'); st.dataframe(flagged.sort_values('risk',ascending=False)[['claim_id','payer','service','amount','risk']].head(100)); st.caption('Illustrative retrospective queue; not a live clinical or billing decision tool.')
elif page=='AI Revenue Cycle Copilot':
    q=st.text_input('Investigate','Denial reasons and authorization policy'); table(q); st.subheader('Relevant fictional guidance'); knowledge(q); st.subheader('Highest-risk held-out claims'); st.dataframe(t.nlargest(10,'risk')[['claim_id','payer','service','risk']]); st.caption('Deterministic orchestration; no generative AI or autonomous actions.')
else:
    st.header('Bring AI to your data. Not your data to AI.'); st.write('Save time. Reduce costs. Minimize security risks.'); st.table(pd.DataFrame({'Demo':['Keyword analytics','TF-IDF retrieval','Logistic regression','Rule-based orchestration','Streamlit'],'Proposed Snowflake implementation':['Cortex Analyst','Cortex Search','Snowpark ML','Cortex Agents','Streamlit in Snowflake']})); st.subheader('Illustrative annual value scenario'); volume=st.number_input('Annual claims',min_value=0,value=100000); rate=st.slider('Denial rate (%)',0,100,15)/100; reduction=st.slider('Relative denial reduction (%)',0,100,10)/100; value=st.number_input('Net value per avoided denial ($)',min_value=0,value=100); st.metric('Illustrative gross annual value',f'${volume*rate*reduction*value:,.0f}'); st.caption('Assumptions only; excludes implementation costs and does not predict actual savings.')
