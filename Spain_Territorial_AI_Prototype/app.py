"""Spain Territorial AI Explorer — SDG 11 academic prototype."""
from pathlib import Path
import unicodedata
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='Spain Territorial AI Explorer',page_icon='🏘️',layout='wide')
@st.cache_data
def get_data():
    return pd.read_csv(ROOT/'data/municipalities.csv',dtype={'ine_code':str,'province_code':str})
@st.cache_resource
def get_model():
    return joblib.load(ROOT/'models/population_growth_rf.joblib')

def fmt(v,digits=1,suffix=''):
    return f'{v:,.{digits}f}{suffix}' if pd.notna(v) else 'Not available'

def predict_for_row(row,artifact):
    values=pd.DataFrame([{name:row[name] for name in artifact['features']}])
    return float(artifact['model'].predict(values)[0])

try:
    df=get_data();artifact=get_model()
except Exception as exc:
    st.error(f'Unable to load local data/model: {exc}');st.stop()

st.title('🏘️ Spain Territorial AI Explorer')
st.caption('SDG 11 · Sustainable Cities and Communities | Academic research prototype')
st.info('**Historical backtest, not a future forecast.** The AI uses population information available by 2015 to estimate 2015–2025 growth. Rental and economic indicators are descriptive 2024–2025 context and are NOT inputs to the trained model.')

page=st.sidebar.radio('Explore', ['Municipality AI estimate','Compare municipalities','Territorial screening','Territorial rebalancing planner','Model evaluation','Methods and ethics'])
valid=df.loc[(df.pop2015>0)&df.actual_growth_2015_2025_pct.notna()].copy()
def search_alias(name):
    name = str(name)
    plain = ''.join(ch for ch in unicodedata.normalize('NFKD', name) if not unicodedata.combining(ch))
    return f' ({plain})' if plain.lower() != name.lower() else ''

valid['choice']=(valid['municipality'].fillna('Unnamed municipality')
    +valid['municipality'].fillna('').map(search_alias)
    +' · '+valid['province_code'].fillna('??')+' · '+valid['ine_code'])
valid=valid.sort_values(['municipality','ine_code'])

if page=='Municipality AI estimate':
    st.header('Municipality AI estimate')
    selected=st.selectbox('Select municipality',valid['choice'].tolist(),index=0)
    row=valid.loc[valid.choice==selected].iloc[0]
    prediction=predict_for_row(row,artifact)
    a,b,c=st.columns(3)
    a.metric('AI-estimated growth (2015–2025)',fmt(prediction,1,'%'))
    b.metric('Observed growth (2015–2025)',fmt(row.actual_growth_2015_2025_pct,1,'%'))
    c.metric('Absolute prediction error',fmt(abs(prediction-row.actual_growth_2015_2025_pct),1,' pp'))
    st.subheader('Historical population')
    history=pd.DataFrame({'Year':[1996,2005,2010,2015,2025],'Population':[row[f'pop{y}'] for y in [1996,2005,2010,2015,2025]]}).dropna()
    st.line_chart(history.set_index('Year'))
    st.subheader('Territorial context (not AI predictors)')
    c1,c2,c3,c4=st.columns(4)
    c1.metric('Median rent 2024',fmt(row.rent_2024_eur_m2,2,' EUR/m²'))
    c2.metric('Industry workers share 2025',fmt(row.industry_share_2025,1,'%'))
    c3.metric('Total workers 2025',fmt(row.total_workers_2025,0))
    c4.metric('Population density 2025',fmt(row.density_2025,1))
    st.caption('This model estimates a historical outcome. The observed outcome is displayed for transparent comparison; it was not supplied as a prediction input.')

elif page=='Compare municipalities':
    st.header('Compare municipalities')
    options=st.multiselect('Choose 2–5 municipalities',valid['choice'].tolist(),default=valid['choice'].head(2).tolist(),max_selections=5)
    if options:
        chosen=valid[valid.choice.isin(options)].copy()
        chosen['AI-estimated growth (%)']=[predict_for_row(r,artifact) for _,r in chosen.iterrows()]
        comparison = chosen[['choice','municipality','province_code','pop2015','pop2025','actual_growth_2015_2025_pct','AI-estimated growth (%)','rent_2024_eur_m2','industry_share_2025']].rename(columns={'actual_growth_2015_2025_pct':'Observed growth (%)'})
        st.dataframe(comparison.drop(columns=['choice']),hide_index=True,use_container_width=True)
        # Plot the renamed display columns, not the original dataframe.
        # The unique choice identifier avoids merging municipalities with identical names.
        st.bar_chart(comparison.set_index('choice')[['Observed growth (%)','AI-estimated growth (%)']])

elif page=='Territorial screening':
    st.header('Exploratory territorial screening')
    st.warning('This is a transparent rules-based filter, **not an AI ranking**. It does not measure transport access, schools, healthcare, available housing supply, or causal impacts.')
    lo,hi=st.slider('Population in 2025',min_value=0,max_value=100000,value=(1000,20000),step=500)
    min_growth=st.slider('Minimum observed population growth, 2015–2025 (%)',-30,50,0)
    max_rent=st.slider('Maximum 2024 median rent (EUR/m²)',1.0,20.0,5.22,0.1)
    min_ind=st.slider('Minimum 2025 industry worker share (%)',0.0,60.0,6.9,0.5)
    filtered=df.loc[df.pop2025.between(lo,hi)&(df.actual_growth_2015_2025_pct>min_growth)&(df.rent_2024_eur_m2<=max_rent)&(df.industry_share_2025>=min_ind)].copy()
    st.metric('Matching municipalities',len(filtered))
    st.dataframe(filtered[['ine_code','municipality','province_code','pop2025','actual_growth_2015_2025_pct','rent_2024_eur_m2','industry_share_2025']].sort_values('actual_growth_2015_2025_pct',ascending=False),hide_index=True,use_container_width=True)
    st.download_button('Download filtered municipalities (CSV)',filtered.to_csv(index=False).encode('utf-8'),file_name='territorial_screening_results.csv',mime='text/csv')

elif page=='Territorial rebalancing planner':
    st.header('Territorial rebalancing planner — exploratory decision support')
    st.info('This module ranks places for **further investigation**, not for automatic public investment. It uses a transparent multi-criteria score, not a trained causal AI model. Connectivity, housing supply, wages, project costs and actual job creation are not yet measured.')
    st.caption(f'Coverage note: rental data are missing for {df.rent_2024_eur_m2.isna().sum():,} of {len(df):,} municipalities ({df.rent_2024_eur_m2.isna().mean():.1%}); these municipalities cannot enter rent-filtered rankings.')
    st.subheader('1. National territorial patterns')
    province = df.groupby('province',dropna=True).agg(population_2015=('pop2015','sum'),population_2025=('pop2025','sum'),municipalities=('ine_code','count'),median_rent=('rent_2024_eur_m2','median')).reset_index()
    province=province.loc[province.population_2015>0].copy()
    province['growth_pct']=100*(province.population_2025/province.population_2015-1)
    measure=st.selectbox('Compare provinces by', ['Population in 2025','Population growth 2015–2025 (%)','Median available rent 2024 (EUR/m²)'])
    metric={'Population in 2025':'population_2025','Population growth 2015–2025 (%)':'growth_pct','Median available rent 2024 (EUR/m²)':'median_rent'}[measure]
    st.bar_chart(province.sort_values(metric,ascending=False).head(20).set_index('province')[[metric]])
    st.caption('Province-level aggregates: rent is the median of municipalities with available values, not a population-weighted provincial rent. These charts are not a geographic map.')
    st.subheader('2. Explore possible alternative hubs')
    c1,c2,c3=st.columns(3)
    with c1:
        pop_min,pop_max=st.slider('Municipality population',1000,200000,(5000,100000),1000)
    with c2:
        rent_ceiling=st.slider('Maximum observed rent (EUR/m²)',3.0,20.0,9.0,0.5)
    with c3:
        min_industry=st.slider('Minimum industry worker share (%)',0.0,50.0,5.0,1.0)
    w1,w2,w3=st.columns(3)
    with w1: weight_afford=st.slider('Housing affordability weight',0,10,5)
    with w2: weight_industry=st.slider('Industrial employment weight',0,10,3)
    with w3: weight_growth=st.slider('Observed population trend weight',0,10,2)
    total=weight_afford+weight_industry+weight_growth
    if total==0:
        st.warning('Select at least one positive criterion weight.')
    else:
        candidate=df.loc[df.pop2025.between(pop_min,pop_max) & df.rent_2024_eur_m2.notna() & (df.rent_2024_eur_m2<=rent_ceiling) & df.industry_share_2025.notna() & (df.industry_share_2025>=min_industry) & df.actual_growth_2015_2025_pct.notna()].copy()
        if candidate.empty:
            st.warning('No municipality matches all criteria. Relax the filters.')
        else:
            # Percentile ranks within the filtered candidate set, not calibrated probabilities.
            candidate['affordability_percentile']=(-candidate.rent_2024_eur_m2).rank(pct=True)*100
            candidate['industry_percentile']=candidate.industry_share_2025.rank(pct=True)*100
            candidate['growth_percentile']=candidate.actual_growth_2015_2025_pct.rank(pct=True)*100
            candidate['exploration_score']=(weight_afford*candidate.affordability_percentile+weight_industry*candidate.industry_percentile+weight_growth*candidate.growth_percentile)/total
            candidate=candidate.sort_values(['exploration_score','ine_code'],ascending=[False,True])
            st.metric('Municipalities matching all filters',len(candidate))
            display=candidate[['municipality','province','ine_code','pop2025','rent_2024_eur_m2','industry_share_2025','actual_growth_2015_2025_pct','exploration_score']].head(30)
            st.dataframe(display.rename(columns={'municipality':'Municipality','province':'Province','ine_code':'INE code','pop2025':'Population 2025','rent_2024_eur_m2':'Rent 2024 EUR/m²','industry_share_2025':'Industry share 2025 (%)','actual_growth_2015_2025_pct':'Observed growth 2015–2025 (%)','exploration_score':'Exploration score /100'}),hide_index=True,use_container_width=True)
            st.download_button('Download ranked candidate list',candidate.to_csv(index=False).encode('utf-8'),file_name='exploratory_territorial_candidates.csv',mime='text/csv')
            st.caption('Scores are weighted percentiles within the current filtered list; changing filters changes the ranking. Higher scores do not establish that investment will work. Missing rental/industry values are excluded and may create selection bias.')
            chosen_candidate=st.selectbox('Inspect one candidate and its evidence',candidate['ine_code'].tolist(),format_func=lambda code: str(candidate.loc[candidate.ine_code==code,'municipality'].iloc[0])+' · '+str(code))
            inspected=candidate.loc[candidate.ine_code==chosen_candidate].iloc[0]
            st.markdown(f"**{inspected['municipality']} — exploratory profile** · Score {inspected['exploration_score']:.1f}/100")
            st.write(f"Rent: {inspected['rent_2024_eur_m2']:.2f} EUR/m²; industrial workers: {inspected['industry_share_2025']:.1f}%; observed population change 2015–2025: {inspected['actual_growth_2015_2025_pct']:.1f}%. The score compares this municipality only with currently filtered candidates.")
            st.caption('Before any real recommendation: verify local housing supply, commuting times, employment demand, services, investment costs and stakeholder feedback.')
    st.subheader('3. Intervention pathways to investigate')
    focus=st.selectbox('Choose planning priority',['Housing pressure','Connectivity','Economic decentralization'])
    ideas={
        'Housing pressure':('Explore housing supply, vacancy, rehabilitation capacity, income-to-rent ratios and access to nearby employment centres.','Needed before recommendations: local incomes, available homes, construction constraints, commuting times.'),
        'Connectivity':('Investigate rail/bus frequency, journey times to jobs, hospitals and education, and broadband coverage.','Needed before recommendations: transport network, service locations, timetable data and infrastructure costs.'),
        'Economic decentralization':('Investigate medium-sized municipalities with industrial activity, available sites, workforce skills and links to markets.','Needed before recommendations: employer data, job vacancies, industrial land, energy access and labor supply.')}
    st.markdown('**Possible research direction:** '+ideas[focus][0])
    st.warning(ideas[focus][1])
    st.markdown('**Responsible interpretation:** this is an evidence-screening workflow, not a simulation of policy effects. The existing Random Forest remains a retrospective demographic estimator and does not estimate causal effects of housing, rail or employment policies.')

elif page=='Model evaluation':
    st.header('Model evaluation')
    metrics=pd.read_csv(ROOT/'data/validation_metrics.csv')
    st.dataframe(metrics.rename(columns={'MAE_pp':'MAE (percentage points)','RMSE_pp':'RMSE (percentage points)'}),hide_index=True,use_container_width=True)
    st.markdown('The Random Forest was evaluated on **1,624 municipalities** excluded from its training split. The deployable model was subsequently refitted on all 8,117 valid historical examples. Metrics shown here are from the original held-out evaluation, **not** from evaluating the refitted model on its training data.')
    st.markdown('**Model features:** 2015 population (log-transformed), growth 2005–2015, growth 2010–2015, growth 1996–2015 and growth 2005–2010. All available by the end of 2015.')

else:
    st.header('Methods and ethical limitations')
    st.markdown('''
**Purpose:** Explore demographic patterns to inform SDG 11 research, not to automate public investment decisions.

**Intended users:** students, urban researchers and planners evaluating Spanish municipal population trends.

**Sources:** INE municipal population series (1996–2025), Urban Areas Atlas, SERPAVI rental indicators. The machine-learning model uses **only** historical population values through 2015.

**Risks:** Historical patterns may reproduce territorial inequalities; missing rental values can bias screening; population growth does not prove sustainability; models can be inaccurate for small municipalities or areas affected by unusual events.

**Mitigations:** Show actual versus predicted growth, error and held-out metrics; label the retrospective time horizon; retain missing values; disclose screening rules; do not present the outputs as policy recommendations or causal effects.

**Next steps:** Add transport access, public services and labor-market indicators measured before the forecast horizon; validate on genuinely future years and diverse municipalities; interview potential users.
''')
