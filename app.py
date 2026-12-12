"""
app.py: Streamlit dashboard for the XJTU-SY bearing project (ENGR 5930).

Run Bearing_ML_pipeline.ipynb first (it writes results/ and models/), then:
    streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

import bearing_pipeline as bp

st.set_page_config(page_title='Bearing RUL & Fault Diagnosis', page_icon='⚙️', layout='wide')

HERE = Path(__file__).parent
# results/ and models/ next to app.py; if an upload flattened them, look next to app.py instead
RES = HERE / 'results' if (HERE / 'results' / 'selection.json').exists() else HERE
MOD = HERE / 'models' if (HERE / 'models' / 'rul_model.joblib').exists() else HERE
BLUE, ORANGE, AQUA, INK, INK2 = '#257de0', '#f47230', '#00b894', '#191919', '#666666'
CLASS_COL = {'outer race': BLUE, 'inner race': ORANGE, 'cage': AQUA}


# ------------------------------------------------------------------ loading
@st.cache_data
def load_data():
    return bp.load_project_data(HERE / 'features.csv', HERE / 'xjtu_sy_metadata.csv')


@st.cache_data
def load_results():
    out = {
        'sel': json.load(open(RES / 'selection.json')),
        'info': json.load(open(MOD / 'model_info.json')),
        'card_rul': pd.read_csv(RES / 'scorecard_rul.csv', index_col=0),
        'card_cls': pd.read_csv(RES / 'scorecard_failure.csv', index_col=0),
        'pts_rul': pd.read_csv(RES / 'points_rul.csv', index_col=0),
        'pts_cls': pd.read_csv(RES / 'points_failure.csv', index_col=0),
        'pb_rul': pd.read_csv(RES / 'per_bearing_rul.csv'),
        'oof_rul': pd.read_csv(RES / 'oof_rul.csv'),
        'oof_cls': pd.read_csv(RES / 'oof_failure.csv'),
    }
    return out


@st.cache_resource
def load_models():
    try:
        return joblib.load(MOD / 'rul_model.joblib'), joblib.load(MOD / 'failure_model.joblib')
    except Exception as e:      # usually a different scikit-learn / torch version than the one that saved them
        st.error(f'Could not load the saved models ({type(e).__name__}: {e}). Re-run Bearing_ML_pipeline.ipynb '
                 'in this environment to recreate models/.')
        st.stop()


needed = [HERE / 'features.csv', HERE / 'xjtu_sy_metadata.csv', RES / 'selection.json', MOD / 'rul_model.joblib',
          MOD / 'failure_model.joblib']
missing = [p.name for p in needed if not p.exists()]
if missing:
    st.error('Missing files: ' + ', '.join(missing) + '. Put features.csv and xjtu_sy_metadata.csv next to app.py '
             'and run Bearing_ML_pipeline.ipynb once to create results/ and models/.')
    st.stop()

data, post, single, compound = load_data()
R = load_results()
RUL_M, CLS_M = R['sel']['rul']['model'], R['sel']['failure']['model']


def proba_cols(model):
    return [f'{model}|{c}' for c in bp.CLASSES]


def style_fig(fig, h=380):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor='white',
                      font=dict(size=12, color=INK), legend=dict(orientation='h', y=-0.2))
    fig.update_xaxes(showgrid=True, gridcolor='#eeeeee', zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor='#eeeeee', zeroline=False)
    return fig


# ------------------------------------------------------------------ sidebar
st.sidebar.title('⚙️ Bearing ML')
page = st.sidebar.radio('Page', ['Overview', 'Model comparison', 'Bearing explorer', 'Results analysis',
                                 'Predict on new data'])
st.sidebar.markdown('---')
st.sidebar.markdown(f'**RUL model:** {RUL_M}  \n**Failure-type model:** {CLS_M}')
st.sidebar.caption('XJTU-SY run-to-failure dataset · 15 bearings · leave-one-bearing-out evaluation')


# ================================================================== OVERVIEW
if page == 'Overview':
    st.title('Fault Diagnosis and Remaining Useful Life Prediction of Rolling Bearings')
    st.caption('ENGR 5930 project · XJTU-SY dataset · Faissal Saeed Kamal')
    st.markdown('Two questions, answered once a bearing starts to degrade: **how much life is left** (RUL) and '
                '**which component is failing** (outer race, inner race or cage). Every score below comes from '
                'bearings the model never saw during training.')

    cr, cc = R['card_rul'].loc[RUL_M], R['card_cls'].loc[CLS_M]
    a, b = st.columns(2)
    with a:
        st.subheader(f'RUL: {RUL_M}')
        k = st.columns(4)
        k[0].metric('Median RMSE', f"{cr.RMSE:.3f}", help='fraction of post-onset life')
        k[1].metric('Median MAE', f"{cr.MAE:.3f}")
        k[2].metric('R²', f"{cr.R2:.2f}")
        k[3].metric('Effectiveness (of 100)', f"{cr.effectiveness:.0f}")
        with st.expander('Why this model'):
            for r in R['sel']['rul']['reasons']:
                st.write('•', r)
    with b:
        st.subheader(f'Failure type: {CLS_M}')
        k = st.columns(4)
        k[0].metric('Macro-F1', f"{cc.macro_F1:.2f}")
        k[1].metric('Balanced acc.', f"{cc.balanced_accuracy:.2f}")
        k[2].metric('Right by vote', f"{cc.vote_accuracy * 12:.0f}/12")
        k[3].metric('Effectiveness (of 100)', f"{cc.effectiveness:.0f}")
        with st.expander('Why this model'):
            for r in R['sel']['failure']['reasons']:
                st.write('•', r)

    st.subheader('The 15 bearings')
    tbl = (data.groupby('run_id').agg(condition=('condition', 'first'), failure=('failure', 'first'),
                                      life_min=('t_min', 'size'), onset_min=('onset_idx', 'first'),
                                      baseline_cv=('baseline_cv', 'first')))
    tbl['onset_%_of_life'] = (100 * tbl.onset_min / tbl.life_min).round(0)
    tbl['post_onset_min'] = tbl.life_min - tbl.onset_min
    tbl['note'] = np.where(tbl.index.isin(bp.FLAGGED), 'no healthy baseline: not scored',
                           np.where(~tbl.failure.isin(bp.CLASSES), 'compound fault: reported separately', ''))
    st.dataframe(tbl.round(3), width='stretch')
    st.markdown('**Method.** Features are scaled by each bearing\'s first 20 minutes. Degradation onset = pooled RMS '
                'above mean + 3σ of that baseline for 5 consecutive minutes; only post-onset snapshots are modelled. '
                'RUL is expressed as a fraction of post-onset life (1 at onset, 0 at failure).')


# ================================================================== MODEL COMPARISON
elif page == 'Model comparison':
    st.title('Model comparison')
    st.markdown('Each metric ranks the models: best = 100 points, worst = 0. The **effectiveness score** is the '
                'average. The best model is chosen by score; a simpler model replaces it only when it scores within '
                '5 points and a Wilcoxon test finds no difference per bearing.')
    t1, t2 = st.tabs(['RUL (regression)', 'Failure type (classification)'])

    def comparison(card, pts, chosen, fmt):
        c1, c2 = st.columns([1, 1.3])
        srt = card.sort_values('effectiveness')
        fig = go.Figure(go.Bar(x=srt.effectiveness, y=srt.index, orientation='h',
                               marker_color=[ORANGE if m == chosen else BLUE for m in srt.index],
                               text=srt.effectiveness.round(0), textposition='outside'))
        fig.update_xaxes(range=[0, 110], title='effectiveness score')
        c1.plotly_chart(style_fig(fig, 420).update_layout(title=f'Effectiveness (orange = chosen: {chosen})'),
                        width='stretch')
        p = pts.loc[srt.index[::-1]]
        fig = px.imshow(p.round(0), text_auto=True, color_continuous_scale='Blues', zmin=0, zmax=100, aspect='auto')
        c2.plotly_chart(style_fig(fig, 420).update_layout(title='Points per metric', coloraxis_showscale=False),
                        width='stretch')
        st.dataframe(card.style.format(fmt), width='stretch')

    with t1:
        comparison(R['card_rul'], R['pts_rul'], RUL_M,
                   {'RMSE': '{:.3f}', 'MAE': '{:.3f}', 'R2': '{:.3f}', 'CRA': '{:.2f}', 'PHM_score': '{:.3f}',
                    'train_time_s': '{:.1f}', 'effectiveness': '{:.1f}'})
        st.caption('RMSE, MAE (median over bearings) and R² are on RUL as a fraction of post-onset life. '
                   'CRA weights accuracy toward end of life. The PHM 2012 score penalises over-estimating RUL harder.')
        st.subheader('RMSE per held-out bearing')
        rm = R['pb_rul'].pivot(index='model', columns='bearing', values='RMSE').loc[R['card_rul'].index]
        fig = px.imshow(rm.clip(upper=0.5).round(2), text_auto=True, color_continuous_scale='Blues', aspect='auto',
                        zmin=0, zmax=0.5)
        st.plotly_chart(style_fig(fig, 430).update_layout(coloraxis_colorbar_title='RMSE (capped 0.5)'),
                        width='stretch')

    with t2:
        comparison(R['card_cls'], R['pts_cls'], CLS_M,
                   {c: '{:.3f}' for c in R['card_cls'].columns if c not in ('rank',)})
        st.subheader('Confusion matrix')
        m = st.selectbox('Model', list(R['card_cls'].index), index=list(R['card_cls'].index).index(CLS_M))
        oc = R['oof_cls']
        ev = oc[(oc.set == 'leave-one-bearing-out') & ~oc.run_id.isin(bp.FLAGGED)]
        pred = ev[proba_cols(m)].values.argmax(1)
        w = 1.0 / ev.run_id.map(ev.run_id.value_counts()).values
        cm = pd.crosstab(ev.failure, pd.Series([bp.CLASSES[i] for i in pred], index=ev.index), values=w,
                         aggfunc='sum', normalize='index').reindex(index=bp.CLASSES, columns=bp.CLASSES).fillna(0)
        cnt = pd.crosstab(ev.failure, pd.Series([bp.CLASSES[i] for i in pred], index=ev.index)) \
            .reindex(index=bp.CLASSES, columns=bp.CLASSES).fillna(0).astype(int)
        a, b = st.columns(2)
        fig = px.imshow(cm.round(2), text_auto=True, color_continuous_scale='Blues', zmin=0, zmax=1,
                        labels=dict(x='predicted', y='true'))
        a.plotly_chart(style_fig(fig, 360).update_layout(title='Row share (each bearing weighted equally)',
                                                         coloraxis_showscale=False), width='stretch')
        fig = px.imshow(cnt, text_auto=True, color_continuous_scale='Greys', labels=dict(x='predicted', y='true'))
        b.plotly_chart(style_fig(fig, 360).update_layout(title='Snapshot counts', coloraxis_showscale=False),
                       width='stretch')


# ================================================================== BEARING EXPLORER
elif page == 'Bearing explorer':
    st.title('Bearing explorer')
    st.caption('Predictions here are leave-one-bearing-out: the model that predicted a bearing never saw it.')
    b = st.selectbox('Bearing', sorted(data.run_id.unique()))
    g = data[data.run_id == b]
    onset = int(g.onset_idx.iloc[0])
    info = st.columns(5)
    info[0].metric('Condition', g.condition.iloc[0])
    info[1].metric('Failure', g.failure.iloc[0])
    info[2].metric('Life', f'{len(g)} min')
    info[3].metric('Onset', f'minute {onset}')
    info[4].metric('Post-onset', f'{len(g) - onset} min')
    if b in bp.FLAGGED:
        st.warning('This bearing has no stable healthy baseline, so its onset and scaling are unreliable. '
                   'It is predicted but left out of all scores.')

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g.t_min, y=np.exp(g.log_rms_pool), name='pooled RMS / healthy baseline',
                             line=dict(color=BLUE)))
    fig.add_vline(x=onset, line_dash='dash', line_color=ORANGE, annotation_text='onset')
    fig.update_yaxes(title='× healthy RMS'); fig.update_xaxes(title='minute')
    st.plotly_chart(style_fig(fig, 300).update_layout(title='Health indicator'), width='stretch')

    c1, c2 = st.columns(2)
    with c1:
        o = R['oof_rul'][R['oof_rul'].run_id == b]
        models = st.multiselect('RUL models to show', list(R['card_rul'].index), default=[RUL_M])
        fig = go.Figure(go.Scatter(x=o.t_since_onset, y=o.rul_norm, name='true', line=dict(color=INK, width=3)))
        pal = [BLUE, ORANGE, AQUA, '#f2a600', '#8a5cd6', '#e0457b', '#7f7f7f', '#17becf', '#bcbd22', '#8c564b']
        for i, m in enumerate(models):
            fig.add_trace(go.Scatter(x=o.t_since_onset, y=o[m].clip(upper=1.5), name=m, line=dict(color=pal[i % 10])))
        fig.update_yaxes(title='RUL / post-onset life', range=[0, 1.5]); fig.update_xaxes(title='minutes since onset')
        st.plotly_chart(style_fig(fig, 380).update_layout(title='Remaining useful life'), width='stretch')
        pbb = R['pb_rul'][(R['pb_rul'].bearing == b) & R['pb_rul'].model.isin(models)].set_index('model')
        st.dataframe(pbb[['RMSE', 'MAE', 'bias', 'CRA', 'PHM_score']].round(3), width='stretch')
    with c2:
        oc = R['oof_cls'][R['oof_cls'].run_id == b]
        pc = oc[proba_cols(CLS_M)].values
        fig = go.Figure()
        for k, c in enumerate(bp.CLASSES):
            fig.add_trace(go.Scatter(x=oc.t_since_onset, y=pc[:, k], name=c, stackgroup='one',
                                     line=dict(width=0.5, color=CLASS_COL[c])))
        fig.update_yaxes(title='probability', range=[0, 1]); fig.update_xaxes(title='minutes since onset')
        st.plotly_chart(style_fig(fig, 380).update_layout(title=f'Failure-type probabilities ({CLS_M})'),
                        width='stretch')
        pred = pd.Series([bp.CLASSES[i] for i in pc.argmax(1)])
        vote = pred.value_counts()
        truth = g.failure.iloc[0]
        if truth in bp.CLASSES:
            st.markdown(f'**Vote:** {vote.index[0]} ({vote.iloc[0] / len(pred):.0%} of snapshots) · '
                        f'**true:** {truth} · {"✅ correct" if vote.index[0] == truth else "❌ wrong"} · '
                        f'snapshots correct: {(pred == truth).mean():.0%}')
        else:
            st.markdown(f'**Compound fault ({truth}).** Model trained on all 13 single-fault bearings predicts: ' +
                        ', '.join(f'{k} {v / len(pred):.0%}' for k, v in vote.items()))


# ================================================================== RESULTS ANALYSIS
elif page == 'Results analysis':
    st.title('Descriptive analysis of the chosen models')
    st.caption('Leave-one-bearing-out predictions on the scored bearings (Bearing3_5 excluded). '
               'Each bearing is weighted equally.')
    t1, t2 = st.tabs([f'RUL ({RUL_M})', f'Failure type ({CLS_M})'])
    with t1:
        o = R['oof_rul'][~R['oof_rul'].run_id.isin(bp.FLAGGED)].copy()
        o['error'] = o[RUL_M] - o.rul_norm
        w = bp.rul_weights(o.run_id.values)
        mean = np.average(o.error, weights=w)
        k = st.columns(5)
        k[0].metric('Mean error (bias)', f'{mean:+.3f}')
        k[1].metric('SD of error', f'{np.sqrt(np.average((o.error - mean) ** 2, weights=w)):.3f}')
        k[2].metric('Within ±0.10', f'{100 * np.average(o.error.abs() <= .1, weights=w):.0f}%')
        k[3].metric('Within ±0.20', f'{100 * np.average(o.error.abs() <= .2, weights=w):.0f}%')
        k[4].metric('Over-estimated (late)', f'{100 * np.average(o.error > 0, weights=w):.0f}%')
        c1, c2 = st.columns(2)
        fig = px.histogram(o, x='error', nbins=40, color_discrete_sequence=[BLUE])
        fig.add_vline(x=0, line_color=INK); fig.add_vline(x=mean, line_dash='dash', line_color=ORANGE)
        c1.plotly_chart(style_fig(fig).update_layout(title='Error distribution (predicted − true)'),
                        width='stretch')
        fig = px.density_heatmap(o, x='rul_norm', y=RUL_M, nbinsx=25, nbinsy=25, color_continuous_scale='Blues')
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', line=dict(color=INK), showlegend=False))
        c2.plotly_chart(style_fig(fig).update_layout(title='Predicted vs true', coloraxis_showscale=False,
                                                     xaxis_title='true', yaxis_title='predicted'),
                        width='stretch')
        o['stage'] = pd.cut(1 - o.rul_norm, bins=np.linspace(0, 1, 11), include_lowest=True,
                            labels=[f'{i * 10}-{i * 10 + 10}%' for i in range(10)])
        st_ = o.groupby('stage', observed=True).apply(lambda d: pd.Series({
            'MAE': np.average(d.error.abs(), weights=bp.rul_weights(d.run_id.values)),
            'bias': np.average(d.error, weights=bp.rul_weights(d.run_id.values))})).reset_index()
        fig = go.Figure([go.Bar(x=st_.stage, y=st_.MAE, name='MAE', marker_color=BLUE),
                         go.Bar(x=st_.stage, y=st_.bias, name='bias', marker_color=ORANGE)])
        fig.update_xaxes(title='share of post-onset life already used')
        st.plotly_chart(style_fig(fig).update_layout(title='Error by life stage', barmode='group'),
                        width='stretch')
        pbr = o.groupby('run_id').agg(condition=('condition', 'first'),
                                      RMSE=('error', lambda e: np.sqrt(np.mean(e ** 2))),
                                      MAE=('error', lambda e: e.abs().mean()), bias=('error', 'mean'))
        a, b = st.columns([1.4, 1])
        a.dataframe(pbr.round(3).sort_values('RMSE'), width='stretch')
        b.dataframe(pbr.groupby('condition')[['RMSE', 'MAE', 'bias']].mean().round(3), width='stretch')
    with t2:
        oc = R['oof_cls']
        ev = oc[(oc.set == 'leave-one-bearing-out') & ~oc.run_id.isin(bp.FLAGGED)].copy()
        P = ev[proba_cols(CLS_M)].values
        ev['pred'] = [bp.CLASSES[i] for i in P.argmax(1)]
        ev['confidence'] = P.max(1)
        ev['correct'] = ev.pred == ev.failure
        ev['life_used'] = ev.t_since_onset / ev.groupby('run_id').t_since_onset.transform('max')
        w = 1.0 / ev.run_id.map(ev.run_id.value_counts())
        k = st.columns(4)
        k[0].metric('Accuracy (each bearing equal)', f'{np.average(ev.correct, weights=w):.2f}')
        k[1].metric('Mean confidence, correct', f'{ev.confidence[ev.correct].mean():.2f}')
        k[2].metric('Mean confidence, wrong', f'{ev.confidence[~ev.correct].mean():.2f}')
        k[3].metric('Mann-Whitney p', f'{stats.mannwhitneyu(ev.confidence[ev.correct], ev.confidence[~ev.correct]).pvalue:.2g}')
        c1, c2 = st.columns(2)
        ev['stage'] = pd.cut(ev.life_used, bins=[0, .2, .4, .6, .8, 1], include_lowest=True,
                             labels=['0-20%', '20-40%', '40-60%', '60-80%', '80-100%'])
        acc = ev.groupby(['failure', 'stage'], observed=True).apply(
            lambda d: np.average(d.correct, weights=1 / d.run_id.map(d.run_id.value_counts()))).reset_index(name='acc')
        fig = px.line(acc, x='stage', y='acc', color='failure', markers=True, color_discrete_map=CLASS_COL)
        c1.plotly_chart(style_fig(fig).update_layout(title='Accuracy as degradation progresses',
                                                     yaxis_range=[0, 1.05], yaxis_title='share correct'),
                        width='stretch')
        fig = px.histogram(ev, x='confidence', color=ev.correct.map({True: 'correct', False: 'wrong'}),
                           nbins=20, barmode='overlay', color_discrete_map={'correct': BLUE, 'wrong': ORANGE})
        c2.plotly_chart(style_fig(fig).update_layout(title='Confidence of correct vs wrong predictions',
                                                     legend_title=''), width='stretch')
        pbc = ev.groupby('run_id').agg(condition=('condition', 'first'), true=('failure', 'first'),
                                       accuracy=('correct', 'mean'), confidence=('confidence', 'mean'),
                                       vote=('pred', lambda s: s.value_counts().idxmax()))
        pbc['vote_right'] = pbc.vote == pbc.true
        st.dataframe(pbc.round(2), width='stretch')


# ================================================================== PREDICT
else:
    st.title('Predict on new data')
    rul_model, cls_model = load_models()
    st.markdown(f'Uses the **final models** ({RUL_M} for RUL, {CLS_M} for failure type), trained on all bearings. '
                'Upload one bearing\'s per-minute features, in the same format as `features.csv`.')
    with st.expander('Required format'):
        st.markdown('One row per minute, in time order, with columns `snapshot, rms_h, rms_v, kurtosis_h, '
                    'kurtosis_v, crest_h, crest_v` (a `run_id` column is optional). The first 20 minutes must be '
                    'healthy: they are the baseline every feature is scaled by. At least 25 rows are needed.')
        st.dataframe(pd.read_csv(HERE / 'features.csv').head(5), width='stretch')

    src = st.radio('Data source', ['Upload a CSV', 'Try a bearing from the dataset'], horizontal=True)
    df = None
    if src == 'Upload a CSV':
        up = st.file_uploader('Features CSV', type='csv')
        if up is not None:
            df = pd.read_csv(up)
    else:
        b = st.selectbox('Bearing', sorted(data.run_id.unique()))
        cut = st.slider('Use the first N minutes (simulates a bearing still running)', 25,
                        int((data.run_id == b).sum()), int((data.run_id == b).sum()))
        df = pd.read_csv(HERE / 'features.csv')
        df = df[df.run_id == b].sort_values('snapshot').head(cut)
        st.info('This bearing was in the final models\' training data, so these predictions are optimistic. '
                'The Bearing explorer page shows honest, leave-one-bearing-out predictions.')

    if df is not None:
        need = {'snapshot', 'rms_h', 'rms_v', 'kurtosis_h', 'kurtosis_v', 'crest_h', 'crest_v'}
        if not need.issubset(df.columns):
            st.error('Missing columns: ' + ', '.join(sorted(need - set(df.columns))))
            st.stop()
        df = df.copy()
        if 'run_id' not in df.columns:
            df['run_id'] = 'uploaded'
        df['run_id'] = df.run_id.astype(str).iloc[0]
        try:
            d = bp.prepare(df, run_to_failure=False)
        except ValueError as e:
            st.error(str(e)); st.stop()
        onset = int(d.onset_idx.iloc[0])
        fig = go.Figure(go.Scatter(x=d.t_min, y=np.exp(d.log_rms_pool), line=dict(color=BLUE), name='health indicator'))
        if onset >= 0:
            fig.add_vline(x=onset, line_dash='dash', line_color=ORANGE, annotation_text='onset')
        st.plotly_chart(style_fig(fig, 280).update_layout(title='Pooled RMS / healthy baseline',
                                                          xaxis_title='minute'), width='stretch')
        if onset < 0:
            st.success(f'No degradation detected in {len(d)} minutes: the bearing still looks healthy, '
                       'so no RUL or failure type is predicted.')
            st.stop()
        pr = d[d.post_onset].reset_index(drop=True)
        rul = rul_model.predict(pr, d)
        P = cls_model.predict_proba(pr)
        tau = pr.t_since_onset.values
        est_left = np.where((rul < 1) & (tau > 0), tau * rul / np.clip(1 - rul, 1e-3, None), np.nan)
        vote = pd.Series([bp.CLASSES[i] for i in P.argmax(1)]).value_counts()
        k = st.columns(4)
        k[0].metric('Degradation onset', f'minute {onset}')
        k[0].caption(f'{len(pr)} minutes ago')
        k[1].metric('RUL now (fraction of post-onset life)', f'{rul[-1]:.2f}')
        k[2].metric('Estimated minutes left', '—' if np.isnan(est_left[-1]) else f'≈ {est_left[-1]:.0f}',
                    help='minutes since onset × RUL / (1 − RUL): the model\'s fraction turned into minutes')
        k[3].metric('Likely failing part', vote.index[0])
        k[3].caption(f'{vote.iloc[0] / len(pr):.0%} of post-onset minutes')
        c1, c2 = st.columns(2)
        fig = go.Figure(go.Scatter(x=tau, y=rul, line=dict(color=BLUE), name='predicted RUL'))
        fig.update_yaxes(range=[0, 1.05], title='RUL / post-onset life'); fig.update_xaxes(title='minutes since onset')
        c1.plotly_chart(style_fig(fig).update_layout(title='Predicted RUL'), width='stretch')
        fig = go.Figure()
        for j, c in enumerate(bp.CLASSES):
            fig.add_trace(go.Scatter(x=tau, y=P[:, j], name=c, stackgroup='one', line=dict(width=0.5, color=CLASS_COL[c])))
        fig.update_yaxes(range=[0, 1], title='probability'); fig.update_xaxes(title='minutes since onset')
        c2.plotly_chart(style_fig(fig).update_layout(title='Failure-type probabilities'), width='stretch')
        out = pr[['t_min', 't_since_onset']].assign(rul_fraction=rul.round(3), est_minutes_left=np.round(est_left, 0),
                                                    **{f'p_{c}': P[:, j].round(3) for j, c in enumerate(bp.CLASSES)})
        st.download_button('Download predictions (CSV)', out.to_csv(index=False), 'predictions.csv', 'text/csv')
