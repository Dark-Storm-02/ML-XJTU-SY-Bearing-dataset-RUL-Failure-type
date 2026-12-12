"""
bearing_pipeline.py
For the XJTU-SY bearing project (ENGR 5930):
data preparation, features, all models for both tasks, leave-one-bearing-out (LOBO)
evaluation, and scoring. Used by Bearing_ML_pipeline.ipynb and app.py so both
always apply exactly the same steps.
"""
import warnings
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import (BaggingRegressor, RandomForestRegressor, GradientBoostingRegressor,
                              BaggingClassifier, RandomForestClassifier, GradientBoostingClassifier)
from sklearn.metrics import (f1_score, recall_score, precision_score, cohen_kappa_score,
                             roc_auc_score, balanced_accuracy_score, r2_score)

import torch
import torch.nn as nn

warnings.filterwarnings('ignore')
torch.set_num_threads(2)

SEED = 42
N_BASE, K_CONSEC, ROLL = 20, 5, 10        # baseline minutes, consecutive exceedances, rolling window
CLASSES = ['outer race', 'inner race', 'cage']
FLAGGED = ['Bearing3_5']                  # no healthy baseline: predicted, not scored
RAW = ['rms_h', 'rms_v', 'kurtosis_h', 'kurtosis_v', 'crest_h', 'crest_v']
SEQ_FEATS = ['log_rms_h', 'log_rms_v', 'log_kurtosis_h', 'log_kurtosis_v']
RUL_FEATS = SEQ_FEATS + ['roll_mean', 'roll_slope', 't_since_onset']
CLS_BASE = ['log_' + f for f in RAW] + ['hv_ratio']
CLS_FEATS = CLS_BASE + ['rm_' + f for f in CLS_BASE]
LSTM_WINDOW = 20

# lower = simpler; used to prefer a simpler model when two score alike
COMPLEXITY = {'Linear regression': 1, 'Logistic regression': 1, 'Majority class': 0, 'ARIMA': 2, 'VAR': 2,
              'Regression tree': 2, 'Classification tree': 2, 'Bagging': 3, 'Random forest': 3,
              'Gradient boosting': 3, 'XGBoost': 3, 'ANN': 4, 'LSTM': 5}


# =============================================================== data preparation
def _slope(w):
    return np.polyfit(np.arange(len(w)), w, 1)[0]


def detect_onset(pool):
    """First minute where pooled RMS exceeds mean + 3 sigma of the first 20 min for 5 minutes in a row."""
    base = pool[:N_BASE]
    above = pool > base.mean() + 3 * base.std(ddof=1)
    for i in range(N_BASE, len(pool) - K_CONSEC + 1):
        if above[i:i + K_CONSEC].all():
            return i
    return None


def prepare(features, labels=None, conditions=None, run_to_failure=True):
    """
    features: DataFrame with run_id, snapshot and rms/kurtosis/crest per channel (one row per minute).
    labels: Series run_id -> failure (optional). conditions: Series run_id -> operating condition (optional).
    run_to_failure: True when each run ends at failure, so the true RUL is known.
    Returns the per-snapshot table with all features, onset and (if known) the RUL target.
    """
    df = features.sort_values(['run_id', 'snapshot']).reset_index(drop=True)
    parts = []
    for b, g in df.groupby('run_id', sort=True):
        g = g.copy()
        L = len(g)
        if L < N_BASE + K_CONSEC:
            raise ValueError(f'{b}: needs at least {N_BASE + K_CONSEC} snapshots, has {L}')
        g['t_min'] = np.arange(L)
        for f in RAW:
            g['log_' + f] = np.log(g[f] / g[f].iloc[:N_BASE].mean())
        g['hv_ratio'] = g.log_rms_h - g.log_rms_v
        pool = np.sqrt((g.rms_h ** 2 + g.rms_v ** 2) / 2).values
        base = pool[:N_BASE]
        onset = detect_onset(pool)
        g['log_rms_pool'] = np.log(pool / base.mean())
        g['baseline_cv'] = base.std(ddof=1) / base.mean()
        g['onset_idx'] = -1 if onset is None else onset
        g['post_onset'] = False if onset is None else g.t_min >= onset
        g['t_since_onset'] = 0 if onset is None else (g.t_min - onset).clip(lower=0)
        if run_to_failure and onset is not None:
            g['post_life'] = (L - 1) - onset
            g['rul_min'] = (L - 1) - g.t_min
            g['rul_norm'] = g.rul_min / g.post_life
        g['roll_mean'] = g.log_rms_pool.rolling(ROLL, min_periods=1).mean()
        g['roll_slope'] = g.log_rms_pool.rolling(ROLL, min_periods=2).apply(_slope, raw=True).fillna(0)
        parts.append(g)
    data = pd.concat(parts, ignore_index=True)
    for f in CLS_BASE:
        data['rm_' + f] = data.groupby('run_id')[f].transform(lambda s: s.rolling(ROLL, min_periods=1).mean())
    if labels is not None:
        data['failure'] = data.run_id.map(labels)
    if conditions is not None:
        data['condition'] = data.run_id.map(conditions)
    return data


def load_project_data(features_path='features.csv', metadata_path='xjtu_sy_metadata.csv'):
    """Returns data (all snapshots), post (post-onset, RUL rows), single (failure-type rows), compound."""
    meta = pd.read_csv(metadata_path)
    by_run = meta.groupby('run_id')
    data = prepare(pd.read_csv(features_path), by_run.failure.first(), by_run.operating_condition.first())
    post = data[data.post_onset].reset_index(drop=True)
    single = post[post.failure.isin(CLASSES)].reset_index(drop=True)
    single['y'] = single.failure.map({c: i for i, c in enumerate(CLASSES)})
    compound = post[~post.failure.isin(CLASSES)].reset_index(drop=True)
    return data, post, single, compound


def rul_weights(groups):
    s = pd.Series(groups)
    return (1.0 / s.map(s.value_counts())).values


def cls_weights(frame):
    n_rows = frame.run_id.map(frame.run_id.value_counts())
    n_bear = frame.failure.map(frame.groupby('failure').run_id.nunique())
    w = (1.0 / (n_rows * n_bear)).values
    return w / w.mean()


# =============================================================== RUL models
class SklearnRUL:
    def __init__(self, make):
        self.make = make

    def fit(self, train, data=None):
        self.sc = StandardScaler().fit(train[RUL_FEATS])
        self.m = self.make()
        self.m.fit(self.sc.transform(train[RUL_FEATS]), train.rul_norm.values,
                   sample_weight=rul_weights(train.run_id.values))
        self.make = None            # lambdas can't be saved; the fitted model is all that's needed
        return self

    def predict(self, test, data=None):
        return np.clip(self.m.predict(self.sc.transform(test[RUL_FEATS])), 0, 1)


class ForecastRUL:
    """ARIMA(1,1,0)+drift or VAR(1): forecast the health indicator until it crosses the failure threshold."""
    HIST_PRE = 10

    def __init__(self, kind):
        self.kind = kind

    def fit(self, train, data):
        tr = data[data.run_id.isin(train.run_id.unique())]
        self.thr = tr.groupby('run_id').log_rms_pool.last().median()
        self.h_max = int(tr[tr.post_onset].groupby('run_id').t_since_onset.max().max())
        return self

    def _bearing(self, g):
        from statsmodels.tsa.arima.model import ARIMA
        from statsmodels.tsa.api import VAR
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')          # statsmodels convergence messages
            return self._bearing_loop(g, ARIMA, VAR)

    def _bearing_loop(self, g, ARIMA, VAR):
        onset = g.onset_idx.iloc[0]
        hi = g.log_rms_pool.values
        out = []
        for i in range(onset, len(g)):
            if hi[i] >= self.thr:
                out.append(0); continue
            start = max(0, onset - self.HIST_PRE)
            if self.kind == 'ARIMA':
                s = hi[start:i + 1]
                try:
                    path = ARIMA(s, order=(1, 1, 0), trend='t').fit().forecast(self.h_max)
                except Exception:
                    path = s[-1] + np.mean(np.diff(s)) * np.arange(1, self.h_max + 1)
            else:
                dY = np.diff(g[SEQ_FEATS].values[start:i + 1], axis=0)
                try:
                    res = VAR(dY).fit(1)
                    fd = res.forecast(dY[-res.k_ar:], self.h_max)
                except Exception:
                    fd = np.tile(dY.mean(0), (self.h_max, 1))
                path = hi[i] + np.cumsum(fd[:, :2].mean(1))
            cross = np.nonzero(path >= self.thr)[0]
            out.append(cross[0] + 1 if len(cross) else self.h_max)
        return np.array(out, float)

    def predict(self, test, data):
        pred = np.zeros(len(test))
        for b in test.run_id.unique():
            m = (test.run_id == b).values
            g = data[data.run_id == b].reset_index(drop=True)
            minutes = self._bearing(g)
            idx = test.t_min.values[m] - g.onset_idx.iloc[0]
            pred[m] = minutes[idx] / test.post_life.values[m]
        return pred


def _torch():
    return torch, nn


class ANNRegressorNet(nn.Module):
    """k inputs -> 16 -> 8 -> 1 (linear output)."""
    def __init__(self, k):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(k, 16), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class LSTMRegressorNet(nn.Module):
    """LSTM(16) over a window of k features -> 1 (linear output)."""
    def __init__(self, k, hidden=16):
        super().__init__()
        self.lstm = nn.LSTM(k, hidden, batch_first=True)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1])).squeeze(-1)


class ANNClassifierNet(nn.Module):
    """k inputs -> 16 -> 8 -> 3 (softmax applied at prediction)."""
    def __init__(self, k):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(k, 16), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 3))

    def forward(self, x):
        return self.net(x)


def _train_regressor(torch, model, Xtr, ytr, wtr, Xva=None, yva=None, wva=None, seed=0, epochs=200,
                     patience=15, lr=1e-3, bs=32):
    t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xtr, ytr, wtr = t(Xtr), t(ytr), t(wtr)
    use_val = Xva is not None
    if use_val:
        Xva, yva, wva = t(Xva), t(yva), t(wva)
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen)
        for j in range(0, len(perm), bs):
            idx = perm[j:j + bs]
            loss = (wtr[idx] * (model(Xtr[idx]) - ytr[idx]) ** 2).sum() / wtr[idx].sum()
            opt.zero_grad(); loss.backward(); opt.step()
        if not use_val:
            continue
        model.eval()
        with torch.no_grad():
            val = ((wva * (model(Xva) - yva) ** 2).sum() / wva.sum()).item()
        if val < best - 1e-5:
            best, bad = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if use_val:
        model.load_state_dict(best_state)
    model.eval()
    return model, ep + 1


def make_ann_regressor(k):
    return ANNRegressorNet(k)


def make_lstm_regressor(k, hidden=16):
    return LSTMRegressorNet(k, hidden)


class NeuralRUL:
    """ANN (feature vector) or LSTM (20-minute window). Early stopping on 2 training bearings, or a fixed
    number of epochs when fixed_epochs is given (used for the final model trained on every bearing)."""

    def __init__(self, kind='ANN', rng=None, seeds=(0, 1, 2), fixed_epochs=None):
        self.kind, self.rng, self.seeds, self.fixed_epochs = kind, rng, seeds, fixed_epochs
        self.epochs_used = []

    def _X(self, frame, data):
        if self.kind == 'ANN':
            return frame[RUL_FEATS].values
        series = {b: data.loc[data.run_id == b, SEQ_FEATS].values for b in frame.run_id.unique()}
        return np.stack([series[b][t - LSTM_WINDOW + 1:t + 1] for b, t in zip(frame.run_id, frame.t_min)])

    def _scale_fit(self, X):
        if self.kind == 'ANN':
            self.sc = StandardScaler().fit(X)
        else:
            self.sc = StandardScaler().fit(X.reshape(-1, X.shape[-1]))

    def _scale(self, X):
        if self.kind == 'ANN':
            return self.sc.transform(X)
        return self.sc.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)

    def fit(self, train, data):
        torch, _ = _torch()
        bears = sorted(train.run_id.unique())
        if self.fixed_epochs is None:
            val_b = list(self.rng.choice(bears, 2, replace=False))
            fit_rows, val_rows = train[~train.run_id.isin(val_b)], train[train.run_id.isin(val_b)]
        else:
            fit_rows, val_rows = train, None
        Xf = self._X(fit_rows, data)
        self._scale_fit(Xf)
        Xf = self._scale(Xf)
        Xv = None if val_rows is None else self._scale(self._X(val_rows, data))
        self.nets = []
        for s in self.seeds:
            torch.manual_seed(s)
            net = make_ann_regressor(Xf.shape[1]) if self.kind == 'ANN' else make_lstm_regressor(Xf.shape[2])
            kw = dict(seed=s)
            if val_rows is not None:
                kw.update(Xva=Xv, yva=val_rows.rul_norm.values, wva=rul_weights(val_rows.run_id.values))
            else:
                kw.update(epochs=self.fixed_epochs)
            net, ne = _train_regressor(torch, net, Xf, fit_rows.rul_norm.values,
                                       rul_weights(fit_rows.run_id.values), **kw)
            self.nets.append(net); self.epochs_used.append(ne)
        return self

    def predict(self, test, data):
        torch, _ = _torch()
        X = torch.tensor(self._scale(self._X(test, data)), dtype=torch.float32)
        with torch.no_grad():
            p = np.mean([n(X).numpy() for n in self.nets], axis=0)
        return np.clip(p, 0, 1)


def rul_model_factories():
    from xgboost import XGBRegressor
    ann_rng, lstm_rng = np.random.RandomState(SEED), np.random.RandomState(SEED)
    return {
        'Linear regression': lambda: SklearnRUL(LinearRegression),
        'ARIMA': lambda: ForecastRUL('ARIMA'),
        'VAR': lambda: ForecastRUL('VAR'),
        'Regression tree': lambda: SklearnRUL(lambda: DecisionTreeRegressor(max_depth=5, min_samples_leaf=20,
                                                                            random_state=SEED)),
        'Bagging': lambda: SklearnRUL(lambda: BaggingRegressor(DecisionTreeRegressor(min_samples_leaf=5),
                                                               n_estimators=100, random_state=SEED, n_jobs=-1)),
        'Random forest': lambda: SklearnRUL(lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                                                                          max_features=0.5, random_state=SEED,
                                                                          n_jobs=-1)),
        'Gradient boosting': lambda: SklearnRUL(lambda: GradientBoostingRegressor(n_estimators=300,
                                                                                  learning_rate=0.05, max_depth=3,
                                                                                  subsample=0.8,
                                                                                  random_state=SEED)),
        'XGBoost': lambda: SklearnRUL(lambda: XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=3,
                                                           subsample=0.8, colsample_bytree=0.8,
                                                           random_state=SEED, n_jobs=-1)),
        'ANN': lambda: NeuralRUL('ANN', rng=ann_rng),
        'LSTM': lambda: NeuralRUL('LSTM', rng=lstm_rng),
    }


# =============================================================== failure-type models
class MajorityCLS:
    def fit(self, train):
        self.top = train.groupby('failure').run_id.nunique().idxmax()
        return self

    def predict_proba(self, test):
        P = np.zeros((len(test), 3)); P[:, CLASSES.index(self.top)] = 1
        return P


class SklearnCLS:
    def __init__(self, make):
        self.make = make

    def fit(self, train):
        self.sc = StandardScaler().fit(train[CLS_FEATS])
        self.m = self.make().fit(self.sc.transform(train[CLS_FEATS]), train.y.values,
                                 sample_weight=cls_weights(train))
        self.make = None
        return self

    def predict_proba(self, test):
        return self.m.predict_proba(self.sc.transform(test[CLS_FEATS]))


def make_ann_classifier(k):
    return ANNClassifierNet(k)


class NeuralCLS:
    """ANN 14 -> 16 -> 8 -> 3 softmax, fixed 40 epochs (no room for validation bearings), 3 seeds."""

    def __init__(self, seeds=(0, 1, 2), epochs=40):
        self.seeds, self.epochs = seeds, epochs

    def fit(self, train):
        torch, nn = _torch()
        self.sc = StandardScaler().fit(train[CLS_FEATS])
        X = torch.tensor(self.sc.transform(train[CLS_FEATS]), dtype=torch.float32)
        y = torch.tensor(train.y.values, dtype=torch.long)
        w = torch.tensor(cls_weights(train), dtype=torch.float32)
        ce = nn.CrossEntropyLoss(reduction='none')
        self.nets = []
        for s in self.seeds:
            torch.manual_seed(s)
            gen = torch.Generator().manual_seed(s)
            net = make_ann_classifier(X.shape[1])
            opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
            for _ in range(self.epochs):
                net.train()
                perm = torch.randperm(len(X), generator=gen)
                for j in range(0, len(perm), 32):
                    i = perm[j:j + 32]
                    loss = (w[i] * ce(net(X[i]), y[i])).sum() / w[i].sum()
                    opt.zero_grad(); loss.backward(); opt.step()
            net.eval(); self.nets.append(net)
        return self

    def predict_proba(self, test):
        torch, _ = _torch()
        X = torch.tensor(self.sc.transform(test[CLS_FEATS]), dtype=torch.float32)
        with torch.no_grad():
            return np.mean([torch.softmax(n(X), dim=1).numpy() for n in self.nets], axis=0)


def cls_model_factories():
    from xgboost import XGBClassifier
    return {
        'Majority class': lambda: MajorityCLS(),
        'Logistic regression': lambda: SklearnCLS(lambda: LogisticRegression(C=1.0, max_iter=3000)),
        'Classification tree': lambda: SklearnCLS(lambda: DecisionTreeClassifier(
            criterion='entropy', max_depth=4, min_samples_leaf=20, random_state=SEED)),
        'Bagging': lambda: SklearnCLS(lambda: BaggingClassifier(
            DecisionTreeClassifier(criterion='entropy', min_samples_leaf=5), n_estimators=100,
            random_state=SEED, n_jobs=-1)),
        'Random forest': lambda: SklearnCLS(lambda: RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, criterion='entropy', random_state=SEED, n_jobs=-1)),
        'Gradient boosting': lambda: SklearnCLS(lambda: GradientBoostingClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=SEED)),
        'XGBoost': lambda: SklearnCLS(lambda: XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8,
            random_state=SEED, n_jobs=-1)),
        'ANN': lambda: NeuralCLS(),
    }


# =============================================================== leave-one-bearing-out runners
def lobo_rul(make, post, data):
    pred = np.zeros(len(post))
    for b in sorted(post.run_id.unique()):
        tr, te = (post.run_id != b).values, (post.run_id == b).values
        m = make().fit(post[tr], data)
        pred[te] = m.predict(post[te], data)
    return pred


def lobo_cls(make, single, compound):
    P = np.zeros((len(single), 3))
    for b in sorted(single.run_id.unique()):
        tr, te = (single.run_id != b).values, (single.run_id == b).values
        P[te] = make().fit(single[tr]).predict_proba(single[te])
    Pc = make().fit(single).predict_proba(compound) if len(compound) else np.zeros((0, 3))
    return P, Pc


# =============================================================== metrics
def cra(y, p, cutoff=0.05):
    """Cumulative relative accuracy; weights rise toward end of life; last 5% excluded."""
    m = y >= cutoff
    y, p = y[m], p[m]
    w = np.arange(1, len(y) + 1, dtype=float)
    return np.sum(w * (1 - np.abs(y - p) / y)) / w.sum()


def phm2012_score(y, p, cutoff=0.05):
    """PHM 2012 challenge score (0-1, higher is better). Over-estimating RUL (late) is penalised harder."""
    m = y >= cutoff
    er = 100 * (y[m] - p[m]) / y[m]
    a = np.where(er <= 0, np.exp(-np.log(0.5) * er / 5), np.exp(np.log(0.5) * er / 20))
    return a.mean()


def rul_per_bearing(frame, pred, name):
    rows = []
    for b in sorted(frame.run_id.unique()):
        m = (frame.run_id == b).values
        y, p = frame.rul_norm.values[m], pred[m]
        rows.append({'model': name, 'bearing': b, 'RMSE': np.sqrt(np.mean((y - p) ** 2)),
                     'MAE': np.mean(np.abs(y - p)), 'bias': np.mean(p - y), 'CRA': cra(y, p),
                     'PHM_score': phm2012_score(y, p)})
    return pd.DataFrame(rows)


def rul_metrics(frame, pred, name):
    pb = rul_per_bearing(frame, pred, name)
    pb = pb[~pb.bearing.isin(FLAGGED)]
    ev = ~frame.run_id.isin(FLAGGED).values
    r2 = r2_score(frame.rul_norm.values[ev], pred[ev], sample_weight=rul_weights(frame.run_id.values[ev]))
    return {'model': name, 'RMSE': pb.RMSE.median(), 'MAE': pb.MAE.median(), 'R2': r2,
            'CRA': pb.CRA.median(), 'PHM_score': pb.PHM_score.mean()}


RUL_METRIC_DIRECTION = {'RMSE': 'low', 'MAE': 'low', 'R2': 'high', 'CRA': 'high', 'PHM_score': 'high'}


def cls_metrics(single, P, name):
    ev = ~single.run_id.isin(FLAGGED).values
    y, pred = single.y.values[ev], P.argmax(1)[ev]
    bw = (1.0 / single.run_id.map(single.run_id.value_counts())).values[ev]
    vote = pd.Series(P.argmax(1)).groupby(single.run_id.values).agg(lambda s: s.value_counts().idxmax())
    truth = single.groupby('run_id').y.first()
    right = (vote == truth)[~vote.index.isin(FLAGGED)]
    try:
        auc = roc_auc_score(y, P[ev], multi_class='ovr', average='macro', sample_weight=bw)
    except ValueError:
        auc = np.nan
    return {'model': name,
            'macro_F1': f1_score(y, pred, average='macro', sample_weight=bw),
            'balanced_accuracy': balanced_accuracy_score(y, pred, sample_weight=bw),
            'macro_precision': precision_score(y, pred, average='macro', sample_weight=bw, zero_division=0),
            'kappa': cohen_kappa_score(y, pred, sample_weight=bw),
            'ROC_AUC': auc,
            'vote_accuracy': right.mean()}


CLS_METRIC_DIRECTION = {'macro_F1': 'high', 'balanced_accuracy': 'high', 'macro_precision': 'high',
                        'kappa': 'high', 'ROC_AUC': 'high', 'vote_accuracy': 'high'}


def effectiveness(table, directions):
    """Rank-based score: per metric, best model = 100, worst = 0 (ties share the average rank).
    The effectiveness score is the mean over metrics. Ranks are robust to the very large errors of a few models."""
    n = len(table)
    scores = pd.DataFrame(index=table.index)
    for col, d in directions.items():
        rank = table[col].rank(ascending=(d == 'low'), method='average')
        scores[col] = 100 * (n - rank) / (n - 1)
    out = table.copy()
    out['effectiveness'] = scores.mean(axis=1)
    out['rank'] = out.effectiveness.rank(ascending=False, method='min').astype(int)
    return out.sort_values('effectiveness', ascending=False), scores


def select_model(scorecard, per_bearing_metric, metric_name, margin=5.0, alpha=0.05):
    """Highest effectiveness score wins. A simpler model replaces it only if it scores within `margin`
    points AND a Wilcoxon signed-rank test on the per-bearing metric finds no difference (p >= alpha)."""
    top = scorecard.index[0]
    chosen, reasons = top, [f'{top} has the highest effectiveness score ({scorecard.loc[top, "effectiveness"]:.1f}).']
    for m in scorecard.index[1:]:
        if COMPLEXITY.get(m, 9) >= COMPLEXITY.get(chosen, 9):
            continue
        gap = scorecard.loc[top, 'effectiveness'] - scorecard.loc[m, 'effectiveness']
        if gap > margin:
            continue
        a, b = per_bearing_metric[top], per_bearing_metric[m]
        p = wilcoxon(a, b).pvalue if (a - b).abs().sum() > 0 else 1.0
        reasons.append(f'{m} is simpler, {gap:.1f} points behind, Wilcoxon p = {p:.2f} on per-bearing '
                       f'{metric_name}.')
        if p >= alpha:
            chosen = m
            reasons.append(f'-> no detectable difference, so the simpler {m} is chosen.')
    if chosen == top:
        reasons.append('No simpler model qualifies, so it is kept.')
    return chosen, reasons
