import numpy as np
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedKFold

from features import fit_features, prep_data, make_x, undersample


# fits the preprocessing again inside every fold, on the whole fold training part
def make_folds(tr):
    folds = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for a_idx, b_idx in skf.split(tr, tr['TARGET']):
        a = tr.iloc[a_idx]
        b = tr.iloc[b_idx]
        info = fit_features(a)
        d = prep_data(a, info)
        f = {}
        f['info'] = info
        f['a'] = d[['SK_ID_CURR', 'TARGET']]
        f['b'] = b[['SK_ID_CURR', 'TARGET']]
        f['x_a'] = make_x(d, info)
        f['x_b'] = make_x(prep_data(b, info), info)
        folds.append(f)
    return folds


# only the fold training rows are undersampled, the validation fold is left as it is
def cv_auc(model, folds, ratio):
    arr = []
    for f in folds:
        u = undersample(f['a'], ratio)
        model.fit(f['x_a'].loc[u.index], u['TARGET'])
        p = model.predict_proba(f['x_b'])[:, 1]
        arr.append(roc_auc_score(f['b']['TARGET'], p))
    return np.mean(arr), np.std(arr)


def prf(y, p, t):
    pred = (p >= t).astype(int)
    return [precision_score(y, pred), recall_score(y, pred), f1_score(y, pred)]
