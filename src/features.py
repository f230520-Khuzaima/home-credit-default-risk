import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from cleaning import fit_clean, cap_data, fill_data

feats = ['CREDIT_INCOME_RATIO', 'ANNUITY_INCOME_RATIO', 'ANNUITY_CREDIT_RATIO', 'GOODS_CREDIT_RATIO',
         'EMPLOYED_AGE_RATIO', 'INCOME_PER_PERSON', 'EXT_SOURCE_MEAN']


# ratios and averages built from columns of the same row
def add_features(df):
    df = df.copy()
    df['CREDIT_INCOME_RATIO'] = df['AMT_CREDIT'] / df['AMT_INCOME_TOTAL']
    df['ANNUITY_INCOME_RATIO'] = df['AMT_ANNUITY'] / df['AMT_INCOME_TOTAL']
    df['ANNUITY_CREDIT_RATIO'] = df['AMT_ANNUITY'] / df['AMT_CREDIT']
    df['GOODS_CREDIT_RATIO'] = df['AMT_GOODS_PRICE'] / df['AMT_CREDIT']
    df['EMPLOYED_AGE_RATIO'] = df['YEARS_EMPLOYED'] / df['YEARS_BIRTH']
    df['INCOME_PER_PERSON'] = df['AMT_INCOME_TOTAL'] / df['CNT_FAM_MEMBERS']
    df['EXT_SOURCE_MEAN'] = df[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']].mean(axis=1)
    return df


# cap, add features and fill using values learned from training rows
def prep_data(df, info):
    d = add_features(cap_data(df, info))
    d.loc[d['DAYS_EMPLOYED_ANOM'] == 1, 'EMPLOYED_AGE_RATIO'] = 0
    return fill_data(d, info)


# all rows with TARGET = 1 and ratio times as many rows with TARGET = 0
def undersample(df, ratio):
    pos = df[df['TARGET'] == 1]
    neg = df[df['TARGET'] == 0].sample(n=len(pos) * ratio, random_state=42)
    u = pd.concat([pos, neg])
    return u.sample(frac=1, random_state=42)


def add_freq(df, freq):
    df = df.copy()
    for col in freq:
        df[col + '_FREQ'] = df[col].map(freq[col]).fillna(0)
        df = df.drop(columns=col)
    return df


# turns a prepared frame into the model columns
def make_x(d, info):
    d = add_freq(d, info['freq'])
    arr = info['ct'].transform(d)
    x = pd.DataFrame(arr, columns=info['ct'].get_feature_names_out(), index=d.index)
    return x.drop(columns=info['pair_drop'])


# learns everything from the training part it is given
def fit_features(tr):
    info = fit_clean(tr)
    d = add_features(cap_data(tr, info))
    for col in feats:
        info['med'][col] = d[col].median()
    d = prep_data(tr, info)

    low = []
    cats = []
    freq = {}
    for col in info['cat']:
        if d[col].nunique() > 10:
            freq[col] = d[col].value_counts(normalize=True)
        else:
            low.append(col)
            cats.append(sorted(d[col].unique()))
    e = add_freq(d, freq)
    num = []
    for col in e.columns:
        if col != 'SK_ID_CURR' and col != 'TARGET' and col not in low:
            num.append(col)
    enc = OneHotEncoder(categories=cats, drop='first', handle_unknown='ignore', sparse_output=False)
    ct = ColumnTransformer([('onehot', enc, low), ('scale', StandardScaler(), num)], verbose_feature_names_out=False)
    ct.fit(e)
    info['low'] = low
    info['num'] = num
    info['freq'] = freq
    info['ct'] = ct

    # pairs with |r| > 0.9 are found on the whole training part
    info['pair_drop'] = []
    x = make_x(d, info)
    mat = x.corr()
    y = x.corrwith(d['TARGET']).abs()
    names = list(x.columns)
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            r = mat.iloc[i, j]
            if abs(r) > 0.9:
                pairs.append([names[i], names[j], r, y[names[i]], y[names[j]]])
    pairs = pd.DataFrame(pairs, columns=['column_1', 'column_2', 'r', 'target_r_1', 'target_r_2'])
    pairs['abs_r'] = pairs['r'].abs()
    pairs = pairs.sort_values('abs_r', ascending=False)
    pairs['dropped'] = ''
    for k in pairs.index:
        a = pairs.loc[k, 'column_1']
        b = pairs.loc[k, 'column_2']
        if a in info['pair_drop'] or b in info['pair_drop']:
            continue
        first = pairs.loc[k, 'target_r_1'] >= pairs.loc[k, 'target_r_2']
        if a == 'DAYS_EMPLOYED_ANOM':
            first = True
        if b == 'DAYS_EMPLOYED_ANOM':
            first = False
        if first:
            info['pair_drop'].append(b)
            pairs.loc[k, 'dropped'] = b
        else:
            info['pair_drop'].append(a)
            pairs.loc[k, 'dropped'] = a
    info['pairs'] = pairs
    return info
