import numpy as np
import pandas as pd


# fixes that do not learn anything from the data, safe before the split
def fix_data(df):
    df = df.copy()
    df['DAYS_EMPLOYED_ANOM'] = np.where(df['DAYS_EMPLOYED'] == 365243, 1, 0)
    df['DAYS_EMPLOYED'] = df['DAYS_EMPLOYED'].replace(365243, np.nan)
    cols = ['DAYS_BIRTH', 'DAYS_EMPLOYED', 'DAYS_REGISTRATION', 'DAYS_ID_PUBLISH', 'DAYS_LAST_PHONE_CHANGE']
    for col in cols:
        new = col.replace('DAYS', 'YEARS')
        df[new] = df[col].abs() / 365.25
        df = df.drop(columns=col)
    df['CODE_GENDER'] = df['CODE_GENDER'].replace('XNA', np.nan)
    df['NAME_FAMILY_STATUS'] = df['NAME_FAMILY_STATUS'].replace('Unknown', np.nan)
    df['ORGANIZATION_TYPE'] = df['ORGANIZATION_TYPE'].replace('XNA', 'Missing')
    return df


# learns drop list, caps, medians, modes and flags from training rows only
def fit_clean(tr):
    info = {}
    pct = tr.isnull().mean() * 100
    drop = []
    for col in tr.columns:
        if pct[col] > 50 and col != 'EXT_SOURCE_1' and col != 'OWN_CAR_AGE':
            drop.append(col)

    caps = {}
    for col in ['AMT_INCOME_TOTAL', 'AMT_CREDIT']:
        caps[col] = [tr[col].quantile(0.01), tr[col].quantile(0.99)]

    med = {}
    mode = {}
    cat = []
    flags = []
    for col in tr.columns:
        if col in drop or col == 'SK_ID_CURR' or col == 'TARGET':
            continue
        if pd.api.types.is_numeric_dtype(tr[col]):
            med[col] = tr[col].median()
            if pct[col] > 1 and col != 'YEARS_EMPLOYED':
                same = False
                for f in flags:
                    if tr[col].isnull().equals(tr[f].isnull()):
                        same = True
                if same == False:
                    flags.append(col)
        else:
            cat.append(col)
    for col in ['CODE_GENDER', 'NAME_FAMILY_STATUS']:
        mode[col] = tr[col].mode()[0]

    info['drop'] = drop
    info['caps'] = caps
    info['med'] = med
    info['mode'] = mode
    info['cat'] = cat
    info['flags'] = flags
    return info


def cap_data(df, info):
    df = df.drop(columns=info['drop'])
    for col in info['caps']:
        low = info['caps'][col][0]
        high = info['caps'][col][1]
        df[col] = np.clip(df[col], low, high)
        df['LOG_' + col] = np.log1p(df[col])
    return df


def fill_data(df, info):
    df = df.copy()
    for col in info['flags']:
        df[col + '_MISS'] = df[col].isnull().astype(int)

    no_car = (df['FLAG_OWN_CAR'] == 'N') & df['OWN_CAR_AGE'].isnull()
    df.loc[no_car, 'OWN_CAR_AGE'] = 0
    df.loc[df['DAYS_EMPLOYED_ANOM'] == 1, 'YEARS_EMPLOYED'] = 0

    for col in info['med']:
        df[col] = df[col].fillna(info['med'][col])
    for col in info['cat']:
        if col in info['mode']:
            df[col] = df[col].fillna(info['mode'][col])
        else:
            df[col] = df[col].fillna('Missing')
    return df


# reads the raw training file and returns the saved train, valid and test rows
def load_split(raw, out):
    df = fix_data(pd.read_csv(raw + 'application_train.csv'))
    parts = []
    for name in ['train', 'valid', 'test']:
        ids = pd.read_csv(out + 'split_ids_' + name + '.csv')
        parts.append(pd.merge(ids, df, on='SK_ID_CURR', how='left'))
    return parts
