import numpy as np
import pandas as pd


def quantile_shift(df, feature, quantile=0.7):
    threshold = df[feature].quantile(quantile)
    train = df[df[feature] <= threshold]
    test = df[df[feature] > threshold]
    return train, test


# ------------------------------------------------
# Income shift
# ------------------------------------------------

def income_shift(df, feature="AMT_INCOME_TOTAL", quantile=0.7):

    threshold = df[feature].quantile(quantile)

    train_df = df[df[feature] <= threshold]
    test_df = df[df[feature] > threshold]

    return train_df, test_df


# ------------------------------------------------
# Age shift
# ------------------------------------------------

def age_shift(df, feature="DAYS_BIRTH", quantile=0.7):

    threshold = df[feature].quantile(quantile)

    train_df = df[df[feature] <= threshold]
    test_df = df[df[feature] > threshold]

    return train_df, test_df


# ------------------------------------------------
# Risk score shift
# (simulate using EXT_SOURCE_1)
# ------------------------------------------------

def risk_score_shift(df, feature="EXT_SOURCE_1", quantile=0.7):

    df = df.dropna(subset=[feature])

    threshold = df[feature].quantile(quantile)

    train_df = df[df[feature] <= threshold]
    test_df = df[df[feature] > threshold]

    return train_df, test_df


# ------------------------------------------------
# Missingness shift
# ------------------------------------------------

def missingness_shift(df, feature="AMT_INCOME_TOTAL", frac=0.2):

    df_copy = df.copy()

    idx = df_copy.sample(frac=frac).index

    df_copy.loc[idx, feature] = np.nan

    train_df = df
    test_df = df_copy

    return train_df, test_df


# ------------------------------------------------
# Noise shift
# ------------------------------------------------

def noise_shift(df, feature="AMT_INCOME_TOTAL", noise_std=0.1):

    df_copy = df.copy()

    noise = np.random.normal(
        0,
        noise_std * df_copy[feature].std(),
        size=len(df_copy)
    )

    df_copy[feature] = df_copy[feature] + noise

    train_df = df
    test_df = df_copy

    return train_df, test_df