"""Reusable preprocessing pipeline for the NYC taxi trips dataset (Task 02 bonus).

Usage
-----
    from preprocessing import prepare, build_pipeline
    clean = prepare(raw_df)            # stateless row-level cleaning (types, duplicates, invalid rows)
    pipe = build_pipeline()            # feature engineering -> outlier capping -> encode + scale
    X_train_t = pipe.fit_transform(train)
    X_test_t = pipe.transform(test)    # uses statistics learned on the training data only
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder, OrdinalEncoder

DIST_BANDS = ["short", "medium", "long", "very long"]
GROUP_SIZES = ["solo", "small group", "large group"]

CONT = ["distance", "fare", "tip", "tolls", "total", "trip_duration_min", "avg_speed_mph",
        "fare_per_mile", "tip_pct", "other_charges"]
BOUNDED = ["passengers", "pickup_hour", "pickup_weekday"]
BINARY = ["is_weekend", "is_rush_hour", "is_tipped", "same_borough", "has_toll", "is_airport"]
NOMINAL = ["color", "payment", "time_of_day", "pickup_borough", "dropoff_borough"]
ORDINAL = ["distance_band", "group_size"]
FREQ = ["pickup_zone", "dropoff_zone"]

# Outlier rule: winsorise the extreme upper 1% tail (values above the 99th percentile are set to it).
# IQR fences would cap ~11% of the (right-skewed) distances, which are genuine long trips, so they are used for detection only.
# other_charges is not capped: its values are fixed official surcharges.
CAP_COLUMNS = ["distance", "fare", "total", "trip_duration_min", "avg_speed_mph", "fare_per_mile", "tip", "tolls", "tip_pct"]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Stateless row-level cleaning: fix types, drop duplicates, drop physically impossible trips."""
    df = df.copy()
    df["pickup"] = pd.to_datetime(df["pickup"])
    df["dropoff"] = pd.to_datetime(df["dropoff"])
    df = df.drop_duplicates()
    minutes = (df["dropoff"] - df["pickup"]).dt.total_seconds() / 60
    with np.errstate(divide="ignore", invalid="ignore"):
        speed = df["distance"] / (minutes / 60)
    keep = (minutes > 0) & (df["distance"] > 0) & (speed <= 80)
    return df[keep].reset_index(drop=True)


class TaxiFeatureEngineer(BaseEstimator, TransformerMixin):
    """Fixes missing / invalid values and creates the engineered features (stateless)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        # --- missing / invalid values
        X["passengers"] = X["passengers"].replace(0, 1)  # 0 passengers is a data-entry error -> mode (1)
        pay_missing = X["payment"].isna()
        X.loc[pay_missing, "payment"] = np.where(X.loc[pay_missing, "tip"] > 0, "credit card", "cash")
        for c in ["pickup_zone", "dropoff_zone", "pickup_borough", "dropoff_borough"]:
            X[c] = X[c].fillna("Unknown")
        # --- engineered features
        minutes = (X["dropoff"] - X["pickup"]).dt.total_seconds() / 60
        X["trip_duration_min"] = minutes
        X["avg_speed_mph"] = X["distance"] / (minutes / 60)
        X["pickup_hour"] = X["pickup"].dt.hour
        X["pickup_weekday"] = X["pickup"].dt.dayofweek
        X["is_weekend"] = (X["pickup_weekday"] >= 5).astype(int)
        X["time_of_day"] = pd.cut(X["pickup_hour"], [-1, 5, 11, 17, 23],
                                  labels=["night", "morning", "afternoon", "evening"]).astype(str)
        h = X["pickup_hour"]
        X["is_rush_hour"] = (((h.between(7, 9)) | (h.between(16, 18))) & (X["is_weekend"] == 0)).astype(int)
        X["fare_per_mile"] = X["fare"] / X["distance"]
        X["tip_pct"] = X["tip"] / X["fare"] * 100
        X["is_tipped"] = (X["tip"] > 0).astype(int)
        X["same_borough"] = ((X["pickup_borough"] == X["dropoff_borough"]) & (X["pickup_borough"] != "Unknown")).astype(int)
        X["other_charges"] = (X["total"] - X["fare"] - X["tip"] - X["tolls"]).clip(lower=0).round(2)
        X["has_toll"] = (X["tolls"] > 0).astype(int)
        X["is_airport"] = (X["pickup_zone"].str.contains("Airport") | X["dropoff_zone"].str.contains("Airport")).astype(int)
        X["distance_band"] = pd.cut(X["distance"], [0, 1, 3, 8, np.inf], labels=DIST_BANDS).astype(str)
        X["group_size"] = pd.cut(X["passengers"], [0, 1, 3, 99], labels=GROUP_SIZES).astype(str)
        return X


class OutlierCapper(BaseEstimator, TransformerMixin):
    """Caps the upper tail at the q-th quantile. Limits are learned in fit(), so test data uses training limits."""

    def __init__(self, columns=None, quantile=0.99):
        self.columns = columns
        self.quantile = quantile

    def fit(self, X, y=None):
        cols = self.columns or CAP_COLUMNS
        self.bounds_ = {c: X[c].quantile(self.quantile) for c in cols}
        return self

    def transform(self, X):
        X = X.copy()
        for c, hi in self.bounds_.items():
            X[c] = X[c].clip(upper=hi)
        return X


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replaces each category by its relative frequency in the training data (unseen -> 0)."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.columns_ = list(X.columns)
        self.maps_ = {c: X[c].value_counts(normalize=True).to_dict() for c in self.columns_}
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        return pd.DataFrame({f"{c}_freq": X[c].map(self.maps_[c]).fillna(0.0).values for c in self.columns_},
                            index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{c}_freq" for c in self.columns_])


def build_pipeline() -> Pipeline:
    encode_scale = ColumnTransformer(
        [("cont", StandardScaler(), CONT),
         ("bounded", MinMaxScaler(), BOUNDED),
         ("binary", "passthrough", BINARY),
         ("nominal", OneHotEncoder(handle_unknown="ignore", sparse_output=False), NOMINAL),
         ("ordinal", OrdinalEncoder(categories=[DIST_BANDS, GROUP_SIZES]), ORDINAL),
         ("freq", FrequencyEncoder(), FREQ)],
        remainder="drop", verbose_feature_names_out=False)
    encode_scale.set_output(transform="pandas")
    return Pipeline([("features", TaxiFeatureEngineer()),
                     ("outliers", OutlierCapper()),
                     ("encode_scale", encode_scale)])
