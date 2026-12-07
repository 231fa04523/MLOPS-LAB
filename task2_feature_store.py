import os
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

RAW_FEATURES = [
    "discharge_pressure",
    "motor_temperature",
    "vibration",
    "duty_cycle",
    "days_since_service",
    "filter_pressure_drop",
    "cooling_airflow",
    "standby_compressor",
]

ENGINEERED_FEATURES = [
    "thermal_load_index",
    "cooling_deficit_ratio",
    "mechanical_wear_stress",
    "filter_clog_rate",
]

ALL_MODEL_FEATURES = RAW_FEATURES + ENGINEERED_FEATURES


class CompressorFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Task 2: Feature Engineering and Feature Store
    Deterministic feature transformer shared identically across training,
    validation, locked testing, batch inference, and FastAPI serving.
    """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        # 1. Thermal Load Index
        df["thermal_load_index"] = (df["motor_temperature"] * df["duty_cycle"]) / 100.0
        # 2. Cooling Deficit Ratio
        df["cooling_deficit_ratio"] = df["motor_temperature"] / np.maximum(df["cooling_airflow"], 1.0)
        # 3. Mechanical Wear Stress
        df["mechanical_wear_stress"] = df["vibration"] * (1.0 + df["days_since_service"] / 180.0)
        # 4. Filter Clog Rate
        df["filter_clog_rate"] = df["filter_pressure_drop"] / np.maximum(df["discharge_pressure"], 0.1)
        return df[ALL_MODEL_FEATURES]


def build_preprocessing_pipeline(feature_cols=None) -> Pipeline:
    """
    Builds an unfitted preprocessing pipeline (fitted strictly on training data).
    """
    if feature_cols is None:
        feature_cols = ALL_MODEL_FEATURES

    numeric_cols = [c for c in feature_cols if c != "standby_compressor"]
    binary_cols = [c for c in feature_cols if c == "standby_compressor"]

    scaler = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("bin", "passthrough", binary_cols),
        ],
        remainder="drop",
    )
    return Pipeline([
        ("feature_engineering", CompressorFeatureEngineer()),
        ("scaler", scaler),
    ])


def split_version_df(df: pd.DataFrame, seed: int = 21):
    """
    Splits a dataset into 60% training, 20% validation, 20% locked test (seed 21).
    """
    train_df, temp_df = train_test_split(
        df, test_size=0.40, random_state=seed, stratify=df["unscheduled_stop"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=seed, stratify=temp_df["unscheduled_stop"]
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def run_preprocessing():
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("feature_store", exist_ok=True)

    df_v1 = pd.read_csv("data/raw/compressor_v1.csv")
    df_v2 = pd.read_csv("data/raw/compressor_v2.csv")

    # Materialize reusable feature store
    engineer = CompressorFeatureEngineer()
    df_v1_c = df_v1.assign(dataset_version="V1")
    df_v2_c = df_v2.assign(dataset_version="V2")
    combined = pd.concat([df_v1_c, df_v2_c], ignore_index=True)
    transformed = engineer.transform(combined[RAW_FEATURES])
    store_df = pd.concat(
        [combined[["record_id", "dataset_version"]], transformed, combined[["unscheduled_stop"]]],
        axis=1,
    )
    store_df.to_csv("feature_store/feature_store.csv", index=False)

    # Split each version independently (seed 21)
    v1_train, v1_val, v1_test = split_version_df(df_v1, seed=21)
    v2_train, v2_val, v2_test = split_version_df(df_v2, seed=21)

    pd.concat([v1_train, v2_train], ignore_index=True).to_csv("data/processed/train.csv", index=False)
    pd.concat([v1_val, v2_val], ignore_index=True).to_csv("data/processed/val.csv", index=False)
    v1_test.to_csv("data/processed/test_v1.csv", index=False)
    v2_test.to_csv("data/processed/test_v2.csv", index=False)
    pd.concat([v1_test, v2_test], ignore_index=True).to_csv("data/processed/test_pooled.csv", index=False)
    print("Feature store materialized and 60/20/20 splits saved.")


if __name__ == "__main__":
    run_preprocessing()
