import json
import os
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    confusion_matrix,
)

from task2_feature_store import RAW_FEATURES, ALL_MODEL_FEATURES, build_preprocessing_pipeline


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def train_and_evaluate():
    """
    Task 3: Model Development, Tuning, MLflow Tracking, Selection & Locked Test Evaluation
    """
    os.makedirs("models", exist_ok=True)
    os.makedirs("evidence", exist_ok=True)

    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("SET08_Air_Compressor_Shutdown_Prediction")

    train_df = pd.read_csv("data/processed/train.csv")
    val_df = pd.read_csv("data/processed/val.csv")
    test_v1_df = pd.read_csv("data/processed/test_v1.csv")
    test_v2_df = pd.read_csv("data/processed/test_v2.csv")
    test_pooled_df = pd.read_csv("data/processed/test_pooled.csv")

    X_train, y_train = train_df[RAW_FEATURES], train_df["unscheduled_stop"]
    X_val, y_val = val_df[RAW_FEATURES], val_df["unscheduled_stop"]

    # Compare raw vs raw + engineered features on validation set
    feature_comparison = {}
    for fs_name, fs_cols in {"raw_only": RAW_FEATURES, "raw_plus_engineered": ALL_MODEL_FEATURES}.items():
        with mlflow.start_run(run_name=f"FeatureComparison_{fs_name}"):
            mlflow.log_param("feature_set", fs_name)
            pipe = Pipeline([
                ("prep", build_preprocessing_pipeline(fs_cols)),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ])
            pipe.fit(X_train, y_train)
            metrics = compute_metrics(y_val, pipe.predict(X_val))
            mlflow.log_metric("val_macro_f1", metrics["macro_f1"])
            feature_comparison[fs_name] = metrics

    # Train and tune 3 distinct algorithms (Logistic Regression baseline, Random Forest, Gradient Boosting)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = {
        "LogisticRegression_Baseline": {
            "estimator": LogisticRegression(max_iter=1000, random_state=42),
            "param_grid": {"clf__C": [0.1, 1.0, 10.0]},
        },
        "RandomForest_Tuned": {
            "estimator": RandomForestClassifier(random_state=42),
            "param_grid": {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [5, 8, None],
                "clf__min_samples_leaf": [1, 3],
            },
        },
        "GradientBoosting_Tuned": {
            "estimator": GradientBoostingClassifier(random_state=42),
            "param_grid": {
                "clf__n_estimators": [100, 150],
                "clf__learning_rate": [0.05, 0.1],
                "clf__max_depth": [2, 3],
            },
        },
    }

    best_model_name, best_val_f1, best_pipeline, baseline_pipeline = None, -1.0, None, None
    experiment_results = {}

    for name, cfg in candidates.items():
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_param("data_versions", "V1 (seed 42) + V2 (seed 43)")
            mlflow.log_param("split_seed", 21)

            full_pipe = Pipeline([
                ("prep", build_preprocessing_pipeline(ALL_MODEL_FEATURES)),
                ("clf", cfg["estimator"]),
            ])
            grid = GridSearchCV(full_pipe, param_grid=cfg["param_grid"], scoring="f1_macro", cv=cv, n_jobs=-1)
            grid.fit(X_train, y_train)
            best_est = grid.best_estimator_

            mlflow.log_params(grid.best_params_)
            val_metrics = compute_metrics(y_val, best_est.predict(X_val))
            mlflow.log_metric("val_macro_f1", val_metrics["macro_f1"])
            mlflow.log_metric("val_precision_macro", val_metrics["precision_macro"])
            mlflow.log_metric("val_recall_macro", val_metrics["recall_macro"])
            mlflow.log_metric("val_accuracy", val_metrics["accuracy"])

            mlflow.sklearn.log_model(
                sk_model=best_est,
                artifact_path="model",
                registered_model_name=f"Compressor_{name}",
            )

            experiment_results[name] = {
                "run_id": run.info.run_id,
                "best_params": grid.best_params_,
                "validation_metrics": val_metrics,
            }

            if name == "LogisticRegression_Baseline":
                baseline_pipeline = best_est
            if val_metrics["macro_f1"] > best_val_f1:
                best_val_f1 = val_metrics["macro_f1"]
                best_model_name = name
                best_pipeline = best_est

    # Register winning model in MLflow Model Registry
    with mlflow.start_run(run_name=f"Production_Winner_{best_model_name}"):
        mlflow.log_param("selected_model", best_model_name)
        mlflow.log_metric("selected_val_macro_f1", best_val_f1)
        mlflow.sklearn.log_model(
            sk_model=best_pipeline,
            artifact_path="production_model",
            registered_model_name="IndustrialCompressorShutdownModel",
        )

    # Evaluate final model and baseline on locked test sets (V1, V2, Pooled)
    locked_test_report = {"baseline": {}, "final_model": {}}
    for split_name, df_split in {
        "V1_Locked_Test": test_v1_df,
        "V2_Locked_Test": test_v2_df,
        "Pooled_Locked_Test": test_pooled_df,
    }.items():
        X_t, y_t = df_split[RAW_FEATURES], df_split["unscheduled_stop"]
        locked_test_report["baseline"][split_name] = compute_metrics(y_t, baseline_pipeline.predict(X_t))
        locked_test_report["final_model"][split_name] = compute_metrics(y_t, best_pipeline.predict(X_t))

    # Freeze final fitted preprocessing + model pipeline
    joblib.dump(best_pipeline, "models/final_pipeline.joblib")

    with open("evidence/evaluation_summary.json", "w") as f:
        json.dump({
            "feature_comparison": feature_comparison,
            "validation_results": experiment_results,
            "selected_model": best_model_name,
            "locked_test_results": locked_test_report,
        }, f, indent=2)

    print(f"Best model: {best_model_name} (Val Macro F1: {best_val_f1:.4f})")


if __name__ == "__main__":
    train_and_evaluate()
