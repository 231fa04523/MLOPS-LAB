import argparse
import sys
import joblib
import pandas as pd
from task2_feature_store import RAW_FEATURES


def main():
    """
    Task 5: Standalone Batch Inference Script
    Accepts --input and --output CSV paths and outputs record_id and prediction (0/1).
    """
    parser = argparse.ArgumentParser(
        description="Batch inference CLI for Industrial Air Compressor Unscheduled Stop Prediction"
    )
    parser.add_argument("--input", required=True, help="Path to input CSV file")
    parser.add_argument("--output", required=True, help="Path to save output predictions CSV")
    parser.add_argument(
        "--model",
        default="models/final_pipeline.joblib",
        help="Path to frozen joblib model pipeline",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input)

    if "record_id" not in df.columns:
        df["record_id"] = [f"REC_{i+1:04d}" for i in range(len(df))]

    missing_cols = [c for c in RAW_FEATURES if c not in df.columns]
    if missing_cols:
        print(f"Error: Missing required input columns: {missing_cols}", file=sys.stderr)
        sys.exit(1)

    pipeline = joblib.load(args.model)
    preds = pipeline.predict(df[RAW_FEATURES]).astype(int)

    out_df = pd.DataFrame({
        "record_id": df["record_id"],
        "prediction": preds,
    })
    out_df.to_csv(args.output, index=False)
    print(f"Saved {len(out_df)} predictions to {args.output}")


if __name__ == "__main__":
    main()
