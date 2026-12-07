import os
import numpy as np
import pandas as pd


def generate_dataset(version: str = "V1", n_samples: int = 800, seed: int = 42) -> pd.DataFrame:
    """
    Task 1: Dataset Creation, Versioning and Data Pipeline
    Generates synthetic industrial air compressor operational records according to SET 08 specs.
    """
    rng = np.random.default_rng(seed)

    # Sample independent normalized inputs u_a .. u_g from U(0, 1)
    u_a = rng.uniform(0.0, 1.0, n_samples)
    u_b = rng.uniform(0.0, 1.0, n_samples)
    u_c = rng.uniform(0.0, 1.0, n_samples)
    u_d = rng.uniform(0.0, 1.0, n_samples)
    u_e = rng.uniform(0.0, 1.0, n_samples)
    u_f = rng.uniform(0.0, 1.0, n_samples)
    u_g = rng.uniform(0.0, 1.0, n_samples)

    # In V2, extended production shifts alter b, d, e, g normalized distributions
    if version.upper() == "V2":
        u_b = rng.uniform(0.25, 1.0, n_samples)
        u_d = rng.uniform(0.25, 1.0, n_samples)
        u_e = rng.uniform(0.25, 1.0, n_samples)
        u_g = rng.uniform(0.0, 0.75, n_samples)

    # Map normalized draws to physical ranges
    discharge_pressure = 5.0 + u_a * (12.0 - 5.0)
    motor_temperature = 45.0 + u_b * (105.0 - 45.0)
    vibration = 1.0 + u_c * (12.0 - 1.0)
    duty_cycle = 20.0 + u_d * (100.0 - 20.0)
    days_since_service = np.round(0.0 + u_e * (180.0 - 0.0)).astype(int)
    filter_pressure_drop = 0.1 + u_f * (2.0 - 0.1)
    cooling_airflow = 40.0 + u_g * (100.0 - 40.0)
    standby_compressor = rng.binomial(1, 0.5, n_samples).astype(int)

    # Recompute normalized values after rounding integer counts
    norm_a = (discharge_pressure - 5.0) / (12.0 - 5.0)
    norm_b = (motor_temperature - 45.0) / (105.0 - 45.0)
    norm_c = (vibration - 1.0) / (12.0 - 1.0)
    norm_d = (duty_cycle - 20.0) / (100.0 - 20.0)
    norm_e = (days_since_service - 0.0) / (180.0 - 0.0)
    norm_f = (filter_pressure_drop - 0.1) / (2.0 - 0.1)
    norm_g = (cooling_airflow - 40.0) / (100.0 - 40.0)
    norm_h = standby_compressor.astype(float)

    # Risk score equation
    risk_score = (
        0.11 * norm_a
        + 0.16 * norm_b
        + 0.16 * norm_c
        + 0.12 * norm_d
        + 0.10 * norm_e
        + 0.10 * norm_f
        + 0.12 * (1.0 - norm_g)
        + 0.04 * (1.0 - norm_h)
        + 0.17 * norm_b * norm_d
    )

    noise = rng.normal(0.0, 0.09, n_samples)
    unscheduled_stop = ((risk_score + noise) >= 0.55).astype(int)

    prefix = "V1" if version.upper() == "V1" else "V2"
    record_ids = [f"{prefix}_{i+1:04d}" for i in range(n_samples)]

    return pd.DataFrame({
        "record_id": record_ids,
        "discharge_pressure": np.round(discharge_pressure, 4),
        "motor_temperature": np.round(motor_temperature, 4),
        "vibration": np.round(vibration, 4),
        "duty_cycle": np.round(duty_cycle, 4),
        "days_since_service": days_since_service,
        "filter_pressure_drop": np.round(filter_pressure_drop, 4),
        "cooling_airflow": np.round(cooling_airflow, 4),
        "standby_compressor": standby_compressor,
        "unscheduled_stop": unscheduled_stop,
    })


def main():
    os.makedirs("data/raw", exist_ok=True)
    df_v1 = generate_dataset(version="V1", n_samples=800, seed=42)
    df_v2 = generate_dataset(version="V2", n_samples=400, seed=43)

    df_v1.to_csv("data/raw/compressor_v1.csv", index=False)
    df_v2.to_csv("data/raw/compressor_v2.csv", index=False)
    print(f"Saved V1 ({len(df_v1)} rows) and V2 ({len(df_v2)} rows)")


if __name__ == "__main__":
    main()
