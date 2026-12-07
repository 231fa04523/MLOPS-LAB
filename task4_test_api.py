from fastapi.testclient import TestClient
from task4_fastapi_app import app

client = TestClient(app)


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "healthy"


def test_valid_normal_operation():
    payload = {
        "discharge_pressure": 6.2,
        "motor_temperature": 52.0,
        "vibration": 2.1,
        "duty_cycle": 35.0,
        "days_since_service": 15,
        "filter_pressure_drop": 0.3,
        "cooling_airflow": 90.0,
        "standby_compressor": 1,
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    assert res.json()["status"] == "Normal Operation"


def test_valid_shutdown_risk():
    payload = {
        "discharge_pressure": 11.5,
        "motor_temperature": 102.0,
        "vibration": 11.2,
        "duty_cycle": 96.0,
        "days_since_service": 170,
        "filter_pressure_drop": 1.85,
        "cooling_airflow": 42.0,
        "standby_compressor": 0,
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    assert res.json()["status"] == "Shutdown Risk"


def test_invalid_negative_vibration():
    payload = {
        "discharge_pressure": 8.0,
        "motor_temperature": 70.0,
        "vibration": -1.5,
        "duty_cycle": 60.0,
        "days_since_service": 45,
        "filter_pressure_drop": 0.8,
        "cooling_airflow": 75.0,
        "standby_compressor": 1,
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 422


def test_invalid_duty_cycle_above_100():
    payload = {
        "discharge_pressure": 8.0,
        "motor_temperature": 70.0,
        "vibration": 4.0,
        "duty_cycle": 115.0,
        "days_since_service": 45,
        "filter_pressure_drop": 0.8,
        "cooling_airflow": 75.0,
        "standby_compressor": 1,
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 422


if __name__ == "__main__":
    # Non-Swagger API Client Demonstration
    print("HEALTH:", client.get("/health").json())
    print("VALID 1 (Normal):", client.post("/predict", json={
        "discharge_pressure": 6.2, "motor_temperature": 52.0, "vibration": 2.1,
        "duty_cycle": 35.0, "days_since_service": 15, "filter_pressure_drop": 0.3,
        "cooling_airflow": 90.0, "standby_compressor": 1
    }).json())
    print("VALID 2 (Risk):", client.post("/predict", json={
        "discharge_pressure": 11.5, "motor_temperature": 102.0, "vibration": 11.2,
        "duty_cycle": 96.0, "days_since_service": 170, "filter_pressure_drop": 1.85,
        "cooling_airflow": 42.0, "standby_compressor": 0
    }).json())
    invalid_res = client.post("/predict", json={
        "discharge_pressure": 8.0, "motor_temperature": 70.0, "vibration": -1.5,
        "duty_cycle": 115.0, "days_since_service": 45, "filter_pressure_drop": 0.8,
        "cooling_airflow": 75.0, "standby_compressor": 1
    })
    print("INVALID (Status", invalid_res.status_code, "):", invalid_res.json())
