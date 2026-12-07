**SET 08: Predicting Abnormal Operation of an Industrial Air Compressor**

**Scenario:** A factory relies on industrial air compressors to maintain pneumatic equipment. High pressure demand, excessive heat, vibration and filter degradation may lead to an operational shutdown. Predict whether the compressor will require an unscheduled stop during its next shift.

Develop, optimize, automate and deploy a complete MLOps solution. Higher independently verified predictive performance earns higher marks. Perform the following five tasks:

1. **Dataset Creation, Versioning and Data Pipeline:** Generate your own synthetic datasets: V1 (800 normal-operation records, seed 42) and V2 (400 changed-condition records, seed 43). Use the following exact CSV column names and input ranges:
a: discharge_pressure (5–12 bar); b: motor_temperature (45–105 °C); c: vibration (1–12 mm/s); d: duty_cycle (20–100 %); e: days_since_service (0–180 days); f: filter_pressure_drop (0.1–2 bar); g: cooling_airflow (40–100 %); h: standby_compressor (0 or 1).
Sample independent normalized inputs a–h from U(0,1), map to the physical ranges above, round integer counts, and recompute normalized values. Binary inputs use Bernoulli(0.5). Extended production shifts increase motor temperature, wear and duty cycle. In V2 replace the specified normalized draws with b: U(0.25, 1), d: U(0.25, 1), e: U(0.25, 1), g: U(0, 0.75); leave the other inputs unchanged.
Risk score = 0.11 × a + 0.16 × b + 0.16 × c + 0.12 × d + 0.10 × e + 0.10 × f + 0.12 × (1-g) + 0.04 × (1-h) + 0.17 × b × d. Set unscheduled_stop = 1 if risk score + N(0, 0.09²) ≥ 0.55; otherwise 0. Draw the noise independently for each record. Retain the generation script and both raw CSVs. Use record_id only as an identifier, not as a model input. Split each version into 60% training, 20% validation and 20% locked test records (seed 21). Build an automated preprocessing pipeline fitted only on training data.


2. **Feature Engineering and Feature Store:** Design at least two useful derived features; compare alternative feature combinations and save a reusable feature file. Demonstrate feature reuse and identical training/inference transformations. Do not use the target, latent noise or the full simulation equation as an input feature.


3. **Model Development and Performance Optimization:** Train at least three distinct algorithms, including a Logistic Regression baseline. Tune at least one candidate and compare models using macro F1-score (primary), precision, recall, accuracy and confusion matrix. Track data versions, parameters and validation metrics in MLflow; select and register the best model. Evaluate the final model and baseline on the locked test set, reporting V1, V2 and pooled results. Select using validation data only.


4. **Workflow Automation, CI/CD and Model Serving:** Automate preprocessing, training and evaluation using Prefect. Configure GitHub Actions to run at least one valid-input test and one invalid-input test. Reject negative vibration and duty cycle above 100%. Serve the registered model through FastAPI with /predict and /health. Return Shutdown Risk or Normal Operation. Demonstrate two valid predictions and one invalid request using an available API client (no Swagger UI).


5. **Performance Evaluation and Submission:** Submit the generation code, both datasets, feature store, training code, MLflow evidence, final fitted preprocessing/model pipeline, API, tests and a PDF report to GitHub. Include architecture, experiments, model comparison, workflow/CI evidence and API outputs. Include predict.py accepting --input and --output CSV paths, producing record_id and prediction columns (0/1 for classification; numerical value for regression). Freeze the final model before submission. The examiner may run it on independently generated unseen records. Submit the repository link.
