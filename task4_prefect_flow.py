from prefect import flow, task
from task1_generate_data import main as generate_data_main
from task2_feature_store import run_preprocessing
from task3_train_mlflow import train_and_evaluate


@task(name="Task-1-Generate-Synthetic-Datasets", retries=1)
def task_generate_data():
    generate_data_main()


@task(name="Task-2-Feature-Store-And-Preprocessing", retries=1)
def task_preprocess():
    run_preprocessing()


@task(name="Task-3-Train-Tune-Evaluate-MLflow", retries=1)
def task_train_evaluate():
    train_and_evaluate()


@flow(name="SET08-Industrial-Air-Compressor-MLOps-Pipeline")
def compressor_mlops_flow():
    """
    Task 4 (Part A): Prefect Workflow Automation
    Orchestrates data generation, feature store materialization, preprocessing, and training.
    """
    task_generate_data()
    task_preprocess()
    task_train_evaluate()


if __name__ == "__main__":
    compressor_mlops_flow()
