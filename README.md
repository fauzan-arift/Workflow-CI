# Workflow CI - Diabetes Classification

[![CI](https://github.com/fauzan-arift/Workflow-CI/actions/workflows/ci.yml/badge.svg)](https://github.com/fauzan-arift/Workflow-CI/actions/workflows/ci.yml)

Automatic model retraining with **MLflow Project** and **GitHub Actions**.

## Structure
```
├── .github/workflows/ci.yml
└── MLProject/
    ├── MLProject
    ├── conda.yaml
    ├── modelling.py
    └── diabetes_preprocessing/
```
`artifacts/` is created by the CI and holds the model from the latest run.

## CI flow
The workflow runs on every push to `main`, or manually via *Run workflow*.
1. Set up Python 3.12.7
2. Install dependencies
3. Set the MLflow tracking URI
4. `mlflow run MLProject --env-manager=local`
5. Get the latest MLflow `run_id`
6. Install the model's requirements and check that it loads
7. Commit the run artifacts to `artifacts/` in this repo

## Run locally
```bash
pip install mlflow==2.19.0 scikit-learn pandas numpy
mlflow run MLProject --env-manager=local
```
