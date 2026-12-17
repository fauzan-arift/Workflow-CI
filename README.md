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

## CI flow
The workflow runs on every push to `main`, or manually via *Run workflow*.
1. Set up Python 3.12.7
2. Install dependencies
3. `mlflow run MLProject --env-manager=local`
4. Get the latest MLflow `run_id`

## Run locally
```bash
pip install mlflow==2.19.0 scikit-learn pandas numpy
mlflow run MLProject --env-manager=local
```
