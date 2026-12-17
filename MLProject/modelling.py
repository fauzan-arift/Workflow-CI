import argparse
import os

import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score

TARGET = "CLASS"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="diabetes_preprocessing")
    parser.add_argument("--n_estimators", type=int, default=200)
    parser.add_argument("--random_state", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()

    train = pd.read_csv(os.path.join(args.data_dir, "train_preprocessed.csv"))
    test = pd.read_csv(os.path.join(args.data_dir, "test_preprocessed.csv"))
    X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]
    X_test, y_test = test.drop(columns=[TARGET]), test[TARGET]

    mlflow.sklearn.autolog()

    # tracking uri and run id are set by `mlflow run`
    with mlflow.start_run():
        model = RandomForestClassifier(
            n_estimators=args.n_estimators,
            class_weight="balanced",
            random_state=args.random_state,
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
        print(f"F1       : {f1_score(y_test, y_pred, average='weighted'):.4f}")
        print(classification_report(y_test, y_pred, target_names=["N", "P", "Y"]))


if __name__ == "__main__":
    main()
