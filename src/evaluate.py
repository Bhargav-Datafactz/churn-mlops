import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, roc_auc_score
import pickle
import json
import csv
import os
import mlflow

os.makedirs("metrics", exist_ok=True)

test = pd.read_csv("data/prepared/test.csv")
X_test = test.drop("churn", axis=1)
y_test = test["churn"]

with open("models/model.pkl", "rb") as f:
    model = pickle.load(f)

predictions = model.predict(X_test)
proba = model.predict_proba(X_test)[:, 1]

metrics = {
    "accuracy": round(accuracy_score(y_test, predictions), 4),
    "f1_score": round(f1_score(y_test, predictions), 4),
    "precision": round(precision_score(y_test, predictions), 4),
    "recall": round(recall_score(y_test, predictions), 4),
    "roc_auc": round(roc_auc_score(y_test, proba), 4)
}

with open("metrics/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

cm = confusion_matrix(y_test, predictions)
with open("metrics/confusion.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["actual", "predicted", "count"])
    for i, actual in enumerate(["no_churn", "churn"]):
        for j, predicted in enumerate(["no_churn", "churn"]):
            writer.writerow([actual, predicted, cm[i][j]])

# Log to MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
experiment = mlflow.get_experiment_by_name("churn-prediction")
runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id],
                          order_by=["start_time DESC"], max_results=1)
if not runs.empty:
    run_id = runs.iloc[0]["run_id"]
    with mlflow.start_run(run_id=run_id):
        for k, v in metrics.items():
            mlflow.log_metric(k, v)
        mlflow.log_artifact("metrics/metrics.json")
        mlflow.log_artifact("metrics/confusion.csv")

for k, v in metrics.items():
    print(f"{k}: {v}")
