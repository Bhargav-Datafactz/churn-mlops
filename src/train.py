import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle
import yaml
import os
import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature

os.makedirs("models", exist_ok=True)

with open("params.yaml") as f:
    params = yaml.safe_load(f)

train = pd.read_csv("data/prepared/train.csv")
X_train = train.drop("churn", axis=1)
y_train = train["churn"]

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("churn-prediction")

with mlflow.start_run():
    mlflow.log_params(params["train"])
    mlflow.log_params(params["preprocess"])
    mlflow.set_tag("model_type", "RandomForest")
    mlflow.set_tag("dataset", "telecom-churn")

    model = RandomForestClassifier(
        n_estimators=params["train"]["n_estimators"],
        max_depth=params["train"]["max_depth"],
        min_samples_split=params["train"]["min_samples_split"],
        random_state=params["train"]["random_state"]
    )
    model.fit(X_train, y_train)

    signature = infer_signature(X_train, model.predict(X_train))
    mlflow.sklearn.log_model(
        model, name="model", signature=signature,
        input_example=X_train.head(3),
        registered_model_name="churn-classifier"
    )

    with open("models/model.pkl", "wb") as f:
        pickle.dump(model, f)

    print("Model trained, logged, and registered!")
