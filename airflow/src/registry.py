import mlflow
from mlflow.tracking import MlflowClient

def setup_experiment(name):
    mlflow.set_experiment(name)

def register_model(model, model_name, input_example):
    mlflow.sklearn.log_model(
        sk_model=model,
        name=model_name,
        registered_model_name=model_name,
        input_example=input_example
    )

def promote_to_production(model_name, version):
    client = MlflowClient()
    client.transition_model_version_stage(
        name=model_name,
        version=version,
        stage="Production"
    )

def archive_previous_versions(model_name):
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{model_name}'")
    for v in versions:
        if v.current_stage == "Production":
            client.transition_model_version_stage(
                name=model_name,
                version=v.version,
                stage="Archived"
            )
