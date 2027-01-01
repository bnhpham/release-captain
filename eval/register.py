"""
Registers the two LLM versions and all RAG prompts in MLflow, so each one gets a version number.
This makes it possible to look up later which model and which prompt an eval run used.
Run it only once: it stops with an error if the model name is already registered.

Usage: python eval/register.py   (needs MLflow running on http://localhost:5000)
"""
import json
from pathlib import Path
import mlflow

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("model-registration")
client = mlflow.MlflowClient()

# Create one model name that holds all versions
client.create_registered_model("docuscale-llm")

# Model versions: v1 = Qwen2.5-1.5B, v2 = Qwen2.5-0.5B
for file in ("model-manifest.json", "model-manifest-v2.json"):
    # Upload the manifest (a small JSON file that describes the model) in its own run
    with mlflow.start_run(run_name=file) as run:
        mlflow.log_artifact(file, "model")

    # Create a new model version that points to the uploaded manifest
    # The manifest fields (e.g. file name and sha256) are also saved as tags
    v = client.create_model_version("docuscale-llm",
                                    f"runs:/{run.info.run_id}/model",
                                    run.info.run_id,
                                    tags=json.loads(Path(file).read_text()),
                                    description="Manifest only. Weights are in the LLM image.")
    
    print(file, "-> version", v.version)

# Prompt versions: register them in order, so MLflow counts them like our file names (v1, v2, ...)
for name, versions in {"planner": (1, 2), "answer": (1, 2, 3)}.items():
    for v in versions:
        text = Path(f"app/prompts/{name}_v{v}.txt").read_text(encoding="utf-8")
        mlflow.genai.register_prompt(f"rag-{name}", text, commit_message=f"{name}_v{v}")