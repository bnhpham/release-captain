# Self-Hosted MLOps Pipeline on Google Kubernetes Engine

This repo demonstrates how to run and release a scalable LLM application with an automated MLOps pipeline. The example app summarizes documents and answers user questions with RAG, using a self-hosted LLM (Qwen2.5-1.5B-Instruct on llama.cpp). It runs on the Google Kubernetes Engine (GKE) and adds LLM pods automatically when load goes up. Every push to the main branch is tested and released automatically, and a release that fails its checks is rolled back. MLflow is used for experiment tracking, model registry and prompt versioning. Prometheus and Grafana monitor the system and send alerts.

## Key Features

- **API**: FastAPI app ([app/main.py](app/main.py)) with `POST /process`, `POST /rag/ask`, `/health`, `/version` and `/metrics`.
- **LLM**: llama.cpp server with the pinned Qwen2.5-1.5B GGUF model ([Dockerfile.llm](Dockerfile.llm), [model-manifest.json](model-manifest.json)).
- **Iterative multi-hop RAG**: [app/rag.py](app/rag.py) searches through several paragraphs and searches again with a new query if the LLM decides that something is missing.
- **Qdrant**: Vector database from HotpotQA, embedded with all-MiniLM-L6-v2 ([rag/index.py](rag/index.py)).
- **MLflow**: Tracks experiments ([eval/run_rag.py](eval/run_rag.py)) and registers all model and prompt versions ([eval/register.py](eval/register.py)).
- **Kubernetes + Helm**: Helm chart in [charts/docuscale/](charts/docuscale/). An HPA runs 1–3 LLM pods and adds one when CPU goes above 65 %.
- **Google Cloud Platform**: GKE cluster, Artifact Registry for the images and Workload Identity so GitHub can deploy without a key file.
- **Continuous Integration**: [ci.yml](.github/workflows/ci.yml) runs ruff, pytest and helm lint, then builds the API image and smoke-tests it.
- **Continuous Delivery**: [release.yml](.github/workflows/release.yml) and [scripts/release.sh](scripts/release.sh) run *build --> check Qdrant --> helm upgrade --> smoke tests --> eval gates (post-deploy/online)*. If a step fails after the deploy has started, they roll back automatically.
- **Evaluation**: 15 test documents for `/process` and 40 [HotpotQA](https://hotpotqa.github.io/) questions for `/rag/ask` in [eval/](eval/). The pass/fail rules are in [eval/RUBRIC.md](eval/RUBRIC.md).
  - *Retrieval Evaluation*: Recall@K, Precision@K, nDCG@K and MRR check if the right paragraphs were found.
  - *Generation*: BLEU, ROUGE-1/2/L and METEOR compare the answer with the correct one.
  - *LLM-as-a-Judge*: Another LLM scores Answer Relevancy and Faithfulness with RAGAS.
- **Monitoring**: Prometheus and Grafana ([monitoring/](monitoring/)), with one dashboard and 3 alerts: error rate, p95 latency, and LLM at max replicas.
- **Load test**: Kubernetes Job in [loadtest/](loadtest/).

## System Architecture

<img src="assets/system_architecture.jpg?" alt="System architecture">

A user sends a document or a question to the API. For a document, the API asks the LLM directly. For a question, it first searches Qdrant for relevant paragraphs. During the interaction between the user and the system, Prometheus collects metrics from both the API and the LLM. A developer's `git push` starts GitHub Actions, which builds the image, deploys it with Helm and rolls back if a check fails. During the release, another LLM judges the RAG answers and MLflow logs the scores.

## Reproduce on GCP

You need `gcloud`, `kubectl`, `helm`, `docker`, `jq` and Python 3.12, a GCP project with billing enabled, and an Anthropic API key for the judge.

### 1. Clone the repo

```bash
git clone https://github.com/bnhpham/release-captain.git
cd release-captain
```

### 2. Get the model (not stored in Git)

```bash
pip install -U huggingface_hub
hf download Qwen/Qwen2.5-1.5B-Instruct-GGUF qwen2.5-1.5b-instruct-q4_k_m.gguf --revision 91cad51170dc346986eccefdc2dd33a9da36ead9 --local-dir models
sha256sum models/qwen2.5-1.5b-instruct-q4_k_m.gguf   # must match sha256 in model-manifest.json
```

### 3. Create the cluster and the registry

Each LLM pod needs 2 CPU and 4 GiB of memory, so pick nodes large enough for 3 of them. Qdrant and the API need a little extra.

```bash
gcloud config set project <PROJECT_ID>
gcloud artifacts repositories create docuscale --repository-format=docker --location=europe-west1
gcloud container clusters create docuscale --zone europe-west1-b --machine-type <machine-type> --num-nodes <n>
gcloud container clusters get-credentials docuscale --zone europe-west1-b
```

### 4. Use your project ID

The project ID is written in `values.yaml`, `release.sh`, `release.yml` and `rbac.yaml`. Replace it everywhere:

```bash
grep -rl project-5e2f3275-ad6e-41b7-bc9 . | xargs sed -i "s/project-5e2f3275-ad6e-41b7-bc9/<PROJECT_ID>/g"
```

### 5. Push the LLM image

```bash
REG=europe-west1-docker.pkg.dev/<PROJECT_ID>/docuscale
gcloud auth configure-docker europe-west1-docker.pkg.dev
docker build -f Dockerfile.llm -t $REG/llm:qwen25-1.5b-q4km-91cad51 .
docker push $REG/llm:qwen25-1.5b-q4km-91cad51
```

Put the pushed digest (`sha256:...`) into `llm.digest` in [charts/docuscale/values.yaml](charts/docuscale/values.yaml).

### 6. First deploy

`release.sh` needs a release that already works, so the first install is done by hand:

```bash
kubectl apply -f k8s/namespace.yaml -f k8s/rbac.yaml
docker build -f Dockerfile.api -t $REG/api:v1 . && docker push $REG/api:v1
DIGEST=$(gcloud artifacts docker images describe $REG/api:v1 --format='value(image_summary.digest)')
helm install docuscale charts/docuscale -n docuscale --set api.digest=$DIGEST --set api.version=v1 --wait --timeout 10m
```

Later releases go through `bash scripts/release.sh <tag>`, which GitHub Actions also uses. They need the next step first.

### 7. Set up Qdrant

Install the vector database in the cluster:

```bash
helm repo add qdrant https://qdrant.github.io/qdrant-helm
helm install qdrant qdrant/qdrant --version 1.21.0 -n docuscale --set persistence.size=5Gi --set resources.requests.cpu=100m --set resources.requests.memory=256Mi --set resources.limits.memory=1Gi --wait
```

Open a tunnel and keep it running. If Qdrant also runs on your computer, stop it first, because it uses the same port:

```bash
kubectl -n docuscale port-forward svc/qdrant 6333:6333
```

Fill the database from a second terminal. The paragraphs are already in [rag/corpus.jsonl](rag/corpus.jsonl):

```bash
pip install -r requirements.txt
python rag/index.py            # prints "Indexed 400"
python rag/index.py --check    # prints nothing if everything is there
```

### 8. Monitoring

```bash
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm repo add grafana https://grafana.github.io/helm-charts
helm install prometheus prometheus-community/prometheus --version 31.3.1 -n monitoring --create-namespace -f monitoring/prometheus-values.yaml
helm install grafana grafana/grafana --version 10.5.15 -n monitoring -f monitoring/grafana-values.yaml

kubectl -n monitoring create configmap docuscale-dashboard --from-file=monitoring/dashboards/docuscale.json
kubectl -n monitoring label configmap docuscale-dashboard grafana_dashboard=1
kubectl -n monitoring create configmap docuscale-alerts --from-file=monitoring/alerts/docuscale-alerts.yaml
kubectl -n monitoring label configmap docuscale-alerts grafana_alert=1
```

Open Grafana at http://localhost:3000 (user `admin`):

```bash
kubectl -n monitoring get secret grafana -o jsonpath='{.data.admin-password}' | base64 -d
kubectl -n monitoring port-forward svc/grafana 3000:80
```

### 9. CI/CD with GitHub Actions

Let GitHub log in to GCP without a key file (Workload Identity):

```bash
gcloud iam service-accounts create github-deployer
gcloud projects add-iam-policy-binding <PROJECT_ID> --member=serviceAccount:github-deployer@<PROJECT_ID>.iam.gserviceaccount.com --role=roles/artifactregistry.writer
gcloud projects add-iam-policy-binding <PROJECT_ID> --member=serviceAccount:github-deployer@<PROJECT_ID>.iam.gserviceaccount.com --role=roles/container.clusterViewer

gcloud iam workload-identity-pools create github --location=global
gcloud iam workload-identity-pools providers create-oidc github --location=global --workload-identity-pool=github \
  --issuer-uri=https://token.actions.githubusercontent.com \
  --attribute-mapping=google.subject=assertion.sub,attribute.repository=assertion.repository \
  --attribute-condition="assertion.repository=='<github-user>/release-captain' && assertion.ref=='refs/heads/main'"
gcloud iam service-accounts add-iam-policy-binding github-deployer@<PROJECT_ID>.iam.gserviceaccount.com --role=roles/iam.workloadIdentityUser \
  --member="principalSet://iam.googleapis.com/projects/<PROJECT_NUMBER>/locations/global/workloadIdentityPools/github/attribute.repository/<github-user>/release-captain"
```

In the GitHub repo, under Settings → Secrets and variables → Actions, add these **variables**:
- `WIF_PROVIDER` = `projects/<PROJECT_NUMBER>/locations/global/workloadIdentityPools/github/providers/github`
- `GCP_SA` = `github-deployer@<PROJECT_ID>.iam.gserviceaccount.com`
- `JUDGE_MODEL` = the Claude model that judges the answers, e.g. `claude-haiku-5-5`

And this **secret**:
- `JUDGE_KEY` = your Anthropic API key

From now on, every push to `main` is released automatically. The release manifest, the eval results and the MLflow data are uploaded as a workflow artifact. If the judge is not available, the release is rolled back too: no score means no release.

### 10. Load test (optional)

```bash
kubectl -n docuscale create configmap loadtest --from-file=loadtest/load.py
kubectl apply -f loadtest/job.yaml
kubectl -n docuscale logs -f job/loadtest
```

Watch the HPA and the latency in Grafana while it runs.

## Run locally

You need Docker and Python 3.12. Get the model first:

```powershell
pip install -U huggingface_hub
hf download Qwen/Qwen2.5-1.5B-Instruct-GGUF qwen2.5-1.5b-instruct-q4_k_m.gguf --revision 91cad51170dc346986eccefdc2dd33a9da36ead9 --local-dir models
Get-FileHash models\qwen2.5-1.5b-instruct-q4_k_m.gguf -Algorithm SHA256
```

The hash must match `sha256` in [model-manifest.json](model-manifest.json). Then choose the RAG prompts and start the three containers (API, LLM and Qdrant):

```powershell
$env:PLANNER_PROMPT="planner_v2"; $env:ANSWER_PROMPT="answer_v3"   # same prompts as in the cluster
docker compose up -d --build
```

Fill Qdrant (only needed once):

```powershell
pip install -r requirements.txt
python rag/index.py
```

Open http://127.0.0.1:8080/docs and try `POST /process` or `POST /rag/ask`. The model server runs on port 8081.

`/rag/ask` only searches the paragraphs that belong to a question, so it needs a question and its ID from [eval/hotpot/](eval/hotpot/):

```json
{
  "question": "The Oberoi family is part of a hotel company that has a head office in what city?",
  "question_id": "5a879ab05542996e4f30887e"
}
```

The correct answer is *Delhi*.

### Run the tests

They use fake model answers and a fake search, so they need neither the model file nor Qdrant:

```powershell
pip install -r requirements.txt pytest
python -m pytest -q
```

### Run the RAG evaluation (optional)

Start MLflow in a second terminal and keep it open:

```powershell
pip install -r requirements.txt -r requirements-eval.txt
mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --port 5000
```

Register the models and prompts once, then run the evaluation. The judge calls the Claude API, which costs money:

```powershell
python eval/register.py

$env:JUDGE_KEY="<your Anthropic API key>"; $env:JUDGE_MODEL="claude-haiku-5-5"
$env:MLFLOW_TRACKING_URI="http://localhost:5000"
python eval/run_rag.py http://localhost:8080 dev my-run
```

Compare the runs at http://localhost:5000. The scores and plots are also saved in [results/](results/).

## License

Model: Qwen2.5-1.5B-Instruct-GGUF, Apache-2.0 ([source](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF)).

Dataset: [rag/corpus.jsonl](rag/corpus.jsonl) and [eval/hotpot/](eval/hotpot/) contain a small part of [HotpotQA](https://hotpotqa.github.io/) (Yang et al., 2018), CC BY-SA 4.0. The paragraphs come from Wikipedia.
