# Self-Hosted MLOps Pipeline on Google Kubernetes Engine

This repo demonstrates how to run and release a scalable LLM application with an automated MLOps pipeline. The example app sorts short documents into categories and summarizes them using a self-hosted LLM (Qwen2.5-1.5B-Instruct on llama.cpp). It runs on the Google Kubernetes Engine (GKE) and adds LLM pods automatically when load goes up. Every push to the main branch is tested and released automatically, and a release that fails its checks is rolled back. Prometheus and Grafana monitor the system and send alerts.

## Key Features

- **API**: FastAPI app ([app/main.py](app/main.py)) with `POST /process`, `/health`, `/version` and `/metrics`.
- **LLM**: llama.cpp server with the pinned Qwen2.5-1.5B GGUF model ([Dockerfile.llm](Dockerfile.llm), [model-manifest.json](model-manifest.json)).
- **Kubernetes + Helm**: Helm chart in [charts/docuscale/](charts/docuscale/). An HPA runs 1–3 LLM pods and adds one when CPU goes above 65 %.
- **Google Cloud Platform**: GKE cluster, Artifact Registry for the images and Workload Identity so GitHub can deploy without a key file.
- **Continuous Integration**: [ci.yml](.github/workflows/ci.yml) runs ruff, pytest and helm lint, then builds the API image and smoke-tests it.
- **Continuous Delivery**: [release.yml](.github/workflows/release.yml) and [scripts/release.sh](scripts/release.sh) run *build --> helm upgrade --> smoke test --> eval gate (post-deploy/online)*. If a step fails, they roll back automatically.
- **Evaluation**: 15 test documents in [eval/](eval/). The pass/fail rules are in [eval/RUBRIC.md](eval/RUBRIC.md).
- **Monitoring**: Prometheus and Grafana ([monitoring/](monitoring/)), with one dashboard and 3 alerts: error rate, p95 latency, and LLM at max replicas.
- **Load test**: Kubernetes Job in [loadtest/](loadtest/).

## System Architecture

<img src="assets/system_architecture.jpg?" alt="System architecture">

A user sends a document to the API, the API asks the LLM, and Prometheus collects metrics from both. A developer's `git push` starts GitHub Actions, which builds the image, deploys it with Helm and rolls back if a check fails.

## Reproduce on GCP

You need `gcloud`, `kubectl`, `helm`, `docker` and `jq`, and a GCP project with billing enabled.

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

Each LLM pod needs 2 CPU and 4 GiB of memory, so pick nodes large enough for 3 of them.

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

Later releases go through `bash scripts/release.sh <tag>`, which GitHub Actions also uses.

### 7. Monitoring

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

### 8. CI/CD with GitHub Actions

Let GitHub log in to GCP without a key file (Workload Identity):

```bash
gcloud iam service-accounts create github-deployer
gcloud projects add-iam-policy-binding <PROJECT_ID> --member=serviceAccount:github-deployer@<PROJECT_ID>.iam.gserviceaccount.com --role=roles/artifactregistry.writer
gcloud projects add-iam-policy-binding <PROJECT_ID> --member=serviceAccount:github-deployer@<PROJECT_ID>.iam.gserviceaccount.com --role=roles/container.clusterViewer

gcloud iam workload-identity-pools create github --location=global
gcloud iam workload-identity-pools providers create-oidc github --location=global --workload-identity-pool=github \
  --issuer-uri=https://token.actions.githubusercontent.com \
  --attribute-mapping=google.subject=assertion.sub,attribute.repository=assertion.repository \
  --attribute-condition="assertion.repository=='<github-user>/release-captain'"
gcloud iam service-accounts add-iam-policy-binding github-deployer@<PROJECT_ID>.iam.gserviceaccount.com --role=roles/iam.workloadIdentityUser \
  --member="principalSet://iam.googleapis.com/projects/<PROJECT_NUMBER>/locations/global/workloadIdentityPools/github/attribute.repository/<github-user>/release-captain"
```

In the GitHub repo, under Settings → Secrets and variables → Actions → Variables, add:
- `WIF_PROVIDER` = `projects/<PROJECT_NUMBER>/locations/global/workloadIdentityPools/github/providers/github`
- `GCP_SA` = `github-deployer@<PROJECT_ID>.iam.gserviceaccount.com`

From now on, every push to `main` is released automatically. The release manifest and the eval results are uploaded as a workflow artifact.

### 9. Load test (optional)

```bash
kubectl -n docuscale create configmap loadtest --from-file=loadtest/load.py
kubectl apply -f loadtest/job.yaml
kubectl -n docuscale logs -f job/loadtest
```

Watch the HPA and the latency in Grafana while it runs.

## Run locally

Only needs Docker. Get the model first:

```powershell
pip install -U huggingface_hub
hf download Qwen/Qwen2.5-1.5B-Instruct-GGUF qwen2.5-1.5b-instruct-q4_k_m.gguf --revision 91cad51170dc346986eccefdc2dd33a9da36ead9 --local-dir models
Get-FileHash models\qwen2.5-1.5b-instruct-q4_k_m.gguf -Algorithm SHA256
```

The hash must match `sha256` in [model-manifest.json](model-manifest.json). Then start both containers:

```powershell
docker compose up -d --build
```

Open http://127.0.0.1:8080/docs and try `POST /process`. The model server runs on port 8081.

Run the tests (they use a fake model answer, so they don't need the model file):

```powershell
pip install -r requirements.txt pytest
python -m pytest -q
```

## License

Model: Qwen2.5-1.5B-Instruct-GGUF, Apache-2.0 ([source](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF)).
