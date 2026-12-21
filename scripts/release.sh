#!/usr/bin/env bash
# Usage: scripts/release.sh <tag>   (image $REG/api:<tag> must already be pushed)

set -euo pipefail
NS=docuscale
REG=europe-west1-docker.pkg.dev/project-5e2f3275-ad6e-41b7-bc9/docuscale
TAG=$1

DIGEST=$(gcloud artifacts docker images describe "$REG/api:$TAG" --format='value(image_summary.digest)')
echo "API digest: $DIGEST"
echo "Before:"; helm history docuscale -n $NS --max 1 || true

# Only the API changes. The LLM digest comes unchanged from values.yaml
helm upgrade --install docuscale charts/docuscale -n $NS \
  --set api.digest=$DIGEST --set api.version=$TAG \
  --force-conflicts \
  --wait --timeout 10m

# Smoke test: send a REAL document through the internal Service, inside the cluster
if ! kubectl -n $NS run smoke-$TAG --rm -i --restart=Never --image=curlimages/curl -- \
     -sf -m 120 -X POST http://docuscale/process -H 'Content-Type: application/json' \
     -d '{"text":"Invoice 123. Total: EUR 50. Payment due in 14 days."}' | grep '"category"'; then
  echo "Smoke test failed -> rolling back"
  helm rollback docuscale -n $NS --wait
  exit 1
fi
helm history docuscale -n $NS --max 3