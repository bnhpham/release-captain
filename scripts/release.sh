#!/usr/bin/env bash
# Usage: scripts/release.sh <tag>   (image $REG/api:<tag> must already be pushed)
set -euo pipefail
NS=docuscale
REG=europe-west1-docker.pkg.dev/project-5e2f3275-ad6e-41b7-bc9/docuscale
TAG=$1
mkdir -p results

DIGEST=$(gcloud artifacts docker images describe "$REG/api:$TAG" --format='value(image_summary.digest)')
PREV=$(helm status docuscale -n $NS -o json | jq .version) # known-good revision BEFORE upgrade
echo "API digest: $DIGEST | known-good Helm revision: $PREV"

# Smoke test (1 simple input)
smoke() {
  kubectl -n $NS run smoke-$RANDOM --rm -i --restart=Never --image=curlimages/curl -- \
    -sS --fail-with-body --connect-timeout 5 --retry 3 --retry-delay 2 -m 70 -X POST http://docuscale/process -H 'Content-Type: application/json' \
    -d '{"text":"Invoice 123. Total: EUR 50. Payment due in 14 days."}' | grep '"category"'
}
# Rollback (go back + prove it worked)
rollback() {
  echo "Candidate $TAG REJECTED ($1) -> rolling back to revision $PREV"
  helm rollback docuscale $PREV -n $NS --wait --timeout 10m
  smoke || { echo "Rollback smoke test FAILED too"; exit 2; }
  echo "Stable revision $PREV restored and serving"; helm history docuscale -n $NS --max 4
  exit 1
}

helm upgrade --install docuscale charts/docuscale -n $NS \
  --set api.digest=$DIGEST --set api.version=$TAG \
  --force-conflicts --wait --timeout 10m || rollback "Pods not Ready"

# release manifest = the exact combination being tested
jq -n --arg tag "$TAG" --arg api "$DIGEST" \
  --arg llm "$(kubectl -n $NS get deploy llm -o jsonpath='{.spec.template.spec.containers[0].image}')" \
  --arg prompt "$(sha256sum app/prompts/process_v1.txt | cut -c1-12)" \
  --argjson model "$(cat model-manifest.json)" \
  --argjson rev "$(helm status docuscale -n $NS -o json | jq .version)" \
  '{release:$tag, helm_revision:$rev, api_digest:$api, llm_image:$llm,
    prompt:{file:"process_v1.txt", hash:$prompt},
    decoding:{temperature:0.1, max_tokens:100, ctx:1024}, model:$model}' \
  > results/release-$TAG.json
cat results/release-$TAG.json

smoke || rollback "smoke test"

# AI quality gate against the real model using eval data
kubectl -n $NS port-forward svc/docuscale 8080:80 >/dev/null & PF=$!
sleep 5
python eval/run_eval.py http://localhost:8080 $TAG || { kill $PF; rollback "evaluation gate"; }
kill $PF
echo "Candidate $TAG PASSED all gates"
helm history docuscale -n $NS --max 3