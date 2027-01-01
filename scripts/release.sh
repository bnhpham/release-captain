#!/usr/bin/env bash
# Deploys a new API version to the cluster with Helm and tests it there.
# If a step after the deploy fails, it goes back to the last working version and exits with an error.
# What was released (or why it failed) is saved in results/.
#
# Usage: scripts/release.sh <tag>   (image $REG/api:<tag> must already be pushed)
set -euo pipefail
NS=docuscale
REG=europe-west1-docker.pkg.dev/project-5e2f3275-ad6e-41b7-bc9/docuscale
TAG=$1
mkdir -p results

DIGEST=$(gcloud artifacts docker images describe "$REG/api:$TAG" --format='value(image_summary.digest)')
PREV=$(helm history docuscale -n $NS -o json | jq '[.[] | select(.status=="deployed")][-1].revision') # Pick last revision that really succeeded before upgrade
echo "API digest: $DIGEST | known-good Helm revision: $PREV"

# Smoke test (1 simple input)
smoke() {
  kubectl -n $NS run smoke-$RANDOM --rm -i --restart=Never --image=curlimages/curl -- \
    -sS --fail-with-body --connect-timeout 5 --retry 3 --retry-delay 2 -m 70 -X POST http://docuscale/process -H 'Content-Type: application/json' \
    -d '{"text":"Invoice 123. Total: EUR 50. Payment due in 14 days."}' | grep '"category"'
}
# Open a tunnel, run a command, close the tunnel. Usage: tunnel <service> <ports> <command...>
tunnel() {
  local svc=$1 ports=$2 rc=0; shift 2
  kubectl -n $NS port-forward svc/$svc $ports >/dev/null & local pf=$!
  sleep 5
  "$@" || rc=$?
  kill $pf 2>/dev/null || true; wait $pf 2>/dev/null || true
  return $rc
}
API=http://localhost:8080
# Rollback (go back + prove it worked)
rollback() {
  # $1 = the reason for the rollback. Restore the last working revision, wait until its Pods are ready and check that it really answers.
  # Exit code 2 = even the rollback failed, someone must look at it
  echo "Candidate $TAG REJECTED ($1) -> rolling back to revision $PREV"
  helm rollback docuscale $PREV -n $NS --wait --timeout 10m
  smoke || { echo "Rollback smoke test FAILED too"; exit 2; }

  # Check RAG too. --allow-old skips this check if the restored version is from before RAG existed.
  # Then write down what failed and why (with the MLflow run ID, if the RAG evaluation got that far).
  tunnel docuscale 8080:80 python eval/smoke_rag.py $API --allow-old || { echo "Rollback RAG smoke FAILED"; exit 2; }
  jq -n --arg tag "$TAG" --arg why "$1" --argjson rev "$PREV" \
    --arg run "$(jq -r .mlflow_run_id results/rag-$TAG.json 2>/dev/null || true)" \
    '{release:$tag, status:"failed", reason:$why, restored_revision:$rev, mlflow_run_id:$run}' > results/FAILED-$TAG.json

  echo "Stable revision $PREV restored and serving"; helm history docuscale -n $NS --max 4
  exit 1
}

# Before the deploy: check that the vector database has all paragraphs
# If not, stop here. Nothing was changed yet, so no rollback is needed
tunnel qdrant 6333:6333 python rag/index.py --check || { echo "Vector index not ready, nothing deployed"; exit 1; }

# Deploy the new image and wait up to 10 minutes until all Pods are ready, otherwise roll back
# The digest identifies exactly one image, while a tag could be moved to another image later
helm upgrade --install docuscale charts/docuscale -n $NS \
  --set api.digest=$DIGEST --set api.version=$TAG \
  --force-conflicts --wait --timeout 10m || rollback "Pods not Ready"

# release manifest = the exact combination being tested
# Collect the versions of everything that affects the answers: API image, LLM image, prompt, model and RAG settings
# The RAG settings come from the running API (/version)
jq -n --arg tag "$TAG" --arg api "$DIGEST" \
  --arg llm "$(kubectl -n $NS get deploy llm -o jsonpath='{.spec.template.spec.containers[0].image}')" \
  --arg prompt "$(sha256sum app/prompts/process_v1.txt | cut -c1-12)" \
  --argjson model "$(cat model-manifest.json)" \
  --argjson rev "$(helm status docuscale -n $NS -o json | jq .version)" \
  '{release:$tag, rag:$rag, helm_revision:$rev, api_digest:$api, llm_image:$llm,
    prompt:{file:"process_v1.txt", hash:$prompt},
    decoding:{temperature:0.1, max_tokens:100, ctx:4096}, model:$model}' \
  --argjson rag "$(tunnel docuscale 8080:80 curl -s $API/version | jq .rag)" \
    > results/release-$TAG.json || rollback "release manifest"
cat results/release-$TAG.json

# Test the new version, from quick checks to full evaluations. The first failure triggers the rollback:
# 1. /process answers  2. /rag/ask answers  3. quality of /process  4. quality of RAG (search and answers)
smoke || rollback "smoke test"
tunnel docuscale 8080:80 python eval/smoke_rag.py $API || rollback "RAG smoke test"
tunnel docuscale 8080:80 python eval/run_eval.py $API $TAG || rollback "evaluation gate"
tunnel docuscale 8080:80 python eval/run_rag.py $API release $TAG --gate || rollback "RAG quality gate"
echo "Candidate $TAG PASSED | MLflow run: $(jq -r .mlflow_run_id results/rag-$TAG.json)"
helm history docuscale -n $NS --max 3

# AI quality gate against the real model using eval data
#kubectl -n $NS port-forward svc/docuscale 8080:80 >/dev/null & PF=$!
#sleep 5
#python eval/run_eval.py http://localhost:8080 $TAG || { kill $PF; rollback "evaluation gate"; }
#kill $PF
#echo "Candidate $TAG PASSED all gates"
#helm history docuscale -n $NS --max 3