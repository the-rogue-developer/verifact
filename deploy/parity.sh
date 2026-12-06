#!/usr/bin/env bash
# Re-run the ONNX parity check on the deployment host (Phase 3, M3), with the deployed image.
#
#   sudo -u deploy /opt/verifact/repo/deploy/parity.sh
#
# Data: ONLY FEVER dev and the Hindi test, copied by hand from the laptop into
#   /opt/verifact/parity/data/processed/fever/dev.jsonl
#   /opt/verifact/parity/data/processed/hindi/translated_test.jsonl
# Fact-check article text (test_time, NewsMeter, the challenge sets) is never copied to the server,
# not even for a moment; the script refuses to run if any other file is in the data folder.
#
# The API is stopped while it runs (~1 h on 2 vCPUs): the check loads every model variant, and the
# host has 4 GB. The report goes to /opt/verifact/parity/results/onnx_parity_<label>.json; copy it
# back to results/serving/ on the laptop and commit it.
set -euo pipefail

VERIFACT_HOME="${VERIFACT_HOME:-/opt/verifact}"
cd "$VERIFACT_HOME"     # not the caller's directory, which the deploy user may not be able to read (see deploy.sh)
WORK="$VERIFACT_HOME/parity"
REPO="$VERIFACT_HOME/repo"
LABEL="${1:-azure}"
IMAGE="ghcr.io/the-rogue-developer/verifact-api:sha-$(cut -c1-12 "$VERIFACT_HOME/state/current")"
ALLOWED=("processed/fever/dev.jsonl" "processed/hindi/translated_test.jsonl")

log() { printf '%s parity: %s\n' "$(date -u +%FT%TZ)" "$*" >&2; }

# 1. The data folder holds exactly the two allowed files, nothing else.
found="$(cd "$WORK/data" && find . -type f | sed 's#^\./##' | sort)"
expected="$(printf '%s\n' "${ALLOWED[@]}" | sort)"
if [[ "$found" != "$expected" ]]; then
	log "refusing: $WORK/data must hold exactly: ${ALLOWED[*]}"
	log "found: $(echo "$found" | tr '\n' ' ')"
	exit 1
fi

mkdir -p "$WORK/bundle" "$WORK/results"
uid="$(id -u):$(id -g)"

# 2. The full model bundle (every variant, for the comparison), at the revision the image pins.
#    The token is mounted as a file readable by this user only, never passed as a variable.
token_file="$(mktemp)"
trap 'rm -f "$token_file"' EXIT
grep -E '^HF_TOKEN=' "$VERIFACT_HOME/.env" | cut -d= -f2- >"$token_file"
log "downloading the full bundle"
docker run --rm --user "$uid" -e HF_TOKEN_PATH=/run/secrets/hf_token -e HF_HOME=/tmp/hf \
	-e HOME=/tmp -v "$token_file:/run/secrets/hf_token:ro" -v "$WORK/bundle:/bundle" "$IMAGE" python -c '
import os
from huggingface_hub import snapshot_download
pins = dict(item.split("=", 1) for item in os.environ["VERIFACT_IMAGE_SET"].split(";"))
snapshot_download(repo_id=pins["serving.bundle.repo_id"], revision=pins["serving.bundle.revision"],
                  repo_type="model", local_dir="/bundle")
'

# 3. Stop the API, run the check in the same image, start the API again (even if the check fails).
log "stopping the API for the check"
"$VERIFACT_HOME/deploy.sh" stop-api
trap 'rm -f "$token_file"; "$VERIFACT_HOME/deploy.sh" start-api' EXIT
docker run --rm --user "$uid" -e HOME=/tmp -e HF_HOME=/data/hf -e HF_HUB_OFFLINE=1 -w /work \
	-v verifact_hf-cache:/data/hf:ro \
	-v "$WORK/bundle/artifacts:/work/artifacts:ro" \
	-v "$WORK/bundle/data/corpus:/work/data/corpus:ro" \
	-v "$WORK/data/processed:/work/data/processed:ro" \
	-v "$REPO/data/relevance:/work/data/relevance:ro" \
	-v "$REPO/configs:/work/configs:ro" \
	-v "$REPO/scripts:/work/scripts:ro" \
	-v "$WORK/results:/work/results" \
	"$IMAGE" python scripts/check_onnx_parity.py --sets fever_dev hindi_test \
	--set "parity.output=results/onnx_parity_${LABEL}.json" serving.threads=2
log "done: $WORK/results/onnx_parity_${LABEL}.json"
