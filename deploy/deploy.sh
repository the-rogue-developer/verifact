#!/usr/bin/env bash
# Deploy, roll back or inspect VeriFact on the server (Phase 3, M3).
#
# Installed as /opt/verifact/deploy.sh. The CI deploy key can run ONLY this script, and only its
# deploy / rollback / status commands: its line in ~deploy/.ssh/authorized_keys starts with
#   command="/opt/verifact/deploy.sh --ci",restrict
# and the command the client asked for arrives in SSH_ORIGINAL_COMMAND. On the server (all commands):
#   sudo -u deploy /opt/verifact/deploy.sh status
#
# Commands:
#   deploy <40-hex commit>   check out that commit's deploy files, pull its image (sha-<first 12>),
#                            start it, and wait for the health check; if it never gets healthy,
#                            go back to the commit that was running before and exit 1
#   rollback                 deploy the previous commit again (the same health gate)
#   status                   the running commit, the previous one and the API's health
#   flush-cache              empty Redis (verdict cache + rate-limit counters), e.g. before a load test
#   reload                   apply an edited /opt/verifact/.env (same commit), then wait for health
#   stop-api | start-api     used by parity.sh, which needs the memory
#
# Why the whole commit and not just the image: the compose file and Caddyfile change with the code,
# so a rollback must restore them too. The repo is public, so the server clones it without credentials.
set -euo pipefail

VERIFACT_HOME="${VERIFACT_HOME:-/opt/verifact}"
# First, leave the caller's directory. `sudo -u deploy deploy.sh` keeps the admin's working directory
# (e.g. /home/azureuser, mode 750), which the deploy user can't read, and docker compose fails at start
# when it can't stat its working directory. Every path below is absolute, so nothing else depends on it.
cd "$VERIFACT_HOME" || { printf 'deploy: error: cannot cd to %s\n' "$VERIFACT_HOME" >&2; exit 1; }
REPO="$VERIFACT_HOME/repo"
STATE="$VERIFACT_HOME/state"
IMAGE="${VERIFACT_IMAGE:-ghcr.io/the-rogue-developer/verifact-api}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-900}"    # seconds; a warm start takes ~35 s, a new model bundle downloads first
HEALTH_INTERVAL="${HEALTH_INTERVAL:-5}"

log() { printf '%s deploy: %s\n' "$(date -u +%FT%TZ)" "$*" >&2; }
die() { log "error: $*"; exit 1; }

compose() {
	IMAGE_TAG="$IMAGE_TAG" docker compose -p verifact -f "$REPO/deploy/docker-compose.yml" \
		--env-file "$VERIFACT_HOME/.env" "$@"
}

# The command: from SSH for the CI key (--ci), otherwise from the arguments. Split on spaces; nothing
# is evaluated. The CI key may only deploy, roll back and look: if it leaked, it still couldn't stop
# the API or empty its cache.
if [[ "${1:-}" == --ci ]]; then
	read -r -a ARGS <<<"${SSH_ORIGINAL_COMMAND:-}"
	[[ "${ARGS[0]:-}" =~ ^(deploy|rollback|status)$ ]] || die "the CI key may only run: deploy <commit> | rollback | status"
else
	ARGS=("$@")
fi
ACTION="${ARGS[0]:-status}"
[[ ${#ARGS[@]} -le 2 ]] || die "too many arguments"

is_commit() { [[ "$1" =~ ^[0-9a-f]{40}$ ]]; }
tag_of() { printf 'sha-%s' "${1:0:12}"; }
# compose needs IMAGE_TAG to read the file at all; start() sets the real one.
IMAGE_TAG="$(tag_of "$(cat "$STATE/current" 2>/dev/null || echo 000000000000)")"
MAX_RESTARTS="${MAX_RESTARTS:-2}"          # a server that can't load its models exits; Docker restarts it

restarts() {
	local id
	id="$(compose ps -q api 2>/dev/null || true)"
	[[ -n "$id" ]] && docker inspect --format '{{.RestartCount}}' "$id" 2>/dev/null || echo 0
}

health() {
	local id
	id="$(compose ps -q api 2>/dev/null || true)"
	[[ -n "$id" ]] || { echo "absent"; return; }
	docker inspect --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}' "$id" \
		2>/dev/null || echo "absent"
}

wait_healthy() {
	local waited=0 status
	while (( waited < HEALTH_TIMEOUT )); do
		status="$(health)"
		[[ "$status" == "healthy" ]] && { log "healthy after ${waited} s"; return 0; }
		if (( $(restarts) > MAX_RESTARTS )); then
			log "the API restarted more than $MAX_RESTARTS times (model loading fails?)"
			return 1
		fi
		sleep "$HEALTH_INTERVAL"
		waited=$(( waited + HEALTH_INTERVAL ))
	done
	log "not healthy after ${HEALTH_TIMEOUT} s (last status: ${status:-unknown})"
	return 1
}

# Check out a commit and start its image. Returns non-zero if any step or the health check fails.
start() {
	local commit="$1" before
	before="$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo none)"
	git -C "$REPO" fetch --quiet origin || return 1
	git -C "$REPO" cat-file -e "${commit}^{commit}" 2>/dev/null || { log "commit $commit not found"; return 1; }
	git -C "$REPO" checkout --quiet --detach "$commit" || return 1
	IMAGE_TAG="$(tag_of "$commit")"
	log "pulling $IMAGE:$IMAGE_TAG"
	compose pull --quiet api || return 1
	compose up -d --remove-orphans || return 1
	# Caddy reads its file only at start: restart it when the Caddyfile changed.
	if [[ "$before" != none ]] && ! git -C "$REPO" diff --quiet "$before" "$commit" -- deploy/Caddyfile; then
		log "Caddyfile changed: restarting caddy"
		compose restart caddy || return 1
	fi
	wait_healthy
}

prune() {
	# Keep the images of the running and the previous commit (for a fast rollback), remove older ones.
	local keep=("$(tag_of "$(cat "$STATE/current")")")
	[[ -s "$STATE/previous" ]] && keep+=("$(tag_of "$(cat "$STATE/previous")")")
	docker image ls --format '{{.Repository}}:{{.Tag}}' "$IMAGE" | while read -r ref; do
		local tag="${ref##*:}" wanted=0
		for k in "${keep[@]}"; do [[ "$tag" == "$k" ]] && wanted=1; done
		(( wanted )) || docker image rm "$ref" >/dev/null 2>&1 || true
	done
}

deploy() {
	local target="$1" current=""
	[[ -s "$STATE/current" ]] && current="$(cat "$STATE/current")"
	if [[ "$target" == "$current" && "$(health)" == "healthy" ]]; then
		log "$target is already running and healthy"
		return 0
	fi
	log "deploying $target (running: ${current:-none})"
	if start "$target"; then
		[[ -n "$current" && "$current" != "$target" ]] && echo "$current" >"$STATE/previous"
		echo "$target" >"$STATE/current"
		prune
		log "deployed $target"
		return 0
	fi
	if [[ -z "$current" ]]; then
		die "deploy of $target failed and there is no previous commit to go back to"
	fi
	log "deploy of $target failed: rolling back to $current"
	if start "$current"; then
		die "rolled back to $current; $target was NOT deployed"
	fi
	die "rollback to $current failed too: the API is down, see: docker compose -p verifact logs api"
}

mkdir -p "$STATE"
exec 9>"$STATE/deploy.lock"
flock -n 9 || die "another deploy is running"

case "$ACTION" in
	deploy)
		is_commit "${ARGS[1]:-}" || die "usage: deploy <40-hex commit>"
		deploy "${ARGS[1]}"
		;;
	rollback)
		[[ -s "$STATE/previous" ]] || die "no previous commit recorded"
		previous="$(cat "$STATE/previous")"
		deploy "$previous"
		;;
	status)
		echo "current:  $(cat "$STATE/current" 2>/dev/null || echo none)"
		echo "previous: $(cat "$STATE/previous" 2>/dev/null || echo none)"
		echo "api:      $(health)"
		;;
	flush-cache)
		compose exec -T redis redis-cli FLUSHALL >/dev/null
		log "redis flushed"
		;;
	reload)
		# After editing /opt/verifact/.env: recreate the containers whose settings changed, same commit.
		compose up -d
		wait_healthy || die "the API did not get healthy after the reload"
		;;
	stop-api)
		compose stop api
		log "api stopped (start it again with: start-api)"
		;;
	start-api)
		compose start api
		wait_healthy || die "the API did not get healthy"
		;;
	*)
		die "unknown command '$ACTION' (deploy <commit> | rollback | status | flush-cache | reload | stop-api | start-api)"
		;;
esac
