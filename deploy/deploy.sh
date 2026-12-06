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
#   deploy <40-hex commit>   check out that commit's deploy files, pull its images (sha-<first 12>),
#                            start them, and wait for the health checks (the API, and the Telegram bot
#                            when it is enabled); if they never get healthy, go back to the commit that
#                            was running before and exit 1
#   rollback                 deploy the previous commit again (the same health gate)
#   status                   the running commit, the previous one, and the API's and the bot's health
#   flush-cache              empty Redis (verdict cache + rate-limit counters), e.g. before a load test
#   reload                   apply an edited /opt/verifact/.env (same commit), then wait for health
#   stop-api | start-api     used by parity.sh, which needs the memory
#
# Why the whole commit and not just the image: the compose file and Caddyfile change with the code,
# so a rollback must restore them too. The repo is public, so the server clones it without credentials.
#
# The Telegram bot (M5) is enabled by COMPOSE_PROFILES=bot in .env. When it is, it is pulled and
# health-gated with the API: a release whose bot can't start (a bug, a bad config, a secret it can't read)
# is rolled back. Its health means "the polling loop is alive", not "Telegram is reachable", so a Telegram
# outage never fails a deploy (docs/operations.md, "The bot and deploys").
set -euo pipefail

VERIFACT_HOME="${VERIFACT_HOME:-/opt/verifact}"
# First, leave the caller's directory. `sudo -u deploy deploy.sh` keeps the admin's working directory
# (e.g. /home/azureuser, mode 750), which the deploy user can't read, and docker compose fails at start
# when it can't stat its working directory. Every path below is absolute, so nothing else depends on it.
cd "$VERIFACT_HOME" || { printf 'deploy: error: cannot cd to %s\n' "$VERIFACT_HOME" >&2; exit 1; }
REPO="$VERIFACT_HOME/repo"
STATE="$VERIFACT_HOME/state"
IMAGE="${VERIFACT_IMAGE:-ghcr.io/the-rogue-developer/verifact-api}"
BOT_IMAGE="${VERIFACT_BOT_IMAGE:-ghcr.io/the-rogue-developer/verifact-bot}"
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

# The bot runs when .env enables its profile AND the checked-out compose file has it (older commits don't).
# Not a pipe into grep -q: with pipefail, grep exiting early could fail compose with SIGPIPE (a false "off").
bot_enabled() { grep -qx bot <<<"$(compose config --services 2>/dev/null)"; }

services() {
	echo api
	if bot_enabled; then echo bot; fi
}

container_of() { compose ps -q "$1" 2>/dev/null || true; }

restarts() {
	local id
	id="$(container_of "$1")"
	[[ -n "$id" ]] && docker inspect --format '{{.RestartCount}}' "$id" 2>/dev/null || echo 0
}

health() {
	local id
	id="$(container_of "$1")"
	[[ -n "$id" ]] || { echo "absent"; return; }
	docker inspect --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}' "$id" \
		2>/dev/null || echo "absent"
}

all_healthy() {
	local service
	for service in $(services); do
		[[ "$(health "$service")" == healthy ]] || return 1
	done
}

wait_healthy() {
	local waited=0 service pending=()
	while (( waited < HEALTH_TIMEOUT )); do
		pending=()
		for service in $(services); do
			[[ "$(health "$service")" == healthy ]] || pending+=("$service")
			if (( $(restarts "$service") > MAX_RESTARTS )); then
				log "the $service container restarted more than $MAX_RESTARTS times (see: docker compose -p verifact logs $service)"
				return 1
			fi
		done
		(( ${#pending[@]} == 0 )) && { log "healthy after ${waited} s: $(services | tr '\n' ' ')"; return 0; }
		sleep "$HEALTH_INTERVAL"
		waited=$(( waited + HEALTH_INTERVAL ))
	done
	log "not healthy after ${HEALTH_TIMEOUT} s: ${pending[*]}"
	return 1
}

# An enabled bot needs both of its secrets in .env. A missing one is a setup mistake, not a bad release:
# stop before anything changes, instead of starting a release that can only fail and roll back.
check_env() {
	grep -Eq '^COMPOSE_PROFILES=.*\bbot\b' "$VERIFACT_HOME/.env" 2>/dev/null || return 0
	local name
	for name in TELEGRAM_BOT_TOKEN VERIFACT_BOT_API_KEY; do
		grep -Eq "^${name}=.+" "$VERIFACT_HOME/.env" ||
			die "COMPOSE_PROFILES enables the bot, but $name is empty in .env: nothing was changed (docs/deploy.md, Telegram bot)"
	done
}

# Compose leaves a service's container running when its profile is turned off: remove it explicitly.
remove_disabled_bot() {
	bot_enabled && return 0
	local ids
	ids="$(docker ps -aq --filter label=com.docker.compose.project=verifact --filter label=com.docker.compose.service=bot)"
	[[ -n "$ids" ]] || return 0
	log "the bot is not enabled: removing its container"
	# shellcheck disable=SC2086 # one id per word
	docker rm -f $ids >/dev/null
}

# Check out a commit and start its images. Returns non-zero if any step or a health check fails.
start() {
	local commit="$1" before
	before="$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo none)"
	git -C "$REPO" fetch --quiet origin || return 1
	git -C "$REPO" cat-file -e "${commit}^{commit}" 2>/dev/null || { log "commit $commit not found"; return 1; }
	git -C "$REPO" checkout --quiet --detach "$commit" || return 1
	IMAGE_TAG="$(tag_of "$commit")"
	log "pulling $IMAGE_TAG for: $(services | tr '\n' ' ')"
	# shellcheck disable=SC2046 # one service name per word
	compose pull --quiet $(services) || return 1
	compose up -d --remove-orphans || return 1
	remove_disabled_bot || return 1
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
	docker image ls --format '{{.Repository}}:{{.Tag}}' "$IMAGE" "$BOT_IMAGE" | while read -r ref; do
		local tag="${ref##*:}" wanted=0
		for k in "${keep[@]}"; do [[ "$tag" == "$k" ]] && wanted=1; done
		(( wanted )) || docker image rm "$ref" >/dev/null 2>&1 || true
	done
}

deploy() {
	local target="$1" current=""
	[[ -s "$STATE/current" ]] && current="$(cat "$STATE/current")"
	if [[ "$target" == "$current" ]] && all_healthy; then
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
	die "rollback to $current failed too: check docker compose -p verifact ps, then the logs of the failing service"
}

mkdir -p "$STATE"
exec 9>"$STATE/deploy.lock"
flock -n 9 || die "another deploy is running"

case "$ACTION" in
	deploy)
		is_commit "${ARGS[1]:-}" || die "usage: deploy <40-hex commit>"
		check_env
		deploy "${ARGS[1]}"
		;;
	rollback)
		[[ -s "$STATE/previous" ]] || die "no previous commit recorded"
		previous="$(cat "$STATE/previous")"
		check_env
		deploy "$previous"
		;;
	status)
		echo "current:  $(cat "$STATE/current" 2>/dev/null || echo none)"
		echo "previous: $(cat "$STATE/previous" 2>/dev/null || echo none)"
		echo "api:      $(health api)"
		if bot_enabled; then echo "bot:      $(health bot)"; else echo "bot:      not enabled"; fi
		;;
	flush-cache)
		compose exec -T redis redis-cli FLUSHALL >/dev/null
		log "redis flushed"
		;;
	reload)
		# After editing /opt/verifact/.env: recreate the containers whose settings changed, same commit.
		# Also how the bot is turned on (COMPOSE_PROFILES=bot) or off (remove it from COMPOSE_PROFILES).
		check_env
		if bot_enabled; then compose pull --quiet bot; fi
		compose up -d
		remove_disabled_bot
		wait_healthy || die "not healthy after the reload (see: docker compose -p verifact ps)"
		;;
	stop-api)
		compose stop api
		log "api stopped (start it again with: start-api)"
		;;
	start-api)
		compose start api
		wait_healthy || die "not healthy after start-api"
		;;
	*)
		die "unknown command '$ACTION' (deploy <commit> | rollback | status | flush-cache | reload | stop-api | start-api)"
		;;
esac
