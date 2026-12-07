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
#   deploy <40-hex commit>   check out that commit's deploy files, pull its images (sha-<first 12>) if
#                            they aren't on the host yet, start redis, api and caddy and wait for the API's
#                            health check, then start the Telegram bot (when enabled) and wait for its
#                            health check. If either never gets healthy, go back to the commit that was
#                            running before and exit 1
#   rollback                 deploy the previous commit again (the same health gates)
#   status                   the running commit, the previous one, and the API's and the bot's health
#   flush-cache              empty Redis (verdict cache + rate-limit counters), e.g. before a load test
#   reload                   apply an edited /opt/verifact/.env (same commit): the core first, then the
#                            bot. A bot that fails here is a setup mistake: it is stopped, the API keeps
#                            running, and the command exits 1
#   stop-api | start-api     used by parity.sh, which needs the memory
#
# Why the whole commit and not just the image: the compose file and Caddyfile change with the code,
# so a rollback must restore them too. The repo is public, so the server clones it without credentials.
#
# The Telegram bot (M5) is enabled by COMPOSE_PROFILES=bot in .env, and its two secrets are files in
# /opt/verifact/secrets, owned by the bot's user (uid 10001), mode 400 (docs/deploy.md, step 11).
# It is started only after the API is healthy, and on its own, so a bot that fails (even a compose-level
# error, as in the incident in docs/operations.md) can never stop or interrupt the API. Its health means
# "the polling loop is alive", not "Telegram is reachable", so a Telegram outage never fails a deploy.
set -euo pipefail

VERIFACT_HOME="${VERIFACT_HOME:-/opt/verifact}"
# First, leave the caller's directory. `sudo -u deploy deploy.sh` keeps the admin's working directory
# (e.g. /home/azureuser, mode 750), which the deploy user can't read, and docker compose fails at start
# when it can't stat its working directory. Every path below is absolute, so nothing else depends on it.
cd "$VERIFACT_HOME" || { printf 'deploy: error: cannot cd to %s\n' "$VERIFACT_HOME" >&2; exit 1; }
REPO="$VERIFACT_HOME/repo"
STATE="$VERIFACT_HOME/state"
SECRETS="$VERIFACT_HOME/secrets"           # the bot's secret files (compose bind-mounts them, read-only)
IMAGE="${VERIFACT_IMAGE:-ghcr.io/the-rogue-developer/verifact-api}"
BOT_IMAGE="${VERIFACT_BOT_IMAGE:-ghcr.io/the-rogue-developer/verifact-bot}"
BOT_UID="${VERIFACT_BOT_UID:-10001}"       # the bot image's user (Dockerfile.bot); it must own its secret files
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-900}"    # seconds; a warm start takes ~35 s, a new model bundle downloads first
BOT_HEALTH_TIMEOUT="${BOT_HEALTH_TIMEOUT:-120}"   # the bot is healthy within seconds; don't wait 15 minutes
HEALTH_INTERVAL="${HEALTH_INTERVAL:-5}"
CORE=(redis api caddy)                     # what the site needs; always started before, and apart from, the bot
PROJECT="${VERIFACT_PROJECT:-verifact}"    # the compose project; tests use their own, never the server's

log() { printf '%s deploy: %s\n' "$(date -u +%FT%TZ)" "$*" >&2; }
die() { log "error: $*"; exit 1; }

compose() {
	IMAGE_TAG="$IMAGE_TAG" VERIFACT_SECRETS_DIR="$SECRETS" docker compose -p "$PROJECT" \
		-f "$REPO/deploy/docker-compose.yml" --env-file "$VERIFACT_HOME/.env" "$@"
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

# ---- what is running ---------------------------------------------------------------------------

# The bot runs when .env enables its profile AND the checked-out compose file has it (older commits don't).
# Not a pipe into grep -q: with pipefail, grep exiting early could fail compose with SIGPIPE (a false "off").
bot_enabled() { grep -qx bot <<<"$(compose config --services 2>/dev/null)"; }
bot_profile_in_env() { grep -Eq '^COMPOSE_PROFILES=.*\bbot\b' "$VERIFACT_HOME/.env" 2>/dev/null; }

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
	[[ "$(health api)" == healthy ]] || return 1
	! bot_enabled || [[ "$(health bot)" == healthy ]]
}

# wait_healthy <timeout s> <service>: healthy in time, or fail early when the container crash-loops.
wait_healthy() {
	local timeout="$1" service="$2" waited=0 status=""
	while (( waited < timeout )); do
		status="$(health "$service")"
		[[ "$status" == "healthy" ]] && { log "$service healthy after ${waited} s"; return 0; }
		if (( $(restarts "$service") > MAX_RESTARTS )); then
			log "the $service container restarted more than $MAX_RESTARTS times (see: docker compose -p $PROJECT logs $service)"
			return 1
		fi
		sleep "$HEALTH_INTERVAL"
		waited=$(( waited + HEALTH_INTERVAL ))
	done
	log "$service not healthy after ${timeout} s (last status: ${status:-unknown})"
	return 1
}

# ---- the bot's secrets ---------------------------------------------------------------------------

# Prints what is wrong with the bot's secret files, or nothing. Only metadata is read (stat), never the
# contents: the deploy user can't read them, on purpose. Owner = the bot's uid and mode 400 (or 600)
# means the container's user can read them and no other user on the host can.
bot_secrets_problem() {
	local name file meta
	for name in telegram_bot_token bot_api_key; do
		file="$SECRETS/$name"
		[[ -e "$file" ]] || { echo "$file is missing"; return; }
		[[ -s "$file" ]] || { echo "$file is empty"; return; }
		meta="$(stat -c '%u %a' "$file")"
		[[ "$meta" == "$BOT_UID 400" || "$meta" == "$BOT_UID 600" ]] ||
			{ echo "$file must be owned by uid $BOT_UID with mode 400 (it is: uid ${meta% *}, mode ${meta#* })"; return; }
	done
}

# Before a deploy or rollback changes anything: an enabled bot needs its secrets. A missing one is a setup
# mistake, not a bad release, so stop here instead of starting a release that can only fail and roll back.
check_bot_setup() {
	bot_profile_in_env || return 0
	local problem
	problem="$(bot_secrets_problem)"
	[[ -z "$problem" ]] || die "COMPOSE_PROFILES enables the bot, but $problem: nothing was changed (docs/deploy.md, step 11)"
}

warn_old_secrets() {
	local name
	for name in TELEGRAM_BOT_TOKEN VERIFACT_BOT_API_KEY; do
		if grep -Eq "^${name}=." "$VERIFACT_HOME/.env" 2>/dev/null; then
			log "warning: $name is still set in .env but no longer used (the bot reads $SECRETS); remove it (docs/operations.md, incident 2026-12-07)"
		fi
	done
}

# ---- starting things -----------------------------------------------------------------------------

# Pull an image only if the host doesn't have it: sha-<commit> tags never change, and a rollback then
# needs no registry at all.
pull_if_missing() {
	local service="$1" image="$2"
	docker image inspect "$image:$IMAGE_TAG" >/dev/null 2>&1 && return 0
	log "pulling $image:$IMAGE_TAG"
	compose pull --quiet "$service"
}

# Compose leaves a service's container running when its profile is turned off: remove it explicitly.
# Works whatever the checked-out compose file says (by label), so also for commits without the bot.
remove_bot() {
	local ids
	ids="$(docker ps -aq --filter "label=com.docker.compose.project=$PROJECT" --filter label=com.docker.compose.service=bot)"
	[[ -n "$ids" ]] || return 0
	log "removing the bot's container ($1)"
	# shellcheck disable=SC2086 # one id per word
	docker rm -f $ids >/dev/null
}

# redis, api and caddy, by name: compose never creates the bot's container here, so nothing the bot
# needs (its image, its secret files, its config) can stop or interrupt the API.
start_core() {
	local before="$1" commit="$2"
	log "starting ${CORE[*]}"
	compose up -d --remove-orphans "${CORE[@]}" || return 1
	# Caddy reads its file only at start: restart it when the Caddyfile changed.
	if [[ "$before" != none && "$before" != "$commit" ]] &&
		! git -C "$REPO" diff --quiet "$before" "$commit" -- deploy/Caddyfile; then
		log "Caddyfile changed: restarting caddy"
		compose restart caddy || return 1
	fi
	wait_healthy "$HEALTH_TIMEOUT" api
}

# Then the bot, on its own. Returns 1 if it can't start or doesn't get healthy (the API is not touched).
start_bot() {
	if ! bot_enabled; then
		remove_bot "the bot is not enabled"
		return 0
	fi
	local problem
	problem="$(bot_secrets_problem)"
	[[ -z "$problem" ]] || { log "bot: $problem"; return 1; }
	pull_if_missing bot "$BOT_IMAGE" || return 1
	log "starting bot"
	compose up -d bot || return 1
	wait_healthy "$BOT_HEALTH_TIMEOUT" bot
}

# Check out a commit and start it. Returns 0 (all healthy), 1 (the core failed) or 2 (the API is healthy
# but the bot failed).
start() {
	local commit="$1" before
	before="$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo none)"
	git -C "$REPO" fetch --quiet origin || return 1
	git -C "$REPO" cat-file -e "${commit}^{commit}" 2>/dev/null || { log "commit $commit not found"; return 1; }
	git -C "$REPO" checkout --quiet --detach "$commit" || return 1
	IMAGE_TAG="$(tag_of "$commit")"
	# Both images before anything restarts: a missing image must not leave the site half-updated.
	pull_if_missing api "$IMAGE" || return 1
	if bot_enabled; then pull_if_missing bot "$BOT_IMAGE" || return 1; fi
	start_core "$before" "$commit" || return 1
	start_bot || return 2
}

prune() {
	# Keep the images of the running and the previous commit (for a fast rollback), remove older ones.
	local keep=("$(tag_of "$(cat "$STATE/current")")")
	[[ -s "$STATE/previous" ]] && keep+=("$(tag_of "$(cat "$STATE/previous")")")
	# One repository per `docker image ls`: it takes at most one (PR #14 passed two, which failed every
	# deploy right after recording it; only the real-compose test, tests/test_deploy_compose.py, saw it).
	local repository ref tag wanted k
	for repository in "$IMAGE" "$BOT_IMAGE"; do
		while read -r ref; do
			tag="${ref##*:}" wanted=0
			for k in "${keep[@]}"; do [[ "$tag" == "$k" ]] && wanted=1; done
			(( wanted )) || docker image rm "$ref" >/dev/null 2>&1 || true
		done < <(docker image ls --format '{{.Repository}}:{{.Tag}}' "$repository")
	done
}

deploy() {
	local target="$1" current="" rc=0
	[[ -s "$STATE/current" ]] && current="$(cat "$STATE/current")"
	if [[ "$target" == "$current" ]] && all_healthy; then
		log "$target is already running and healthy"
		return 0
	fi
	log "deploying $target (running: ${current:-none})"
	start "$target" || rc=$?
	if (( rc == 0 )); then
		[[ -n "$current" && "$current" != "$target" ]] && echo "$current" >"$STATE/previous"
		echo "$target" >"$STATE/current"
		prune
		log "deployed $target"
		return 0
	fi
	# A release whose bot fails is rolled back like one whose API fails: the release is the likely cause.
	if (( rc == 2 )); then log "the API of $target is healthy, but its bot failed"; fi
	if [[ -z "$current" ]]; then
		if (( rc == 2 )); then remove_bot "it failed; the API keeps running"; fi
		die "deploy of $target failed and there is no previous commit to go back to"
	fi
	log "deploy of $target failed: rolling back to $current"
	rc=0
	start "$current" || rc=$?
	case "$rc" in
		0) die "rolled back to $current; $target was NOT deployed" ;;
		2) remove_bot "it fails on the previous release too"
		   die "rolled back to $current, and its API is healthy, but its bot fails too: the cause is the bot's setup (secrets, token), not the release. The bot is stopped; fix it, then: deploy.sh reload" ;;
		*) die "rollback to $current failed too: check docker compose -p verifact ps, then the logs of the failing service" ;;
	esac
}

mkdir -p "$STATE"
exec 9>"$STATE/deploy.lock"
flock -n 9 || die "another deploy is running"

case "$ACTION" in
	deploy)
		is_commit "${ARGS[1]:-}" || die "usage: deploy <40-hex commit>"
		check_bot_setup
		warn_old_secrets
		deploy "${ARGS[1]}"
		;;
	rollback)
		[[ -s "$STATE/previous" ]] || die "no previous commit recorded"
		previous="$(cat "$STATE/previous")"
		check_bot_setup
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
		# The core first; a bot problem here is a setup mistake: keep the API up, stop the bot, exit 1.
		warn_old_secrets
		commit="$(cat "$STATE/current" 2>/dev/null || echo none)"
		start_core "$commit" "$commit" || die "the API did not get healthy after the reload (see: docker compose -p verifact ps)"
		if ! start_bot; then
			remove_bot "it failed; the API keeps running"
			die "the bot failed (see above). The API is up and the bot is stopped: fix its setup, then reload again"
		fi
		log "reloaded"
		;;
	stop-api)
		compose stop api
		log "api stopped (start it again with: start-api)"
		;;
	start-api)
		compose start api
		wait_healthy "$HEALTH_TIMEOUT" api || die "not healthy after start-api"
		;;
	*)
		die "unknown command '$ACTION' (deploy <commit> | rollback | status | flush-cache | reload | stop-api | start-api)"
		;;
esac
