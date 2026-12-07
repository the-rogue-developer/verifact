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
#                            they aren't on the host yet, prepare the database (when enabled; see below),
#                            start redis, api and caddy and wait for the API's health check, then start the
#                            Telegram bot (when enabled) and wait for its health check. If the API or the
#                            bot never gets healthy, go back to the commit that was running before and exit 1
#   rollback                 deploy the previous commit again (the same health gates)
#   status                   the running commit, the previous one, and the API's, the bot's and the
#                            database's health
#   flush-cache              empty Redis (verdict cache + rate-limit counters), e.g. before a load test
#   reload                   apply an edited /opt/verifact/.env or a replaced secret file (same commit): the
#                            database, then the core, then the bot. A bot that fails here is a setup
#                            mistake: it is stopped, the API keeps running, and the command exits 1
#   stop-api | start-api     used by parity.sh, which needs the memory
#   backup                   dump the database into /opt/verifact/backups (checked, then kept 7 days, at
#                            least the newest 3)
#   nightly                  retention (check log and feedback rows older than 1 year, feedback text older
#                            than 180 days), then backup, then old feedback exports go. Run by the systemd
#                            timer deploy/systemd/verifact-nightly.timer (docs/deploy.md, step 12)
#   export-feedback          settled, not yet exported votes as JSON lines into /opt/verifact/exports
#                            (docs/operations.md, "Feedback")
#   review <accepted|rejected> <id>[,<id>...]   the review's result for exported votes
#
# Why the whole commit and not just the image: the compose file and Caddyfile change with the code,
# so a rollback must restore them too. The repo is public, so the server clones it without credentials.
#
# The Telegram bot (M5) is enabled by COMPOSE_PROFILES=bot in .env, and its two secrets are files in
# /opt/verifact/secrets, owned by the bot's user (uid 10001), mode 400 (docs/deploy.md, step 11).
# It is started only after the API is healthy, and on its own, so a bot that fails (even a compose-level
# error, as in the incident in docs/operations.md) can never stop or interrupt the API. Its health means
# "the polling loop is alive", not "Telegram is reachable", so a Telegram outage never fails a deploy.
#
# The database (M4) is enabled by `db` in COMPOSE_PROFILES, and its secrets are files (docs/deploy.md,
# step 12). It is optional for the site, so it never gates a deploy or causes a rollback: postgres is
# started first and on its own, then the migrations run (deploy/migrations, through the container's local
# socket) and verifact_app gets its password; if any of that fails, a warning is logged, `status` shows it,
# and the API starts without the check log. The exit code stays 0 (docs/plans/m4.md, question 2).
set -euo pipefail

VERIFACT_HOME="${VERIFACT_HOME:-/opt/verifact}"
# First, leave the caller's directory. `sudo -u deploy deploy.sh` keeps the admin's working directory
# (e.g. /home/azureuser, mode 750), which the deploy user can't read, and docker compose fails at start
# when it can't stat its working directory. Every path below is absolute, so nothing else depends on it.
cd "$VERIFACT_HOME" || { printf 'deploy: error: cannot cd to %s\n' "$VERIFACT_HOME" >&2; exit 1; }
REPO="$VERIFACT_HOME/repo"
STATE="$VERIFACT_HOME/state"
SECRETS="$VERIFACT_HOME/secrets"           # the bot's and the database's secret files (read-only mounts)
BACKUPS="$VERIFACT_HOME/backups"           # database dumps (mode 700); outside the repo
EXPORTS="$VERIFACT_HOME/exports"           # feedback exports (mode 700, files 600); outside the repo
IMAGE="${VERIFACT_IMAGE:-ghcr.io/the-rogue-developer/verifact-api}"
BOT_IMAGE="${VERIFACT_BOT_IMAGE:-ghcr.io/the-rogue-developer/verifact-bot}"
BOT_UID="${VERIFACT_BOT_UID:-10001}"       # the bot image's user (Dockerfile.bot); it must own its secret files
API_UID="${VERIFACT_API_UID:-10001}"       # the API image's user (Dockerfile): owns checklog_hmac_key
API_GID="${VERIFACT_API_GID:-10001}"       # ... and its group, which may read api/db_password
PG_UID="${VERIFACT_PG_UID:-70}"            # the postgres image's user: the database's secret files
DB_HEALTH_TIMEOUT="${DB_HEALTH_TIMEOUT:-60}"
BACKUP_KEEP_DAYS="${BACKUP_KEEP_DAYS:-7}"
BACKUP_KEEP_MIN="${BACKUP_KEEP_MIN:-3}"    # always kept, however old: a VM that was off still has backups
CHECKS_KEEP="${CHECKS_KEEP:-1 year}"       # the check log's retention (docs/plans/m4.md, question 3)
FEEDBACK_TEXT_KEEP="${FEEDBACK_TEXT_KEEP:-180 days}"   # feedback's claim and comment text (question 3)
FEEDBACK_SETTLE="${FEEDBACK_SETTLE:-1 day}"   # a vote can change for 24 h (feedback.pending_ttl_s); exported after
EXPORT_KEEP_DAYS="${EXPORT_KEEP_DAYS:-30}" # feedback exports on the server; the copy lives on the laptop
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
if [[ "$ACTION" == review ]]; then max_args=3; else max_args=2; fi
[[ ${#ARGS[@]} -le $max_args ]] || die "too many arguments"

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
db_enabled() { grep -qx postgres <<<"$(compose config --services 2>/dev/null)"; }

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

# ---- the database (M4) ---------------------------------------------------------------------------

# Prints what is wrong with the database's secret files, or nothing. Metadata only (stat), like the bot's:
#   secrets/postgres_password          uid 70, mode 400           Postgres only (the owner, at first start)
#   secrets/api/                       mode 711                   the API opens files by name, can't list
#   secrets/api/db_password            uid 70, gid 10001, 440     Postgres (to set it) and the API's group
#   secrets/api/checklog_hmac_key      uid 10001, mode 400        the API only
# secret_file_problem <path under secrets/> <uid> <gid, or - for any> <mode>: what is wrong, or nothing.
secret_file_problem() {
	local file="$SECRETS/$1" uid gid mode
	[[ -e "$file" ]] || { echo "$file is missing"; return; }
	[[ -s "$file" ]] || { echo "$file is empty"; return; }
	read -r uid gid mode < <(stat -c '%u %g %a' "$file")
	if [[ "$uid" != "$2" || "$mode" != "$4" ]] || [[ "$3" != - && "$gid" != "$3" ]]; then
		echo "$file must be uid $2, gid $3, mode $4 (it is: uid $uid, gid $gid, mode $mode)"
	fi
}

db_secrets_problem() {
	local spec problem mode
	[[ -d "$SECRETS/api" ]] || { echo "$SECRETS/api is missing"; return; }
	mode="$(stat -c '%a' "$SECRETS/api")"
	[[ "$mode" == 711 ]] || { echo "$SECRETS/api must have mode 711 (it is: $mode)"; return; }
	for spec in "postgres_password $PG_UID - 400" "api/db_password $PG_UID $API_GID 440" 		"api/checklog_hmac_key $API_UID - 400"; do
		# shellcheck disable=SC2086 # four words
		problem="$(secret_file_problem $spec)"
		[[ -z "$problem" ]] || { echo "$problem"; return; }
	done
}

psql_owner() {
	compose exec -T postgres psql -X -q -v ON_ERROR_STOP=1 -U verifact -d verifact "$@"
}

# Apply the checked-out commit's migrations that the database doesn't have yet, each in one transaction
# together with its row in schema_migrations. A migration that was changed after it was applied (another
# checksum) stops the runner: migrations are append-only (tests/test_migrations.py, CI).
migrate() {
	local dir="$REPO/deploy/migrations" applied file name version sum known
	[[ -d "$dir" ]] || return 0             # a commit from before M4
	psql_owner -c "CREATE TABLE IF NOT EXISTS schema_migrations (version integer PRIMARY KEY,
		name text NOT NULL, sha256 text NOT NULL, applied_at timestamptz NOT NULL DEFAULT now())" || return 1
	applied="$(psql_owner -At -c "SELECT version || ' ' || sha256 FROM schema_migrations")" || return 1
	for file in "$dir"/[0-9][0-9][0-9][0-9]_*.sql; do
		[[ -e "$file" ]] || continue
		name="${file##*/}"
		[[ "$name" =~ ^([0-9]{4})_[a-z0-9_]+\.sql$ ]] || { log "migration $name: not a valid file name"; return 1; }
		version=$(( 10#${BASH_REMATCH[1]} ))
		sum="$(sha256sum "$file" | cut -d' ' -f1)"
		known="$(awk -v v="$version" '$1 == v { print $2 }' <<<"$applied")"
		if [[ -n "$known" ]]; then
			[[ "$known" == "$sum" ]] && continue
			log "migration $name was changed after it was applied (another checksum): refusing to go on"
			return 1
		fi
		log "applying migration $name"
		{ cat "$file"; printf "\nINSERT INTO schema_migrations (version, name, sha256) VALUES (%d, '%s', '%s');\n" \
			"$version" "$name" "$sum"; } | psql_owner -1 -f - >/dev/null ||
			{ log "migration $name failed; none of it was applied"; return 1; }
	done
}

# verifact_app's password from the secret file, read INSIDE the container by psql (\set with a backtick
# command): the password is never in an argument list, an environment variable or a log. Also gives the
# role LOGIN (it is created NOLOGIN). Rotation: replace the file, then `deploy.sh reload`.
sync_app_password() {
	psql_owner -f - >/dev/null <<-'SQL'
		\set pw `cat /run/secrets/db_password`
		ALTER ROLE verifact_app WITH LOGIN PASSWORD :'pw';
	SQL
}

db_warn() {
	DB_RESULT="$1"
	log "warning: database: $1. The API runs without the check log (docs/operations.md, \"Database\")"
}

# Never fails: the outcome goes to $STATE/db (shown by `status`) and to the log.
start_db() {
	local problem
	DB_RESULT=ok
	if ! db_enabled; then
		DB_RESULT="not enabled"
		remove_service postgres "the database is not enabled (its data volume is kept)"
	elif problem="$(db_secrets_problem)" && [[ -n "$problem" ]]; then
		db_warn "$problem"
	elif ! compose up -d postgres; then
		db_warn "postgres could not be started"
	elif ! wait_healthy "$DB_HEALTH_TIMEOUT" postgres; then
		db_warn "postgres is not healthy"
	elif ! migrate; then
		db_warn "migrations failed"
	elif ! sync_app_password; then
		db_warn "could not set verifact_app's password"
	fi
	echo "$DB_RESULT" >"$STATE/db"
}

db_status() {
	db_enabled || { echo "not enabled"; return; }
	local result
	result="$(cat "$STATE/db" 2>/dev/null || echo unknown)"
	case "$(health postgres)" in
		healthy) [[ "$result" == ok ]] && echo healthy || echo "running, but the last deploy said: $result" ;;
		absent) echo "down (no container; last deploy: $result)" ;;
		*) echo "down ($(health postgres); last deploy: $result)" ;;
	esac
}

# Rows older than CHECKS_KEEP go, claims first (they reference the checks); the same for feedback, whose
# claim and comment text goes earlier, after FEEDBACK_TEXT_KEEP (the rating and labels stay until
# CHECKS_KEEP). As the owner, on the socket. The feedback part runs only once migration 0002 is applied.
retention() {
	psql_owner -1 -f - <<-SQL
		DELETE FROM check_claims WHERE request_id IN
			(SELECT request_id FROM checks WHERE created_at < now() - interval '$CHECKS_KEEP');
		DELETE FROM checks WHERE created_at < now() - interval '$CHECKS_KEEP';
		SELECT to_regclass('public.feedback') IS NOT NULL AS has_feedback \gset
		\if :has_feedback
			UPDATE feedback_claims c SET claim = NULL FROM feedback f
				WHERE c.check_id = f.check_id AND c.claim IS NOT NULL
				AND f.created_at < now() - interval '$FEEDBACK_TEXT_KEEP';
			UPDATE feedback SET comment = NULL, text_removed_at = now()
				WHERE text_removed_at IS NULL AND created_at < now() - interval '$FEEDBACK_TEXT_KEEP';
			DELETE FROM feedback_claims WHERE check_id IN
				(SELECT check_id FROM feedback WHERE created_at < now() - interval '$CHECKS_KEEP');
			DELETE FROM feedback WHERE created_at < now() - interval '$CHECKS_KEEP';
		\endif
	SQL
}

# Feedback that can no longer change (its check is older than FEEDBACK_SETTLE, so it can't be re-rated)
# and that hasn't been exported yet, as JSON lines (one vote with its scrubbed claims per line), into
# $EXPORTS (mode 700, files 600). Written to a hidden .partial file first; the rows are marked `exported`
# only after the file is in place, with the same cutoff time, so a failed export marks nothing.
# Copy the file to the laptop's private folder OUTSIDE the repo (docs/operations.md, "Feedback").
export_feedback() {
	local name partial cutoff count marked
	install -d -m 700 "$EXPORTS"
	cutoff="$(psql_owner -At -c "SELECT now() - interval '$FEEDBACK_SETTLE'")" || die "the database can't be read: nothing exported"
	name="feedback-$(date -u +%Y%m%dT%H%M%SZ).jsonl" partial="$EXPORTS/.$name.partial"
	( umask 077; psql_owner -At -v cutoff="$cutoff" -f - >"$partial" <<-'SQL'
		SET client_encoding = 'UTF8';
		SELECT json_build_object(
			'id', f.id, 'created_at', f.created_at, 'channel', f.channel, 'language', f.language,
			'verdict', f.verdict, 'rating', f.rating, 'reason', f.reason, 'comment', f.comment,
			'model_key', f.model_key, 'claims_scrubbed', f.claims_scrubbed,
			'claims', COALESCE((SELECT json_agg(json_build_object('position', c.position, 'claim', c.claim,
				'label', c.label, 'confidence', c.confidence, 'evidence_ids', c.evidence_ids) ORDER BY c.position)
				FROM feedback_claims c WHERE c.check_id = f.check_id), '[]'::json))
		FROM feedback f
		WHERE f.review_status = 'new' AND f.created_at < :'cutoff'::timestamptz
		ORDER BY f.id;
	SQL
	) || { rm -f "$partial"; die "the export query failed: nothing exported"; }
	count="$(grep -c . "$partial" || true)"
	if [[ "$count" -eq 0 ]]; then
		rm -f "$partial"
		log "no new feedback to export (votes are exported once they are older than $FEEDBACK_SETTLE)"
		return 0
	fi
	mv "$partial" "$EXPORTS/$name"
	marked="$(psql_owner -At -v cutoff="$cutoff" -f - <<-'SQL'
		WITH marked AS (UPDATE feedback SET review_status = 'exported'
			WHERE review_status = 'new' AND created_at < :'cutoff'::timestamptz RETURNING 1)
		SELECT count(*) FROM marked;
	SQL
	)" || die "exported $count votes to $EXPORTS/$name, but could not mark them exported (the next export repeats them)"
	log "feedback exported: $EXPORTS/$name ($count votes, $marked marked exported)"
}

# After reviewing an export on the laptop: `review accepted 12,15` / `review rejected 13`. Only exported
# rows can be reviewed (a typo in an id can't touch a vote nobody has seen).
review_feedback() {
	local status="${1:-}" ids="${2:-}" updated given
	[[ "$status" =~ ^(accepted|rejected)$ && "$ids" =~ ^[0-9]+(,[0-9]+)*$ ]] ||
		die "usage: review <accepted|rejected> <id>[,<id>...]   (ids from the export file)"
	updated="$(psql_owner -At -f - <<-SQL
		WITH reviewed AS (UPDATE feedback SET review_status = '$status', reviewed_at = now()
			WHERE id IN ($ids) AND review_status <> 'new' RETURNING 1)
		SELECT count(*) FROM reviewed;
	SQL
	)" || die "the review could not be saved"
	given=$(( $(tr -cd , <<<"$ids" | wc -c) + 1 ))
	log "review: $updated of $given votes marked $status"
	[[ "$updated" -eq "$given" ]] || log "warning: $(( given - updated )) ids are unknown or not exported yet"
}

# Exports on the server are a hand-over, not an archive: deleted after EXPORT_KEEP_DAYS.
prune_exports() {
	[[ -d "$EXPORTS" ]] || return 0
	local file
	while IFS= read -r file; do
		rm -f "$file" && log "old feedback export deleted: ${file##*/}"
	done < <(find "$EXPORTS" -maxdepth 1 -name 'feedback-*.jsonl' -mmin +$(( EXPORT_KEEP_DAYS * 24 * 60 )))
}

# pg_dump -Fc into a hidden .partial file, check that pg_restore can read it back, then rename it into
# place, so a half-written dump never looks like a backup. Then prune.
backup() {
	local name partial
	install -d -m 700 "$BACKUPS"
	name="verifact-$(date -u +%Y%m%dT%H%M%SZ).dump" partial="$BACKUPS/.$name.partial"
	( umask 077; compose exec -T postgres pg_dump -U verifact -d verifact -Fc >"$partial" ) ||
		{ rm -f "$partial"; die "pg_dump failed: no new backup"; }
	compose exec -T postgres pg_restore --list <"$partial" >/dev/null ||
		{ rm -f "$partial"; die "the new dump can't be read back: deleted, no new backup"; }
	mv "$partial" "$BACKUPS/$name"
	log "backup written: $BACKUPS/$name ($(stat -c %s "$BACKUPS/$name") bytes)"
	prune_backups
}

# Delete dumps older than BACKUP_KEEP_DAYS, but never the newest BACKUP_KEEP_MIN.
prune_backups() {
	local files file
	mapfile -t files < <(find "$BACKUPS" -maxdepth 1 -name 'verifact-*.dump' -printf '%T@ %p\n' | sort -rn | cut -d' ' -f2-)
	for file in "${files[@]:$BACKUP_KEEP_MIN}"; do
		if [[ -n "$(find "$file" -mmin +$(( BACKUP_KEEP_DAYS * 24 * 60 )))" ]]; then
			rm -f "$file" && log "old backup deleted: ${file##*/}"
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
# Works whatever the checked-out compose file says (by label), so also for commits without the service.
# Named volumes (the database's data) are not touched.
remove_service() {
	local service="$1" reason="$2" ids
	ids="$(docker ps -aq --filter "label=com.docker.compose.project=$PROJECT" --filter "label=com.docker.compose.service=$service")"
	[[ -n "$ids" ]] || return 0
	log "removing the $service container ($reason)"
	# shellcheck disable=SC2086 # one id per word
	docker rm -f $ids >/dev/null
}
remove_bot() { remove_service bot "$1"; }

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
	start_db                                # never fails: a database problem only means "no check log"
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
		[[ "${DB_RESULT:-ok}" =~ ^(ok|not\ enabled)$ ]] || log "warning: deployed, but the database: $DB_RESULT"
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
if [[ "$ACTION" =~ ^(backup|nightly)$ ]]; then
	flock -w 900 9 || die "a deploy has held the lock for 15 minutes: no backup this time"   # wait for it
else
	flock -n 9 || die "another deploy is running"
fi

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
		echo "db:       $(db_status)"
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
		start_db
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
	backup | nightly)
		db_enabled || die "the database is not enabled: nothing to back up"
		[[ "$(health postgres)" == healthy ]] || die "postgres is not healthy ($(health postgres)): no backup"
		if [[ "$ACTION" == nightly ]]; then
			retention >/dev/null || die "retention failed (the backup was not made either)"
			log "retention: check log and feedback rows older than $CHECKS_KEEP deleted, feedback text older than $FEEDBACK_TEXT_KEEP removed"
		fi
		backup
		if [[ "$ACTION" == nightly ]]; then prune_exports; fi
		;;
	export-feedback | review)
		db_enabled || die "the database is not enabled"
		[[ "$(health postgres)" == healthy ]] || die "postgres is not healthy ($(health postgres))"
		if [[ "$ACTION" == review ]]; then review_feedback "${ARGS[1]:-}" "${ARGS[2]:-}"; else export_feedback; fi
		;;
	*)
		die "unknown command '$ACTION' (deploy <commit> | rollback | status | flush-cache | reload | stop-api | start-api | backup | nightly | export-feedback | review)"
		;;
esac
