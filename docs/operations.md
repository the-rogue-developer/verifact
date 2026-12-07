# Operating the server (runbook)

The short version of day-to-day work on the Azure VM. Setup, the reasons behind each choice and the
measurements are in [`deploy.md`](deploy.md).

**Live:** <https://verifact-ritikesh.duckdns.org>, deployed from `main` by GitHub Actions
(environment `verifact-production`).

## Before you start

```bash
ssh verifact-vm          # over Tailscale only; there is no public SSH port
cd /                     # see below
```
- Run server commands as `sudo -u deploy …` from a folder the `deploy` user can read, such as `/`.
  `sudo` keeps your working directory, and `docker compose` fails in `/home/azureuser`, which `deploy`
  can't read. `deploy.sh` and `parity.sh` `cd /opt/verifact` by themselves; plain `docker` commands
  don't need it, but `cd /` is a safe habit.
- `deploy.sh` subcommands (the script's full list): `deploy <40-hex sha>`, `rollback`, `status`,
  `flush-cache`, `reload`, `stop-api`, `start-api`, `backup`, `nightly`, `export-feedback`,
  `review <accepted|rejected> <ids>`. The CI key can run only `deploy`, `rollback` and `status`.

| Where | What |
|---|---|
| `/opt/verifact/deploy.sh` | the installed deploy script (a copy; see *Updating deploy.sh*) |
| `/opt/verifact/.env` | settings and secrets (mode 600, owner `deploy`); never print or copy it |
| `/opt/verifact/secrets/` | the bot's token and API key as files (dir `deploy` 700; files uid 10001, mode 400: only the bot reads them); `postgres_password` (uid 70, 400) |
| `/opt/verifact/secrets/api/` | the check log's `db_password` (uid 70, gid 10001, 440) and `checklog_hmac_key` (uid 10001, 400); dir 711 |
| `/opt/verifact/backups/` | nightly database dumps (dir 700, files 600, owner `deploy`); see *Database* |
| `/opt/verifact/exports/` | feedback exports for review (dir 700, files 600, owner `deploy`; deleted after 30 days); see *Feedback* |
| `/opt/verifact/repo` | git checkout at the **deployed** commit (detached); `deploy/` holds compose + Caddyfile |
| `/opt/verifact/repo/web` | the web page at `/`, served by Caddy (read-only mount); changes only through a commit |
| `/opt/verifact/state/current`, `previous` | the running commit and the one `rollback` returns to |
| containers | `verifact-caddy-1`, `verifact-api-1`, `verifact-redis-1`; `verifact-bot-1` when the bot is on; `verifact-postgres-1` when the database is on |
| volumes | `verifact_hf-cache` (models, ~3 GB), `verifact_caddy-data` (certificates), `verifact_pg-data` (the database) |

## Check status

```bash
sudo -u deploy /opt/verifact/deploy.sh status        # current / previous commit, API, bot and database health
curl -s https://verifact-ritikesh.duckdns.org/health; echo
curl -s https://verifact-ritikesh.duckdns.org/version; echo   # git_sha must equal state/current
sudo docker ps --format 'table {{.Names}}\t{{.Status}}\t{{.Image}}'
```
- `api` should be `Up … (healthy)`. Right after a deploy, a reboot or a VM start it is `(health: starting)`
  for ~35 s (warm), or about 2 minutes on a cold start.
- UptimeRobot checks `/health` every 5 minutes and emails on failure.

## Read logs

Logs are Docker's json-file, capped at 3 × 10 MB per container.
```bash
sudo docker logs --tail 100 verifact-api-1            # JSON lines; never the message text
sudo docker logs --since 30m verifact-caddy-1         # one JSON line per request (status, duration, uri)
sudo docker logs --tail 50 verifact-redis-1
sudo docker logs --tail 50 verifact-bot-1            # JSON lines; never the text, a Telegram ID or the token
sudo journalctl -u docker --since today               # Docker engine itself
```
**Server-edge latency** (time inside Caddy + API, without the client's network), last hour:
```bash
sudo docker logs --since 1h verifact-caddy-1 2>&1 | python3 -c '
import json, sys
d = sorted(e["duration"] * 1000 for e in (json.loads(l) for l in sys.stdin if l.startswith("{"))
           if e.get("logger", "").startswith("http.log.access") and e["request"]["uri"] == "/verify")
print(f"{len(d)} /verify requests; p50 {d[len(d)//2]:.0f} ms, p95 {d[int(len(d)*0.95)]:.0f} ms" if d else "none")'
```

## Resources

```bash
uptime                                    # load average; > 2 means the 2 vCPUs are queueing
free -h                                   # the API holds ~3.3 GB of the 4 GB; swap is a 2 GB safety net
sudo docker stats --no-stream             # per-container CPU and memory (API cap: 3600m)
df -h /                                   # 32 GB disk; keep > 5 GB free
sudo docker system df                     # images, volumes
sudo dmesg -T | grep -i -E 'oom|killed process'    # was something killed for memory?
```
- B2als_v2 is a **burstable** size: it earns CPU credits while idle and spends them under load. If
  latency degrades after long busy periods, check *CPU Credits Remaining* (portal → VM → Metrics).
- A full disk stops Docker. Old images are pruned by `deploy.sh`; the parity bundle
  (`/opt/verifact/parity/bundle`) is the usual large leftover.

## Cache, settings, stop and start

```bash
sudo -u deploy /opt/verifact/deploy.sh flush-cache   # empties Redis: verdict cache AND rate-limit counters
sudo -u deploy nano /opt/verifact/.env               # then:
sudo -u deploy /opt/verifact/deploy.sh reload        # apply .env (same commit), wait for health
sudo -u deploy /opt/verifact/deploy.sh stop-api      # e.g. to free memory; the site answers 502 meanwhile
sudo -u deploy /opt/verifact/deploy.sh start-api     # and wait for health
```

## Deploy or roll back a specific commit

Prefer GitHub: **Actions → Deploy → Run workflow**, `deploy` + the full 40-character SHA, or
`rollback`. It runs the same `deploy.sh` and then checks the public URL serves that commit.

On the server, the same thing:
```bash
sudo -u deploy /opt/verifact/deploy.sh deploy 0123456789abcdef0123456789abcdef01234567   # full SHA
sudo -u deploy /opt/verifact/deploy.sh rollback      # to state/previous (one step back only)
```
- The commit must be on `main` and its image `ghcr.io/the-rogue-developer/verifact-api:sha-<first 12>`
  must exist (the *Publish image* run for it is green).
- If the new version isn't healthy within the timeout, or crash-loops, `deploy.sh` starts the previous
  commit again and exits 1. To go back more than one step, `deploy` an older SHA.
- Only the current and previous images are kept locally, so an older SHA is pulled again (~500 MB).

**Updating deploy.sh** (the installed copy changes only by hand, on purpose; CI can't change what its
key may run). After a merge that changed `deploy/deploy.sh` has been deployed:
```bash
sudo install -o deploy -g deploy -m 750 /opt/verifact/repo/deploy/deploy.sh /opt/verifact/deploy.sh
```

## The Telegram bot

Setup, turning it on and off, and rotating its token: [`deploy.md`, step 11](deploy.md#11-telegram-bot-optional-m5).

**How it works.** `verifact-bot-1` long-polls Telegram (`getUpdates`, 50 s): only outgoing connections,
so there is no port, webhook or public route. For each text message it calls `POST /verify` on
`api:8000` over the private network with its own API key, **one check at a time**, with up to 5 more
waiting in the bot. Beyond that users get "too many checks are waiting". The API serves one inference
at a time with a queue of 2, so the bot alone can never fill the API's queue and push web users into 503s.
Each Telegram user gets 5 checks a minute and 200 a day (the web page's anonymous limit), counted in the
bot's memory: a restart resets them.

**The bot and deploys: what fails a release and what doesn't.**

**Order, always:** `deploy.sh` starts redis, the API and Caddy by name, waits until the API is healthy,
and only then starts the bot on its own (`up -d bot`). Compose never creates the bot's container in the
same `up` as the API, so nothing about the bot (its image, secret files or settings) can stop or interrupt
the API. That's the lesson of the incident below.

| Problem | Whose fault | On `deploy` / `rollback` | On `reload` |
|---|---|---|---|
| The bot crashes at start, crash-loops or never gets healthy (a bug, a bad setting, a rejected token), or compose can't create its container | on deploy: the release (it's what changed) | the API of the new release is already healthy; the whole release is **rolled back** (API and bot). If the previous release's bot fails too, the cause is the setup: its API stays up, the bot is stopped, exit 1 | a setup mistake (`.env` is what changed): **the API keeps running**, the bot is stopped (container removed), exit 1 naming the problem |
| The bot is enabled but a secret file is missing, empty, or has the wrong owner/mode | setup | refused **before changing anything** ("… : nothing was changed") | the API part is applied; the bot isn't started; exit 1 |
| Telegram unreachable, slow or answering errors (5xx, 409, 429) | not ours | logged as `telegram_unreachable` / `telegram_conflict`, retried with backoff (2, 4 … 60 s); **the bot stays healthy and no deploy fails** | the same |
| The API down, busy or slow | the API's own gate | the bot replies "server busy / can't be reached, try again"; the API's own health check gates the deploy | the same |

The rule behind it: rolling back is only useful when the new release caused the failure. A Telegram
outage would fail every release equally, and rolling back can't fix it, so it must never fail a deploy.
That's why the health check isn't "Telegram answered". It's a **heartbeat** file that the polling loop
touches on every iteration, including after a failed poll and its backoff. It means "the loop is alive and
handling errors". Docker marks the bot unhealthy when the file is older than 3 minutes (the longest
normal gap is a 65 s poll plus a 60 s backoff). The container is read-only; the heartbeat is on a 1 MB tmpfs (`/tmp`).

**Checks:**
```bash
sudo docker logs --since 1h verifact-bot-1 | grep -c '"check_done"'            # checks answered
sudo docker logs --since 1h verifact-bot-1 | grep -E 'telegram_unreachable|check_failed|rate_limited|busy_refused'
sudo docker inspect --format '{{.State.Health.Status}} restarts={{.RestartCount}}' verifact-bot-1
```
- `telegram_conflict` (409) means something else is polling with the same token: a second copy of the
  bot (e.g. you ran it on the laptop with the production token), or a webhook was set. Stop the other copy.
- Logs carry a `user` field: an 8-character code from a salted hash of the Telegram user ID. The salt is
  random at every start, so the code can't be turned back into an ID or matched across restarts.
- What a bot user's data looks like on the server is the same as for the web page: the result is in the
  API's Redis cache for up to 24 h. The bot's `/start` message says so, and that messages pass through
  Telegram's servers.

### Incident 2026-12-07: the bot took the API down

**What happened.** The first real `deploy.sh reload` with `COMPOSE_PROFILES=bot` (after PR #14) failed:
```
✘ Container verifact-bot-1  cannot create secret "verifact_telegram_bot_token" in read-only
  service bot: `file` is the sole supported option
✘ Container verifact-api-1  not started: condition "service_healthy" of service "redis" not
  reached: interrupted by the failure
! Container verifact-redis-1 Skipped
```
The site was down until the bot was turned off again (below).

**Causes.**
1. **The secrets.** The bot's token and key were compose secrets with `environment:` as their source
   (values in `.env`). Compose delivers such a secret by writing a file into the container, and the
   bot's container is `read_only: true`, so compose refused to create it. Only `file:` secrets, which
   are read-only bind mounts, work in a read-only container.
2. **The blast radius.** `reload` ran one `docker compose up -d` for every service. The bot's failure
   aborted that whole `up`, including the API and Redis, which were being recreated because `.env` had
   changed (the API key's new hash).
3. **Why no test caught it.** No test ran `docker compose` on the real compose file:
   - `test_deploy.py` runs `deploy.sh` against a fake `docker`;
   - `test_bot_container.py` starts the bot image with `docker run`, mounting the secrets the way
     compose was *assumed* to;
   - `docker compose config`, used to check the file, doesn't create containers.

**Fixes** (the PR after #14):
- **Secrets are files** in `/opt/verifact/secrets`, owned by the bot's uid 10001 with mode 400. Why
  files rather than dropping `read_only`:
  - the bot keeps a read-only filesystem, so even a compromised bot can't change its own code;
  - the owner and mode protect each file by itself, so the bot can read it and no other host user can
    (the folder is also `deploy`-only, 700);
  - the secrets are no longer in `.env`, the file the deploy user and every compose command read.
- **Core first, bot second**, as in the table above.
- **`tests/test_deploy_compose.py`** (CI image job) runs `deploy.sh` with the real compose file, real
  Caddy and Redis, and the real bot image:
  - a first deploy;
  - a `reload` with a broken bot setting (the API container must be untouched);
  - a release whose bot crashes (rolled back);
  - a missing secret file.

  Run against the old compose file, it fails with this incident's exact error.
- **A second bug the new test found:** PR #14's `prune` passed two repositories to `docker image ls`,
  which accepts one. With `pipefail`, every deploy fails right after recording the new commit (the site
  is deployed, the workflow is red). No deploy has run it yet: the last one (PR #14's merge) used the
  older installed copy. But the copy installed for step 11 has it, so the Deploy run for this fix's merge
  will end red once; `deploy.md` step 11 (*Moving from the first setup*) says what to do.

**Recovery, if a bot problem ever takes the site down again:**
```bash
cd /
sudo -u deploy nano /opt/verifact/.env              # remove "bot" from COMPOSE_PROFILES (or the whole line)
sudo -u deploy /opt/verifact/deploy.sh reload       # brings redis, api and caddy back without the bot
sudo -u deploy /opt/verifact/deploy.sh status       # api: healthy, bot: not enabled
curl -s https://verifact-ritikesh.duckdns.org/health; echo
```
Then read the bot's problem in the `reload` output or `sudo docker logs verifact-bot-1`, fix it (for
secrets: `deploy.md` step 11), and turn the bot on again. With the fixed `deploy.sh`, a bot problem no
longer stops the API, so this should only be needed with an old installed copy of `deploy.sh`.

## Database

The check log and feedback (M4): Postgres behind the `db` profile, set up in [`deploy.md`](deploy.md) step 12. What it
holds and why: [`plans/m4.md`](plans/m4.md). It is **optional for the site**: `deploy.sh` never fails or
rolls back a deploy because of it, the API never waits for it, and `/health` stays 200 without it.

```bash
sudo -u deploy /opt/verifact/deploy.sh status         # db: healthy | down (...) | running, but the last
                                                      # deploy said: ... | not enabled
curl -s https://verifact-ritikesh.duckdns.org/health; echo    # "database":"ok", "database_dropped":0
sudo docker logs --tail 50 verifact-postgres-1        # Postgres' own log; never a statement's text
sudo docker logs verifact-api-1 2>&1 | grep checklog  # checklog_database_ok / _down, hourly checklog_summary
```
- `database_dropped` counts records the API dropped (database down or slow, or its 1,000-record queue
  full) since it started. A few around a restart are expected; a growing number means a problem.
- `"database":"down"` with the container healthy usually means the API role's password doesn't match:
  run `reload` (it sets the password from `secrets/api/db_password` again).
- A database problem during a deploy is a `warning: database: …` line in the Deploy run's log and in
  `status`; the run stays green (decision: [`plans/m4.md`](plans/m4.md), question 2). The keyword
  monitor (step 12.8) is what alerts.

**Look at the data** (as the owner, on the container's socket; the API's role can't read anything):
```bash
sudo docker exec -it verifact-postgres-1 psql -U verifact -d verifact
```
```sql
SELECT date_trunc('day', created_at) AS day, channel, count(*), round(avg(latency_ms)) AS avg_ms
  FROM checks GROUP BY 1, 2 ORDER BY 1 DESC, 2;
SELECT verdict, count(*) FROM checks WHERE status = 200 GROUP BY 1 ORDER BY 2 DESC;
SELECT count(*) - count(DISTINCT message_hmac) AS repeats FROM checks WHERE status = 200;
SELECT version, name, applied_at FROM schema_migrations ORDER BY version;
```

### Migrations

Plain numbered SQL files in `deploy/migrations/`, applied by `deploy.sh` before the API starts, each in
one transaction with its row in `schema_migrations` (version, name, SHA-256). To change the schema, add
the next file (`0002_….sql`) and its line in `deploy/migrations/CHECKSUMS`
(`python scripts/check_migrations.py --print-checksums`); `python -m pytest -q tests/test_migrations.py`
checks the rules, and CI checks that merged files never change.
- **Expand only:** new tables, indexes, views, nullable columns (or NOT NULL with a DEFAULT), grants,
  comments. A rollback does not undo a migration, so the previous release must keep working against the
  new schema; the API's INSERTs name their columns, so new nullable columns don't bother it.
- **Never edit a merged migration.** `deploy.sh` refuses a file whose checksum changed after it was
  applied (`migrations failed`), and the check log stays off until that is fixed.
- Enum-like columns (channel, verdict, label) are plain `text` without CHECK constraints: adding a value
  would otherwise need a DROP. The API validates them.
- Every privilege of `verifact_app` is listed in `tests/test_migrations.py`; a new grant must be added
  there on purpose.

#### Contracting the schema
Removing or changing something (DROP, RENAME, a type change, a new constraint, deleting rows) is never a
migration file; the test refuses it. Do it by hand, in two releases:
1. A release whose code no longer uses the column or table. Let it run, and be sure you won't roll back
   to anything older.
2. Then, as the owner: `sudo docker exec -it verifact-postgres-1 psql -U verifact -d verifact`, the
   statement inside `BEGIN; … COMMIT;`, after a fresh `backup`. Note what you did and when in this file.

### Backups

`deploy.sh nightly` (the systemd timer `verifact-nightly.timer`, 02:30 IST; `Persistent=true` runs a
missed night at the next boot) deletes check-log and feedback rows older than **1 year** and feedback
text older than **180 days** (*Feedback*), then writes
`/opt/verifact/backups/verifact-<UTC time>.dump` (`pg_dump -Fc`; folder 700, files 600, owner `deploy`).
Each dump is written as a hidden `.partial` file, read back with `pg_restore --list`, and only then
renamed. Dumps older than 7 days are deleted, but the newest 3 always stay.
```bash
systemctl list-timers verifact-nightly.timer          # last and next run
sudo journalctl -u verifact-nightly -n 30 --no-pager  # what the last runs did
sudo ls -l /opt/verifact/backups
sudo -u deploy /opt/verifact/deploy.sh backup         # one now (e.g. before contracting the schema)
```

**Weekly copy off the VM** (decision: [`plans/m4.md`](plans/m4.md), question 4). The dumps hold the
check log, which is other people's usage data, so the laptop copy goes to a **private folder outside the
repo**: coding tools (including AI assistants) read the repo folder. Set the folder once, as a user
environment variable (untracked, on this laptop only):
```powershell
[Environment]::SetEnvironmentVariable("VERIFACT_PRIVATE_DIR", "$env:USERPROFILE\Documents\verifact-private", "User")
```
Each week, first on the server (over SSH): copy the newest dump to your home folder, readable by you only.
```bash
cd /
f="$(sudo find /opt/verifact/backups -name 'verifact-*.dump' -printf '%T@ %p\n' | sort -rn | head -1 | cut -d' ' -f2)"
sudo install -m 600 -o azureuser -g azureuser "$f" ~/verifact-latest.dump && ls -l ~/verifact-latest.dump
```
Then on the laptop (PowerShell, a new window after setting the variable):
```powershell
$dest = Join-Path $env:VERIFACT_PRIVATE_DIR "backups"
if (-not $env:VERIFACT_PRIVATE_DIR) { throw "set VERIFACT_PRIVATE_DIR first (see above)" }
New-Item -ItemType Directory -Force $dest | Out-Null
if (git -C $dest rev-parse --show-toplevel 2>$null) { throw "$dest is inside a git repository: use a folder outside the repo" }
scp verifact-vm:verifact-latest.dump (Join-Path $dest ("verifact-" + (Get-Date -Format yyyyMMdd) + ".dump"))
ssh verifact-vm rm verifact-latest.dump
Get-ChildItem $dest | Sort-Object LastWriteTime -Descending | Select-Object -First 5
```
Keep the last few weekly copies and delete older ones by hand.

#### Test a restore
Do this once after step 12, and after any change to backups. It restores the newest dump into a
throwaway database in the same container and compares it with the live one; the live database is not
touched.
```bash
cd /
f="$(sudo find /opt/verifact/backups -name 'verifact-*.dump' -printf '%T@ %p\n' | sort -rn | head -1 | cut -d' ' -f2)"; echo "$f"
sudo docker exec verifact-postgres-1 createdb -U verifact verifact_restore_test
sudo cat "$f" | sudo docker exec -i verifact-postgres-1 pg_restore -U verifact -d verifact_restore_test --exit-on-error
for db in verifact verifact_restore_test; do
  sudo docker exec verifact-postgres-1 psql -X -At -U verifact -d "$db" -c \
    "SELECT current_database(), (SELECT count(*) FROM checks), (SELECT count(*) FROM check_claims), (SELECT max(version) FROM schema_migrations)"
done          # the same migration version; the live counts are equal or a little higher (checks since the dump)
sudo docker exec verifact-postgres-1 dropdb -U verifact verifact_restore_test
```

#### Disaster restore
When the data volume is lost or the VM is rebuilt. The role `verifact_app` is cluster-wide, so a dump
doesn't contain it; it is created first.
1. Step 12 done (new secret files if the old ones are gone: old fingerprints then can't be matched with
   new ones, which only affects repeat counts), `db` in `COMPOSE_PROFILES`, `reload`: an empty, migrated
   database.
2. Copy a dump to the server (`/opt/verifact/backups/`, or from the laptop copy with `scp`), then:
   ```bash
   cd /
   sudo -u deploy /opt/verifact/deploy.sh stop-api            # nothing writes during the restore
   sudo docker exec verifact-postgres-1 dropdb -U verifact verifact
   sudo docker exec verifact-postgres-1 createdb -U verifact verifact
   sudo docker exec verifact-postgres-1 psql -U verifact -d verifact -c "DO \$\$ BEGIN CREATE ROLE verifact_app NOLOGIN; EXCEPTION WHEN duplicate_object THEN NULL; END \$\$"
   sudo cat /opt/verifact/backups/verifact-<time>.dump | sudo docker exec -i verifact-postgres-1 pg_restore -U verifact -d verifact --exit-on-error
   sudo -u deploy /opt/verifact/deploy.sh reload               # newer migrations, the role's password, the API
   ```
3. `status` (`db: healthy`) and `/health` (`"database":"ok"`).

**A Postgres major version** (e.g. 19 → 20) can't read the old version's files, so Dependabot is told not
to propose it. Do it on purpose: `backup`, copy the dump off the VM, change the image in both compose
files in a PR and merge it. The deploy then reports `warning: database: postgres is not healthy` (the new
version refuses the old files) while the site keeps running. On the server, remove the old container and
volume (`sudo docker rm -f verifact-postgres-1 && sudo docker volume rm verifact_pg-data`), then follow
*Disaster restore* from step 1 with that dump.

### Feedback

👍/👎 under a result (web page and bot), stored **only when someone rates a check**, next to a consent
line (M4, PR B; [`plans/m4.md`](plans/m4.md)). Unlike the check log this keeps text: the check's claims
and the comment, scrubbed first (phone numbers, emails, links, @handles, UPI, Aadhaar and PAN become
`[PHONE]`, `[EMAIL]`, `[URL]`, `[HANDLE]`, `[UPI]`, `[ID]`; `src/verifact/privacy/scrub.py`). Names stay.
- A check can be rated for 24 hours (its `check_id` waits in Redis); a later vote replaces the earlier one.
- `nightly` removes the claim and comment text after **180 days** and the whole row after **1 year**;
  backups add up to 7 days to both.
- The API's role can add and replace votes but can't read them back (it may read only `check_id`, which
  `ON CONFLICT` needs) and can't touch `review_status`. The flip side of "replace without reading": with
  its password, someone could overwrite every vote's rating, never read one. Backups cover that.
- `503 "can't be saved right now"` on `/feedback` means the database didn't take the vote: nothing was
  stored, and the user is told so. `grep feedback_` in the API's log shows why (error type only).

```bash
sudo docker logs verifact-api-1 2>&1 | grep '"path": "/feedback"' | tail   # rating, reason, channel, scrubbed counts
sudo docker exec -it verifact-postgres-1 psql -U verifact -d verifact -c \
  "SELECT review_status, rating, count(*) FROM feedback GROUP BY 1, 2 ORDER BY 1, 2"
```

**Weekly review.** The export holds other people's claims and comments, so the laptop copy goes to the
private folder outside the repo (`VERIFACT_PRIVATE_DIR`, set as in *Backups*), never into `data/`.
1. On the server: export the votes that can no longer change (older than 24 hours) and not exported yet.
   They are marked `exported` once the file is written.
   ```bash
   cd /
   sudo -u deploy /opt/verifact/deploy.sh export-feedback    # -> /opt/verifact/exports/feedback-<UTC time>.jsonl
   f="$(sudo find /opt/verifact/exports -name 'feedback-*.jsonl' -printf '%T@ %p\n' | sort -rn | head -1 | cut -d' ' -f2)"
   sudo install -m 600 -o azureuser -g azureuser "$f" ~/verifact-feedback.jsonl && wc -l ~/verifact-feedback.jsonl
   ```
2. On the laptop (PowerShell):
   ```powershell
   $dest = Join-Path $env:VERIFACT_PRIVATE_DIR "feedback"
   if (-not $env:VERIFACT_PRIVATE_DIR) { throw "set VERIFACT_PRIVATE_DIR first (see Backups)" }
   New-Item -ItemType Directory -Force $dest | Out-Null
   if (git -C $dest rev-parse --show-toplevel 2>$null) { throw "$dest is inside a git repository: use a folder outside the repo" }
   scp verifact-vm:verifact-feedback.jsonl (Join-Path $dest ("feedback-" + (Get-Date -Format yyyyMMddHHmm) + ".jsonl"))
   ssh verifact-vm rm verifact-feedback.jsonl
   ```
3. Read each vote (one JSON object per line: `id`, `rating`, `reason`, `comment`, `verdict`, `language`,
   and `claims` with each claim's scrubbed text, label and passage ids) in an editor that is not an AI
   tool. Decide for each `id`: **accepted** (a real mistake, worth a training example or a fix) or
   **rejected** (spam, a wrong vote, or text that still holds personal details; then also delete it, below).
4. On the server, record the decisions (only exported votes can be reviewed):
   ```bash
   sudo -u deploy /opt/verifact/deploy.sh review accepted 12,15,21
   sudo -u deploy /opt/verifact/deploy.sh review rejected 13
   ```
Accepted claims become training examples in a later task: the training pipeline reads them from
`VERIFACT_PRIVATE_DIR`, and only those go to Colab or Kaggle for training (README, "Privacy").
Exports on the server are deleted by `nightly` after 30 days; the laptop copy is the one to keep.

**Delete one vote** (a reviewer found personal details the scrubber missed, or someone asks): as the
owner, by its `id`:
```sql
BEGIN;
DELETE FROM feedback_claims WHERE check_id = (SELECT check_id FROM feedback WHERE id = 13);
DELETE FROM feedback WHERE id = 13;
COMMIT;
```
It stays in the backups for up to 7 days, and delete it from the laptop's export file too.

## Firewall and Tailscale checks

```bash
sudo ufw status verbose     # expect: deny incoming; 22/tcp on tailscale0 only; 80/tcp, 443/tcp
sudo ss -tlnp               # listening: sshd :22, docker-proxy :80 :443, tailscaled; nothing else public
tailscale status            # this machine tagged tag:server; your laptop listed
tailscale ip -4             # the 100.x address that DEPLOY_HOST holds
```
- The Azure network security group (portal → VM → Networking) must have inbound rules for 80 and 443
  only, **no rule for 22**. Read-only check from the laptop:
  `az network nsg rule list -g verifact-rg --nsg-name verifact-vm-nsg -o table` (the NSG name may differ;
  `az network nsg list -g verifact-rg -o table`).
- If you can't SSH: is Tailscale up on the laptop and the VM running? Emergency access: portal →
  VM → Help → **Serial console**.

## Updates

- **Ubuntu security updates** install themselves (unattended-upgrades):
  `systemctl status unattended-upgrades`, history in `/var/log/unattended-upgrades/`.
- **Reboot when asked:** if `/var/run/reboot-required` exists, `sudo reboot` at a quiet time. All
  containers come back by themselves (`restart: unless-stopped`); the site answers 502, then `/health`
  503 while the models load, for ~35 s in all.
- **Other packages:** `sudo apt-get update && sudo apt-get -y upgrade`. A Docker Engine upgrade restarts
  the containers.
- **The application, Caddy and Redis** change only through a commit on `main`: the API image by its
  commit tag, Caddy and Redis by the digests pinned in `deploy/docker-compose.yml`.

## Never do by hand

- **Don't run `docker compose up / down / pull` yourself, and don't edit files in `/opt/verifact/repo`
  or `/opt/verifact/state`.** `deploy.sh` keeps the checkout, the running image and the state files in
  step; a hand change breaks the next deploy or rollback. Change things through a commit, or `.env` + `reload`.
- **Don't delete volumes:** no `docker compose down -v`, `docker volume rm` or `docker system prune -a --volumes`.
  `hf-cache` would download ~3 GB again; `caddy-data` loss means new certificates, and Let's Encrypt
  rate-limits repeated ones. Plain `docker system prune -a` also deletes the previous image, which
  makes a rollback slow.
- **Don't open port 22** in the NSG or ufw, and don't disable ufw. SSH goes through Tailscale only.
- **Don't print, paste or copy secrets:** `.env` (HF token, bot token, key hashes), the deploy key, API keys. Don't
  put a token in the repo, the compose file, a workflow or a shell command line.
- **Don't put the bot's token or key in `.env`**: they're files in `/opt/verifact/secrets` (uid 10001,
  mode 400). `deploy.sh` warns if they're still in `.env`.
- **Don't run the bot anywhere else with the production token** (e.g. on the laptop): two copies polling
  one token make Telegram answer 409 to both. Make a second bot in BotFather for experiments.
- **Don't loosen the CI key's `authorized_keys` line** (`command="/opt/verifact/deploy.sh --ci",restrict`).
- **Don't copy fact-check data to the server** (`test_time`, NewsMeter, challenge sets); the parity data
  folder holds FEVER dev and the Hindi test only.
- **Don't `sudo shutdown` to save credit:** the VM stays allocated and keeps billing. Stop it from
  the portal (deallocates), by hand. **Don't turn auto-shutdown back on**: it deallocates the VM every
  night, taking the API offline and killing long runs.
- **Don't change Azure resources from the CLI**; use read-only `az … list/show` commands, and the portal for changes.

## Troubleshooting

**Tailscale shows `verifact-vm` as "Not connected" (SSH times out, the site is down)**
1. Portal → VM → Overview: is the status *Stopped (deallocated)*?
2. Portal → VM → **Activity log**: look for **"Deallocate Virtual Machine"**. *Event initiated by*
   **"Azure Lab Services"** means the auto-shutdown schedule did it: turn it off (VM → Operations →
   Auto-shutdown → *Off*). Any other initiator is a person or a policy; find out who before starting it.
   Read-only from the laptop:
   ```bash
   az monitor activity-log list -g verifact-rg --offset 3d --query "[].{time:eventTimestamp, operation:operationName.value, by:caller}" -o table
   ```
3. Start it: portal → VM → *Start*. Tailscale reconnects by itself within a minute or two; the public IP
   is static, so DNS still points at it.

**After a VM restart** (start after deallocation, `sudo reboot`, a host maintenance event)
- `caddy` and `redis` start by themselves (`restart: unless-stopped`), and so does `tailscaled`.
- The **API** also starts by itself, **unless it had been stopped by hand**: Docker doesn't restart a
  container that was stopped on purpose. `deploy.sh stop-api` does that, and so does `parity.sh` while
  it runs (if the VM goes down mid-run, its `start-api` at the end never happens). Check and fix:
  ```bash
  cd /
  sudo docker ps -a --format 'table {{.Names}}\t{{.Status}}'     # verifact-api-1 "Exited"?
  sudo -u deploy /opt/verifact/deploy.sh start-api               # starts it and waits for health
  sudo -u deploy /opt/verifact/deploy.sh status
  curl -s https://verifact-ritikesh.duckdns.org/version; echo     # git_sha = state/current
  ```
- An interrupted parity run leaves its model bundle behind: `sudo rm -rf /opt/verifact/parity/bundle`
  (several GB). Its data folder holds only FEVER dev and the Hindi test, and can stay.

**More:** the table at the end of [`deploy.md`](deploy.md#troubleshooting) (certificates, rolled-back
deploys, out of memory, the environment's secrets).
