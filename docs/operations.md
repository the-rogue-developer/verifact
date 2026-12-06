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
  `flush-cache`, `reload`, `stop-api`, `start-api`. The CI key can run only `deploy`, `rollback` and `status`.

| Where | What |
|---|---|
| `/opt/verifact/deploy.sh` | the installed deploy script (a copy; see *Updating deploy.sh*) |
| `/opt/verifact/.env` | the server's only secrets file (mode 600, owner `deploy`); never print or copy it |
| `/opt/verifact/repo` | git checkout at the **deployed** commit (detached); `deploy/` holds compose + Caddyfile |
| `/opt/verifact/repo/web` | the web page at `/`, served by Caddy (read-only mount); changes only through a commit |
| `/opt/verifact/state/current`, `previous` | the running commit and the one `rollback` returns to |
| containers | `verifact-caddy-1`, `verifact-api-1`, `verifact-redis-1`; `verifact-bot-1` when the bot is on |
| volumes | `verifact_hf-cache` (models, ~3 GB), `verifact_caddy-data` (certificates) |

## Check status

```bash
sudo -u deploy /opt/verifact/deploy.sh status        # current / previous commit, API and bot health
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

| Problem | Whose fault | What happens |
|---|---|---|
| Crash at start, bad `configs/bot.yaml`, a secret file missing/unreadable/malformed, token rejected (401) | ours: the release or its setup | the bot exits (code 2, or 1 for a bug); Docker restarts it; `deploy.sh` sees it crash-loop or stay unhealthy and **rolls the release back** |
| Bot enabled in `.env` but a secret is empty there | setup | `deploy.sh` refuses **before changing anything** ("… is empty in .env: nothing was changed") |
| Telegram unreachable, slow or answering errors (5xx, 409, 429) | not ours | logged as `telegram_unreachable` / `telegram_conflict`, retried with backoff (2, 4 … 60 s); **the bot stays healthy and no deploy fails** |
| The API down, busy or slow | the API's own gate | the user gets "server busy / can't be reached, try again"; the API's health check already gates the deploy |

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
- **Don't run the bot anywhere else with the production token** (e.g. on the laptop): two copies polling
  one token make Telegram answer 409 to both. Make a second bot in BotFather for experiments.
- **Don't loosen the CI key's `authorized_keys` line** (`command="/opt/verifact/deploy.sh --ci",restrict`).
- **Don't copy fact-check data to the server** (`test_time`, NewsMeter, challenge sets); the parity data
  folder holds FEVER dev and the Hindi test only.
- **Don't `sudo shutdown` to save credit:** the VM stays allocated and keeps billing. Stop it from
  the portal (deallocates) or use auto-shutdown.
- **Don't change Azure resources from the CLI**; use read-only `az … list/show` commands, and the portal for changes.
