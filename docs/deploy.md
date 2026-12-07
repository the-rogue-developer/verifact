# Deploying VeriFact on an Azure VM (Phase 3, M3)

One small Linux VM runs the API behind Caddy (HTTPS), with Redis beside it. Every merge to
`main` builds the image (CI), publishes it, and deploys it. If the new version doesn't pass its
health check, it rolls back by itself.

**Live:** <https://verifact-ritikesh.duckdns.org> (`/health`, `/version`, `POST /verify`, docs at `/docs`).
The setup steps below use `verifact-xyz` as a placeholder name; this deployment's is `verifact-ritikesh`.

```
GitHub merge → CI → Publish image (GHCR, sha-<commit>) → Deploy workflow
                                                           │ Tailscale (private network)
                                                           ▼ ssh deploy@vm  (can only run deploy.sh)
internet ──80/443──▶ Caddy (Let's Encrypt) ──▶ api:8000 ──▶ redis        Azure VM, Ubuntu 24.04
                                               │
                                               └─ hf-cache volume (models, on the OS disk)
```

**Choices and why:**

| Choice | Why |
|---|---|
| Azure for Students | $100 of credit, no card needed. |
| **B2als_v2** (2 vCPU, 4 GB, x86) in **Central India** | The API needs about 3.3 GB with one inference slot. Every earlier measurement was on x86, so this is the same CPU type. The cheapest size with 4 GB that this subscription can use, in the region closest to the users (~$18/month). |
| Caddy + DuckDNS | Free domain and free, automatic HTTPS. |
| Tailscale for SSH | Port 22 is never open to the internet, not even for CI. |
| GHCR package public | The VM pulls without credentials. The image holds no secrets or weights; CI checks this on every build. |

**Files** (all in `deploy/`):

| File | What it is |
|---|---|
| `docker-compose.yml` | The production stack: caddy, api (image by commit tag), redis. |
| `Caddyfile` | HTTPS, security headers, a size limit, and the client address passed to the API. |
| `deploy.sh` | Deploy, roll back, status, reload, cache flush. The CI key can run nothing else. |
| `parity.sh` | Re-runs the ONNX parity check on the server (FEVER dev + Hindi test only). |
| `server.env.example` | Template for `/opt/verifact/.env`, the server's only secrets file. |

---

## Part 1: one-time setup (you do this once)

Order matters: Tailscale comes before the VM, so the VM can join your private network without ever opening SSH to the internet.

### 1. Azure for Students
1. Go to <https://azure.microsoft.com/free/students>, sign in, and verify with your **college email**. No card is asked for.
2. Check where you may create resources. Portal → **Policy** → **Assignments** → *Allowed resource deployment regions*.
   - This subscription allows `centralindia`, `indiasouthcentral`, `uaenorth`, `malaysiawest` and `indonesiacentral`.
   - Use **Central India** (Pune): it's nearest to the users and the cheapest of the five for this size.
3. **Check that the size is available to your subscription first.** These commands only read:
   ```powershell
   winget install -e --id Microsoft.AzureCLI      # once; then open a new terminal
   az login                                       # opens the browser
   az account set --subscription "Azure for Students"
   az vm list-skus --location centralindia --size Standard_B2als_v2 --all --output table
   ```
   Read the *Restrictions* column:
   - **`NotAvailableForSubscription, type: Zone … zones: 1,2,3`**: the size can't go into any availability zone, but a VM **with no zone** works. This was the result on 2026-12-06. Step 4's *No infrastructure redundancy required* creates exactly that.
   - **`type: Location`**: the size isn't available in that region at all. Use a fallback (below).
   - **`None`**: available everywhere, zones included.

   If creating the VM fails anyway (`SkuNotAvailable` or `AllocationFailed`, i.e. no capacity), try these in order:
   1. **India South Central** (Hyderabad), B2als_v2: no restrictions on 2026-12-06. Its B-series price isn't in Azure's public price list yet, so check the price the portal shows before you create.
   2. **Central India, B2ls_v2** (Intel, 4 GB) in **zone 3**: the only zone not restricted. About $33 a month.

   A brand-new subscription shows no quotas (`az vm list-usage` is empty) until its first VM registers the Compute and Network providers. The portal does this for you during step 4.
4. **Budget alert:** Portal → **Cost Management** → **Budgets** → **Add**.
   - Monthly, **$25**, alerts at 50%, 80% and 100%, to your email.
   - $25 is a little above what the setup costs running 24/7 (about $24, see *Cost*), so a 100% alert means something unexpected is running.
   - The credit balance is also at <https://www.microsoftazuresponsorships.com/Balance>.

### 2. SSH keys (on your laptop)
Two key pairs, each for one job:

| Key | Used by | Passphrase | Can do |
|---|---|---|---|
| `verifact-admin` | you | yes | log in as `azureuser` (sudo) |
| `verifact-deploy` | GitHub Actions | none (a CI runner can't type one) | only run `deploy.sh` |

PowerShell (Windows):
```powershell
ssh-keygen -t ed25519 -a 100 -C "verifact-admin" -f "$env:USERPROFILE\.ssh\verifact-admin"
# Press Enter twice at the passphrase prompts for this one: CI can't type a passphrase.
ssh-keygen -t ed25519 -a 100 -C "verifact-deploy (GitHub Actions)" -f "$env:USERPROFILE\.ssh\verifact-deploy"
```
Git Bash, Linux or macOS:
```bash
ssh-keygen -t ed25519 -a 100 -C "verifact-admin" -f ~/.ssh/verifact-admin
ssh-keygen -t ed25519 -a 100 -C "verifact-deploy (GitHub Actions)" -N "" -f ~/.ssh/verifact-deploy
```
- `-t ed25519`: a modern, short key.
- `-a 100`: makes guessing the passphrase of a stolen key file slow.
- The `.pub` files are public. The others are secrets: never commit them or paste them anywhere except where these steps say.

### 3. Tailscale (private network) and its access rules
1. Make an account at <https://login.tailscale.com> (sign in with GitHub; the free Personal plan is enough).
2. Install Tailscale on your laptop and log in. Check that **MagicDNS** is on: Admin console → **DNS**.
3. **Access rules:** Admin console → **Access controls**. Replace the default "allow everything" policy with:
   ```jsonc
   {
     "tagOwners": {
       "tag:server": ["autogroup:admin"],
       "tag:ci":     ["autogroup:admin"],
     },
     "acls": [
       // You, from any of your own devices, may SSH to the server.
       {"action": "accept", "src": ["autogroup:member"], "dst": ["tag:server:22"]},
       // GitHub Actions runners may reach the server's SSH port, and nothing else.
       {"action": "accept", "src": ["tag:ci"], "dst": ["tag:server:22"]},
     ],
   }
   ```
   The server can't open connections to your laptop, and CI can reach nothing but port 22 on the server.
4. **Key for the VM:** Admin console → **Settings → Keys → Generate auth key**.
   - Not reusable, not ephemeral, **pre-approved**, tag **`tag:server`**, expiry 1 day.
   - Copy it (`tskey-auth-…`); you'll use it once, in step 5.
5. **Credential for CI:** Admin console → **Settings → OAuth clients** (newer consoles: *Trust credentials*) → **Generate**.
   - Scope **Auth Keys: write**, tag **`tag:ci`**.
   - Keep the client ID and secret for step 8. The secret is shown only once.

### 4. Create the VM (Azure portal → Virtual machines → Create)
- **Basics:**
  - Resource group: new, `verifact-rg`. Name: `verifact-vm`. Region: **(Asia Pacific) Central India**.
  - Availability options: **No infrastructure redundancy required**. The subscription may not place this size in any zone (step 1.3); a VM with no zone is allowed.
  - Image: **Ubuntu Server 24.04 LTS – x64 Gen2**. Size: **Standard_B2als_v2** (*See all sizes* if it isn't listed).
  - Authentication: **SSH public key**. Username `azureuser`. Key source: *Use existing public key*; paste the contents of `verifact-admin.pub`.
  - Public inbound ports: **None**.
- **Disks:** OS disk **Standard SSD**, **32 GiB**. That covers about 15 GB of images and models, plus the parity bundle while it's in use.
- **Networking:**
  - New virtual network.
  - Public IP: new, **Standard SKU, Static**, so the DNS record never has to change.
  - NIC network security group: **Basic**, inbound ports **None** (rules are added below).
- **Management:**
  - **Auto-shutdown** on, if you won't keep it running 24/7 (see *Cost*), with your email for the 30-minute warning.
  - Leave boot diagnostics **on** (managed storage): this enables the serial console, the emergency way in.
- Create, then add the inbound rules: VM → **Networking → Network settings → Create port rule → Inbound**:

  | Priority | Name | Port | Protocol | Source | Action |
  |---|---|---|---|---|---|
  | 300 | allow-http | 80 | TCP | Any | Allow |
  | 310 | allow-https | 443 | TCP | Any | Allow |

  There is **no rule for 22**. SSH arrives only through Tailscale, which connects outbound from the VM, so no inbound rule is needed.
  Port 80 stays open for Let's Encrypt's check, and Caddy redirects everything else on it to HTTPS.

### 5. Join the VM to the tailnet, without SSH
VM → **Operations → Run command → RunShellScript**:
```bash
curl -fsSL https://tailscale.com/install.sh | sh
tailscale up --auth-key=tskey-auth-PASTE-THE-KEY-FROM-STEP-3 --advertise-tags=tag:server --hostname=verifact-vm
```
- The machine appears in the Tailscale admin console, tagged `tag:server`. Tagged machines don't need re-login, because their key expiry is off; check this in the machine's menu.
- Note its Tailscale IP (`100.x.y.z`).
- From your laptop: `ssh -i ~/.ssh/verifact-admin azureuser@verifact-vm`.

### 6. Prepare the server (SSH in as azureuser)
**Updates, swap and firewall:**
```bash
sudo apt-get update && sudo apt-get -y upgrade        # security updates then arrive by unattended-upgrades
# 2 GB swap: a safety net for memory spikes, not working memory (the API needs ~3.3 GB of the 4).
sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
echo 'vm.swappiness=10' | sudo tee /etc/sysctl.d/99-swappiness.conf && sudo sysctl --system
# A second firewall behind the NSG: SSH only from the tailnet. (Ports published by Docker bypass ufw;
# only caddy's 80/443 are published, on purpose.)
sudo ufw default deny incoming && sudo ufw default allow outgoing
sudo ufw allow in on tailscale0 to any port 22 proto tcp
sudo ufw allow 80/tcp && sudo ufw allow 443/tcp
sudo ufw --force enable
# SSH: keys only, no root login.
printf 'PasswordAuthentication no\nKbdInteractiveAuthentication no\nPermitRootLogin no\n' | sudo tee /etc/ssh/sshd_config.d/99-verifact.conf
sudo systemctl reload ssh
```

**Docker Engine** (from Docker's own apt repository):
```bash
sudo apt-get install -y ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}") stable" | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo systemctl enable --now docker
```

**The deploy user and `/opt/verifact`:**
```bash
sudo useradd --create-home --shell /bin/bash deploy
sudo usermod -aG docker deploy
sudo install -d -o deploy -g deploy -m 750 /opt/verifact /opt/verifact/state
sudo -u deploy git clone https://github.com/the-rogue-developer/verifact.git /opt/verifact/repo
sudo install -o deploy -g deploy -m 750 /opt/verifact/repo/deploy/deploy.sh /opt/verifact/deploy.sh
```
- You run `deploy.sh` as `sudo -u deploy …`, usually from your own home folder. `sudo` keeps that
  working directory, and `/home/azureuser` (mode 750) is unreadable to `deploy`, so `docker compose`
  can't start there. `deploy.sh` and `parity.sh` therefore `cd /opt/verifact` first. A copy installed
  before 2026-12-06 lacks this: reinstall it with the `install` line above.

**The CI key may only run `deploy.sh deploy | rollback | status`.** Paste the one line from `verifact-deploy.pub` where shown:
```bash
sudo install -d -o deploy -g deploy -m 700 /home/deploy/.ssh
echo 'command="/opt/verifact/deploy.sh --ci",restrict PASTE-THE-WHOLE-verifact-deploy.pub-LINE' | sudo tee /home/deploy/.ssh/authorized_keys
sudo chown deploy:deploy /home/deploy/.ssh/authorized_keys && sudo chmod 600 /home/deploy/.ssh/authorized_keys
```
- `command=` replaces whatever the client asks for with `deploy.sh --ci`. The request arrives only as text, and with `--ci` the script accepts just `deploy <commit>`, `rollback` and `status`. The maintenance commands (`reload`, `flush-cache`, `stop-api`) are for you on the server.
- `restrict` turns off port forwarding, agents and terminals.
- Even if the CI key leaked, it could only deploy commits whose image CI published, i.e. commits on `main`.

**The server's secrets file.** Fill it in from the comments in it:
```bash
sudo -u deploy cp /opt/verifact/repo/deploy/server.env.example /opt/verifact/.env
sudo -u deploy chmod 600 /opt/verifact/.env
sudo -u deploy nano /opt/verifact/.env
```
- `VERIFACT_DOMAIN`: your DuckDNS name (step 7).
- `HF_TOKEN`: a **new** fine-grained, **read-only** Hugging Face token with access to `ritikesh666/verifact-models` only (huggingface.co → Settings → Access Tokens → Fine-grained). It's separate from your laptop's token, so either can be revoked alone.
- `VERIFACT_API_KEY_HASHES`: the hash of your own API key (for load tests). Make one on your laptop:
  `python -c "import secrets,hashlib; k=secrets.token_urlsafe(32); print('key:', k); print('hash:', hashlib.sha256(k.encode()).hexdigest())"`
  Keep the key in your password manager; only the hash goes on the server.

### 7. Domain (DuckDNS)
1. <https://www.duckdns.org> → sign in with GitHub → add a subdomain, e.g. `verifact-xyz`.
2. Set its IP to the VM's **static public IP** (Portal → VM → Overview) → *update ip*.
   - The IP is static, so no updater script is needed.
   - Check with `nslookup verifact-xyz.duckdns.org`.

### 8. GitHub: package visibility, environment, secrets
1. **Package public:** github.com → your profile → **Packages** → `verifact-api` → **Package settings** → *Change visibility* → **Public**.
2. **Environment:** repo → **Settings → Environments → New environment** `verifact-production`.
   - The name must match `environment: name:` in `.github/workflows/deploy.yml` exactly. A job that names
     an environment that doesn't exist gets an empty one created for it, with no secrets, so the deploy
     fails at the Tailscale step.
   - *Deployment branches and tags*: **Selected branches** → `main`.
   - Optional: *Required reviewers* → yourself. Each deploy then waits for your click; good during the viva week.
3. **Pin the server's identity for CI.** On your laptop, connected to Tailscale:
   ```bash
   ssh-keyscan -t ed25519 100.x.y.z            # the VM's Tailscale IP
   ```
   Compare the fingerprint with the one the server reports: `ssh azureuser@verifact-vm 'ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub'`.
   Use the IP, not the name: it's what CI connects to, and the known-hosts line must match it.
4. **Environment secrets and variable** (verifact-production → *Add environment secret* / *Add environment
   variable*), or with the GitHub CLI from the repo folder:
   ```bash
   gh secret set DEPLOY_SSH_KEY     --env verifact-production < ~/.ssh/verifact-deploy   # the PRIVATE key file
   ssh-keyscan -t ed25519 100.x.y.z | gh secret set DEPLOY_KNOWN_HOSTS --env verifact-production
   gh secret set DEPLOY_HOST        --env verifact-production --body "100.x.y.z"
   gh secret set TS_OAUTH_CLIENT_ID --env verifact-production      # paste when asked
   gh secret set TS_OAUTH_SECRET    --env verifact-production      # paste when asked
   gh variable set API_URL          --env verifact-production --body "https://verifact-ritikesh.duckdns.org"
   ```

   | Name | Kind | Value | Used by `deploy.yml` for |
   |---|---|---|---|
   | `DEPLOY_SSH_KEY` | secret | private half of `verifact-deploy` | logging in as `deploy` (forced command) |
   | `DEPLOY_KNOWN_HOSTS` | secret | the VM's `ssh-keyscan` line | pinning the server's host key |
   | `DEPLOY_HOST` | secret | the VM's Tailscale IP | where to connect, and the Tailscale ping |
   | `TS_OAUTH_CLIENT_ID`, `TS_OAUTH_SECRET` | secret | the `tag:ci` OAuth client (step 3.5) | joining the tailnet |
   | **`API_URL`** | **variable** | **`https://verifact-ritikesh.duckdns.org`** | the deployment link GitHub shows, and the final check: `/health` must answer and `/version` must report the deployed commit |

   - `API_URL` is a *variable*, not a secret, because it's public. GitHub would print a secret as `***`,
     including in the job summary and on the deployment link.
   - Write it with `https://` and without a trailing `/`. The workflow appends `/health` and `/version`.
   - All six belong to the environment, not to the repository. Only jobs that name `verifact-production`
     (and run on `main`) can read them.

### 9. First deploy (by hand, on the server)
The image of the commit must already be published: the *Publish image* run for that commit is green.
```bash
COMMIT=$(git -C /opt/verifact/repo rev-parse origin/main)
sudo -u deploy HEALTH_TIMEOUT=1800 /opt/verifact/deploy.sh deploy "$COMMIT"
```
- The first start downloads about 3 GB of models into the `hf-cache` volume, hence the long timeout. Later starts take about 35 s.
- Then, from anywhere: `curl https://verifact-xyz.duckdns.org/health` and `/version`. `git_sha` should be `$COMMIT`.
- The certificate is fetched on the first HTTPS request, which takes a few seconds.
- **Test the CI path once:** GitHub → **Actions → Deploy → Run workflow** → `deploy`, with the same commit. It reports "already running and healthy", which proves that Tailscale, the key and the pinned host key all work.

### 10. Uptime monitor (UptimeRobot, free, no card)
<https://uptimerobot.com> → *Add New Monitor*:
- Type HTTP(s), URL `https://verifact-xyz.duckdns.org/health`, every **5 minutes**, alert to your email.
- During a deploy the API restarts and `/health` is 503 for about 35 s. An alert at that moment is expected.

### 11. Telegram bot (optional, M5)
The bot is off until you turn it on, so every step before this works without it. It polls Telegram for
messages (outgoing connections only: no port, no webhook, no public route) and calls the API over the
private network with its own API key, one check at a time. Design and the reasons:
[`operations.md`](operations.md#the-telegram-bot).

**Do these in order.** Each one assumes the previous one is done.

1. **The PR that added the bot is merged and deployed.** *Publish image* is green for that commit, so
   `verifact-bot:sha-<12>` exists. Its first publish creates the package `verifact-bot`, which is
   **private**: github.com → your profile → **Packages** → `verifact-bot` → **Package settings** →
   *Change visibility* → **Public** (the server pulls without credentials, like `verifact-api`).
2. **Install the new `deploy.sh`** (it starts the bot after the API and health-gates it; older copies don't):
   ```bash
   sudo install -o deploy -g deploy -m 750 /opt/verifact/repo/deploy/deploy.sh /opt/verifact/deploy.sh
   ```
3. **Create the bot** in Telegram: open **@BotFather** (check the blue tick) and send:
   - `/newbot` → a display name (e.g. *VeriFact fact-check*) → a username ending in `bot`. BotFather
     answers with the **token**. Treat it like a password: anyone with it controls the bot.
   - `/setjoingroups` → your bot → **Disable**. The bot also leaves any group it's added to.
   - `/setcommands` → your bot → paste:
     ```
     start - What this bot does, and privacy
     help - The same as /start
     ```
   - `/setdescription` (shown before the first message), e.g.: *Send a claim in English, Hindi or
     Hinglish; I check it against Wikipedia passages and show the evidence. A student project: it can be
     wrong. Messages pass through Telegram's servers. Send /start for details.*
4. **A folder for the bot's two secret files.** Compose bind-mounts them read-only into the bot, keeping
   their owner and mode, so each file belongs to the bot's user (uid **10001**, as in `Dockerfile.bot`)
   with mode **400**: the bot can read it, and no other user on the host can, not even `deploy`.
   ```bash
   cd /
   getent passwd 10001 || echo "ok: no host user has uid 10001"     # must print the ok line
   sudo install -d -o deploy -g deploy -m 700 /opt/verifact/secrets
   ```
5. **The token goes straight into its file, without being shown or saved in your shell history.** Paste
   the token at the prompt; nothing is echoed:
   ```bash
   read -rsp 'Bot token: ' T && printf '%s' "$T" | sudo sh -c 'umask 077; f=/opt/verifact/secrets/telegram_bot_token; cat >"$f.new" && chown 10001:10001 "$f.new" && chmod 400 "$f.new" && mv "$f.new" "$f"'; unset T; echo
   ```
6. **The bot's API key is made on the server and written straight into its file.** It is never shown;
   its SHA-256 hash is added to `VERIFACT_API_KEY_HASHES` in `.env` (the API stores only hashes), and
   only the first 12 characters of the hash are printed, to recognise it later:
   ```bash
   sudo python3 - <<'PY'
   import hashlib, os, secrets
   env_path, key_path = "/opt/verifact/.env", "/opt/verifact/secrets/bot_api_key"
   if os.path.exists(key_path):
       raise SystemExit(key_path + " already exists: nothing changed")
   key = secrets.token_urlsafe(32)                      # 256 random bits
   digest = hashlib.sha256(key.encode()).hexdigest()
   owner = os.stat(env_path)                            # .env keeps its owner (deploy) and mode 600
   lines = open(env_path).read().splitlines()
   for i, line in enumerate(lines):
       if line.startswith("VERIFACT_API_KEY_HASHES="):  # keep the hashes already there (your load-test key)
           old = line.split("=", 1)[1].strip()
           lines[i] = "VERIFACT_API_KEY_HASHES=" + (old + "," if old else "") + digest
           break
   else:
       lines.append("VERIFACT_API_KEY_HASHES=" + digest)
   fd = os.open(key_path + ".new", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o400)
   with os.fdopen(fd, "w") as f:
       f.write(key)
   os.chown(key_path + ".new", 10001, 10001)            # the bot's user; mode 400
   os.replace(key_path + ".new", key_path)
   with open(env_path + ".new", "w") as f:              # write a copy, then swap: never a half-written .env
       f.write("\n".join(lines) + "\n")
   os.chown(env_path + ".new", owner.st_uid, owner.st_gid)
   os.chmod(env_path + ".new", 0o600)
   os.replace(env_path + ".new", env_path)
   print("bot API key written to", key_path, "- hash", digest[:12], "added to VERIFACT_API_KEY_HASHES")
   PY
   sudo ls -ln /opt/verifact/secrets      # both files: owner 10001 10001, -r--------, size > 0
   ```
7. **Turn the bot on and apply** (the API restarts once to read the new hash: ~35 s of downtime):
   ```bash
   printf 'COMPOSE_PROFILES=bot\n' | sudo -u deploy tee -a /opt/verifact/.env >/dev/null
   sudo -u deploy /opt/verifact/deploy.sh reload
   ```
   `reload` starts redis, the API and Caddy first and waits for the API; only then the bot. If the bot
   can't start (a missing file, wrong owner or mode, a bad setting), the API stays up, the bot is stopped,
   and `reload` exits 1 naming the problem.
8. **Check it:**
   ```bash
   sudo -u deploy /opt/verifact/deploy.sh status     # api: healthy, bot: healthy
   sudo docker logs --tail 20 verifact-bot-1         # "bot_started" with your bot's username
   ```
   Then from your phone: open the bot, send `/start` (the privacy note), then one claim, e.g.
   *Ranchi is the capital of Jharkhand.* Expect "Checking…" and, ~10 s later, the result in its place.

**Turn it off:** remove `bot` from `COMPOSE_PROFILES` in `.env` (`sudo -u deploy nano /opt/verifact/.env`),
then `reload`: the bot's container is removed. The secret files can stay.
**Rotate the token:** BotFather → `/revoke` → your bot → run step 5 again with the new token → `reload`.
Until then the bot exits on the old token and Docker keeps restarting it; the API is not affected.
**Rotate the bot's API key:** `sudo rm /opt/verifact/secrets/bot_api_key`, remove its hash from
`VERIFACT_API_KEY_HASHES` (the one whose first 12 characters step 6 printed), run step 6 again, `reload`.

**Moving from the first setup (secrets in `.env`) to secret files.** The first version of this step put
`TELEGRAM_BOT_TOKEN` and `VERIFACT_BOT_API_KEY` in `.env`, which can't work with the bot's read-only
container (the incident in [`operations.md`](operations.md#incident-2026-12-07-the-bot-took-the-api-down)).
After the fix is merged and deployed, with `COMPOSE_PROFILES=bot` still removed from `.env`.
The Deploy run for that merge still uses the `deploy.sh` installed from PR #14, whose image clean-up
(`prune`) fails after the new commit is recorded: expect that run to end **red** although the site is
deployed (`status` shows the new commit, healthy). After the first command below, re-run *Actions →
Deploy* with the same commit: it reports "already running and healthy" and turns green.
```bash
cd /
sudo install -o deploy -g deploy -m 750 /opt/verifact/repo/deploy/deploy.sh /opt/verifact/deploy.sh
getent passwd 10001 || echo "ok: no host user has uid 10001"       # must print the ok line
sudo python3 - <<'PY'
import os
env_path, folder = "/opt/verifact/.env", "/opt/verifact/secrets"
names = {"TELEGRAM_BOT_TOKEN": "telegram_bot_token", "VERIFACT_BOT_API_KEY": "bot_api_key"}
owner = os.stat(env_path)
lines = open(env_path).read().splitlines()
values = {}
for line in lines:
    var, _, value = line.partition("=")
    if var in names and value.strip():
        values[var] = value.strip()
missing = sorted(set(names) - set(values))
if missing:
    raise SystemExit("not set in .env: " + ", ".join(missing) + " - nothing changed")
os.makedirs(folder, exist_ok=True)
os.chown(folder, owner.st_uid, owner.st_gid)            # deploy, mode 700: deploy.sh can check the files
os.chmod(folder, 0o700)
for var, name in names.items():                         # each value into its own file: uid 10001, mode 400
    path = os.path.join(folder, name)
    fd = os.open(path + ".new", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o400)
    with os.fdopen(fd, "w") as f:
        f.write(values[var])
    os.chown(path + ".new", 10001, 10001)
    os.replace(path + ".new", path)
kept = [line for line in lines if line.partition("=")[0] not in names]
with open(env_path + ".new", "w") as f:                 # then remove both lines from .env
    f.write("\n".join(kept) + "\n")
os.chown(env_path + ".new", owner.st_uid, owner.st_gid)
os.chmod(env_path + ".new", 0o600)
os.replace(env_path + ".new", env_path)
print("moved", " and ".join(names), "to", folder, "and removed them from .env")
PY
sudo ls -ln /opt/verifact/secrets       # both files: owner 10001 10001, -r--------, size > 0
sudo -u deploy grep -c -E '^(TELEGRAM_BOT_TOKEN|VERIFACT_BOT_API_KEY)=' /opt/verifact/.env   # 0
printf 'COMPOSE_PROFILES=bot\n' | sudo -u deploy tee -a /opt/verifact/.env >/dev/null
sudo -u deploy /opt/verifact/deploy.sh reload
```
Nothing here prints a secret: the values go from `.env` to the files inside Python, and the checks show
only owners, modes, sizes and a count. The API key's hash is already in `VERIFACT_API_KEY_HASHES` and
stays; the API doesn't restart for this `reload` unless something else in `.env` changed.

---

## Part 2: operating it

The day-to-day runbook (status, logs, resources, firewall checks, updates, what never to do by hand) is
[`operations.md`](operations.md). In short:

| Task | How |
|---|---|
| Deploy | Merge to `main`. CI → *Publish image* → *Deploy* (approve it if you set a reviewer). |
| Deploy an older commit | Actions → Deploy → Run workflow → `deploy` + the full SHA. |
| Roll back | Actions → Deploy → Run workflow → `rollback`, or on the server `sudo -u deploy /opt/verifact/deploy.sh rollback` |
| Status | `sudo -u deploy /opt/verifact/deploy.sh status` |
| Logs | `sudo docker logs --tail 100 verifact-api-1` (message text is never logged; Caddy's log drops the API key header); the bot: `verifact-bot-1` |
| Changed `.env` | `sudo -u deploy /opt/verifact/deploy.sh reload` |
| Empty the cache | `sudo -u deploy /opt/verifact/deploy.sh flush-cache` |
| `deploy.sh` itself changed | `sudo install -o deploy -g deploy -m 750 /opt/verifact/repo/deploy/deploy.sh /opt/verifact/deploy.sh` (on purpose by hand: CI can't change what its key may run) |
| Rotate the HF token | Make a new one → edit `.env` → `reload` → delete the old one on huggingface.co |
| Telegram bot on / off, rotate its token | Step 11 above |

**What a deploy does** (`deploy.sh deploy <commit>`):
1. Checks out that commit's `deploy/` files, so the compose file and Caddyfile always match the code.
2. Pulls `ghcr.io/the-rogue-developer/verifact-api:sha-<first 12>`, and `verifact-bot` with the same tag when the bot is on.
3. Recreates redis, the API and Caddy (restarting Caddy only if its file changed) and waits for the API's
   health check. It fails early if the API crash-loops: a server that can't load its models exits.
4. Only then, when the bot is on, starts the bot on its own and waits for its health check. The bot is
   never in the same `docker compose up` as the API, so a bot problem can't stop the API
   ([incident 2026-12-07](operations.md#incident-2026-12-07-the-bot-took-the-api-down)).

- **If it's healthy:** it records the commit, keeps the previous one for rollback, and removes older images.
- **If not** (the API or the bot): it starts the previous commit again and exits 1, so the workflow turns
  red. `reload` is different: a bot that fails there is a setup mistake, so the API keeps running, the bot
  is stopped and `reload` exits 1 ([`operations.md`](operations.md#the-telegram-bot)).

Deploys have about 35 s of downtime. Running the new version beside the old one would need twice the memory, which a 4 GB VM doesn't have.

---

## Part 3: measuring on the real host

**ONNX parity** (FEVER dev and the Hindi test only):
- Fact-check article text (`test_time`, NewsMeter, the challenge sets) is **never copied to the server, not even temporarily**.
- `parity.sh` refuses to run if anything else is in its data folder.

**1. Laptop → server** (PowerShell or Git Bash, from the repo folder, Tailscale connected):
```bash
scp data/processed/fever/dev.jsonl data/processed/hindi/translated_test.jsonl azureuser@verifact-vm:/tmp/
```

**2. On the server** (`ssh azureuser@verifact-vm`):
```bash
# Every level owned by deploy: `install -d` gives missing parent folders to root, and parity.sh
# (running as deploy) must create parity/bundle and parity/results.
sudo install -d -o deploy -g deploy -m 750 /opt/verifact/parity /opt/verifact/parity/data \
  /opt/verifact/parity/data/processed /opt/verifact/parity/data/processed/fever /opt/verifact/parity/data/processed/hindi
sudo install -o deploy -g deploy -m 640 /tmp/dev.jsonl /opt/verifact/parity/data/processed/fever/dev.jsonl
sudo install -o deploy -g deploy -m 640 /tmp/translated_test.jsonl /opt/verifact/parity/data/processed/hindi/translated_test.jsonl
rm /tmp/dev.jsonl /tmp/translated_test.jsonl
sudo find /opt/verifact/parity/data -type f          # must list exactly these two files
# In tmux, so a dropped SSH connection doesn't stop it. About an hour; the API is down meanwhile
# (UptimeRobot will alert). Detach with Ctrl-b d, reattach with: tmux attach -t parity
tmux new -s parity
cd / && sudo -u deploy /opt/verifact/repo/deploy/parity.sh azure 2>&1 | tee /tmp/parity_azure.log
# afterwards: the API is back, the report exists, the host's CPU (int8 results depend on it)
sudo -u deploy /opt/verifact/deploy.sh status
lscpu | grep -E 'Model name|^CPU\(s\)'
grep -o -w -E 'avx2|avx512f|avx512_vnni|avx_vnni' /proc/cpuinfo | sort -u | tr '\n' ' '; echo
sudo install -m 644 /opt/verifact/parity/results/onnx_parity_azure.json /tmp/onnx_parity_azure.json
sudo du -sh /opt/verifact/parity/bundle && sudo rm -rf /opt/verifact/parity/bundle    # free the disk
```
`cd /` first: the repo's copy of `parity.sh` (the deployed commit's) may predate the `cd` fix.

**3. Server → laptop** (from the repo folder), then commit it:
```bash
scp azureuser@verifact-vm:/tmp/onnx_parity_azure.json results/serving/onnx_parity_azure.json
ssh azureuser@verifact-vm 'rm /tmp/onnx_parity_azure.json'
```
Copy the file with `scp`. In Windows PowerShell 5.1, `ssh … 'cat …' > file` writes UTF-16, which isn't
valid JSON for the scripts.

**Latency.** Run from your laptop, through the internet, Caddy and TLS. It also records the server's own time, `latency_ms`.
```bash
ssh azureuser@verifact-vm 'cd / && sudo -u deploy /opt/verifact/deploy.sh flush-cache'   # uncached means uncached
$env:VERIFACT_LOADTEST_KEY = "<your API key>"          # PowerShell; bash: export VERIFACT_LOADTEST_KEY=...
pip install -r requirements-loadtest.txt
python scripts/run_loadtest.py --url https://verifact-ritikesh.duckdns.org --label azure
```
- **Uncached:** each message is sent once, with 1, 2 and 3 users, so about 8 minutes on 2 vCPUs.
  - On a server that real users share, use `--users 1 2`. Then one of the two queue places stays free
    for them: 3 users fill the slot and both queue places, so everyone else gets 503 while it runs.
- **Cached:** 1 request per second per user.
- **Output:** `results/serving/loadtest_azure.json`.
- **Rate limits.** The load test uses an API key (600/minute), so it should never see 429. To check the
  anonymous limit (5/minute since M5; it was 3/minute when M3 measured it), send 6 requests without a key
  within a minute, using an already-cached message. The 6th should get 429 with `Retry-After`. The limiter runs before the cache, so cached
  requests count too.

---

## Cost: keep the credit going

| Item (Central India, Linux, pay-as-you-go; Azure retail prices, 2026-12-06) | per month |
|---|---|
| B2als_v2, running 24/7 ($0.0246/h) | ~$18.0 |
| 32 GiB Standard SSD (E4) | ~$2.6 |
| Static Standard public IPv4 ($0.005/h) | ~$3.7 |
| Outbound traffic (first 100 GB free) | ~$0 |
| **Total, 24/7** | **~$24**, so $100 lasts about 4 months |
| Running 12 h a day (auto-shutdown) | ~$15, about 6–7 months |
| Deallocated, started only for demos | ~$6 (disk + IP) |

- **Auto-shutdown** (VM → Operations → Auto-shutdown) **deallocates** the VM at a set time (choose *India Standard Time*). Start it again from the portal; the containers come back by themselves in about 35 s.
- **Stop vs deallocate:** *Stop* in the portal deallocates (no compute charge). `sudo shutdown` from inside the VM does **not**: the VM stays allocated and keeps billing.
- **Budget alerts** (step 1) email you at $12.50, $20 and $25 a month.
- **When the credit runs out**, Azure disables the subscription and stops its resources; with no card on file, nothing is charged. Copy anything you need (results, the parity report) before that.

## Troubleshooting

| Problem | Where to look |
|---|---|
| No certificate / HTTPS error | `docker compose -p verifact logs caddy`. Check that DNS points at the VM and port 80 is open in the NSG. |
| Deploy rolled back | The workflow log shows `deploy.sh`'s output. On the server: `logs --tail 200 api`. |
| Out of memory | `sudo dmesg | grep -i -E "oom|killed"`, then raise `API_MEM_LIMIT` in `.env` and `reload`, or resize the VM to 8 GB (VM → Size; a 2-minute stop). |
| `deploy.sh` or `docker compose` says it can't stat / read the current directory (permission denied) | An installed `deploy.sh` older than 2026-12-06: reinstall it (Part 2, "`deploy.sh` itself changed"). Meanwhile, `cd /` before `sudo -u deploy …`. |
| Deploy workflow fails at the Tailscale step with empty secrets | The environment named in `deploy.yml` (`verifact-production`) must be the one holding the secrets (step 8). |
| Can't SSH | Is Tailscale up on your laptop? Is the VM running? Emergency way in: VM → Help → **Serial console**. |
