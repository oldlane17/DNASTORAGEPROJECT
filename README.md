# Distributed Volunteer Compute

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/oldlane17/DNASTORAGEPROJECT/blob/main/colab_runner.ipynb)
[![Compute Hours](https://img.shields.io/endpoint?url=https://dnastorage.oldlane17.com/badge.json)](https://dnastorage.oldlane17.com/stats)

A lightweight, free-tier volunteer-computing system built on **Cloudflare Workers + D1** and **GitHub**. Volunteers donate spare CPU or Google Colab time to run deterministic simulation and parameter-sweep jobs, and accepted results are published openly to GitHub.

---

## What We Do & How It Works

Large parameter sweeps and simulation experiments often need more compute hours than a single laptop has, while running a dedicated cluster is expensive. This project splits those sweeps into small, self-contained jobs that anyone can run safely in the background:

1. **You run one script (`worker.py`)** locally or via the one-click Google Colab notebook above.
2. **Claiming a job (`POST /claim-job`):** The Cloudflare Worker checks that your `worker.py` is up to date, picks an open parameter set from Cloudflare D1, and gives you a short-lived `claim_token`.
3. **Pure local execution:** `worker.py` fetches the pinned `compute.py` for that job's exact Git commit (`code_ref`) and computes the output locally. No arbitrary code strings are ever executed.
4. **Validation & quorum (`POST /submit-result`):** The Worker enforces minimum execution time, JSON schema bounds, `no_nan_inf`, and mathematical invariants. For `quorum: 2` jobs, two independent volunteers (from distinct IDs and IP hashes) must agree before the result is committed as a JSON file to the results GitHub repository.
5. **Live progress & hours counter:** Every valid run adds its elapsed compute seconds to the global counter served at `GET /stats` (`total_compute_hours`, `total_compute_seconds`, `jobs_done`, `jobs_total`, `jobs_open`) and rendered in the **Compute Hours** badge at the top of this README.
6. **Privacy:** Volunteer IP addresses are never stored in plain text or written to GitHub—only salted SHA-256 hashes are stored in D1 for rate limiting and anti-Sybil checks. Display names are completely optional (`anonymous` by default).

---

## For Volunteers

### Option A: One-Click Google Colab
1. Click the **Open in Colab** badge at the top of this page.
2. *(Optional)* Enter your display name in `VOLUNTEER_NAME` if you want to be thanked in `CONTRIBUTORS.md`.
3. Click **Play** (or **Runtime → Run all**). It exits automatically once all jobs are finished.

### Option B: Run Locally in 3 Steps (Python 3.9+)
1. **Clone this repository and install `requests`:**
   ```bash
   git clone https://github.com/oldlane17/DNASTORAGEPROJECT.git
   cd DNASTORAGEPROJECT
   pip install requests
   ```
2. **Run the worker** (optionally pass `--name` for contributor credits):
   ```bash
   python worker.py --name "YourName"
   ```
3. **Stop anytime with `Ctrl+C`.** Your volunteer ID and name are remembered in `.volunteer.json`, and unfinished claims simply expire server-side.

---

## For the Owner (Setup & Deployment)

### 1. Create GitHub repositories and token
1. Push this code to `oldlane17/DNASTORAGEPROJECT` on GitHub (`main` branch).
2. Create a separate empty GitHub repository `oldlane17/resultsDNASTORAGE` to store accepted results (`results/<job_type>/<job_id>.json`).
3. Create a fine-grained GitHub Personal Access Token with **Contents: Read and write** permission scoped **only** to `resultsDNASTORAGE`.

### 2. Create D1 database and deploy the Cloudflare Worker
1. Install dev dependencies and log in:
   ```bash
   cd cloudflare
   npm install
   npx wrangler login
   ```
2. Create the D1 database:
   ```bash
   npx wrangler d1 create volunteer-compute
   ```
3. Update `cloudflare/wrangler.toml`:
   - Set `database_id` to the ID returned above.
   - Set `GITHUB_OWNER`, `CODE_REPO`, `RESULTS_REPO`, `BRANCH`, and `SCRIPT_PATH`.
4. Apply the D1 schema:
   ```bash
   npx wrangler d1 execute volunteer-compute --remote --file schema.sql
   ```
5. Deploy the Worker and attach your custom domain (`dnastorage.oldlane17.com` under **Settings → Domains & Routes**):
   ```bash
   npx wrangler deploy
   ```
6. **Add your API secrets inside the Worker's Secrets section:**
   - Open the **Cloudflare Dashboard** → **Workers & Pages** → select `volunteer-compute-worker` → **Settings** → **Variables and Secrets** → **+ Add** → select **Secret** and add:
     - `GITHUB_TOKEN`: your fine-grained GitHub token (`contents: write` on `resultsDNASTORAGE`).
     - `IP_SALT`: any long random string used to hash client IPs (`sha256(ip + IP_SALT)`).
   - *(CLI alternative: `npx wrangler secret put GITHUB_TOKEN` and `npx wrangler secret put IP_SALT`.)*

### 3. Define jobs, seed D1, and credit contributors
See [`docs/JOB_SPEC.md`](docs/JOB_SPEC.md) for how to define a new job type without modifying the Worker or `worker.py`. Delete `jobs/example_sweep/` before launching real jobs.

```bash
python tools/check_job.py <job_type>
python tools/seed_jobs.py <job_type>
npx wrangler d1 execute volunteer-compute --remote --file seed_<job_type>.sql
```

Check live stats and total compute hours at:
- `GET https://dnastorage.oldlane17.com/stats`
- `GET https://dnastorage.oldlane17.com/badge.json`

Generate `CONTRIBUTORS.md` anytime from your results repo:
```bash
python tools/build_contributors.py --results-dir ../resultsDNASTORAGE/results
```
