# Volunteer Compute System

Lightweight distributed volunteer-compute runner backed by Cloudflare Workers, D1, and GitHub.

---

## For Volunteers

Help run simulations in **3 steps** (Python 3.9+):

1. **Clone this repository and install `requests`:**
   ```bash
   git clone https://github.com/<owner>/<repo>.git
   cd <repo>
   pip install requests
   ```
2. **Run the worker** (optionally pass `--name` if you want to appear in `CONTRIBUTORS.md`):
   ```bash
   python worker.py --name "YourName"
   ```
3. **Stop anytime with `Ctrl+C`.** Your name and volunteer ID are saved in `.volunteer.json`, and the script exits automatically when all jobs are finished.

### Run in Google Colab

Paste this into a Colab cell and run it:

```python
!git clone https://github.com/<owner>/<repo>.git
%cd <repo>
!python worker.py --name "YourName"
```

---

## For the Owner (Setup & Deployment)

### 1. Create GitHub repositories and token
1. Host this code in `<CODE_REPO>` on GitHub (`main` branch).
2. Create a separate empty GitHub repository `<RESULTS_REPO>` to store accepted results (`results/<job_type>/<job_id>.json`).
3. Create a fine-grained GitHub Personal Access Token with **Contents: Read and write** permission scoped **only** to `<RESULTS_REPO>`.

### 2. Create and configure Cloudflare D1 + Worker
1. Install dependencies and log in:
   ```bash
   cd cloudflare
   npm install
   npx wrangler login
   ```
2. Create the D1 database:
   ```bash
   npx wrangler d1 create volunteer-compute
   ```
3. Edit `cloudflare/wrangler.toml`:
   - Set `database_id` to the ID printed by `wrangler d1 create`.
   - Set `GITHUB_OWNER`, `CODE_REPO`, `RESULTS_REPO`, `BRANCH`, and `SCRIPT_PATH`.
4. Apply the D1 schema:
   ```bash
   npx wrangler d1 execute volunteer-compute --remote --file schema.sql
   ```
5. Set Worker secrets:
   ```bash
   npx wrangler secret put GITHUB_TOKEN
   npx wrangler secret put IP_SALT
   ```
6. Deploy the Worker:
   ```bash
   npx wrangler deploy
   ```
7. Update `API_URL` and `RAW_BASE_URL` at the top of `worker.py` to match your deployed Worker URL and GitHub code repository, then commit and push `worker.py` to `main`.

### 3. Define and seed jobs
See [`docs/JOB_SPEC.md`](docs/JOB_SPEC.md) for the job specification and checklist.
Remove the placeholder `jobs/example_sweep/` folder before launching real jobs.

```bash
python tools/check_job.py <job_type>
python tools/seed_jobs.py <job_type>
npx wrangler d1 execute volunteer-compute --remote --file seed_<job_type>.sql
```

Check job progress anytime at `GET https://<your-worker>.workers.dev/stats`.

### 4. Generate contributor credits
Clone or pull your results repository, then run:

```bash
python tools/build_contributors.py --results-dir ../<RESULTS_REPO>/results
```
