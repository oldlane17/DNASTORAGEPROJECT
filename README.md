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

Check live stats and total compute hours at:
- `GET https://dnastorage.oldlane17.com/stats`
- `GET https://dnastorage.oldlane17.com/badge.json`


