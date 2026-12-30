# Distributed Volunteer Compute

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/oldlane17/DNASTORAGEPROJECT/blob/main/colab_runner.ipynb)
[![Compute Hours](https://img.shields.io/endpoint?url=https://dnastorage.oldlane17.com/badge.json)](https://dnastorage.oldlane17.com/stats)

A lightweight volunteer-computing coordinator built on **Cloudflare Workers + D1** and **GitHub** for a university lecture project on DNA-based data storage. Spare CPU or Google Colab time can be contributed to run deterministic simulation and parameter-sweep jobs, with validated results archived openly to GitHub.

---

## Architecture &amp; Methodology

Large parameter sweeps and Monte Carlo simulations often require more compute hours than a single workstation can provide within a short timeframe. To address this, the sweeps are partitioned into small, self-contained jobs that can be executed independently:

1. **Execution (`worker.py`):** The client script is executed locally or via the Google Colab notebook linked above.
2. **Job Claim (`POST /claim-job`):** The Cloudflare Worker verifies that `worker.py` matches the current repository version, assigns an open parameter set from Cloudflare D1, and issues a short-lived `claim_token`.
3. **Pinned Local Computation:** `worker.py` fetches the `compute.py` module pinned to the job's exact Git commit (`code_ref`) and executes it locally; no arbitrary code strings are evaluated.
4. **Validation &amp; Quorum (`POST /submit-result`):** Each submission is checked against minimum runtime, JSON schema bounds, `no_nan_inf`, and mathematical invariants. For `quorum: 2` jobs, two independent submissions (from distinct volunteer IDs and IP hashes) must agree before the result is committed as a JSON file to the results repository on GitHub.
5. **Progress Tracking:** Validated runs accumulate elapsed compute seconds into the global counter served at `GET /stats` (`total_compute_hours`, `total_compute_seconds`, `jobs_done`, `jobs_total`, `jobs_open`) and displayed in the **Compute Hours** badge above.
6. **Privacy:** Client IP addresses are never stored in plain text or written to GitHub; only salted SHA-256 hashes are retained in D1 for rate limiting and anti-Sybil checks. Display names are optional (`anonymous` by default).

---

## Running a Worker

### Option A: Google Colab
1. Open the notebook via the **Open in Colab** badge at the top of this page.
2. *(Optional)* Enter a display name in `VOLUNTEER_NAME` for inclusion in `CONTRIBUTORS.md`.
3. Run the notebook (**Runtime → Run all**); execution terminates automatically once all open jobs are completed.

### Option B: Local Execution (Python 3.9+)
1. **Clone the repository and install `requests`:**
   ```bash
   git clone https://github.com/oldlane17/DNASTORAGEPROJECT.git
   cd DNASTORAGEPROJECT
   pip install requests
   ```
2. **Start the worker** (optionally pass `--name` for contributor attribution):
   ```bash
   python worker.py --name "YourName"
   ```
3. **Interrupt anytime with `Ctrl+C`.** The volunteer ID and display name are saved in `.volunteer.json`, and unfinished claims expire automatically server-side.

---

Check live stats, jobs so far, and total compute hours at:
- `GET https://dnastorage.oldlane17.com/` (Live overview & job progress)
- `GET https://dnastorage.oldlane17.com/stats`
- `GET https://dnastorage.oldlane17.com/jobs`
- `GET https://dnastorage.oldlane17.com/badge.json`

---

## Package Structure

This repository contains two distinct Python packages:

- **[`dnastorage_suite/`](dnastorage_suite/__init__.py)** *(Installable Suite — `pyproject.toml`: `dnastorage-suite`)*: The newly built, self-contained DNA Digital Data Storage Suite providing 5 physical DNA codecs (`SimpleCodec`, `GoldmanCodec`, `GrassCodec`, `DNAFountainCodec`, `YinYangCodec`), physical DNA channel simulation (`DNAChannel`), and hot/cold GF(2) tiered pooling (`TieredPool`).
- **[`dna_storage/`](dna_storage/__init__.py)** *(Mathematical & Coding-Theory Core)*: Standalone coding-theory implementations aligned with the lecture notes below (`metrics.py`, `sync_channels.py`, `retrieval.py`, `coupon_collector.py`), used by [`tools/verify_lecture_math.py`](tools/verify_lecture_math.py) and [`tools/analyze_results.py`](tools/analyze_results.py).

## Mathematical Foundation

The simulations and coding-theory tools in this repository are consolidated in [`dna_storage/`](dna_storage/__init__.py) around the lecture notes *Coding Theory Meets Molecular Biology: Mathematical Foundations for DNA-Based Data Storage* (Daniella Bar-Lev, Fall 2026):

- **Chapters 1–2 (`dna_storage/metrics.py`):** DNA alphabets, Hamming metric, LCS/SCS dynamic programming & identity, Levenshtein ($d_L$), Edit ($d_E$), and Fixed-Length Levenshtein ($d_{\text{FLL}}$) distances.
- **Chapters 3–5 (`dna_storage/sync_channels.py`):** Insertion/deletion balls ($I_q(n,t)$, $|D_1(x)|=r(x)$, binary-derivative $|D_2(x)|$), Kulkarni–Kiyavash single-deletion upper bound, and binary Varshamov–Tenengolts ($\text{VT}_a(n)$) deletion/insertion decoders.
- **Chapters 6–7 (`dna_storage/retrieval.py`):** Unordered-set channel & indexed MDS codes, $(e,d)$-clustering-correcting codes (1-bit construction), Type-A confusability, Yaakobi–Bruck 7-read Hamming reconstruction, and 2-/3-read deletion reconstruction.
- **Chapter 8 (`dna_storage/coupon_collector.py`):** Coded coupon collector problem, random access & recovery balance ($\sum_j \mathbb{E}[\tilde{\tau}_j(G)] = nk$), file retrieval (individual / file-dedicated vs. together vs. hybrid GF(2) encodings), the hyperbolic bound ($\sum_i s_i / E_i \le 1$), Vlachos–Bar-Lev mixed-column threshold ($(k-2)/2$), and nonuniform abundance / dropout channels.

Verify the mathematical core and cross-check all `jobs/*/compute.py` workers with:
```bash
python tools/verify_lecture_math.py
```

Analyze completed results against Chapter 8 theoretical bounds with:
```bash
python tools/analyze_results.py --results-dir ../resultsDNASTORAGE/results
```


