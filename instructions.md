# instructions.md — Volunteer Compute System

You are implementing a small volunteer-computing system. Read this whole file before writing code. Build in the order given in **Section 12**. Keep everything **minimal**: this runs on a **free Cloudflare Workers + D1 account** and a free GitHub repo. If a feature is not listed here, do not add it.

---

## 1. Goal

- Volunteers run **one Python script** (on a PC or in Google Colab). It automatically claims jobs, computes them, uploads results, and repeats until no jobs are left.
- Volunteers may **optionally submit a display name** so the owner can thank them.
- A **Cloudflare Worker** hands out jobs, validates results, and stores accepted results in a **GitHub repository**.
- The owner has **not defined the jobs yet**. You must therefore also create a **job-definition regulation** (`docs/JOB_SPEC.md`, Section 9) that tells the owner exactly which files to write and in which format. The system must work with *any* job type that follows that spec.

## 2. Hard constraints (free tier)

| Limit | Consequence for the design |
|---|---|
| Worker free: ~100k requests/day, ~10 ms CPU per request | No heavy work in the Worker. No big JSON parsing, no loops over many rows. |
| D1 free: 5 GB, ~100k writes/day | A few small writes per job. No per-second heartbeat. |
| No Cron needed | Expire claims lazily inside the claim query. No background jobs. |
| GitHub API | Commit **only validated final results**, one small file each. Retry on 409/5xx (max 3, short backoff). |

Other rules:
- Max request body for `/submit-result`: **256 KB** (reject larger with 413). Job specs may lower this.
- Volunteer script: **Python 3.9+, only `requests` + standard library**.
- Worker: **TypeScript, no framework, no npm dependencies** beyond `wrangler` / types. Use WebCrypto (`crypto.subtle`) for SHA-256.
- Never store IP addresses in plain text. Store `sha256(ip + SALT)` only, and only in D1 (never in GitHub).

## 3. Repository layout

```
/
├─ instructions.md              (this file)
├─ README.md                    (volunteer-facing: 3 steps to run it; Colab snippet)
├─ CONTRIBUTORS.md              (generated, see Section 8)
├─ worker.py                    (volunteer script; its SHA-256 is the version check)
├─ docs/
│  └─ JOB_SPEC.md               (owner-facing regulation, Section 9)
├─ jobs/
│  └─ example_sweep/            (working placeholder job type, Section 9.6)
│     ├─ job.json
│     ├─ compute.py
│     └─ params.csv
├─ tools/
│  ├─ seed_jobs.py              (job.json + params.csv -> SQL for D1)
│  └─ build_contributors.py     (results/ -> CONTRIBUTORS.md)
├─ cloudflare/
│  ├─ wrangler.toml
│  ├─ schema.sql
│  └─ src/index.ts
└─ results/                     (written by the Worker via GitHub API)
   └─ <job_type>/<job_id>.json
```

> Recommendation: keep `results/` in a **separate GitHub repo** (e.g. `<project>-results`) so the code repo stays small. Make the results repo name a Worker variable (`RESULTS_REPO`). The code repo is only needed for `worker.py` hash lookup and job definitions.

## 4. Volunteer script (`worker.py`)

Behaviour:

1. On first start create `.volunteer.json` next to the script: `{"volunteer_id": "<uuid4>", "name": ""}`.
2. Name: `--name "Alice"` argument or env `VOLUNTEER_NAME`. Optional. Sanitize client-side too: max 30 chars, letters/digits/space/`._-` only. Empty = `anonymous`. Save to `.volunteer.json` so it is remembered.
3. Compute its own hash: `sha256(open(__file__,'rb').read()).hexdigest()`.
4. Loop:
   - `POST /claim-job` with `{volunteer_id, name, script_hash}`.
   - `200` → job received (`job_id`, `job_type`, `params`, `claim_token`, `expires_at`, `code_ref`). Load the job code (Section 9.4), run it, `POST /submit-result`.
   - `426` → print "Script outdated, updating…", run `git pull` (if inside a git checkout) or re-download `worker.py` from the raw GitHub URL, then **re-exec itself** (`os.execv`). Max 3 consecutive upgrade attempts, then stop with a clear message.
   - `204` → no jobs available: print "All jobs done or taken, thank you!" and exit (Colab: do not busy-loop).
   - `429` → sleep for `Retry-After` seconds, retry.
   - Network/5xx → exponential backoff (5 s, 15 s, 45 s), give up after 5 tries.
5. `Ctrl+C` exits cleanly; an unfinished claim simply expires server-side.
6. Print simple progress lines (job id, elapsed time, jobs completed this session). No logging framework.
7. Constants at the top of the file: `API_URL`, `RAW_BASE_URL` (for downloading job code). Nothing else to configure.

The script must never execute anything except the job's `compute.py` from the **official repo path** given by `code_ref` (see 9.4). It must not `eval`/`exec` strings received from the Worker.

## 5. Cloudflare Worker API

All endpoints accept/return JSON. CORS not needed.

### `POST /claim-job`
Request: `{ volunteer_id, name?, script_hash }`

Steps (in this order, cheapest first):
1. Validate field formats (uuid, hex64, name rules). Else `400`.
2. Rate limit (Section 7). Else `429` + `Retry-After`.
3. **Gate 1 – version:** compare `script_hash` with the expected hash (Section 6.1). Mismatch → `426 {"error":"outdated"}`.
4. Pick one claimable job (Section 5.1). None → `204`.
5. Insert a row into `claims` with `claim_token` = 32 random bytes, hex. `expires_at = now + job_type.claim_ttl_seconds`.
6. Return `200 { job_id, job_type, params, claim_token, expires_at, code_ref }`.

### `POST /submit-result`
Request: `{ volunteer_id, job_id, claim_token, script_hash, result }`

Steps:
1. Body ≤ 256 KB, field formats valid.
2. Look up claim by `(job_id, volunteer_id, claim_token)`; must exist, not expired, not already submitted → else `403`.
3. **Gate 1 again:** `script_hash` must still match → else `426`.
4. **Gate 2 – validation** (Section 6.2): min elapsed time, schema + invariants.
5. Store submission (`submissions` table), mark claim submitted.
6. Quorum check (Section 6.3). If consensus reached → commit result to GitHub (Section 6.4) and mark job `done`.
7. Return `200 { status: "accepted" | "pending_quorum" | "rejected", reason? }`.

### `GET /stats`
Returns `{ jobs_total, jobs_done, jobs_open }` using three `COUNT(*)` queries. Public, cached for 60 s via `Cache-Control`. (Optional but cheap; useful for the README badge.)

### 5.1 Selecting a claimable job
A job is claimable when `status != 'done'` **and**
`(accepted_submissions + active_claims) < quorum_needed` **and** this `volunteer_id` has no claim or submission for it yet.
`active_claims` = claims with `submitted = 0 AND expires_at > now`. Expired claims are ignored (this is the lazy expiry). Order by `priority DESC, job_id ASC`, `LIMIT 1`.

## 6. Validation

### 6.1 Script hash (version check)
- Worker fetches `worker.py` from the raw GitHub URL of the main branch, hashes it with SHA-256, and caches the hash in D1 table `meta` (`key='script_hash'`, `fetched_at`). Refresh when older than **10 minutes**.
- This is a **version check, not security**: an attacker can fake the hash. Real protection is 6.2 and 6.3. Say so in a comment in the code.

### 6.2 Per-submission checks
- **Minimum execution time:** `now - claims.claimed_at >= job_type.min_seconds`. Else reject (`reason: "too_fast"`).
- **Schema:** result matches `output_schema` from `job.json` (required keys, types, numeric ranges, max array length).
- **Invariants:** `no_nan_inf` (always on), plus the declarative invariants listed in `job.json` (Section 9.3). Implement only the invariant kinds listed there.

### 6.3 Quorum
- `job_type.quorum` is `1` or `2` (default 2 for anything the owner cares about; 1 is allowed for cheap, low-stakes jobs).
- With quorum 2, two submissions from **different volunteer_ids** must agree: all numeric fields in `compare_fields` within `tolerance` (absolute, default `1e-6`), all non-numeric fields equal.
- On mismatch: allow **one** extra replica (a third volunteer). Majority of 2 out of 3 wins. If still no majority → job `status='disputed'`, nothing committed.
- The same volunteer_id must never fill two quorum slots for one job. (Different `volunteer_id`s from the same IP-hash also must not: check `ip_hash` too.)

### 6.4 Writing to GitHub
- Use the GitHub Contents API: `PUT /repos/{owner}/{RESULTS_REPO}/contents/results/{job_type}/{job_id}.json` with a fine-grained token (**contents: write on the results repo only**) stored as Worker secret `GITHUB_TOKEN`.
- File content (pretty-printed, stable key order):

```json
{
  "job_id": "example_sweep-000123",
  "job_type": "example_sweep",
  "params": { },
  "result": { },
  "contributors": ["Alice", "anonymous"],
  "script_hash": "<sha256>",
  "validated_at": "2026-12-09T12:00:00Z",
  "quorum": 2
}
```

- `contributors` = the display names of the volunteers whose submissions matched the consensus.
- On `409` or `5xx`: retry up to 3 times with 300 ms / 900 ms / 2 s delay. If it still fails, set job `status='accepted_uncommitted'` and store the final JSON in D1 (`jobs.final_json`). The next successful `/submit-result` call (any job) first retries up to **2** uncommitted jobs. Do not add a Cron trigger.

## 7. Rate limiting (simple, D1-based)

No extra services. Apply in `/claim-job`:
- Per `ip_hash`: max **30 claims per hour** (count rows in `claims` where `ip_hash=? AND claimed_at > now-3600`).
- Per `volunteer_id`: max **3 simultaneously active (unsubmitted, unexpired) claims**.
- Per `ip_hash`: max **10 distinct `volunteer_id`s per day** (stops ID farming).
- All limits are constants at the top of `index.ts`. Return `429` with `Retry-After: 300`.

## 8. Contributor credits

- Names are **optional and opt-in**. Default is `anonymous`.
- Names are stored in `claims.name` and in the result JSON `contributors`. Never publish `volunteer_id`, IPs or hashes of IPs.
- `tools/build_contributors.py`: reads all `results/**/*.json`, counts accepted results per name (ignore `anonymous`), writes `CONTRIBUTORS.md` as a table sorted by count: `| Name | Accepted jobs |`. The owner runs it manually; no automation required.
- Name sanitation (server-side, authoritative): trim, collapse spaces, max 30 chars, allow `[A-Za-z0-9 ._-]` and common Unicode letters, strip anything else. Reject names that contain `http`, `www`, `@`, or are empty after cleaning (fall back to `anonymous`, do not error).

## 9. Job-definition regulation (create `docs/JOB_SPEC.md`)

The owner has not defined the jobs yet. Create `docs/JOB_SPEC.md` **written to the owner**, in plain English, with exactly these parts. Each part must contain a short explanation and a copy-paste template.

### 9.1 What is a job type, what is a job
A **job type** is one kind of computation (e.g. "simulate one parameter set"). A **job** is one concrete run of it with fixed parameters. The owner defines the job type once and lists the parameter sets.

### 9.2 Files the owner must write
For each job type `<type>` the owner creates `jobs/<type>/` with exactly three files:

| File | Purpose |
|---|---|
| `job.json` | Metadata, limits, output schema, invariants |
| `compute.py` | The computation: one function `run(params: dict) -> dict` |
| `params.csv` | One row per job; column headers = parameter names |

### 9.3 `job.json` format (document every field)
```json
{
  "job_type": "example_sweep",
  "description": "One-line description shown to nobody but the owner",
  "quorum": 2,
  "claim_ttl_seconds": 1800,
  "min_seconds": 20,
  "expected_seconds": 120,
  "priority": 0,
  "deterministic": true,
  "compare_fields": ["score", "n_trades"],
  "tolerance": 1e-6,
  "output_schema": {
    "score":    { "type": "number",  "min": -1000, "max": 1000 },
    "n_trades": { "type": "integer", "min": 0 },
    "curve":    { "type": "array", "items": "number", "max_length": 500 }
  },
  "invariants": [
    { "kind": "sum_equals", "fields": ["p_up", "p_down"], "value": 1.0, "tolerance": 1e-6 },
    { "kind": "length_equals_param", "field": "curve", "param": "steps" },
    { "kind": "monotonic_non_decreasing", "field": "timestamps" }
  ],
  "max_result_bytes": 65536,
  "requires": ["numpy"]
}
```
Rules to state in the doc:
- `min_seconds` ≈ 30–50 % of the *fastest* realistic run time. Too high rejects honest volunteers.
- `claim_ttl_seconds` ≈ 5–10× `expected_seconds`.
- `quorum: 2` **requires** `deterministic: true`. Therefore all randomness inside `compute.py` must come from a seed given in `params` (e.g. column `seed`) and must not depend on wall-clock time, CPU count, or thread scheduling. If results cannot be made bit-reproducible, either use a looser `tolerance` or `quorum: 1` with strong invariants.
- Only the invariant kinds listed above are supported (`sum_equals`, `length_equals_param`, `monotonic_non_decreasing`, plus the built-in `no_nan_inf`). Adding a new kind means changing the Worker.
- `requires` lists pip packages the volunteer script installs automatically (`pip install --quiet`) from an **allow-list** (`numpy`, `pandas`, `scipy`, `numba`; the owner may extend the allow-list constant in `worker.py`).

### 9.4 `compute.py` contract
- Exactly one entry point: `def run(params: dict) -> dict`.
- Pure computation: **no network, no file writes outside a temp dir, no reading of local files except those shipped in the same job folder**, no `subprocess`, no `os.system`.
- All inputs come through `params` (values are strings from CSV; the spec says to cast them inside `run`, with a helper shown in the template).
- Output must be a flat-ish JSON-serializable dict that matches `output_schema` (floats rounded to a stated number of digits to avoid noise, e.g. `round(x, 9)`).
- Must finish in under `claim_ttl_seconds` on a normal laptop and use under ~1 GB RAM.
- How it is loaded: `worker.py` downloads `{RAW_BASE_URL}/jobs/<job_type>/compute.py` at the commit named in `code_ref` and runs it. `code_ref` is the commit SHA of the code repo's main branch when the job was seeded, so a job always runs the code it was seeded with.

### 9.5 `params.csv` format
- First row = headers, one row per job, `job_id` is generated as `<job_type>-<row number padded to 6 digits>`.
- Max a few thousand rows per file (free D1 limits). Larger sweeps must be split into several job types.
- Show a 3-row example and a note on how to generate it with a small Python snippet (itertools.product over parameter ranges).

### 9.6 Owner checklist (must be in the doc)
1. Write `compute.py`; run `python -c "import json,compute;print(compute.run({...}))"` locally.
2. Run it **twice** with the same params; outputs must match within `tolerance` (determinism test). `tools/` should contain `check_job.py <type>` doing this automatically plus an output-schema check.
3. Time it; set `expected_seconds`, `min_seconds`, `claim_ttl_seconds`.
4. Write `job.json`, `params.csv`.
5. Commit and push (so `code_ref` exists).
6. Run `python tools/seed_jobs.py <type>` → writes `seed_<type>.sql`; apply with `wrangler d1 execute <DB> --remote --file seed_<type>.sql`.
7. Check `GET /stats`.
8. Do a dry run yourself with `python worker.py --name test`.

### 9.7 Example job type
Create a **working placeholder** `jobs/example_sweep/` (deterministic toy computation with a `seed` param, 20 rows in `params.csv`, complete `job.json`) so the whole pipeline can be tested end-to-end before the owner writes real jobs. Mark it clearly as `EXAMPLE – delete before launch`.

Also create `tools/check_job.py` as described in 9.6 step 2.

## 10. D1 schema (`cloudflare/schema.sql`)

Use these tables (adjust types if needed, keep it small):

```sql
CREATE TABLE job_types (
  job_type TEXT PRIMARY KEY,
  quorum INTEGER NOT NULL,
  claim_ttl_seconds INTEGER NOT NULL,
  min_seconds INTEGER NOT NULL,
  config_json TEXT NOT NULL          -- full job.json (schema, invariants, tolerance)
);

CREATE TABLE jobs (
  job_id TEXT PRIMARY KEY,
  job_type TEXT NOT NULL REFERENCES job_types(job_type),
  params_json TEXT NOT NULL,
  code_ref TEXT NOT NULL,
  priority INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'open', -- open | done | disputed | accepted_uncommitted
  final_json TEXT,                     -- only while accepted_uncommitted
  created_at INTEGER NOT NULL
);
CREATE INDEX idx_jobs_status ON jobs(status, priority DESC, job_id);

CREATE TABLE claims (
  claim_token TEXT PRIMARY KEY,
  job_id TEXT NOT NULL REFERENCES jobs(job_id),
  volunteer_id TEXT NOT NULL,
  name TEXT NOT NULL,
  ip_hash TEXT NOT NULL,
  claimed_at INTEGER NOT NULL,
  expires_at INTEGER NOT NULL,
  submitted INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX idx_claims_job ON claims(job_id);
CREATE INDEX idx_claims_ip ON claims(ip_hash, claimed_at);
CREATE INDEX idx_claims_vol ON claims(volunteer_id);

CREATE TABLE submissions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id TEXT NOT NULL REFERENCES jobs(job_id),
  claim_token TEXT NOT NULL,
  volunteer_id TEXT NOT NULL,
  ip_hash TEXT NOT NULL,
  name TEXT NOT NULL,
  result_json TEXT NOT NULL,
  valid INTEGER NOT NULL,              -- 1 passed gate 2, 0 rejected
  created_at INTEGER NOT NULL
);
CREATE INDEX idx_sub_job ON submissions(job_id);

CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL, fetched_at INTEGER NOT NULL);
```

Keep rows small. Delete rejected `result_json` payloads (set to `'{}'`) to save space. Do not log request bodies.

## 11. Configuration and secrets

`wrangler.toml` vars: `GITHUB_OWNER`, `CODE_REPO`, `RESULTS_REPO`, `BRANCH`, `SCRIPT_PATH` (`worker.py`).
Secrets (`wrangler secret put`): `GITHUB_TOKEN`, `IP_SALT`.
No JWT library and no signing key: the random `claim_token` stored in D1 plays the role of the short-lived job key (valid for one job, one volunteer, until `expires_at`).

## 12. Build order (do one step, show it works, then continue)

1. `cloudflare/schema.sql`, `wrangler.toml`, and a Worker that serves `GET /stats`.
2. `docs/JOB_SPEC.md`, `jobs/example_sweep/*`, `tools/check_job.py`, `tools/seed_jobs.py`.
3. Worker `POST /claim-job` including hash check, rate limits, job selection.
4. `worker.py` (claim → run → print result; no submit yet).
5. Worker `POST /submit-result` with validation, quorum, GitHub commit.
6. `worker.py` submit, upgrade-on-426, name handling.
7. `tools/build_contributors.py`.
8. `README.md`: owner setup (create D1, apply schema, set secrets, deploy, seed) and a **volunteer section** with three steps plus a Colab cell:
   ```
   !git clone https://github.com/<owner>/<repo>.git
   %cd <repo>
   !python worker.py --name "YourName"
   ```
9. Local test with `wrangler dev` against the example job type with two simulated volunteers (two different `.volunteer.json` files) to prove quorum works, including a tampered-result case and a too-fast case.

## 13. Acceptance criteria

- A volunteer needs **only** `python worker.py` (optionally `--name`). Nothing else to configure.
- An outdated `worker.py` is told to update and restarts itself.
- A result submitted faster than `min_seconds`, with NaN/Inf, with wrong schema, or with a wrong/expired/reused `claim_token` is rejected.
- With `quorum: 2`, a result is committed to GitHub only after two different volunteers agree.
- Accepted results appear as `results/<job_type>/<job_id>.json` with the contributor names.
- No Cron, no Durable Objects, no KV, no external services, no npm runtime dependencies.
- `docs/JOB_SPEC.md` lets the owner add a new job type **without touching the Worker or `worker.py`**.

## 14. Out of scope (do not build)

User accounts, dashboards, websockets, heartbeats, payments, automatic hash pinning in CI, reputation systems, Docker. If something seems necessary, **stop and ask the owner** instead of adding it.