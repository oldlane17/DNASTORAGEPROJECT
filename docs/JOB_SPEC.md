# Job Definition Specification (`JOB_SPEC.md`)

This guide explains how to define a new batch of volunteer-computing jobs without changing the Cloudflare Worker or `worker.py`.

---

## 1. What is a job type, what is a job

- A **job type** is one kind of computation (for example: *"simulate one trading strategy parameter set"*). You define its code, rules, and output schema once.
- A **job** is one concrete run of that job type with one fixed set of input parameters (one row in `params.csv`).

Template layout for a new job type named `my_sweep`:

```text
jobs/
└─ my_sweep/
   ├─ job.json
   ├─ compute.py
   └─ params.csv
```

---

## 2. Files you must write

For each job type `<type>`, create the folder `jobs/<type>/` containing **exactly three files**:

| File | Purpose |
|---|---|
| `job.json` | Metadata, timing limits, quorum, output schema, and validation invariants |
| `compute.py` | The computation: exposes one entry point `run(params: dict) -> dict` |
| `params.csv` | One row per job; the first row contains column headers (parameter names) |

Minimal copy-paste skeleton for a new job type:

```bash
mkdir -p jobs/my_sweep
touch jobs/my_sweep/job.json jobs/my_sweep/compute.py jobs/my_sweep/params.csv
```

---

## 3. `job.json` format

Every field in `job.json` is documented below:

| Field | Type | Meaning |
|---|---|---|
| `job_type` | string | Must match the folder name `jobs/<job_type>/`. |
| `description` | string | Short one-line description for your own notes. |
| `quorum` | `1` or `2` | Number of matching volunteers required before accepting a result. Use `2` for important work; `1` is allowed for low-stakes jobs. |
| `claim_ttl_seconds` | integer | How long a volunteer holds a claim before it expires and another volunteer can claim the job. Set to **5–10× `expected_seconds`**. |
| `min_seconds` | integer | Minimum allowed execution time. Submissions faster than this are rejected as `too_fast`. Set to **30–50% of the fastest realistic run time** (too high rejects honest volunteers). |
| `expected_seconds` | integer | Rough expected run time on a normal laptop (used for planning `claim_ttl_seconds`). |
| `priority` | integer | Higher numbers are handed out first (`0` is default). |
| `deterministic` | boolean | Whether `run(params)` produces identical outputs given the same `params`. **`quorum: 2` requires `deterministic: true`**. |
| `compare_fields` | array of strings | Output keys compared between volunteers for quorum consensus. Numeric fields must match within `tolerance`; non-numeric fields must match exactly. |
| `tolerance` | number | Absolute difference allowed when comparing numeric `compare_fields` (default `1e-6`). |
| `output_schema` | object | Expected keys in the returned dict. Each field specifies `type` (`"number"`, `"integer"`, `"boolean"`, `"string"`, or `"array"`). Numbers/integers support optional `min` and `max`. Arrays specify `items` (`"number"`, `"integer"`, `"boolean"`, or `"string"`) and optional `max_length`. |
| `invariants` | array of objects | Extra sanity checks run by the Worker (in addition to the built-in `no_nan_inf` check, which is always on). |
| `max_result_bytes` | integer | Max serialized JSON size of `result` in bytes (must be `<= 262144`, i.e., 256 KB). |
| `requires` | array of strings | Optional pip packages that `worker.py` installs automatically (`pip install --quiet`). Only packages on the `worker.py` allow-list (`numpy`, `pandas`, `scipy`, `numba`) are allowed; edit `ALLOWED_PACKAGES` in `worker.py` if you need more. |

### Rules you must follow
- **`quorum: 2` requires `deterministic: true`.** All randomness inside `compute.py` must come from a seed passed in `params` (e.g. a `seed` column) and must **never** depend on wall-clock time, CPU core count, or thread scheduling. If exact bit-reproducibility is impossible, either increase `tolerance` or use `quorum: 1` with strong invariants.
- **Supported invariant kinds:** Only these three explicit invariant kinds (plus the always-on `no_nan_inf`) are supported by the Worker:
  1. `{"kind": "sum_equals", "fields": ["a", "b"], "value": 1.0, "tolerance": 1e-6}` — sum of the named numeric result fields equals `value` within `tolerance`.
  2. `{"kind": "length_equals_param", "field": "curve", "param": "steps"}` — length of array `result[field]` equals `int(params[param])`.
  3. `{"kind": "monotonic_non_decreasing", "field": "timestamps"}` — every element `arr[i] >= arr[i - 1]` in `result[field]`.
  Adding a new invariant kind requires updating the Cloudflare Worker.

Copy-paste `job.json` template:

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

---

## 4. `compute.py` contract

- **Single entry point:** `def run(params: dict) -> dict`.
- **Pure computation:** No network calls, no file writes outside a temp directory, no reading local files except files shipped inside the same `jobs/<type>/` folder, no `subprocess`, and no `os.system`.
- **Parameter types:** All values in `params` arrive as strings (from `params.csv`), so cast them explicitly inside `run()`.
- **Output format:** Return a flat-ish JSON-serializable `dict` matching `output_schema`. Round floats (e.g., `round(x, 9)`) to avoid cross-platform floating-point noise. Do not return `NaN` or `Inf`.
- **Resource budget:** Each job must finish well under `claim_ttl_seconds` on a normal laptop and use under ~1 GB RAM.
- **How `worker.py` loads it:** When you seed jobs, `seed_jobs.py` records the current Git commit SHA (`code_ref`) of your main branch. Volunteers always download `{RAW_BASE_URL}/jobs/<job_type>/compute.py` at that exact `code_ref`, ensuring every job runs with the code version it was seeded with.

Copy-paste `compute.py` template:

```python
import random


def _as_int(params: dict, key: str) -> int:
    return int(params[key])


def _as_float(params: dict, key: str) -> float:
    return float(params[key])


def run(params: dict) -> dict:
    seed = _as_int(params, "seed")
    steps = _as_int(params, "steps")
    drift = _as_float(params, "drift")

    rng = random.Random(seed)
    value = 0.0
    curve = []
    timestamps = []
    up_count = 0

    for i in range(steps):
        step = drift + rng.uniform(-1.0, 1.0)
        if step >= 0:
            up_count += 1
        value += step
        curve.append(round(value, 9))
        timestamps.append(i)

    p_up = round(up_count / steps, 9)
    p_down = round(1.0 - p_up, 9)

    return {
        "score": round(value, 9),
        "n_trades": steps,
        "p_up": p_up,
        "p_down": p_down,
        "curve": curve,
        "timestamps": timestamps,
    }
```

---

## 5. `params.csv` format

- Row 1 is the header row; each subsequent row defines one job.
- `seed_jobs.py` generates `job_id` as `<job_type>-<row number padded to 6 digits>` (e.g., `my_sweep-000001`, `my_sweep-000002`, ...).
- Keep each `params.csv` to **at most a few thousand rows** to stay within free D1 storage and write limits. Split larger parameter sweeps across multiple job types (e.g. `sweep_part1`, `sweep_part2`).

Copy-paste 3-row `params.csv` example:

```csv
seed,steps,drift
101,50,0.01
102,50,0.05
103,100,-0.02
```

Quick Python snippet to generate a parameter grid with `itertools.product`:

```python
import csv
import itertools

seeds = [101, 102, 103]
steps_list = [50, 100]
drifts = [-0.02, 0.0, 0.02]

with open("jobs/my_sweep/params.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["seed", "steps", "drift"])
    for seed, steps, drift in itertools.product(seeds, steps_list, drifts):
        writer.writerow([seed, steps, drift])
```

---

## 6. Owner checklist

Follow these steps in order whenever you add a new job type `<type>`:

1. Write `jobs/<type>/compute.py` and test it on one sample input:
   ```bash
   python -c "import json, sys; sys.path.insert(0, 'jobs/<type>'); import compute; print(json.dumps(compute.run({'seed':'1','steps':'10','drift':'0.01'})))"
   ```
2. Run the determinism and schema check **twice** automatically:
   ```bash
   python tools/check_job.py <type>
   ```
3. Time a typical run and set `expected_seconds`, `min_seconds` (30–50% of fastest run), and `claim_ttl_seconds` (5–10× `expected_seconds`) in `jobs/<type>/job.json`.
4. Finalize `jobs/<type>/job.json` and `jobs/<type>/params.csv`.
5. Commit and push to your main branch on GitHub so `code_ref` exists remotely.
6. Generate the seed SQL and apply it to D1:
   ```bash
   python tools/seed_jobs.py <type>
   npx wrangler d1 execute volunteer-compute --remote --file seed_<type>.sql
   ```
7. Check `GET /stats` on your Worker URL to confirm the jobs are open.
8. Do a dry run yourself:
   ```bash
   python worker.py --name test
   ```
