#!/usr/bin/env python3
"""Generate D1 seed SQL (seed_<type>.sql) from jobs/<type>/job.json and params.csv."""

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path


def sql_str(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def resolve_code_ref(job_dir: Path) -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.PIPE).strip()
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise RuntimeError(
            "Could not determine git HEAD commit SHA. Commit your job files first or pass --code-ref <sha>."
        ) from exc

    status = subprocess.check_output(
        ["git", "status", "--porcelain", str(job_dir)], text=True, stderr=subprocess.PIPE
    ).strip()
    if status:
        print(
            f"WARNING: {job_dir} has uncommitted changes; volunteers will fetch commit {sha}.",
            file=sys.stderr,
        )
    return sha


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate D1 seed SQL for a job type.")
    parser.add_argument("job_type", help="Job type folder name under jobs/ (e.g. example_sweep)")
    parser.add_argument("--out", help="Output SQL path (default: seed_<job_type>.sql)")
    parser.add_argument("--code-ref", help="Override git commit SHA (useful for local testing)")
    args = parser.parse_args()

    job_type = Path(args.job_type).name
    job_dir = Path("jobs") / job_type
    job_json_path = job_dir / "job.json"
    params_path = job_dir / "params.csv"

    for p in (job_json_path, params_path):
        if not p.is_file():
            print(f"ERROR: missing {p}", file=sys.stderr)
            return 1

    config = json.loads(job_json_path.read_text(encoding="utf-8"))
    if config.get("job_type") != job_type:
        print(f"ERROR: job.json job_type={config.get('job_type')!r} != {job_type!r}", file=sys.stderr)
        return 1

    with params_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("ERROR: params.csv has no rows", file=sys.stderr)
        return 1

    code_ref = args.code_ref or resolve_code_ref(job_dir)
    now = int(time.time())
    quorum = int(config["quorum"])
    ttl = int(config["claim_ttl_seconds"])
    min_seconds = int(config["min_seconds"])
    priority = int(config.get("priority", 0))
    config_json = json.dumps(config, separators=(",", ":"))

    lines = [
        f"-- Seed SQL for job_type={job_type} (code_ref={code_ref}, rows={len(rows)})",
        (
            "INSERT INTO job_types (job_type, quorum, claim_ttl_seconds, min_seconds, config_json) "
            f"VALUES ({sql_str(job_type)}, {quorum}, {ttl}, {min_seconds}, {sql_str(config_json)}) "
            "ON CONFLICT(job_type) DO UPDATE SET "
            "quorum=excluded.quorum, "
            "claim_ttl_seconds=excluded.claim_ttl_seconds, "
            "min_seconds=excluded.min_seconds, "
            "config_json=excluded.config_json;"
        ),
    ]

    for idx, row in enumerate(rows, start=1):
        job_id = f"{job_type}-{idx:06d}"
        row_priority = int(row["priority"]) if row.get("priority", "").strip() != "" else priority
        params_json = json.dumps(row, separators=(",", ":"))
        lines.append(
            "INSERT OR IGNORE INTO jobs (job_id, job_type, params_json, code_ref, priority, status, created_at) "
            f"VALUES ({sql_str(job_id)}, {sql_str(job_type)}, {sql_str(params_json)}, "
            f"{sql_str(code_ref)}, {row_priority}, 'open', {now});"
        )

    out_path = Path(args.out) if args.out else Path(f"seed_{job_type}.sql")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {out_path} ({len(rows)} jobs, code_ref={code_ref})")
    print(f"Apply locally:  npx.cmd wrangler d1 execute volunteer-compute --local --file {out_path}")
    print(f"Apply remotely: npx.cmd wrangler d1 execute volunteer-compute --remote --file {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
