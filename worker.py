#!/usr/bin/env python3
"""Volunteer compute worker script (Python 3.9+, requests + stdlib only)."""

import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

import requests

API_URL = "https://dnastorage.oldlane17.com"
RAW_BASE_URL = "https://raw.githubusercontent.com/oldlane17/DNASTORAGEPROJECT"

ALLOWED_PACKAGES = {"numpy", "pandas", "scipy", "numba"}
DEFAULT_BRANCH = "main"
MAX_UPGRADE_ATTEMPTS = 3
MAX_NETWORK_TRIES = 5
BACKOFF_SECONDS = [5, 15, 45, 45]

SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent
STATE_FILE = SCRIPT_DIR / ".volunteer.json"
CACHE_DIR = SCRIPT_DIR / ".job_cache"
SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
UPGRADE_ENV_VAR = "_VOLUNTEER_UPGRADE_ATTEMPTS"


def sanitize_name(raw: str) -> str:
    lower = raw.lower()
    if "http" in lower or "www" in lower or "@" in raw:
        return "anonymous"
    cleaned = "".join(ch for ch in raw if ch.isalnum() or ch in " ._-")
    cleaned = " ".join(cleaned.split()).strip()[:30].strip()
    if not cleaned or "http" in cleaned.lower() or "www" in cleaned.lower():
        return "anonymous"
    return cleaned


def load_or_create_state(cli_name: str | None) -> dict:
    state = {"volunteer_id": str(uuid.uuid4()), "name": ""}
    if STATE_FILE.is_file():
        try:
            loaded = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and loaded.get("volunteer_id"):
                state["volunteer_id"] = str(loaded["volunteer_id"])
                state["name"] = str(loaded.get("name", ""))
        except (OSError, json.JSONDecodeError):
            pass

    raw_name = cli_name if cli_name is not None else os.environ.get("VOLUNTEER_NAME")
    if raw_name is not None:
        state["name"] = sanitize_name(raw_name)
    elif state["name"]:
        state["name"] = sanitize_name(state["name"])

    STATE_FILE.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return state


def get_script_hash() -> str:
    return hashlib.sha256(SCRIPT_PATH.read_bytes()).hexdigest()


def ensure_requires(requires: list, installed_cache: set) -> None:
    for pkg in requires:
        if not isinstance(pkg, str) or pkg not in ALLOWED_PACKAGES:
            raise RuntimeError(f"Package {pkg!r} is not in ALLOWED_PACKAGES")
        if pkg in installed_cache:
            continue
        if importlib.util.find_spec(pkg) is None:
            print(f"Installing required package: {pkg}")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", pkg])
        installed_cache.add(pkg)


def load_job_module(raw_base: str, job_type: str, code_ref: str, installed_cache: set):
    if not SAFE_NAME_RE.match(job_type) or not SAFE_NAME_RE.match(code_ref):
        raise ValueError(f"Unsafe job_type={job_type!r} or code_ref={code_ref!r}")

    job_dir = CACHE_DIR / job_type / code_ref
    job_dir.mkdir(parents=True, exist_ok=True)
    compute_path = job_dir / "compute.py"
    job_json_path = job_dir / "job.json"

    base = raw_base.rstrip("/")
    if not job_json_path.is_file():
        resp = requests.get(f"{base}/{code_ref}/jobs/{job_type}/job.json", timeout=30)
        resp.raise_for_status()
        job_json_path.write_bytes(resp.content)

    config = json.loads(job_json_path.read_text(encoding="utf-8"))
    ensure_requires(config.get("requires", []), installed_cache)

    if not compute_path.is_file():
        resp = requests.get(f"{base}/{code_ref}/jobs/{job_type}/compute.py", timeout=30)
        resp.raise_for_status()
        compute_path.write_bytes(resp.content)

    spec = importlib.util.spec_from_file_location(f"compute_{job_type}_{code_ref}", compute_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load {compute_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(job_dir))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.pop(0)
    return mod


def self_upgrade_and_reexec(raw_base: str) -> None:
    attempts = int(os.environ.get(UPGRADE_ENV_VAR, "0")) + 1
    if attempts > MAX_UPGRADE_ATTEMPTS:
        print(
            f"Update failed after {MAX_UPGRADE_ATTEMPTS} consecutive attempts. "
            "Please update worker.py manually and try again.",
            file=sys.stderr,
        )
        sys.exit(1)

    print("Script outdated, updating...")
    updated = False
    try:
        in_git = (
            subprocess.run(
                ["git", "rev-parse", "--is-inside-work-tree"],
                cwd=str(SCRIPT_DIR),
                capture_output=True,
                text=True,
            ).returncode
            == 0
        )
    except FileNotFoundError:
        in_git = False

    if in_git:
        pull = subprocess.run(
            ["git", "pull", "--ff-only"],
            cwd=str(SCRIPT_DIR),
            capture_output=True,
            text=True,
        )
        if pull.returncode == 0:
            updated = True

    if not updated:
        url = f"{raw_base.rstrip('/')}/{DEFAULT_BRANCH}/worker.py"
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        SCRIPT_PATH.write_bytes(resp.content)

    os.environ[UPGRADE_ENV_VAR] = str(attempts)
    argv = [sys.executable, str(SCRIPT_PATH), *sys.argv[1:]]
    if os.name == "nt":
        # On Windows, os.execv spawns a detached child and exits the parent immediately.
        raise SystemExit(subprocess.call(argv))
    os.execv(sys.executable, argv)


def post_with_retries(url: str, payload: dict, raw_base: str) -> requests.Response:
    encoded = json.dumps(payload, allow_nan=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}

    net_failures = 0
    while True:
        try:
            resp = requests.post(url, data=encoded, headers=headers, timeout=30)
        except requests.RequestException as exc:
            net_failures += 1
            if net_failures >= MAX_NETWORK_TRIES:
                raise RuntimeError(f"Network error after {MAX_NETWORK_TRIES} tries: {exc}") from exc
            delay = BACKOFF_SECONDS[min(net_failures - 1, len(BACKOFF_SECONDS) - 1)]
            print(f"Network error ({exc}); retrying in {delay}s...")
            time.sleep(delay)
            continue

        if resp.status_code == 426:
            self_upgrade_and_reexec(raw_base)

        if resp.status_code == 429:
            retry_after = int(resp.headers.get("Retry-After", "300"))
            print(f"Rate limited (429); sleeping {retry_after}s...")
            time.sleep(retry_after)
            continue

        if resp.status_code >= 500:
            net_failures += 1
            if net_failures >= MAX_NETWORK_TRIES:
                raise RuntimeError(f"Server error HTTP {resp.status_code} after {MAX_NETWORK_TRIES} tries")
            delay = BACKOFF_SECONDS[min(net_failures - 1, len(BACKOFF_SECONDS) - 1)]
            print(f"Server error {resp.status_code}; retrying in {delay}s...")
            time.sleep(delay)
            continue

        os.environ[UPGRADE_ENV_VAR] = "0"
        return resp


def main() -> int:
    parser = argparse.ArgumentParser(description="Volunteer compute worker")
    parser.add_argument("--name", default=None, help="Optional display name for contributor credits")
    args = parser.parse_args()

    api_url = os.environ.get("API_URL", API_URL).rstrip("/")
    raw_base = os.environ.get("RAW_BASE_URL", RAW_BASE_URL).rstrip("/")
    state = load_or_create_state(args.name)
    display_name = state["name"] or "anonymous"
    script_hash = get_script_hash()
    installed_cache: set = set()
    completed = 0

    print(f"Volunteer {display_name} ({state['volunteer_id']}) ready.")

    while True:
        claim_resp = post_with_retries(
            f"{api_url}/claim-job",
            {
                "volunteer_id": state["volunteer_id"],
                "name": display_name,
                "script_hash": script_hash,
            },
            raw_base,
        )

        if claim_resp.status_code == 204:
            print("All jobs done or taken, thank you!")
            return 0

        if not claim_resp.ok:
            print(f"Claim failed ({claim_resp.status_code}): {claim_resp.text}", file=sys.stderr)
            return 1

        job = claim_resp.json()
        job_id = job["job_id"]

        t0 = time.monotonic()
        mod = load_job_module(raw_base, job["job_type"], job["code_ref"], installed_cache)
        result = mod.run(job["params"])
        elapsed = time.monotonic() - t0

        submit_resp = post_with_retries(
            f"{api_url}/submit-result",
            {
                "volunteer_id": state["volunteer_id"],
                "job_id": job_id,
                "claim_token": job["claim_token"],
                "script_hash": script_hash,
                "result": result,
            },
            raw_base,
        )

        if not submit_resp.ok:
            print(f"Submit failed for {job_id} ({submit_resp.status_code}): {submit_resp.text}", file=sys.stderr)
            continue

        body = submit_resp.json()
        status = body.get("status", "unknown")
        reason = body.get("reason")
        completed += 1
        detail = f"{status} ({reason})" if reason else status
        print(f"[{completed}] {job_id} finished in {elapsed:.2f}s -> {detail}")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nStopped by user. Goodbye!")
        raise SystemExit(0)
