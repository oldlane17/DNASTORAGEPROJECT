#!/usr/bin/env python3
"""Validate a job type in jobs/<type>/ by checking job.json, schema, invariants, and determinism."""

import argparse
import csv
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

SUPPORTED_INVARIANTS = {"sum_equals", "length_equals_param", "monotonic_non_decreasing"}
MAX_ALLOWED_BYTES = 256 * 1024


def _is_number(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _is_integer(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def check_no_nan_inf(obj: object, path: str = "result") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"{path} contains non-finite float: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            check_no_nan_inf(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            check_no_nan_inf(item, f"{path}[{idx}]")


def check_scalar(val: object, spec_type: str, field_name: str, minimum=None, maximum=None) -> None:
    if spec_type == "number":
        if not _is_number(val):
            raise ValueError(f"Field '{field_name}' expected number, got {type(val).__name__}")
    elif spec_type == "integer":
        if not _is_integer(val):
            raise ValueError(f"Field '{field_name}' expected integer, got {type(val).__name__}")
    elif spec_type == "boolean":
        if not isinstance(val, bool):
            raise ValueError(f"Field '{field_name}' expected boolean, got {type(val).__name__}")
    elif spec_type == "string":
        if not isinstance(val, str):
            raise ValueError(f"Field '{field_name}' expected string, got {type(val).__name__}")
    else:
        raise ValueError(f"Unsupported schema type '{spec_type}' for '{field_name}'")

    if spec_type in ("number", "integer"):
        if minimum is not None and val < minimum:
            raise ValueError(f"Field '{field_name}' = {val} < min {minimum}")
        if maximum is not None and val > maximum:
            raise ValueError(f"Field '{field_name}' = {val} > max {maximum}")


def validate_output(result: object, params: dict, config: dict) -> None:
    if not isinstance(result, dict):
        raise ValueError("compute.run() must return a dict")

    check_no_nan_inf(result)

    max_bytes = config.get("max_result_bytes", MAX_ALLOWED_BYTES)
    encoded = json.dumps(result, allow_nan=False).encode("utf-8")
    if len(encoded) > max_bytes:
        raise ValueError(f"Serialized result is {len(encoded)} bytes, exceeds max_result_bytes={max_bytes}")

    schema = config.get("output_schema", {})
    for field, rule in schema.items():
        if field not in result:
            raise ValueError(f"Missing required output field '{field}'")
        val = result[field]
        rtype = rule["type"]
        if rtype == "array":
            if not isinstance(val, list):
                raise ValueError(f"Field '{field}' expected array, got {type(val).__name__}")
            max_len = rule.get("max_length")
            if max_len is not None and len(val) > max_len:
                raise ValueError(f"Field '{field}' length {len(val)} > max_length {max_len}")
            item_type = rule.get("items", "number")
            for idx, item in enumerate(val):
                check_scalar(item, item_type, f"{field}[{idx}]", rule.get("min"), rule.get("max"))
        else:
            check_scalar(val, rtype, field, rule.get("min"), rule.get("max"))

    for inv in config.get("invariants", []):
        kind = inv.get("kind")
        if kind == "sum_equals":
            fields = inv["fields"]
            target = float(inv["value"])
            tol = float(inv.get("tolerance", config.get("tolerance", 1e-6)))
            total = 0.0
            for f in fields:
                v = result.get(f)
                if not _is_number(v):
                    raise ValueError(f"Invariant sum_equals: field '{f}' is not numeric")
                total += float(v)
            if abs(total - target) > tol:
                raise ValueError(f"Invariant sum_equals failed: sum({fields})={total} != {target} (tol={tol})")
        elif kind == "length_equals_param":
            field = inv["field"]
            param = inv["param"]
            arr = result.get(field)
            if not isinstance(arr, list):
                raise ValueError(f"Invariant length_equals_param: '{field}' is not an array")
            expected_len = int(params[param])
            if len(arr) != expected_len:
                raise ValueError(
                    f"Invariant length_equals_param failed: len({field})={len(arr)} != {param}={expected_len}"
                )
        elif kind == "monotonic_non_decreasing":
            field = inv["field"]
            arr = result.get(field)
            if not isinstance(arr, list):
                raise ValueError(f"Invariant monotonic_non_decreasing: '{field}' is not an array")
            for i in range(1, len(arr)):
                if not _is_number(arr[i - 1]) or not _is_number(arr[i]):
                    raise ValueError(f"Invariant monotonic_non_decreasing: non-numeric entry in '{field}'")
                if arr[i] < arr[i - 1]:
                    raise ValueError(
                        f"Invariant monotonic_non_decreasing failed at {field}[{i}]: {arr[i]} < {arr[i - 1]}"
                    )
        else:
            raise ValueError(f"Unsupported invariant kind '{kind}'")


def validate_config(config: dict, expected_type: str) -> None:
    if config.get("job_type") != expected_type:
        raise ValueError(f"job.json job_type='{config.get('job_type')}' does not match '{expected_type}'")
    quorum = config.get("quorum")
    if quorum not in (1, 2):
        raise ValueError(f"quorum must be 1 or 2, got {quorum!r}")
    if quorum == 2 and not config.get("deterministic", False):
        raise ValueError("quorum=2 requires deterministic=true")
    for inv in config.get("invariants", []):
        if inv.get("kind") not in SUPPORTED_INVARIANTS:
            raise ValueError(f"Unsupported invariant kind: {inv.get('kind')!r}")
    max_bytes = config.get("max_result_bytes", MAX_ALLOWED_BYTES)
    if not isinstance(max_bytes, int) or max_bytes <= 0 or max_bytes > MAX_ALLOWED_BYTES:
        raise ValueError(f"max_result_bytes must be between 1 and {MAX_ALLOWED_BYTES}")


def compare_outputs(r1: dict, r2: dict, fields: list, tolerance: float) -> None:
    keys = fields if fields else sorted(set(r1.keys()) | set(r2.keys()))
    for k in keys:
        if k not in r1 or k not in r2:
            raise ValueError(f"Determinism check: key '{k}' missing in one run")
        v1, v2 = r1[k], r2[k]
        if _is_number(v1) and _is_number(v2):
            if abs(float(v1) - float(v2)) > tolerance:
                raise ValueError(f"Determinism check failed for '{k}': {v1} vs {v2} (tol={tolerance})")
        elif v1 != v2:
            raise ValueError(f"Determinism check failed for '{k}': {v1!r} != {v2!r}")


def load_compute(compute_path: Path):
    spec = importlib.util.spec_from_file_location("job_compute", compute_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {compute_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(compute_path.parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.pop(0)
    if not callable(getattr(mod, "run", None)):
        raise ValueError(f"{compute_path} must define run(params: dict) -> dict")
    return mod


def main() -> int:
    parser = argparse.ArgumentParser(description="Check a job type definition, schema, invariants, and determinism.")
    parser.add_argument("job_type", help="Job type folder name under jobs/ (e.g. example_sweep)")
    parser.add_argument("--row", type=int, default=1, help="1-based data row in params.csv to test (default: 1)")
    args = parser.parse_args()

    job_type = Path(args.job_type).name
    job_dir = Path("jobs") / job_type
    job_json_path = job_dir / "job.json"
    compute_path = job_dir / "compute.py"
    params_path = job_dir / "params.csv"

    for p in (job_json_path, compute_path, params_path):
        if not p.is_file():
            print(f"ERROR: missing required file {p}", file=sys.stderr)
            return 1

    config = json.loads(job_json_path.read_text(encoding="utf-8"))
    validate_config(config, job_type)

    with params_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("ERROR: params.csv has no data rows", file=sys.stderr)
        return 1
    if args.row < 1 or args.row > len(rows):
        print(f"ERROR: --row {args.row} out of range (1..{len(rows)})", file=sys.stderr)
        return 1

    sample_params = dict(rows[args.row - 1])
    mod = load_compute(compute_path)

    print(f"Checking job_type={job_type} on row {args.row}/{len(rows)}: {sample_params}")

    t0 = time.monotonic()
    res1 = mod.run(dict(sample_params))
    dt1 = time.monotonic() - t0
    validate_output(res1, sample_params, config)
    print(f"  Run 1: OK ({dt1:.3f}s)")

    t1 = time.monotonic()
    res2 = mod.run(dict(sample_params))
    dt2 = time.monotonic() - t1
    validate_output(res2, sample_params, config)
    print(f"  Run 2: OK ({dt2:.3f}s)")

    if config.get("deterministic", False):
        tol = float(config.get("tolerance", 1e-6))
        compare_outputs(res1, res2, config.get("compare_fields", []), tol)
        print(f"  Determinism check: OK (tolerance={tol})")

    min_s = config.get("min_seconds", 0)
    if dt1 < min_s or dt2 < min_s:
        print(
            f"  WARNING: run took {min(dt1, dt2):.3f}s < min_seconds={min_s}s; honest volunteers may be rejected!",
            file=sys.stderr,
        )

    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
