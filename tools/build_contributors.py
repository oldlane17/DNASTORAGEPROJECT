#!/usr/bin/env python3
"""Read results/**/*.json and generate CONTRIBUTORS.md sorted by accepted job count."""

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build CONTRIBUTORS.md from accepted result JSON files.")
    parser.add_argument("--results-dir", default="results", help="Path to results directory (default: results)")
    parser.add_argument("--out", default="CONTRIBUTORS.md", help="Output markdown file (default: CONTRIBUTORS.md)")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    counts: Counter[str] = Counter()

    if results_dir.is_dir():
        for path in sorted(results_dir.rglob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            for name in data.get("contributors", []):
                if isinstance(name, str) and name and name != "anonymous":
                    counts[name] += 1

    sorted_rows = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0].lower(), kv[0]))

    lines = [
        "# Contributors",
        "",
        "Thank you to everyone who donated compute time!",
        "",
        "| Name | Accepted jobs |",
        "|---|---|",
    ]
    for name, count in sorted_rows:
        safe_name = name.replace("|", "\\|")
        lines.append(f"| {safe_name} | {count} |")

    if not sorted_rows:
        lines.append("| *(none yet)* | 0 |")

    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({len(sorted_rows)} named contributors)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
