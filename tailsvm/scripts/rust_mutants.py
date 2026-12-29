# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""Write the results of a cargo-mutants run as mutation/rust.json, with the status of every
mutant and, for each one that no test detects, its source line and the reason recorded in
mutation/reviewed.json for the same file, function, source line, column and replacement, so
that a reason follows its change when lines move and is dropped when the line changes.

Usage: python rust_mutants.py <cargo-mutants output directory>, after running, from
tailsvm/rust, cargo mutants --all-features -f src/risk.rs -f src/rankers.rs -f src/conformal.rs
"""

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
STATUS = {"CaughtMutant": "caught", "MissedMutant": "missed", "Timeout": "timeout",
          "Unviable": "unviable"}  # fmt: skip


def main() -> None:
    out = Path(sys.argv[1]) / "mutants.out" / "outcomes.json"
    outcomes = json.loads(out.read_text())["outcomes"]
    entries = json.loads((HERE / "mutation" / "reviewed.json").read_text())
    reviewed = {(e["file"], e["function"], e["line"], e["column"], e["replacement"]): e["reason"]
                for e in entries if e["tool"] == "cargo-mutants"}  # fmt: skip
    mutants, counts, kinds = {}, {}, {}
    for o in outcomes:
        m = o["scenario"].get("Mutant") if isinstance(o["scenario"], dict) else None
        if not m:
            continue
        line, col = m["span"]["start"]["line"], m["span"]["start"]["column"]
        key = f"{m['file']}:{line}:{col} {m['replacement']}"
        status = STATUS.get(o["summary"], o["summary"])
        counts[status] = counts.get(status, 0) + 1
        entry = {"status": status, "function": (m.get("function") or {}).get("function_name")}
        if status == "missed":
            source = (HERE / "rust" / m["file"]).read_text().splitlines()[line - 1].strip()
            entry["line"] = source
            entry["reason"] = reviewed.get(
                (m["file"], entry["function"], source, col, m["replacement"]), "unreviewed"
            )
            kind = "reviewed" if entry["reason"] != "unreviewed" else "unreviewed"
            kinds[kind] = kinds.get(kind, 0) + 1
        mutants[key] = entry
    version = subprocess.run(["cargo", "mutants", "--version"], capture_output=True,
                             text=True).stdout.strip()  # fmt: skip
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True,
                            text=True).stdout.strip()  # fmt: skip
    record = {"tool": version, "commit": commit, "files": ["src/risk.rs", "src/rankers.rs",
              "src/conformal.rs"], "counts": counts, "missed_kinds": kinds,
              "mutants": dict(sorted(mutants.items()))}  # fmt: skip
    (HERE / "mutation" / "rust.json").write_text(json.dumps(record, indent=1) + "\n")
    print(counts, kinds)


if __name__ == "__main__":
    main()
