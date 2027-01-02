# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""Mutation testing of the Python package with mutmut 3, in a scratch copy of tailsvm/python.

Two runs, each with the tests that exercise its modules:

  core         risk.py, rankers.py and conformal.py, against every test except the slow model
               and scikit-learn suites;
  certificate  cvar_svm.py (the CVaR-SVM, its float diagnostics and the exact certificate),
               against tests/test_certificate.py and tests/test_cvar_svm.py.

ordinal.py and datasets.py are not mutated: their tests refit cross-fitted SVMs, which makes a
run take hours. Usage: python scripts/mutation.py core|certificate [--jobs 4]. Needs mutmut 3.
The counts are printed at the end and written, with the status of every mutant, to
mutation/python-<run>.json (or the path given with --json); `mutmut show <name>` in the scratch
directory, which is printed too, shows each surviving mutant. With --only conformal.py, only that
module is mutated, and its results replace those of the module in the file, whose other modules
keep the results and the commit of their own run.
"""

import argparse
import importlib.metadata
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "python"
ALL = ["ordinal.py", "cvar_svm.py", "datasets.py", "__init__.py", "risk.py", "rankers.py",
       "conformal.py"]  # fmt: skip
RUNS = {
    "core": (
        ["risk.py", "rankers.py", "conformal.py"],
        [
            "--ignore=tests/" + t
            for t in (
                "test_sklearn_api.py",
                "test_cvar_svm.py",
                "test_certificate.py",
                "test_certificate_exact.py",
                "test_adversarial.py",
                "test_ordinal.py",
                "test_lifecycle.py",
                "test_performance.py",
                "test_datasets.py",
                "test_readme.py",  # fits a model, and reads the README, which is not copied
            )
        ],
    ),  # fmt: skip
    "certificate": (
        ["cvar_svm.py"],
        [
            "tests/test_certificate.py",
            "tests/test_certificate_exact.py",
            "tests/test_cvar_svm.py",
            "tests/test_regressions.py",
            "tests/test_adversarial.py",
        ],
    ),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", choices=RUNS)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--only", nargs="+", default=None, metavar="MODULE")
    a = ap.parse_args()
    mutate, tests = RUNS[a.run]
    every = mutate
    if a.only:
        if not set(a.only) <= set(mutate):
            ap.error(f"--only takes modules of the run: {', '.join(mutate)}")
        mutate = a.only
    work = Path(tempfile.mkdtemp(prefix=f"tailsvm-mutation-{a.run}-"))
    shutil.copytree(HERE / "src", work / "src")
    shutil.copytree(HERE / "tests", work / "tests", ignore=shutil.ignore_patterns("__pycache__"))
    skip = [f"src/tailsvm/{f}" for f in ALL if f not in mutate]
    (work / "pyproject.toml").write_text(
        "[tool.mutmut]\n"
        'source_paths = ["src/tailsvm"]\n'
        f"do_not_mutate = {skip!r}\n"
        f"pytest_add_cli_args = {['-x', '-q', '-p', 'no:cacheprovider', *tests]!r}\n\n"
        "[tool.pytest.ini_options]\n"
        'pythonpath = ["src", "tests"]\n'
        'testpaths = ["tests"]\n'
    )
    subprocess.run([sys.executable, "-m", "mutmut", "run", "--max-children", str(a.jobs)],
                   cwd=work, check=False)  # fmt: skip
    out = subprocess.run([sys.executable, "-m", "mutmut", "results", "--all", "true"], cwd=work,
                         capture_output=True, text=True).stdout  # fmt: skip
    counts: dict[str, int] = {}
    mutants: dict[str, str] = {}
    for line in out.splitlines():
        if ": " in line:
            name, status = (x.strip() for x in line.rsplit(": ", 1))
            mutants[name] = status
            counts[status] = counts.get(status, 0) + 1
    print(f"scratch directory: {work}")
    print(counts)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True,
                            text=True).stdout.strip()  # fmt: skip
    path = a.json or HERE.parent / "mutation" / f"python-{a.run}.json"
    path.parent.mkdir(exist_ok=True)
    commits = dict.fromkeys(mutate, commit)
    undetected = {}
    if a.only:  # keep the other modules' results
        old = json.loads(path.read_text())
        again = tuple(f"tailsvm.{m.removesuffix('.py')}." for m in mutate)
        kept = {k: v for k, v in old["mutants"].items() if not k.startswith(again)}
        undetected = {k: v for k, v in old["undetected"].items() if not k.startswith(again)}
        mutants = kept | mutants
        counts = {}
        for status in mutants.values():
            counts[status] = counts.get(status, 0) + 1
        previous = old.get("commits") or dict.fromkeys(old["mutated"], old["commit"])
        commits = {m: commits.get(m, previous.get(m)) for m in every}
    record = {"tool": "mutmut", "version": importlib.metadata.version("mutmut"), "run": a.run,
              "commit": commit, "commits": commits, "mutated": every, "tests": tests,
              "counts": counts, "mutants": dict(sorted(mutants.items())),
              "undetected": undetected}  # fmt: skip
    path.write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
