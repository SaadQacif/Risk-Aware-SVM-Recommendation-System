# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""Attach the diff and a kind to every mutant that a mutation run did not detect.

Usage: python classify_mutants.py <scratch directory> <results json>, after scripts/mutation.py.
The kinds that can be told from the diff alone are assigned here; each is equivalent for a
stated reason, or changes only an error message:

  message      the text of an error message, a warning or a message string changes
  dtype        the dtype argument of a conversion whose input is already of that type or
               converts exactly, so the values are the same
  zip-strict   strict=True dropped from a zip over sequences whose lengths are equal by
               construction or were checked before
  sum-start    the start value Fraction(0) of a sum of rationals replaced by the integer 0

Every other survivor gets the kind "reviewed" and the reason from mutation/reviewed.json,
where a person who read it wrote why it is equivalent or why it survives. An entry there names
the function and the exact lines before and after the change, not the mutant's number, so a
reason stays attached to the same change when an edit renumbers the mutants, and is dropped
when the code it was written for changes. A survivor with no matching entry gets
"unreviewed". Timeouts count as detected.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

STRING = re.compile(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'')
MESSAGE = re.compile(r"raise |Error\(|warn\(|message|_float_array\(|_real_scalar\(")
DTYPE = re.compile(r"asarray|validate_data|np\.(empty|ones|zeros|full)\(|dtype")


def diff(work: Path, name: str) -> tuple[str, str]:
    out = subprocess.run([sys.executable, "-m", "mutmut", "show", name], cwd=work,
                         capture_output=True, text=True).stdout  # fmt: skip
    minus = " ".join(x[1:].strip() for x in out.splitlines() if x.startswith("-") and
                     not x.startswith("---"))  # fmt: skip
    plus = " ".join(x[1:].strip() for x in out.splitlines() if x.startswith("+") and
                    not x.startswith("+++"))  # fmt: skip
    return minus, plus


def kind(minus: str, plus: str) -> str | None:
    if STRING.sub('""', minus) == STRING.sub('""', plus) and MESSAGE.search(minus):
        return "message"
    if MESSAGE.search(minus) and re.search(r"(Error|warn)\(None\)", plus):
        return "message"
    if MESSAGE.search(minus) and any(minus[:m.start()] + "None" + minus[m.end():] == plus
                                     for m in STRING.finditer(minus)):  # fmt: skip
        return "message"
    if any(minus[:m.start()] + "None" + minus[m.end():] == plus
           for m in re.finditer(r"\bmessage\b(?!\s*=)", minus)):  # fmt: skip
        return "message"
    if "zip(" in minus and "strict" in minus and STRING.sub("", minus).replace(
            "strict=True", "") == STRING.sub("", plus).replace("strict=None", "").replace(
            "strict=False", "").replace(", )", ")").replace(",)", ")"):  # fmt: skip
        return "zip-strict"
    if "zip(" in minus and re.sub(r",?\s*strict=\w+", "", minus).replace(" ", "") == re.sub(
            r",?\s*strict=\w+", "", plus).replace(" ", "").replace(",)", ")"):  # fmt: skip
        return "zip-strict"
    if DTYPE.search(minus) and re.sub(r"\bfloat\b|np\.int64|dtype=[\w.]+|None", "", minus).replace(
            " ", "").replace(",)", ")").replace(",,", ",") == re.sub(
            r"\bfloat\b|np\.int64|dtype=[\w.]+|None", "", plus).replace(" ", "").replace(
            ",)", ")").replace(",,", ","):  # fmt: skip
        return "dtype"
    if "Fraction(0)" in minus and minus.replace(", Fraction(0)", "").replace(" ", "") == \
            plus.replace(", )", ")").replace(" ", ""):  # fmt: skip
        return "sum-start"
    return None


def main() -> None:
    work, path = Path(sys.argv[1]), Path(sys.argv[2])
    record = json.loads(path.read_text())
    reviewed_path = path.parent / "reviewed.json"
    entries = json.loads(reviewed_path.read_text()) if reviewed_path.exists() else []
    reviewed = {(e["function"], e["before"], e["after"]): e["reason"] for e in entries
                if e["tool"] == "mutmut"}  # fmt: skip
    details = {}
    earlier = record.get("undetected", {})  # modules that a run with --only left as they were
    for name, status in record["mutants"].items():
        if status == "killed" or status == "timeout":
            continue
        if name in earlier:
            details[name] = earlier[name]
            continue
        minus, plus = diff(work, name)
        k = kind(minus, plus)
        entry = {"status": status, "before": minus, "after": plus}
        if k:
            entry["kind"] = k
        elif (name.rsplit("__mutmut_", 1)[0], minus, plus) in reviewed:
            entry["kind"] = "reviewed"
            entry["reason"] = reviewed[(name.rsplit("__mutmut_", 1)[0], minus, plus)]
        else:
            entry["kind"] = "unreviewed"
        details[name] = entry
    record["undetected"] = details
    kinds: dict[str, int] = {}
    for e in details.values():
        kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
    record["undetected_kinds"] = kinds
    path.write_text(json.dumps(record, indent=1) + "\n")
    print(kinds)


if __name__ == "__main__":
    main()
