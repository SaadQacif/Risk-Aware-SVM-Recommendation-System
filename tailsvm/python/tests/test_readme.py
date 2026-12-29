# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""The example in the package README runs and prints what it says."""

import contextlib
import io
import re
from pathlib import Path


def test_the_readme_example_runs():
    text = (Path(__file__).parents[1] / "README.md").read_text()
    code = re.search(r"```python\n(.*?)```", text, flags=re.DOTALL).group(1)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, "README.md", "exec"), {})
    assert out.getvalue() == "[1.5]\n"
