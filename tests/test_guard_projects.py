"""The guard on whole repositories; see `eval.guard_projects_eval`."""
from __future__ import annotations

import json
import os
import shutil

import pytest

from eval.guard_projects_eval import CASES, run


@pytest.mark.skipif(os.name == "nt" or not shutil.which("bash") or not shutil.which("git"), reason="the cases are set up with bash")
def test_known_projects_stay_right():
    result = run(json.loads(CASES.read_text(encoding="utf-8")))
    assert result["exact"] >= 0.97 and result["missed"] <= 0.02 and result["false_alarms"] <= 0.02, result["failures"]
