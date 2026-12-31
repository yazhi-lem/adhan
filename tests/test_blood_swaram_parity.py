"""Parity of the Blood lab port (``lang/blood/swaram``) with the Python tokenizer.

Skipped where the Blood toolchain or Clang is absent, which includes CI.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BLOOD = Path(os.environ.get("BLOOD", Path.home() / ".blood/bin/blood"))
CLANG = os.environ.get("BLOOD_CC") or shutil.which("clang")


@pytest.mark.skipif(not (BLOOD.exists() and CLANG), reason="Blood toolchain or Clang not found")
def test_blood_port_matches_python():
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    script = ROOT / "lang/blood/swaram/parity.py"
    run = subprocess.run(
        [sys.executable, script, "--no-sweep"], env=env, capture_output=True, text=True
    )
    assert run.returncode == 0, run.stdout + run.stderr
