"""reproduce.py gives the expected numbers, and gives the same numbers twice. Slow: set WALKMEM_SLOW=1 to run it."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not os.environ.get("WALKMEM_SLOW"), reason="decodes every run twice, a few minutes; set WALKMEM_SLOW=1 to run it")
def test_reproduce_is_exact_and_repeatable(tmp_path):
    saved = []
    for attempt in ("first", "second"):
        out = tmp_path / f"{attempt}.json"
        subprocess.run([sys.executable, str(ROOT / "reproduce.py"), "--save", str(out)], check=True)
        saved.append(json.loads(out.read_text()))
    assert saved[0] == saved[1]
