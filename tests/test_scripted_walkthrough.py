"""Exercise the real CLI and its independently verified fixture."""
from pathlib import Path
import subprocess
import sys


def test_scripted_walkthrough():
    root = Path(__file__).resolve().parents[1]
    original = root / "examples/bugfix-project/src/calc.py"
    before = original.read_bytes()
    demo = subprocess.run(
        [sys.executable, "examples/scripted_demo.py"], cwd=root,
        text=True, capture_output=True, timeout=45, check=False,
    )
    assert original.read_bytes() == before
    assert demo.returncode == 0, demo.stderr + demo.stdout
    assert "tools: read_file -> edit_file -> bash" in demo.stdout
    assert "3 passed" in demo.stdout
    assert demo.stdout.rstrip().endswith("RESULT: PASS")
