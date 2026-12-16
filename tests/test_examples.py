"""Every script in examples/ runs and reports a solved task."""

import os
import subprocess
import sys

import pytest

from conftest import REPO

EXAMPLES = sorted(p.name for p in (REPO / "examples").glob("[0-9]*.py"))
SLOW = {"04_reuse_learning.py"}
# Text each example prints only when it worked as intended.
EXPECT = {
    "01_quickstart.py": "(optimal)",
    "02_python_simulator.py": "(optimal)",
    "03_external_program.py": "(optimal)",
    "04_reuse_learning.py": "planned in the sound model",
    "05_custom_heuristic.py": "(optimal)",
}


def test_every_example_is_checked():
    assert set(EXAMPLES) == set(EXPECT)


@pytest.mark.parametrize("name", [
    pytest.param(n, marks=pytest.mark.slow) if n in SLOW else n for n in EXAMPLES])
def test_example_runs(name, tmp_path):
    env = dict(os.environ, PYTHONHASHSEED="0",
               PYTHONPATH=os.pathsep.join([str(REPO / "src"), os.environ.get("PYTHONPATH", "")]))
    p = subprocess.run([sys.executable, str(REPO / "examples" / name)], cwd=tmp_path, env=env,
                       capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stderr[-3000:]
    assert EXPECT[name] in p.stdout and "not solved" not in p.stdout, p.stdout
