"""
Regression: Memory kept a relative db_path, so changing the working directory
after startup made every query fail with "unable to open database file".
"""
import os
import shutil
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from backend.memory import Memory  # noqa: E402


class TestMemoryPath:
    def test_survives_working_directory_change(self):
        original = os.getcwd()
        start, other = tempfile.mkdtemp(), tempfile.mkdtemp()
        try:
            os.chdir(start)
            mem = Memory(db_path="./db")
            os.chdir(other)
            assert mem.count() == 0
            mem.save("a distinctive task", "print(1)")
            assert mem.count() == 1
        finally:
            os.chdir(original)
            shutil.rmtree(start, ignore_errors=True)
            shutil.rmtree(other, ignore_errors=True)
