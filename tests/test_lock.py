"""The lock files agree with requirements.txt (decision 0005): exact pins and ranges are satisfied, PyPI entries carry hashes,
the Hyperfuel client is locked to a commit. CPU only, stdlib."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # TEST-01

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def _parse_lock(name):
    pins, hashes, cur = {}, {}, None
    for line in (ROOT / name).read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s\\]+)", line)
        if m:
            cur = _norm(m.group(1))
            pins[cur] = m.group(2)
            hashes[cur] = 0
        elif line.lstrip().startswith("--hash=") and cur:
            hashes[cur] += 1
    return pins, hashes


def _vt(version):
    return tuple(int(p) for p in re.findall(r"\d+", version.split("+")[0]))


class LockTests(unittest.TestCase):
    def test_requirements_are_satisfied_by_the_lock(self):
        pins, _ = _parse_lock("requirements.lock")
        checked = 0
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
            m = re.match(r"^([A-Za-z0-9_.\-]+)\s*((?:[<>=!]=?[^,\s]+,?)+)$", line.strip())
            if not m:
                continue
            locked = pins.get(_norm(m.group(1)))
            self.assertIsNotNone(locked, m.group(1))
            for op, ver in re.findall(r"([<>=!]=?)([^,\s]+)", m.group(2)):
                a, b = _vt(locked), _vt(ver)
                ok = {"==": a == b, ">=": a >= b, "<": a < b, "<=": a <= b, ">": a > b, "!=": a != b}[op]
                self.assertTrue(ok, f"{m.group(1)} {op}{ver} vs lock {locked}")
            checked += 1
        self.assertGreater(checked, 15)

    def test_every_pypi_entry_has_hashes_and_the_client_is_locked_to_a_commit(self):
        for name in ("requirements.lock", "requirements-gui.lock", "requirements-4dgs.lock"):
            pins, hashes = _parse_lock(name)
            self.assertGreater(len(pins), 50, name)
            for pkg, n in hashes.items():
                self.assertGreater(n, 0, f"{name}: {pkg} has no hash")
            text = (ROOT / name).read_text(encoding="utf-8")
            self.assertRegex(text, r"(?m)^hyperfuel-orchestrator-py @ git\+https://github\.com/samwyzz/hyperfuel\.git@[0-9a-f]{40}#subdirectory=")


if __name__ == "__main__":
    unittest.main()
