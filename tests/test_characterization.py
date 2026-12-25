"""Characterization tests: what the code does today, CPU only (no model, no GPU, no downloads).

Run: python -m unittest discover -s tests -v   (use the project's .venv python)
"""

from __future__ import annotations

import os

# Never touch a GPU from tests: hide every device before torch is imported anywhere.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import hashlib
import importlib
import json
import subprocess
import sys
import tempfile
import unittest
from functools import partial
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))

from fdanyone import config  # noqa: E402
from fdanyone.cli import check_arguments  # noqa: E402
from fdanyone.errors import FourDAnyoneError  # noqa: E402
from hyperfuel_media import files  # noqa: E402
from hyperfuel_media.files import remove_tree, resolve_output_path, sha256_file, write_json  # noqa: E402

AtomicResultDirectory = partial(files.AtomicDirectory, error=FourDAnyoneError)  # as the exporter uses it
lock_output = partial(files.lock_output, error=FourDAnyoneError)  # as the pipelines use it

SCRATCH = REPOSITORY / ".test-tmp"


def scratch_dir() -> Path:
    SCRATCH.mkdir(exist_ok=True)
    return Path(tempfile.mkdtemp(dir=SCRATCH))


def tearDownModule():
    import shutil

    shutil.rmtree(SCRATCH, ignore_errors=True)


class ImportTests(unittest.TestCase):
    def test_core_modules_import_without_cuda(self):
        for name in ("fdanyone.config", "fdanyone.errors", "fdanyone.video", "fdanyone.cli", "fdanyone.output_directory",
                     "fdanyone.run_request", "fdanyone.orchestrator", "fdanyone.attention"):
            with self.subTest(module=name):
                importlib.import_module(name)

    def test_expected_errors_share_one_base(self):
        from fdanyone import errors

        for name in ("ConfigurationError", "AssetError", "VideoContractError"):
            self.assertTrue(issubclass(getattr(errors, name), FourDAnyoneError))


class ConfigTests(unittest.TestCase):
    def test_inference_contract_is_frozen(self):
        cfg = config.InferenceConfig()
        self.assertEqual((cfg.num_frames, cfg.height, cfg.width), (121, 1280, 704))
        with self.assertRaises(Exception):  # frozen dataclass
            cfg.num_frames = 5  # type: ignore[misc]

    def test_denoising_profile_validates(self):
        ok = config.DenoisingProfile("t", 4, 1.0, 5.0, 2, False)
        self.assertEqual(ok.to_dict()["num_inference_steps"], 4)
        for bad in ((0, 1.0, 5.0, 2), (4, 0.0, 5.0, 2), (4, 1.5, 5.0, 2), (4, 1.0, 0.0, 2), (4, 1.0, 5.0, 0)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                config.DenoisingProfile("t", bad[0], bad[1], bad[2], bad[3], False)


class CliArgumentTests(unittest.TestCase):
    @staticmethod
    def target(video_path, output_dir=None, seed=1):
        return None

    def test_valid_arguments_pass(self):
        check_arguments(self.target, ["clip.mp4", "--seed", "3"])
        check_arguments(self.target, ["--video_path=clip.mp4"])

    def test_unknown_option_and_missing_value_and_extra_positional_exit(self):
        for args, text in ((["--nope", "1"], "Unknown or ambiguous"), (["--seed"], "needs a value"),
                           (["a.mp4", "b", "3", "d"], "Unexpected positional")):
            with self.subTest(args=args), self.assertRaises(SystemExit) as ctx:
                check_arguments(self.target, args)
            self.assertIn(text, str(ctx.exception))


class CommandLineTests(unittest.TestCase):
    def run_help(self, script):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONUTF8": "1"}
        return subprocess.run([sys.executable, str(REPOSITORY / script), "--help"], capture_output=True, text=True,
                              env=env, cwd=REPOSITORY, timeout=180, encoding="utf-8")

    def test_inference_help(self):
        r = self.run_help("inference.py")
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        self.assertIn("video_path", r.stdout + r.stderr)

    def test_reconstruct_help(self):
        r = self.run_help("reconstruct.py")
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        self.assertIn("DATA_DIR", r.stdout + r.stderr)


class OutputLockTests(unittest.TestCase):
    def test_second_holder_is_refused_and_lock_is_reusable_after_release(self):
        out = scratch_dir() / "run"
        with lock_output(out):
            with self.assertRaises(FourDAnyoneError) as ctx:
                with lock_output(out):
                    pass
            self.assertIn("Another inference run", str(ctx.exception))
        with lock_output(out):  # released on exit, the sidecar stays
            pass
        self.assertTrue((out.parent / f".{out.name}.lock").exists())


class AtomicDirectoryTests(unittest.TestCase):
    def test_commit_publishes_only_after_success(self):
        dest = scratch_dir() / "result"
        with AtomicResultDirectory(dest) as work:
            (work / "a.txt").write_text("x")
            self.assertFalse(dest.exists())
            self.assertTrue(work.name.startswith(".result.work-"))
        self.assertEqual((dest / "a.txt").read_text(), "x")
        self.assertEqual([p.name for p in dest.parent.iterdir()], ["result"])

    def test_failure_leaves_no_destination_and_no_work_dir(self):
        dest = scratch_dir() / "result"
        with self.assertRaises(RuntimeError):
            with AtomicResultDirectory(dest) as work:
                (work / "a.txt").write_text("x")
                raise RuntimeError("boom")
        self.assertEqual(list(dest.parent.iterdir()), [])

    def test_existing_destination_is_refused(self):
        dest = scratch_dir() / "result"
        dest.mkdir()
        with self.assertRaises(FourDAnyoneError):
            with AtomicResultDirectory(dest):
                pass


class FileHelperTests(unittest.TestCase):
    def test_write_json_sha_and_remove_tree(self):
        d = scratch_dir()
        write_json(d / "sub" / "a.json", {"b": 1, "a": 2})
        text = (d / "sub" / "a.json").read_text()
        self.assertEqual(json.loads(text), {"a": 2, "b": 1})
        self.assertLess(text.index('"a"'), text.index('"b"'))  # sorted keys
        self.assertEqual(sha256_file(d / "sub" / "a.json"), hashlib.sha256((d / "sub" / "a.json").read_bytes()).hexdigest())
        self.assertEqual([p.name for p in (d / "sub").iterdir()], ["a.json"])  # no temp file left
        remove_tree(d / "sub")
        self.assertFalse((d / "sub").exists())
        remove_tree(d / "sub")  # absent is fine
        with self.assertRaises(ValueError):
            remove_tree(d, attempts=0)

    def test_resolve_output_path_keeps_a_dangling_leaf(self):
        d = scratch_dir()
        self.assertEqual(resolve_output_path(d / "x" / ".." / "leaf").name, "leaf")


if __name__ == "__main__":
    unittest.main()
