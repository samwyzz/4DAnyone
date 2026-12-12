"""Characterization of the Space's job runner (fdanyone/space/jobs.py): what a run does with its worker process. CPU only: the
worker is a tiny stand-in script (no model, no GPU, no download); `read_result` is replaced where a result would be read.

The stand-in worker speaks what both generations of the runner understand: it reads the job file given as argv[1], writes
`status.json` beside it like the real worker, prints log lines, and prints the media layer's `result` line when it succeeds.
`use_worker` is the only place that knows how the runner is told which worker to start; the assertions do not.

Run: python -m unittest discover -s tests -v   (use the project's .venv python)
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))

from fdanyone.space import jobs  # noqa: E402
from fdanyone.space.task import SpaceConfig  # noqa: E402

SUCCESS = """
    import json, sys, time
    from pathlib import Path
    status = Path(sys.argv[1]).with_name("status.json")
    print("loading models", flush=True)
    status.write_text(json.dumps({"message": "Recovering motion", "fraction": 0.2}))
    time.sleep(0.8)
    print("done", flush=True)
    print(json.dumps({"type": "result", "ok": True, "data": {}}), flush=True)
"""
FAIL_WITH_STATUS = """
    import json, sys
    from pathlib import Path
    Path(sys.argv[1]).with_name("status.json").write_text(json.dumps({"message": "No person found", "fraction": 0.0, "error": True}))
    print("Traceback (most recent call last): boom", flush=True)
    sys.exit(1)
"""
FAIL_PLAIN = """
    import sys
    print("native crash", flush=True)
    sys.exit(3)
"""
FAIL_AFTER_STAGE = """
    import json, sys
    from pathlib import Path
    Path(sys.argv[1]).with_name("status.json").write_text(json.dumps({"message": "Loading Models", "fraction": 0.5}))
    sys.exit(4)
"""
HANG = """
    import sys, time
    from pathlib import Path
    beat = Path(sys.argv[1]).with_name("{name}.beat")
    while True:
        beat.write_text(str(time.time()))
        time.sleep(0.1)
"""

def use_worker(manager: jobs.JobManager, script: Path) -> None:
    """Tell the runner to start `script` instead of the real worker."""
    manager._command = lambda request: [sys.executable, "-u", str(script), str(request)]


class RunnerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()
        config = SpaceConfig(self.tmp / "out", self.tmp / "cache", self.tmp / "models", self.tmp / "gvhmr", video_path=self.tmp / "in.mp4")
        self.manager = jobs.JobManager(config)
        self.addCleanup(self.manager.close)

    def start(self, source: str, **format_fields):
        script = self.tmp / "worker.py"
        script.write_text(textwrap.dedent(source).format(**format_fields) if format_fields else textwrap.dedent(source), encoding="utf-8")
        use_worker(self.manager, script)
        directory = self.tmp / "cache" / "jobs" / "t1"
        directory.mkdir(parents=True)
        payload = {"video_path": str(self.tmp / "in.mp4"), "output_dir": str(self.tmp / "out")}
        (directory / "request.json").write_text(json.dumps(payload), encoding="utf-8")
        job = jobs.Job("t1", directory, self.tmp / "out", payload)
        self.manager.job = job
        job.future = self.manager.executor.submit(self.manager._run, job)
        return job

    def finish(self, job, timeout=30):
        deadline = time.time() + timeout
        while job.state not in jobs.FINISHED and time.time() < deadline:
            time.sleep(0.05)
        self.assertIn(job.state, jobs.FINISHED, f"the run never finished (state {job.state}, message {job.message})")
        return job

    def log(self, job) -> str:
        return (job.directory / "inference.log").read_text(encoding="utf-8", errors="replace")

    def test_a_successful_run_is_complete_once_its_result_is_valid_and_keeps_the_workers_output_in_the_run_log(self):
        with mock.patch("fdanyone.space.viewer.read_result", return_value=None) as read_result:
            job = self.finish(self.start(SUCCESS))
        self.assertEqual((job.state, job.message), ("complete", "Complete"))
        read_result.assert_called_once_with(job.output_dir)
        log = self.log(job)
        self.assertIn("loading models", log)
        self.assertIn("done", log)

    def test_worker_status_files_drive_the_monitor_while_it_runs(self):
        with mock.patch("fdanyone.space.viewer.read_result", return_value=None):
            job = self.finish(self.start(SUCCESS))
        self.assertEqual(job.monitor.last_status, (0.2, "Recovering motion", None))

    def test_an_invalid_result_fails_the_run_even_when_the_worker_exited_cleanly(self):
        with mock.patch("fdanyone.space.viewer.read_result", side_effect=jobs.FourDAnyoneError("result is incomplete")):
            job = self.finish(self.start(SUCCESS))
        self.assertEqual((job.state, job.message), ("failed", "Failed: result is incomplete"))

    def test_a_worker_that_reports_an_error_status_fails_with_its_message(self):
        job = self.finish(self.start(FAIL_WITH_STATUS))
        self.assertEqual((job.state, job.message), ("failed", "Failed: No person found"))
        self.assertIn("boom", self.log(job))

    def test_a_worker_that_dies_without_a_status_fails_with_its_exit_code_and_a_pointer_to_the_log(self):
        job = self.finish(self.start(FAIL_PLAIN))
        self.assertEqual((job.state, job.message), ("failed", "Failed: Inference exited with code 3. See the run log."))
        self.assertIn("native crash", self.log(job))

    def test_a_worker_that_dies_mid_stage_names_the_last_stage(self):
        job = self.finish(self.start(FAIL_AFTER_STAGE))
        self.assertEqual(job.state, "failed")
        self.assertEqual(job.message, "Failed: Inference exited with code 4. See the run log. Last stage: Loading Models.")

    def test_cancel_stops_the_worker_and_the_run_is_cancelled_not_failed(self):
        job = self.start(HANG, name="worker")
        beat = job.directory / "worker.beat"
        deadline = time.time() + 20
        while not beat.exists() and time.time() < deadline:
            time.sleep(0.05)
        self.assertTrue(beat.exists(), "the worker never started")
        self.manager.cancel(job.token)
        self.finish(job)
        self.assertEqual((job.state, job.message), ("cancelled", "Stopped. Resume inference or delete the saved output."))
        time.sleep(0.5)
        seen = beat.stat().st_mtime
        time.sleep(0.8)
        self.assertEqual(beat.stat().st_mtime, seen, "the worker is still running")

    def test_closing_the_manager_cancels_a_running_job(self):
        job = self.start(HANG, name="worker")
        beat = job.directory / "worker.beat"
        deadline = time.time() + 20
        while not beat.exists() and time.time() < deadline:
            time.sleep(0.05)
        self.manager.close()
        self.assertEqual(job.state, "cancelled")

    def test_the_worker_runs_in_the_repository_with_its_modules_importable(self):
        script = """
            import os, sys
            print("cwd=" + os.getcwd(), flush=True)
            print("home=" + repr(os.environ.get("PYTHONHOME")), flush=True)
            import fdanyone
            print("import ok " + os.path.dirname(fdanyone.__file__), flush=True)
            print('{"type": "result", "ok": true, "data": {}}', flush=True)
        """
        with mock.patch("fdanyone.space.viewer.read_result", return_value=None):
            job = self.finish(self.start(script))
        log = self.log(job)
        self.assertIn(f"cwd={jobs.REPOSITORY}", log)
        self.assertIn("import ok", log)


if __name__ == "__main__":
    unittest.main()
