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

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import textwrap
import time
import types
import unittest
import uuid
from pathlib import Path
from unittest import mock

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))

from fdanyone.errors import FourDAnyoneError  # noqa: E402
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
    manager.WORKER = str(script)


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
        token = uuid.uuid4().hex    # what JobManager.submit makes
        directory = self.tmp / "cache" / "jobs" / token
        directory.mkdir(parents=True)
        payload = {"video_path": str(self.tmp / "in.mp4"), "output_dir": str(self.tmp / "out")}
        (directory / "request.json").write_text(json.dumps(payload), encoding="utf-8")
        job = jobs.Job(token, directory, self.tmp / "out", payload)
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
        with mock.patch("fdanyone.space.viewer.read_result", side_effect=FourDAnyoneError("result is incomplete")):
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

    def test_the_worker_runs_in_the_repository(self):
        script = """
            import os
            print("cwd=" + os.getcwd(), flush=True)
            print('{"type": "result", "ok": true, "data": {}}', flush=True)
        """
        with mock.patch("fdanyone.space.viewer.read_result", return_value=None):
            job = self.finish(self.start(script))
        self.assertIn(f"cwd={jobs.REPOSITORY}", self.log(job))

    def test_the_real_worker_module_is_importable_from_the_repository_without_a_pythonpath(self):
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
        run = subprocess.run([sys.executable, "-m", jobs.JobManager.WORKER], cwd=jobs.REPOSITORY, env=env, capture_output=True, text=True, timeout=60)
        self.assertNotIn("No module named", run.stderr)
        self.assertIn("IndexError", run.stderr)      # reached main() and found no job file argument: the module resolved

    def test_the_real_worker_reads_its_params_from_job_json_and_ends_with_a_result_line(self):
        from fdanyone.space import worker

        directory = self.tmp / "w"
        directory.mkdir()
        job_file = directory / "job.json"
        job_file.write_text(json.dumps({"contract": 1, "id": "x", "engine": "inference", "params": {"video_path": "v.mp4"}, "settings": {}, "out_dir": str(directory / "out")}), encoding="utf-8")
        seen = {}

        def fake_inference(**options):
            seen.update(options)
            return {"frames": 7}

        out = io.StringIO()
        with mock.patch.dict(sys.modules, {"inference": types.SimpleNamespace(inference=fake_inference)}), contextlib.redirect_stdout(out):
            code = worker.main(str(job_file))
        self.assertEqual((code, seen), (0, {"video_path": "v.mp4"}))
        result = json.loads(out.getvalue().strip().splitlines()[-1])
        self.assertEqual((result["type"], result["ok"], result["data"]), ("result", True, {"summary": {"frames": 7}}))
        self.assertEqual(json.loads((directory / "status.json").read_text())["summary"], {"frames": 7})

    def test_the_real_worker_reports_a_failure_in_status_and_in_a_failed_result_line(self):
        from fdanyone.space import worker

        directory = self.tmp / "w2"
        directory.mkdir()
        job_file = directory / "job.json"
        job_file.write_text(json.dumps({"contract": 1, "params": {}}), encoding="utf-8")

        def broken(**options):
            raise RuntimeError("no person found")

        out = io.StringIO()
        with mock.patch.dict(sys.modules, {"inference": types.SimpleNamespace(inference=broken)}), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(io.StringIO()):
            code = worker.main(str(job_file))
        self.assertEqual(code, 1)
        result = json.loads(out.getvalue().strip().splitlines()[-1])
        self.assertEqual((result["ok"], result["error"]), (False, "no person found"))
        status = json.loads((directory / "status.json").read_text())
        self.assertEqual((status["message"], status["error"]), ("no person found", True))

    def test_cancel_ends_the_workers_whole_process_tree_including_a_grandchild(self):
        script = """
            import subprocess, sys, time
            from pathlib import Path
            child = Path(sys.argv[1]).with_name("child.beat")
            subprocess.Popen([sys.executable, "-c", "import time, sys\\nwhile True:\\n    open(sys.argv[1], 'w').write(str(time.time())); time.sleep(0.1)", str(child)])
            beat = Path(sys.argv[1]).with_name("worker.beat")
            while True:
                beat.write_text(str(time.time()))
                time.sleep(0.1)
        """
        job = self.start(script)
        beats = [job.directory / "worker.beat", job.directory / "child.beat"]
        deadline = time.time() + 20
        while not all(b.exists() for b in beats) and time.time() < deadline:
            time.sleep(0.05)
        self.assertTrue(all(b.exists() for b in beats), "the worker tree never started")
        self.manager.cancel(job.token)
        self.finish(job)
        time.sleep(0.6)
        seen = [b.stat().st_mtime for b in beats]
        time.sleep(0.8)
        self.assertEqual([b.stat().st_mtime for b in beats], seen, "part of the worker tree is still running")

    def test_progress_bars_redraw_one_line_and_the_next_line_starts_fresh(self):
        stream = io.StringIO(newline="")
        writer = jobs.RunLog(stream)
        for text in ("loading", "step:  10%|#  | 1/10 [00:01<00:09]", "step:  20%|## | 2/10 [00:02<00:08]", "done"):
            writer.event({"type": "log", "msg": text})
        writer.event({"type": "progress", "msg": "ignored"})
        writer.event({"type": "output", "path": "x"})
        writer.close()
        self.assertEqual(stream.getvalue(), "loading\nstep:  10%|#  | 1/10 [00:01<00:09]\rstep:  20%|## | 2/10 [00:02<00:08]\r\ndone\n")


if __name__ == "__main__":
    unittest.main()
