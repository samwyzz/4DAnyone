"""GPU lease (fdanyone/orchestrator.py and its three call sites) against a fake hyperfueld. CPU only, no model.

Run: python -I -m unittest discover -s tests -v   (use the project's .venv python)
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # TEST-01

import json
import sys
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))

from fdanyone import orchestrator  # noqa: E402
from fdanyone.errors import ConfigurationError  # noqa: E402


class FakeDaemon(ThreadingHTTPServer):
    """Records every request; `deny` makes acquire answer 409 like the daemon does."""

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.requests: list[tuple[str, dict]] = []
        self.active: set[int] = set()
        self.deny = False
        self.next_id = 1
        threading.Thread(target=self.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        daemon: FakeDaemon = self.server  # type: ignore[assignment]
        daemon.requests.append((self.path, body))
        if self.path == "/v1/acquire/adhoc":
            if daemon.deny:
                return self.reply(409, {"error": "denied", "message": "not enough free VRAM", "needed_mb": body["vram_mb"]})
            lease_id, daemon.next_id = daemon.next_id, daemon.next_id + 1
            daemon.active.add(lease_id)
            return self.reply(200, {"id": lease_id, "kind": "adhoc", "holder": body["holder"], "vram_mb": body["vram_mb"]})
        if self.path == "/v1/release":
            daemon.active.discard(body["lease_id"])
            return self.reply(200, {})
        self.reply(404, {"error": "not_found", "message": self.path})

    def reply(self, code: int, payload: dict):
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class DaemonTestCase(unittest.TestCase):
    def setUp(self):
        self.daemon = FakeDaemon()
        self.addCleanup(self.daemon.server_close)
        self.addCleanup(self.daemon.shutdown)
        patcher = mock.patch.dict(os.environ, {"HYPERFUEL_ORCH_URL": self.daemon.url})
        patcher.start()
        self.addCleanup(patcher.stop)
        for var in ("FDANYONE_VRAM_MB_INFERENCE", "FDANYONE_VRAM_MB_RECONSTRUCT", "FDANYONE_VRAM_MB_RENDER"):
            os.environ.pop(var, None)


class LeaseTests(DaemonTestCase):
    def test_lease_is_taken_with_owner_pid_and_released_after(self):
        with orchestrator.gpu_lease("inference") as lease_id:
            self.assertEqual(self.daemon.active, {lease_id})
        self.assertEqual(self.daemon.active, set())
        (path, body), (release_path, release_body) = self.daemon.requests
        self.assertEqual(path, "/v1/acquire/adhoc")
        self.assertEqual(body, {"holder": "4done-inference", "vram_mb": orchestrator.VRAM_MB["inference"], "owner_pid": os.getpid()})
        self.assertEqual((release_path, release_body), ("/v1/release", {"lease_id": lease_id}))

    def test_lease_is_released_when_the_job_fails(self):
        with self.assertRaises(KeyError):
            with orchestrator.gpu_lease("render"):
                raise KeyError("job failed")
        self.assertEqual(self.daemon.active, set())

    def test_vram_override_by_env(self):
        with mock.patch.dict(os.environ, {"FDANYONE_VRAM_MB_RENDER": "1234"}):
            with orchestrator.gpu_lease("render"):
                pass
        self.assertEqual(self.daemon.requests[0][1]["vram_mb"], 1234)

    def test_denied_admission_is_a_configuration_error_with_the_daemon_message(self):
        self.daemon.deny = True
        with self.assertRaises(ConfigurationError) as ctx:
            with orchestrator.gpu_lease("inference"):
                self.fail("the job must not start")
        self.assertIn("not enough free VRAM", str(ctx.exception))
        self.assertIn("409", str(ctx.exception))

    def test_daemon_down_refuses_clearly(self):
        port = self.daemon.server_address[1]
        self.daemon.shutdown()
        self.daemon.server_close()
        with mock.patch.dict(os.environ, {"HYPERFUEL_ORCH_URL": f"http://127.0.0.1:{port}"}):
            with self.assertRaises(ConfigurationError) as ctx:
                with orchestrator.gpu_lease("inference"):
                    self.fail("the job must not start")
        self.assertIn("start hyperfueld", str(ctx.exception))

    def test_a_failed_release_only_warns(self):
        with self.assertLogs("hyperfuel_orchestrator", "WARNING"):
            with orchestrator.gpu_lease("render"):
                self.daemon.shutdown()
                self.daemon.server_close()


class CallSiteTests(DaemonTestCase):
    """Each GPU entry point holds the lease while its work runs, and the work runs only with one."""

    def test_inference_holds_the_lease_around_the_pipeline(self):
        seen = {}

        def run_pipeline(**kwargs):
            seen["active"] = set(self.daemon.active)
            return {"ok": True}

        stub = types.ModuleType("fdanyone.pipeline")
        stub.run_pipeline = run_pipeline
        import inference

        with mock.patch.dict(sys.modules, {"fdanyone.pipeline": stub}):
            self.assertEqual(inference.inference("clip.mp4"), {"ok": True})
        self.assertEqual(len(seen["active"]), 1)
        self.assertEqual(self.daemon.active, set())
        self.assertEqual(self.daemon.requests[0][1]["holder"], "4done-inference")

    def test_inference_does_not_start_when_admission_is_denied(self):
        self.daemon.deny = True
        stub = types.ModuleType("fdanyone.pipeline")
        stub.run_pipeline = lambda **kwargs: self.fail("pipeline must not run")
        import inference

        with mock.patch.dict(sys.modules, {"fdanyone.pipeline": stub}):
            with self.assertRaises(ConfigurationError):
                inference.inference("clip.mp4")

    def test_reconstruct_and_render_hold_a_lease(self):
        import reconstruct

        seen = []
        pipeline = types.ModuleType("fdanyone.reconstruction.pipeline")
        pipeline.run = lambda *a, **k: seen.append(("run", len(self.daemon.active)))
        render = types.ModuleType("fdanyone.reconstruction.render")
        render.render_video = lambda *a, **k: seen.append(("render", len(self.daemon.active)))
        with mock.patch.dict(sys.modules, {"fdanyone.reconstruction.pipeline": pipeline, "fdanyone.reconstruction.render": render}):
            reconstruct.reconstruct("in", "out")
            reconstruct.render("model.npz", "out.mp4")
        self.assertEqual(seen, [("run", 1), ("render", 1)])
        self.assertEqual(self.daemon.active, set())
        self.assertEqual([r[1]["holder"] for r in self.daemon.requests if r[0] == "/v1/acquire/adhoc"],
                         ["4done-reconstruct", "4done-render"])

    def test_help_and_argument_errors_need_no_daemon(self):
        port = self.daemon.server_address[1]
        self.daemon.shutdown()
        self.daemon.server_close()
        with mock.patch.dict(os.environ, {"HYPERFUEL_ORCH_URL": f"http://127.0.0.1:{port}"}):
            import subprocess

            r = subprocess.run([sys.executable, str(REPOSITORY / "inference.py"), "--help"], capture_output=True, text=True,
                               cwd=REPOSITORY, env=dict(os.environ))
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
