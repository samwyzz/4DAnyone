"""GPU placement (fdanyone/orchestrator.py and its three call sites) against a fake place() and a fake hyperfuel-cloud CLI.
CPU only, no model, no daemon, no cloud.

Run: python -I -m unittest discover -s tests -v   (use the project's .venv python)
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # TEST-01

import json
import subprocess
import sys
import tempfile
import textwrap
import types
import unittest
from pathlib import Path
from unittest import mock

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))

import hyperfuel_orchestrator as ho  # noqa: E402

from fdanyone import orchestrator  # noqa: E402
from fdanyone.errors import ConfigurationError  # noqa: E402

CARD = {"index": 0, "uuid": "GPU-aaaa-1111", "name": "Fake 3090", "total_mb": 24576}
CONFIG_VARS = ("FDANYONE_VRAM_MB_INFERENCE", "FDANYONE_VRAM_MB_RECONSTRUCT", "FDANYONE_VRAM_MB_RENDER", "FDANYONE_MAX_WAIT_S",
               "FDANYONE_CLOUD_IMAGE", "FDANYONE_CLOUD_CMD", "FDANYONE_CLOUD_CAP_NUSD", "FDANYONE_CLOUD_MAX_MINUTES")


class FakeOrchestrator:
    """Stands in for the client a LocalPlacement releases through; counts the live leases."""

    def __init__(self):
        self.active: set[int] = set()
        self.released: list[int] = []

    def status(self):
        return {"leases": [{"id": lease_id} for lease_id in self.active]}  # a daemon older than 0.7.0 names no GPU

    def release(self, lease_id, *, missing_ok=False):
        self.active.discard(lease_id)
        self.released.append(lease_id)


class PlaceTestCase(unittest.TestCase):
    """`outcome` is what the fake place() does: a LocalPlacement is made, a CloudResult returned, an exception raised."""

    def setUp(self):
        environ = mock.patch.dict(os.environ)
        environ.start()
        self.addCleanup(environ.stop)
        for var in (*CONFIG_VARS, "CUDA_VISIBLE_DEVICES"):
            os.environ.pop(var, None)
        self.card: dict | None = CARD
        self.orch = FakeOrchestrator()
        self.calls: list[tuple[dict, dict]] = []
        self.outcome = None
        patcher = mock.patch.object(ho, "place", self.place)
        patcher.start()
        self.addCleanup(patcher.stop)

    def place(self, job, **kwargs):
        self.calls.append((dict(job), kwargs))
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        if self.outcome is None:  # default: the local GPU takes it
            lease_id = len(self.calls)
            self.orch.active.add(lease_id)
            return ho.LocalPlacement(lease_id=lease_id, vram_mb=job["vram_mb"], owner_pid=os.getpid(), _orchestrator=self.orch,
                                     result={"gpu": self.card} if self.card else {})
        return self.outcome

    @staticmethod
    def refused(code, reason, cls=ho.PlacementRefused, **result):
        return cls(code, reason, result={"placement": "refused", "code": code, "reason": reason, **result})


class JobSpecTests(PlaceTestCase):
    def test_without_an_image_the_job_is_private_vetted_and_capped_with_no_engine_block_and_never_asks_for_the_cloud_key(self):
        with orchestrator.gpu_lease("inference", "unit"):
            pass
        (job, kwargs), = self.calls
        self.assertEqual(job["privacy"], "private_vetted")
        self.assertNotIn("engine", job)
        self.assertEqual(job["cap_nusd"], orchestrator.DEFAULT_CAP_NUSD)
        self.assertEqual((job["class"], job["vram_mb"], job["max_wait_s"]), ("batch", orchestrator.VRAM_MB["inference"], 300))
        self.assertIsNone(kwargs["keys_profile"])

    def test_the_lease_owner_is_this_process_and_is_sent_explicitly(self):
        # hyperfuel-orchestrator-py 0.4.2: a place job states who owns the lease; the worker process holds it while the body runs
        with orchestrator.gpu_lease("render", "unit"):
            pass
        (job, kwargs), = self.calls
        self.assertEqual(kwargs["owner_pid"], os.getpid())
        self.assertNotIn("owner_pid", job)  # the client puts it into the job it sends

    def test_with_an_image_owner_media_goes_to_vetted_hosts_under_a_cap(self):
        os.environ.update(FDANYONE_CLOUD_IMAGE="registry.example/4done:1", FDANYONE_CLOUD_CAP_NUSD="1000", FDANYONE_MAX_WAIT_S="7")
        with orchestrator.gpu_lease("render", "unit"):
            pass
        (job, kwargs), = self.calls
        self.assertEqual((job["privacy"], job["cap_nusd"], job["max_wait_s"]), ("private_vetted", 1000, 7))
        self.assertEqual(job["engine"]["image"], "registry.example/4done:1")
        self.assertEqual(job["engine"]["cmd"], "python reconstruct.py render")
        self.assertEqual(kwargs["keys_profile"], "cloud")

    def test_idempotency_key_is_stable_per_unit_of_work_and_differs_between_units_and_jobs(self):
        key = orchestrator.idempotency_key
        self.assertEqual(key("inference", "a|b"), key("inference", "a|b"))
        self.assertNotEqual(key("inference", "a|b"), key("inference", "a|c"))
        self.assertNotEqual(key("inference", "a|b"), key("render", "a|b"))
        self.assertLessEqual(len(key("inference", "x" * 10000)), 200)

    def test_vram_override_by_env(self):
        os.environ["FDANYONE_VRAM_MB_RENDER"] = "1234"
        with orchestrator.gpu_lease("render", "unit"):
            pass
        self.assertEqual(self.calls[0][0]["vram_mb"], 1234)


class PlacementTests(PlaceTestCase):
    def test_local_placement_holds_the_lease_while_the_body_runs_and_releases_after(self):
        with orchestrator.gpu_lease("inference", "unit") as gpu:
            self.assertEqual(self.orch.active, {1})
            self.assertEqual(gpu.uuid, CARD["uuid"])
        self.assertEqual(self.orch.active, set())
        self.assertEqual(self.orch.released, [1])

    def test_the_lease_is_released_when_the_job_crashes(self):
        with self.assertRaises(KeyError):
            with orchestrator.gpu_lease("render", "unit"):
                raise KeyError("job failed")
        self.assertEqual(self.orch.active, set())
        self.assertEqual(len(self.orch.released), 1)

    def test_a_busy_gpu_is_waited_for_by_the_policy_not_refused_at_once(self):
        os.environ["FDANYONE_MAX_WAIT_S"] = "45"
        with orchestrator.gpu_lease("inference", "unit"):
            pass
        self.assertEqual(self.calls[0][0]["max_wait_s"], 45)  # place() polls the daemon for that long (class batch)

    def test_busy_past_the_wait_without_an_image_is_the_loud_no_image_error(self):
        self.outcome = self.refused("no_image", "no 23000 MB free within 300 s (eta unknown s)", cls=ho.NoImage)
        with self.assertRaises(ConfigurationError) as ctx:
            with orchestrator.gpu_lease("inference", "unit"):
                self.fail("the job must not start")
        message = str(ctx.exception)
        self.assertIn("no 23000 MB free within 300 s", message)
        self.assertIn("cloud placement needs a published engine image: owner approval for a registry pending, Hyperfuel decision 0013", message)

    def test_no_fit_ever_without_an_image_is_the_loud_no_image_error(self):
        self.outcome = self.refused("no_image", "40000 MB never fits this GPU", cls=ho.NoImage)
        with self.assertRaises(ConfigurationError) as ctx:
            with orchestrator.gpu_lease("inference", "unit"):
                self.fail("the job must not start")
        self.assertIn("never fits this GPU", str(ctx.exception))
        self.assertIn("needs a published engine image", str(ctx.exception))

    def test_daemon_down_without_an_image_says_to_start_the_daemon(self):
        self.outcome = self.refused("no_image", "the daemon is unreachable (ECONNREFUSED)", cls=ho.NoImage, daemon_unreachable=True)
        with self.assertRaises(ConfigurationError) as ctx:
            with orchestrator.gpu_lease("inference", "unit"):
                self.fail("the job must not start")
        self.assertIn("start hyperfueld", str(ctx.exception))

    def test_a_cap_refusal_is_a_clear_error_naming_the_cap(self):
        os.environ["FDANYONE_CLOUD_IMAGE"] = "registry.example/4done:1"
        self.outcome = self.refused("cap_exhausted", "the cap of 1000 nUSD cannot cover the run", cls=ho.OverCap)
        with self.assertRaises(ConfigurationError) as ctx:
            with orchestrator.gpu_lease("inference", "unit"):
                self.fail("the job must not start")
        self.assertIn("FDANYONE_CLOUD_CAP_NUSD", str(ctx.exception))
        self.assertIn("cannot cover", str(ctx.exception))

    def test_other_refusals_carry_their_code(self):
        os.environ["FDANYONE_CLOUD_IMAGE"] = "registry.example/4done:1"
        self.outcome = self.refused("no_capacity", "every adapter is out of stock")
        with self.assertRaises(ConfigurationError) as ctx:
            with orchestrator.gpu_lease("inference", "unit"):
                self.fail("the job must not start")
        self.assertIn("no_capacity", str(ctx.exception))

    def test_a_missing_cli_and_a_placement_failure_are_configuration_errors(self):
        for outcome, text in ((ho.CloudCliNotFound("the hyperfuel-cloud CLI is not installed"), "not installed"),
                              (ho.PlacementTimeout("did not finish within 10 s"), "did not finish")):
            with self.subTest(text=text):
                self.outcome = outcome
                with self.assertRaises(ConfigurationError) as ctx:
                    with orchestrator.gpu_lease("render", "unit"):
                        self.fail("the job must not start")
                self.assertIn(text, str(ctx.exception))

    def test_a_cloud_result_is_never_silent(self):
        cloud = {"run_id": "r1", "adapter": "vast", "billed_nusd": 5, "outcome": "ok", "ok": True}
        self.outcome = ho.CloudResult.from_json(cloud)
        with self.assertRaises(ConfigurationError) as ctx:
            with orchestrator.gpu_lease("render", "unit"):
                self.fail("the body must not run locally after a cloud run")
        self.assertIn("r1", str(ctx.exception))
        self.assertIn("object store", str(ctx.exception))
        self.outcome = ho.CloudResult.from_json({**cloud, "ok": False, "outcome": "failed"})
        with self.assertRaises(ho.PlacementError):  # a failed cloud run keeps the client's own error (billing is in it)
            with orchestrator.gpu_lease("render", "unit"):
                pass


class LeasedGpuTests(PlaceTestCase):
    """The lease names the card: the process is restricted to it, and nothing guesses when it is not named."""

    def lease(self, **kwargs):
        with orchestrator.gpu_lease("inference", "unit", **kwargs):
            return os.environ.get("CUDA_VISIBLE_DEVICES")

    def test_the_process_is_restricted_to_the_leased_card_by_uuid(self):
        self.card = {**CARD, "index": 1, "uuid": "GPU-bbbb-2222"}
        self.assertEqual(self.lease(), "GPU-bbbb-2222")

    def test_devices_the_user_named_are_left_alone(self):
        self.assertIsNone(self.lease(devices_named=True))

    def test_a_visible_list_that_holds_the_leased_card_is_narrowed_to_it(self):
        for visible in ("1,0", "GPU-aaaa", " GPU-AAAA-1111 "):
            with self.subTest(visible=visible):
                os.environ["CUDA_VISIBLE_DEVICES"] = visible
                self.assertEqual(self.lease(), CARD["uuid"])

    def test_a_hidden_leased_card_is_refused_and_the_lease_released(self):
        for visible in ("1", "", "GPU-bbbb"):
            with self.subTest(visible=visible):
                os.environ["CUDA_VISIBLE_DEVICES"] = visible
                with self.assertRaisesRegex(ConfigurationError, "hides"):
                    self.lease()
                self.assertEqual(self.orch.active, set())

    def test_a_daemon_that_does_not_name_the_gpu_is_refused_and_the_lease_released(self):
        self.card = None
        with self.assertRaisesRegex(ConfigurationError, "hyperfueld"):
            self.lease()
        self.assertEqual(self.orch.active, set())
        self.assertEqual(len(self.orch.released), 1)

    def test_low_memory_is_decided_by_the_leased_cards_size(self):
        for total_mb, low in ((12288, True), (24576, True), (32768, False)):
            self.assertEqual(orchestrator.is_low_memory(ho.GpuInfo.from_json({**CARD, "total_mb": total_mb})), low)

    def test_windows_never_lets_pytorch_reserve_more_than_the_card_has_free(self):
        class Cuda:
            def __init__(self, *free_gib):
                self.free, self.limits = [int(f * 1024**3) for f in free_gib], {}

            def is_available(self):
                return bool(self.free)

            def device_count(self):
                return len(self.free)

            def mem_get_info(self, device):
                return self.free[device], 24 * 1024**3

            def set_per_process_memory_fraction(self, fraction, device):
                self.limits[device] = fraction * 24

        cuda = Cuda(22.8, 12.5)
        orchestrator.limit_cuda_memory(cuda, platform="win32")
        self.assertEqual({d: round(gib, 2) for d, gib in cuda.limits.items()}, {0: 22.3, 1: 12.0})
        linux = Cuda(22.8)
        orchestrator.limit_cuda_memory(linux, platform="linux")  # expandable segments do the job there
        self.assertEqual(linux.limits, {})
        orchestrator.limit_cuda_memory(Cuda(), platform="win32")

    def test_inference_configures_the_allocator_from_the_lease_before_the_pipeline_import(self):
        seen = {}

        def run_pipeline(**kwargs):
            seen.update(kwargs, allocator=os.environ.get(orchestrator.CUDA_ALLOCATOR_CONF, ""), limited=limit.called)
            return {}

        stub = types.ModuleType("fdanyone.pipeline")
        stub.run_pipeline = run_pipeline
        import inference

        os.environ.pop(orchestrator.CUDA_ALLOCATOR_CONF, None)
        with mock.patch.dict(sys.modules, {"fdanyone.pipeline": stub}), mock.patch.object(inference, "limit_cuda_memory") as limit:
            inference.inference("clip.mp4")
        self.assertTrue(seen["limited"])
        self.assertEqual(seen["attention_backend"], "sdpa")
        self.assertIn("expandable_segments:True", seen["allocator"])


class FakeCliContractTests(unittest.TestCase):
    """The real place() against a fake hyperfuel-cloud script: what 4done sends is what the CLI accepts."""

    SCRIPT = textwrap.dedent(
        """
        import json, sys
        job = json.load(sys.stdin)
        json.dump({"argv": sys.argv[1:], "job": job}, open(sys.argv[0] + ".seen", "w"))
        if job["privacy"] == "public" or "cap_nusd" not in job:
            print(json.dumps({"placement": "refused", "code": "invalid_job", "reason": "owner media is private_vetted and capped"})); sys.exit(2)
        if "engine" in job and not job["engine"].get("image"):
            print(json.dumps({"placement": "refused", "code": "invalid_job", "reason": "engine.image required"})); sys.exit(2)
        print(json.dumps({"placement": "local", "lease_id": 41})); sys.exit(0)
        """
    )

    def test_a_private_vetted_job_without_image_is_accepted_by_the_cli_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            cli = Path(tmp) / "fake-cloud.py"
            cli.write_text(self.SCRIPT, encoding="utf-8")
            orch = FakeOrchestrator()
            with mock.patch.dict(os.environ, {"HYPERFUEL_CLOUD_CLI": str(cli)}):
                for var in CONFIG_VARS:
                    os.environ.pop(var, None)
                placed = ho.place(orchestrator.job_spec("render", "unit"), keys_profile=None, orchestrator=orch)
            self.assertIsInstance(placed, ho.LocalPlacement)
            self.assertEqual(placed.lease_id, 41)
            seen = json.loads(Path(str(cli) + ".seen").read_text(encoding="utf-8"))
            self.assertEqual(seen["argv"], ["place", "--job", "-"])
            self.assertEqual(seen["job"]["owner_pid"], os.getpid())
            placed.release()
            self.assertEqual(orch.released, [41])


class CallSiteTests(PlaceTestCase):
    """Each GPU entry point holds the lease while its work runs, and the work runs only with one."""

    def setUp(self):
        super().setUp()
        import inference

        limit = mock.patch.object(inference, "limit_cuda_memory")  # it would ask the real card
        limit.start()
        self.addCleanup(limit.stop)

    def test_inference_holds_the_lease_around_the_pipeline(self):
        seen = {}

        def run_pipeline(**kwargs):
            seen["active"] = set(self.orch.active)
            return {"ok": True}

        stub = types.ModuleType("fdanyone.pipeline")
        stub.run_pipeline = run_pipeline
        import inference

        with mock.patch.dict(sys.modules, {"fdanyone.pipeline": stub}):
            self.assertEqual(inference.inference("clip.mp4"), {"ok": True})
        self.assertEqual(len(seen["active"]), 1)
        self.assertEqual(self.orch.active, set())
        self.assertEqual(self.calls[0][0]["vram_mb"], orchestrator.VRAM_MB["inference"])
        self.assertTrue(self.calls[0][0]["idempotency_key"].startswith("4done-inference-"))

    def test_inference_does_not_start_when_placement_is_refused(self):
        self.outcome = self.refused("no_image", "no room", cls=ho.NoImage)
        stub = types.ModuleType("fdanyone.pipeline")
        stub.run_pipeline = lambda **kwargs: self.fail("pipeline must not run")
        import inference

        with mock.patch.dict(sys.modules, {"fdanyone.pipeline": stub}):
            with self.assertRaises(ConfigurationError):
                inference.inference("clip.mp4")

    def test_the_same_unit_of_work_keeps_its_key_and_another_gets_its_own(self):
        stub = types.ModuleType("fdanyone.pipeline")
        stub.run_pipeline = lambda **kwargs: {}
        import inference

        with mock.patch.dict(sys.modules, {"fdanyone.pipeline": stub}):
            inference.inference("clip.mp4", output_dir="out1")
            inference.inference("clip.mp4", output_dir="out1")
            inference.inference("clip.mp4", output_dir="out2")
        keys = [c[0]["idempotency_key"] for c in self.calls]
        self.assertEqual(keys[0], keys[1])
        self.assertNotEqual(keys[0], keys[2])

    def test_reconstruct_and_render_hold_a_lease(self):
        import reconstruct

        seen = []
        pipeline = types.ModuleType("fdanyone.reconstruction.pipeline")
        pipeline.run = lambda *a, **k: seen.append(("run", len(self.orch.active)))
        render = types.ModuleType("fdanyone.reconstruction.render")
        render.render_video = lambda *a, **k: seen.append(("render", len(self.orch.active)))
        with mock.patch.dict(sys.modules, {"fdanyone.reconstruction.pipeline": pipeline, "fdanyone.reconstruction.render": render}):
            reconstruct.reconstruct("in", "out")
            reconstruct.render("model.npz", "out.mp4")
        self.assertEqual(seen, [("run", 1), ("render", 1)])
        self.assertEqual(self.orch.active, set())
        self.assertEqual([c[0]["vram_mb"] for c in self.calls], [orchestrator.VRAM_MB["reconstruct"], orchestrator.VRAM_MB["render"]])

    def test_help_and_argument_errors_need_no_daemon(self):
        r = subprocess.run([sys.executable, str(REPOSITORY / "inference.py"), "--help"], capture_output=True, text=True,
                           cwd=REPOSITORY, env={**os.environ, "HYPERFUEL_ORCH_URL": "http://127.0.0.1:9"})
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
