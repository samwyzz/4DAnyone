"""Model files come from hyperfuel-assets (decision 0006): the real pinned CLI against a fake machine.json, a stub HTTP server on
loopback that counts requests, and entries copied from the real manifest (same licence blocks). CPU only; nothing leaves the machine.

Run: python -I -m unittest discover -s tests -v   (use the project's .venv python)
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # TEST-01

import copy
import hashlib
import json
import re
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))

from fdanyone import assets, download, model_assets  # noqa: E402
from fdanyone.errors import AssetError  # noqa: E402

REAL_RUNTIMES = str(model_assets.cli().parents[6])  # <runtimes>, resolved before any fake machine file
assert (Path(REAL_RUNTIMES) / "hyperfuel-assets" / (REPOSITORY / ".hyperfuel-assets.tag").read_text(encoding="utf-8").strip()).is_dir()
REAL_MANIFEST = model_assets.manifest()
PERMISSIVE_ID = "perceptual/imagenet-vgg-verydeep-19-conv.safetensors"  # cc-by-4.0
OPEN_BIREFNET = [f"birefnet/{name}" for name in assets.BIREFNET_FILES]  # mit
NEEDS_ACCEPTANCE_ID = "gvhmr/gvhmr_siga24_release.ckpt"  # gvhmr-research-non-profit, commercial false


class StubHub:
    """Serves one body per path and counts every request, so 'no download' is a number."""

    def __init__(self, bodies: dict[str, bytes]):
        self.bodies, self.requests = bodies, []
        hub = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                hub.requests.append(self.path)
                body = hub.bodies.get(self.path)
                self.send_response(200 if body is not None else 404)
                self.send_header("Content-Length", str(len(body or b"")))
                self.end_headers()
                self.wfile.write(body or b"")

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class LayerTestCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        machine = self.tmp / "machine.json"
        roots = {name: str(self.tmp / name) for name in ("models", "data", "apps", "temp")} | {"runtimes": REAL_RUNTIMES}
        machine.write_text(json.dumps({"version": 1, "roots": roots, "models": {}, "tools": {}}), encoding="utf-8")
        env = mock.patch.dict(os.environ, {"HYPERFUEL_MACHINE_FILE": str(machine), "HYPERFUEL_ASSETS_STATE": str(self.tmp / "state"),
                                           "HYPERFUEL_RUNTIMES": REAL_RUNTIMES})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("HYPERFUEL_ASSETS_ACCEPT", None)
        self.hub = StubHub({})
        self.addCleanup(self.hub.close)

    def fake_manifest(self, ids, bodies: dict[str, bytes] | None = None) -> dict:
        """The real entries (paths, roots, licence blocks) with the source moved to the stub and the pin to the given bytes."""
        entries = {}
        for asset in ids:
            entry = copy.deepcopy(REAL_MANIFEST[asset])
            data = (bodies or {}).get(asset, f"fake bytes of {asset}".encode())
            self.hub.bodies["/" + asset] = data
            entry["source"] = {"type": "url", "url": f"{self.hub.base}/{asset}"}
            entry["sha256"], entry["size"] = hashlib.sha256(data).hexdigest(), len(data)
            entries[asset] = entry
        path = self.tmp / "manifest.json"
        path.write_text(json.dumps({"version": 1, "assets": entries}), encoding="utf-8")
        patcher = mock.patch.object(model_assets, "MANIFEST", path)
        patcher.start()
        self.addCleanup(patcher.stop)
        return entries

    def place(self, asset: str, entries: dict) -> Path:
        """Put the pinned bytes at the layer's destination, as an earlier run would have."""
        destination = model_assets.where(asset)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(self.hub.bodies["/" + asset])
        return destination


class LicenceGateTests(LayerTestCase):
    def test_the_gated_smplx_model_is_refused_by_the_layer_with_exit_4_and_never_requested(self):
        entries = self.fake_manifest([model_assets.SMPLX_ID])
        entries[model_assets.SMPLX_ID]["sha256"] = model_assets.UNPINNED  # as in the real manifest; only the url is the stub
        (self.tmp / "manifest.json").write_text(json.dumps({"version": 1, "assets": entries}), encoding="utf-8")
        licence = REAL_MANIFEST[model_assets.SMPLX_ID]["licence"]
        self.assertTrue(licence["gated"] and licence["commercial"] is False)
        import subprocess

        done = subprocess.run(["node", str(model_assets.cli()), "ensure", model_assets.SMPLX_ID, "--manifest", str(self.tmp / "manifest.json")],
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 4, done.stderr)
        self.assertIn("needs acceptance", done.stderr)
        self.assertEqual(done.stdout.strip(), "")
        self.assertEqual(self.hub.requests, [])
        self.assertFalse(model_assets.where(model_assets.SMPLX_ID).exists())

    def test_the_wrapper_refuses_the_unpinned_smplx_entry_without_running_the_cli_even_if_the_licence_were_accepted(self):
        os.environ["HYPERFUEL_ASSETS_ACCEPT"] = REAL_MANIFEST[model_assets.SMPLX_ID]["licence"]["id"]
        with mock.patch.object(model_assets.subprocess, "run") as run:
            with self.assertRaises(model_assets.LicenceRefused):
                model_assets.ensure(model_assets.SMPLX_ID)
        run.assert_not_called()

    def test_a_licence_that_needs_acceptance_is_refused_with_the_flag_to_pass_and_nothing_is_downloaded(self):
        self.fake_manifest([NEEDS_ACCEPTANCE_ID])
        with self.assertRaises(model_assets.LicenceRefused) as ctx:
            model_assets.ensure(NEEDS_ACCEPTANCE_ID)
        self.assertIn("--accept-licence gvhmr-research-non-profit", str(ctx.exception))
        self.assertEqual(self.hub.requests, [])

    def test_download_surfaces_the_refusal_as_an_asset_error_that_says_acceptance_is_the_owners(self):
        self.fake_manifest([PERMISSIVE_ID, NEEDS_ACCEPTANCE_ID])
        with self.assertRaises(AssetError) as ctx:
            download._place(NEEDS_ACCEPTANCE_ID, self.tmp / "models-dir", "gvhmr/gvhmr_siga24_release.ckpt")
        self.assertIn("owner's decision", str(ctx.exception))
        self.assertEqual(self.hub.requests, [])


class PlacementTests(LayerTestCase):
    def test_an_ungated_asset_already_in_place_resolves_to_its_path_without_any_request(self):
        entries = self.fake_manifest([PERMISSIVE_ID])
        placed = self.place(PERMISSIVE_ID, entries)
        self.assertEqual(model_assets.ensure(PERMISSIVE_ID), placed)
        self.assertEqual(placed, self.tmp / "models" / "4done" / "perceptual" / "imagenet-vgg-verydeep-19-conv.safetensors")
        self.assertEqual(model_assets.where(PERMISSIVE_ID), placed)
        self.assertEqual(self.hub.requests, [])

    def test_a_missing_ungated_asset_is_fetched_from_the_pinned_source_verified_and_placed(self):
        self.fake_manifest([PERMISSIVE_ID])
        placed = model_assets.ensure(PERMISSIVE_ID)
        self.assertEqual(placed.read_bytes(), self.hub.bodies["/" + PERMISSIVE_ID])
        self.assertEqual(self.hub.requests, ["/" + PERMISSIVE_ID])
        model_assets.ensure(PERMISSIVE_ID)  # verified and registered: not fetched again
        self.assertEqual(len(self.hub.requests), 1)

    def test_a_file_that_differs_from_the_pin_is_replaced_not_trusted(self):
        entries = self.fake_manifest([PERMISSIVE_ID])
        placed = self.place(PERMISSIVE_ID, entries)
        placed.write_bytes(b"corrupted")
        self.assertEqual(model_assets.ensure(PERMISSIVE_ID).read_bytes(), self.hub.bodies["/" + PERMISSIVE_ID])
        self.assertEqual(len(self.hub.requests), 1)

    def test_an_accepted_licence_lets_a_present_verified_file_through(self):
        entries = self.fake_manifest([NEEDS_ACCEPTANCE_ID])
        placed = self.place(NEEDS_ACCEPTANCE_ID, entries)
        os.environ["HYPERFUEL_ASSETS_ACCEPT"] = "gvhmr-research-non-profit"
        self.assertEqual(model_assets.ensure(NEEDS_ACCEPTANCE_ID), placed)
        self.assertEqual(self.hub.requests, [])

    def test_the_foreground_model_is_placed_and_linked_into_a_separate_model_dir(self):
        entries = self.fake_manifest(OPEN_BIREFNET)
        for asset in OPEN_BIREFNET:
            self.place(asset, entries)
        model_dir = self.tmp / "my-models"
        root = download.ensure_foreground_model(model_dir)
        self.assertEqual(root, (model_dir / "birefnet").resolve())
        for name in assets.BIREFNET_FILES:
            self.assertTrue((root / name).samefile(self.tmp / "models" / "4done" / "birefnet" / name))
        self.assertEqual(assets.resolve_foreground_model(model_dir), root)
        self.assertEqual(self.hub.requests, [])
        download.ensure_foreground_model(model_dir)  # idempotent

    def test_the_default_models_junction_is_the_placed_folder_so_nothing_is_linked(self):
        entries = self.fake_manifest(OPEN_BIREFNET)
        for asset in OPEN_BIREFNET:
            self.place(asset, entries)
        placed_root = self.tmp / "models" / "4done"
        self.assertEqual(model_assets.models_root(), placed_root)
        with mock.patch.object(model_assets.os, "link") as link:
            download.ensure_foreground_model(placed_root)
        link.assert_not_called()


class LinkTests(unittest.TestCase):
    def test_a_different_file_at_the_destination_is_refused_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "placed").write_bytes(b"pinned")
            (root / "other").write_bytes(b"something else")
            with self.assertRaises(AssetError):
                model_assets.link_into(root / "placed", root / "other")
            self.assertEqual((root / "other").read_bytes(), b"something else")

    def test_the_same_file_is_left_alone_and_a_missing_one_is_linked_with_parents(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "placed").write_bytes(b"pinned")
            os.link(root / "placed", root / "same")
            self.assertEqual(model_assets.link_into(root / "placed", root / "same"), root / "same")
            linked = model_assets.link_into(root / "placed", root / "a" / "b" / "new")
            self.assertEqual(linked.read_bytes(), b"pinned")


class ManifestTests(unittest.TestCase):
    def test_every_file_the_code_names_is_in_the_manifest_at_the_frozen_revision_with_a_real_pin(self):
        expected = {
            **{name: (assets.HF_REPO_ID, assets.HF_REVISION) for name in (*assets.MODEL_FILES, *assets.EXAMPLE_FILES)},
            **{f"birefnet/{name}": (assets.BIREFNET_REPO_ID, assets.BIREFNET_REVISION) for name in assets.BIREFNET_FILES},
        }
        self.assertEqual(set(REAL_MANIFEST) - set(expected), {model_assets.SMPLX_ID})
        for asset, (repo, revision) in expected.items():
            with self.subTest(asset=asset):
                entry = REAL_MANIFEST[asset]
                self.assertEqual((entry["source"]["type"], entry["source"]["repo"], entry["source"]["revision"]), ("hf", repo, revision))
                self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
                self.assertNotEqual(entry["sha256"], model_assets.UNPINNED)
                self.assertGreater(entry["size"], 0)
                self.assertTrue(entry["licence"]["id"])

    def test_placed_paths_keep_the_repository_layout_so_the_models_folder_and_the_gvhmr_links_do_not_change(self):
        for asset, entry in REAL_MANIFEST.items():
            with self.subTest(asset=asset):
                if entry["root"] == "models":
                    self.assertEqual(entry["path"], f"4done/{asset}" if not asset.startswith("smplx/") else "4done/body_models/smplx/SMPLX_NEUTRAL.npz")
        self.assertEqual(REAL_MANIFEST[model_assets.SMPLX_ID]["path"], "4done/" + assets.SMPLX_MODEL)

    def test_only_smplx_is_unpinned_and_it_can_never_be_open(self):
        unpinned = [a for a, e in REAL_MANIFEST.items() if e["sha256"] == model_assets.UNPINNED]
        self.assertEqual(unpinned, [model_assets.SMPLX_ID])
        licence = REAL_MANIFEST[model_assets.SMPLX_ID]["licence"]
        self.assertTrue(licence["gated"])
        self.assertIs(licence["commercial"], False)

    def test_download_py_has_no_downloader_of_its_own_left(self):
        source = (REPOSITORY / "fdanyone" / "download.py").read_text(encoding="utf-8")
        for needle in ("snapshot_download", "hf_hub_download", "urlretrieve"):
            self.assertNotIn(needle, source)
        self.assertIsNone(re.search(r"huggingface\.co/[^\s\"']+/resolve/", source))


if __name__ == "__main__":
    unittest.main()
