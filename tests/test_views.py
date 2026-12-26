"""The one-command view tool: what it reports as missing, and which side of the person a view shows."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPOSITORY), str(REPOSITORY / "scripts")]

import views  # noqa: E402
from fdanyone import model_assets  # noqa: E402
from fdanyone.assets import BIREFNET_DIR, BIREFNET_FILES, MODEL_FILES, SMPLX_MODEL  # noqa: E402
from fdanyone.geometry.cameras import camera_ring  # noqa: E402
from fdanyone.stills import body_azimuth, sharpness  # noqa: E402


class CheckTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name) / "with space"
        self.gvhmr = self.root / "gvhmr-src"
        (self.gvhmr / "hmr4d").mkdir(parents=True)
        (self.gvhmr / "hmr4d" / "__init__.py").touch()
        self.models = self.root / "models"
        for relative in (*MODEL_FILES, *(f"{BIREFNET_DIR}/{name}" for name in BIREFNET_FILES)):
            (self.models / relative).parent.mkdir(parents=True, exist_ok=True)
            (self.models / relative).touch()

    def check(self):
        with mock.patch.object(model_assets, "ensure", return_value=None):
            return views.problems(str(self.models), str(self.gvhmr), None)

    def test_only_the_body_model_is_named_when_only_it_is_missing(self):
        found = self.check()
        self.assertEqual(len(found), 1, found)
        self.assertIn("SMPLX_NEUTRAL.npz", found[0])

    def test_nothing_is_reported_when_everything_is_there(self):
        (self.models / SMPLX_MODEL).parent.mkdir(parents=True)
        (self.models / SMPLX_MODEL).touch()
        self.assertEqual(self.check(), [])

    def test_an_unaccepted_licence_is_reported(self):
        with mock.patch.object(model_assets, "ensure", side_effect=model_assets.LicenceRefused("needs acceptance")):
            found = views.problems(str(self.models), str(self.gvhmr), None)
        self.assertIn("not accepted", found[0])

    def test_views_must_be_a_multiple_of_six(self):
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            views.parse(["--check", "--views", "8", "--model_dir", "x"])


class AzimuthTests(unittest.TestCase):
    def test_reported_azimuth_matches_the_side_the_camera_stands_on(self):
        """The person faces +z and their left is +x; the ring is built the way the skeleton stage builds it."""
        cameras = camera_ring(
            center=np.zeros(3), front_direction=np.array([0.0, 0.0, -1.0]), K=np.eye(3), image_height=1280, image_width=704
        )
        for camera in cameras:
            x, _, z = camera.position
            seen = np.degrees(np.arctan2(x, z)) % 360.0  # 0 front, 90 the person's left
            difference = abs(seen - body_azimuth(camera.yaw_degrees)) % 360.0
            self.assertLess(min(difference, 360.0 - difference), 1e-6, camera.yaw_degrees)

    def test_a_crisp_picture_scores_above_a_flat_one(self):
        flat = np.full((32, 32, 3), 100, np.uint8)
        crisp = flat.copy()
        crisp[::2] = 200
        self.assertGreater(sharpness(crisp), sharpness(flat))


if __name__ == "__main__":
    unittest.main()
