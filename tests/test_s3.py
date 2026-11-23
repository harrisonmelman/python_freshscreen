"""Builds the baseline scenes from S3 instead of the local freshscreen library.

Uses the same cases and baselines as test_scenes.py, so a pass means process_one_image_from_s3
produces exactly what process_one_image produced from local files. Needs network access and an
rclone remote for the dataset bucket (see DATA_REMOTE in freshscreen/config.py). Small n5 pyramid
levels are cached in CACHE_DIR, so only the first run downloads anything.

Run from anywhere:
    python tests/test_s3.py
"""
import os
import shutil
import sys
import tempfile
import unittest

TESTS_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.dirname(TESTS_DIR))
import prototype_write_neuroglancer_scene_json as scene_writer
from freshscreen.config import RCLONE
from test_scenes import CASES, LABEL_PRECOMPUTED, read_display_json


@unittest.skipUnless(shutil.which(RCLONE) or os.path.exists(RCLONE), f"rclone not found: {RCLONE}")
class S3SceneBaselineTests(unittest.TestCase):
    maxDiff = None

    def test_s3_scenes_match_baselines(self):
        for name, case in CASES.items():
            if name == "color_with_dwi_nhdr":
                # that case records the old dwi-nhdr workaround for color files. from S3, every color
                # volume is read with its own nhdr, which is the gqi_color case
                continue
            with self.subTest(name), tempfile.TemporaryDirectory() as temp_dir:
                n5_name = os.path.basename(case["n5_filepath"])
                scene_writer.process_one_image_from_s3(
                    n5_name, LABEL_PRECOMPUTED, temp_dir,
                    is_stereotaxic=case["is_stereotaxic"],
                    overlay_layers=case.get("overlay_layers"),
                    color_overlay=case.get("color_overlay"),
                )
                output = read_display_json(f"{temp_dir}/{n5_name}.json")
                self.assertEqual(output, read_display_json(f"{TESTS_DIR}/baseline/{name}.json"))


if __name__ == "__main__":
    unittest.main()
