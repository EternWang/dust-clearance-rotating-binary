"""Check the HD loop and its GIF fallback as served in the README."""

from fractions import Fraction
from importlib.util import find_spec
import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

import numpy as np
from PIL import Image, ImageSequence


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
sys.path.insert(0, str(ROOT / "src"))


class AnimationTest(unittest.TestCase):
    @unittest.skipUnless(find_spec("skia"), "Install skia-python to test the renderer")
    def test_trail_between_simulation_steps(self):
        from make_animation import trail

        history = np.array([[0, 0], [4, 2], [8, 8], [10, 6]], dtype=np.float32)
        np.testing.assert_array_equal(trail(history, 0, 2), history[:1])
        np.testing.assert_allclose(trail(history, 0.25, 2), [[0, 0], [1, 0.5]])
        np.testing.assert_allclose(trail(history, 2.5, 2), [[2, 1], [6, 5], [9, 7]])
        np.testing.assert_array_equal(trail(history, 3, 2), history[-3:])

    @unittest.skipUnless(shutil.which("ffprobe"), "ffprobe required to inspect animated AVIF")
    def test_hd_loop(self):
        output = subprocess.check_output([
            "ffprobe", "-v", "error", "-show_entries",
            "stream=width,height,nb_frames,avg_frame_rate,duration", "-of", "json",
            str(FIGURES / "orbit_evolution.avif"),
        ])
        # Some builds also expose the AVIF cover image as a one-frame stream.
        video = max(json.loads(output)["streams"], key=lambda s: int(s.get("nb_frames", 0)))
        self.assertEqual((video["width"], video["height"]), (1440, 960))
        self.assertEqual(int(video["nb_frames"]), 600)
        self.assertEqual(Fraction(video["avg_frame_rate"]), 60)
        self.assertAlmostEqual(float(video["duration"]), 10.0)

    def test_gif_loop(self):
        with Image.open(FIGURES / "orbit_evolution.gif") as gif:
            self.assertEqual(gif.info["loop"], 0)
            delays = [frame.info["duration"] for frame in ImageSequence.Iterator(gif)]
        self.assertGreater(len(delays), 1)
        self.assertEqual(sum(delays), 10_000)
        self.assertLessEqual(max(delays) - min(delays), 10)  # GIF rounds to 10 ms.
