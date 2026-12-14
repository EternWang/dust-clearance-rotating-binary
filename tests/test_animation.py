"""Check the HD loop and its GIF fallback as served in the README."""

from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
import unittest

from PIL import Image, ImageSequence


FIGURES = Path(__file__).resolve().parents[1] / "figures"


class AnimationTest(unittest.TestCase):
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
        self.assertEqual(int(video["nb_frames"]), 316)
        self.assertEqual(Fraction(video["avg_frame_rate"]), Fraction(316, 10))
        self.assertAlmostEqual(float(video["duration"]), 10.0)

    def test_gif_loop(self):
        with Image.open(FIGURES / "orbit_evolution.gif") as gif:
            self.assertEqual(gif.info["loop"], 0)
            delays = [frame.info["duration"] for frame in ImageSequence.Iterator(gif)]
        self.assertGreater(len(delays), 1)
        self.assertEqual(sum(delays), 10_000)
        self.assertLessEqual(max(delays) - min(delays), 10)  # GIF rounds to 10 ms.
