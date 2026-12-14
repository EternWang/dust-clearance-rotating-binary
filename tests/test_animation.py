"""Check the animation that readers see, including the final GIF frame delay."""

from pathlib import Path
import unittest

from PIL import Image, ImageSequence


PREVIEW = Path(__file__).resolve().parents[1] / "figures/orbit_evolution.gif"


class AnimationTest(unittest.TestCase):
    def test_readme_loop(self):
        with Image.open(PREVIEW) as gif:
            self.assertEqual(gif.info["loop"], 0)
            delays = [frame.info["duration"] for frame in ImageSequence.Iterator(gif)]
        self.assertGreater(len(delays), 1)
        self.assertEqual(sum(delays), 10_000)
        self.assertLessEqual(max(delays) - min(delays), 10)  # GIF rounds to 10 ms.
