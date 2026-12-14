"""Render dust trajectories directly from the default RK4 run with Skia and FFmpeg."""
from __future__ import annotations

import argparse
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from matplotlib import font_manager
import numpy as np
import skia

from simulate_dust import Params, run

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 840, 560
UNIT = 84
INK, TEXT = 0xFF000000, 0xFFDAE6EE
ICE, AMBER = 0xFF89DBFF, 0xFFFFB274
# The two star identities are independent of the dust outcome colors.
PRIMARY_STAR, SECONDARY_STAR = 0xFFF8F8FF, 0xFFCC79FF
FACE = skia.Typeface.MakeFromFile(font_manager.findfont("DejaVu Sans"))


def trajectories():
    """Keep the checked-in data intact. Verify the denser replay against it."""
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "dense.npz"
        run(replace(Params(), save_every=1), path)
        with np.load(ROOT / "outputs/sim_results.npz") as ref, np.load(path) as data:
            for key in ("dt", "steps", "D", "max_radius", "seed", "r0",
                        "escaped_at_step", "survived"):
                np.testing.assert_array_equal(data[key], ref[key], err_msg=key)
            arrays = []
            for key in ("history_pos", "history_star1_pos", "history_star2_pos"):
                values = data[key]
                np.testing.assert_allclose(values[ref["history_steps"]], ref[key],
                                           atol=1e-10, rtol=1e-10, err_msg=key)
                arrays.append((values * [UNIT, -UNIT]).astype(np.float32))
            return (*arrays, data["escaped_at_step"])


def paint(color, width=1, alpha=1.0):
    p = skia.Paint(Color=color, AntiAlias=True, StrokeWidth=width,
                   StrokeCap=skia.Paint.kRound_Cap)
    p.setAlphaf(alpha)
    return p


def glow(canvas, center, radius, colors, stops):
    shader = skia.GradientShader.MakeRadial(center, radius, colors, stops)
    canvas.drawCircle(*center, radius, skia.Paint(Shader=shader, AntiAlias=True))


def star(canvas, xy, radius, color):
    center = tuple(xy)
    rgb = color & 0xFFFFFF
    glow(canvas, center, 8*radius, [0xE0000000 | rgb, 0x45000000 | rgb,
                                   0x11000000 | rgb, rgb], [0, .2, .55, 1])
    glow(canvas, center, 1.55*radius, [0xFFFFFFFF, 0xFFFFFFFF, color, rgb],
         [0, .25, .64, 1])


def points(xy):
    return list(zip(*xy.T.tolist()))


def trail(history, step, length):
    """Slide a fixed-length trail along the segments between RK4 samples."""
    index = int(step)
    fraction = step - index
    start = max(0, index - length)
    samples = history[start:index + 1]
    if fraction == 0:
        return samples
    following = history[start + 1:index + 2]
    shifted = samples + np.float32(fraction) * (following - samples)
    if index < length:
        return np.concatenate((history[:1], shifted))
    return shifted


def grains(canvas, history, ids, color):
    if not len(ids):
        return
    track = history[:, ids]
    canvas_points = points(track[-1])
    # Each fading tail follows a single grain through simulation time.
    for age, (a, b) in enumerate(zip(track[-2::-1], track[::-1])):
        weight = (1 - age / 22) ** 1.6
        pairs = np.stack([a, b], axis=1).reshape(-1, 2)
        canvas.drawPoints(skia.Canvas.kLines_PointMode, points(pairs),
                          paint(color, .65 + .45*weight, .40*weight))
    for size, opacity in [(4.4, .12), (1.9, .92)]:
        canvas.drawPoints(skia.Canvas.kPoints_PointMode, canvas_points,
                          paint(color, size, opacity))


def render(data, step, width):
    dust, primary, secondary, exits = data
    surface = skia.Surface(width, width * HEIGHT // WIDTH)
    canvas = surface.getCanvas()
    canvas.scale(width/WIDTH, width/WIDTH)
    canvas.clear(INK)
    canvas.translate(WIDTH/2, HEIGHT/2)
    ring = paint(0xFF98B5CA, 1, .42)
    ring.setStyle(skia.Paint.kStroke_Style)
    ring.setPathEffect(skia.DashPathEffect.Make([3, 6], 0))
    canvas.drawCircle(0, 0, Params.max_radius * UNIT, ring)
    tail = trail(dust, step, 22)
    # A grain disappears at its recorded crossing, even between display frames.
    outgoing = np.flatnonzero(exits > step)
    staying = np.flatnonzero(exits < 0)
    grains(canvas, tail, outgoing, AMBER)
    grains(canvas, tail, staying, ICE)
    for orbit, r, tint in [(primary, 8.5, PRIMARY_STAR), (secondary, 6, SECONDARY_STAR)]:
        track = trail(orbit, step, 60)
        for age, (a, b) in enumerate(zip(track[-2::-1], track[::-1])):
            strength = (1-age/60)**1.4
            canvas.drawLine(*a, *b, paint(tint, 2.5*strength, strength))
        star(canvas, track[-1], r, tint)

    canvas.translate(-WIDTH/2, -HEIGHT/2)
    font = skia.Font(FACE, 18)
    canvas.drawString(f"t = {step * Params.dt:.2f}", 28, 42, font, paint(TEXT))
    label = f"{len(staying) + len(outgoing):,} remaining"
    canvas.drawString(label, WIDTH-28-font.measureText(label), 42, font, paint(TEXT))
    bar = paint(TEXT, 1.3, .85)
    canvas.drawLine(30, 526, 30+UNIT, 526, bar)
    for x in (30, 30+UNIT):
        canvas.drawLine(x, 522, x, 530, bar)
    canvas.drawString("1 D", 58, 514, skia.Font(FACE, 16), paint(TEXT))

    # Dust colors describe the full simulation, even in the two-orbit preview.
    end = Params.steps * Params.dt
    legend = [(ICE, f"Inside through t = {end:g}"), (AMBER, f"Crosses by t = {end:g}")]
    left = WIDTH - 28 - max(font.measureText(text) for _, text in legend)
    for y, (color, text) in zip((501, 529), legend):
        canvas.drawCircle(left - 16, y - 6.5, 5.5, paint(color))
        canvas.drawString(text, left, y, font, paint(TEXT))
    return surface.makeImageSnapshot().toarray(colorType=skia.ColorType.kRGBA_8888_ColorType)


def export(data, target, width, fps, end, speed):
    """Pipe simulation states directly to FFmpeg at the playback rate."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fmt = target.suffix.lower()
    if fmt in {".avif", ".gif"}:
        seconds = 10 if speed is None else end / speed
        rate = fps or (60 if fmt == ".avif" else 15)
        frame_count = max(2, round(seconds * rate))
        # Include the last frame's display time in the loop.
        rate = Fraction(frame_count / seconds).limit_denominator(10000)
    else:
        rate = fps or 15
        frame_count = round(end * rate / (speed or 1)) + 1

    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
           "-pix_fmt", "rgba", "-s", f"{width}x{width*HEIGHT//WIDTH}", "-r", str(rate),
           "-i", "pipe:0"]
    if fmt == ".avif":
        # Preserve the color of narrow trails at high pixel densities.
        cmd += ["-c:v", "libaom-av1", "-cpu-used", "6", "-row-mt", "1",
                "-threads", "8", "-tiles", "2x1", "-crf", "34", "-b:v", "0",
                "-pix_fmt", "yuv444p", "-loop", "0"]
    elif fmt == ".gif":
        # GIF timestamps use centiseconds. Use a global palette to avoid flicker.
        last_delay = round(100 * seconds) - round(100 * (frame_count - 1) / rate)
        cmd += ["-filter_complex",
                "split[a][b];[a]palettegen=max_colors=80:reserve_transparent=0[p];"
                "[b][p]paletteuse=dither=none:diff_mode=rectangle",
                "-loop", "0", "-final_delay", str(max(2, last_delay))]
    else:
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16",
                "-movflags", "+faststart"]
    steps = np.linspace(0, end / Params.dt, frame_count)
    if fmt != ".avif":
        steps = np.rint(steps).astype(int)
    with subprocess.Popen(cmd + [str(target)], stdin=subprocess.PIPE) as process:
        for step in steps:
            process.stdin.write(render(data, step, width).tobytes())
        process.stdin.close()
        if process.wait():
            raise RuntimeError("FFmpeg failed to encode the animation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "figures/orbit_evolution.avif")
    parser.add_argument("--width", type=int, help="Default: 1440 for AVIF, 720 otherwise")
    parser.add_argument("--fps", type=float,
                        help="Default: 60 fps for AVIF, 15 fps otherwise")
    parser.add_argument("--end", type=float, default=6.3)
    parser.add_argument("--speed", type=float,
                        help="Model time units per second (default: 10 s loop or 1 unit/s MP4)")
    args = parser.parse_args()
    fmt = args.output.suffix.lower()
    if args.width is None:
        args.width = 1440 if fmt == ".avif" else 720
    if args.width < 300 or args.width % 6 or any(v is not None and v <= 0 for v in (args.fps, args.speed)):
        parser.error("Use width >= 300 divisible by 6, positive fps and positive speed")
    if fmt not in {".avif", ".gif", ".mp4"} or not 0 < args.end <= Params.steps*Params.dt:
        parser.error("Choose .avif, .gif or .mp4 and an end time in (0, 40]")
    export(trajectories(), args.output, args.width, args.fps, args.end, args.speed)
