"""Repeat the same initial conditions at fixed end time with smaller RK4 steps."""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import numpy as np

from simulate_dust import Params, run


def compare(directory: Path, params: Params, refinements=(1, 2, 4, 8, 16, 32)):
    original = None
    for factor in refinements:
        p = replace(params, dt=params.dt / factor, steps=params.steps * factor,
                    save_every=0)
        path = directory / f"refinement-{factor}.npz"
        run(p, path)
        with np.load(path) as data:
            survived = data["survived"]
            if original is None:
                original = survived
            d1 = np.linalg.norm(data["final_pos"] - data["final_star1_pos"], axis=1)
            d2 = np.linalg.norm(data["final_pos"] - data["final_star2_pos"], axis=1)
            yield {
                "dt": p.dt,
                "steps": p.steps,
                "end_time": float(data["t_end"]),
                "remaining": int(survived.sum()),
                "remaining_fraction": float(survived.mean()),
                "within_softening_of_primary": int((survived & (d1 < p.softening)).sum()),
                "within_softening_of_secondary": int((survived & (d2 < p.softening)).sum()),
                "changed_from_baseline": int((original != survived).sum()),
            }


def remaining_over_time(exits, sample_steps):
    """Count grains that have never crossed, including any with no recorded exit."""
    first = np.sort(exits[exits >= 0])
    return len(exits) - np.searchsorted(first, sample_steps, side="right")


def write_history(directory, rows, target):
    """Compare the first and last integrations at exactly the same physical times."""
    times = np.linspace(0, rows[0]["end_time"], 201)
    counts = []
    for row in (rows[0], rows[-1]):
        factor = row["steps"] // rows[0]["steps"]
        steps = np.rint(times / row["dt"]).astype(int)
        np.testing.assert_allclose(steps * row["dt"], times)
        with np.load(directory / f"refinement-{factor}.npz") as data:
            counts.append(remaining_over_time(data["escaped_at_step"], steps))
    np.savetxt(target, np.column_stack((times, *counts)), delimiter=",", comments="",
               fmt=["%.1f", "%d", "%d"], header="time,baseline,finest")


def plot_comparison(rows, history, directory):
    """Pair the clearance history with a refinement study at the same end time."""
    time, base, fine = np.loadtxt(history, delimiter=",", skiprows=1, unpack=True)
    dt = np.array([float(r["dt"]) for r in rows])
    factors = np.rint(dt[0] / dt).astype(int)
    totals = np.array([int(r["remaining"]) for r in rows])
    near = np.array([int(r["within_softening_of_primary"]) +
                     int(r["within_softening_of_secondary"]) for r in rows])
    np.testing.assert_array_equal([base[-1], fine[-1]], totals[[0, -1]])
    blue, orange, gray = "#116398", "#b14b12", "#4b5560"

    style = {"svg.hashsalt": "binary-dust", "font.family": "STIXGeneral",
             "font.size": 12.5, "mathtext.fontset": "stix", "axes.edgecolor": "#34393f",
             "axes.linewidth": .7, "axes.labelcolor": "#151c23", "text.color": "#151c23",
             "xtick.color": "#34393f", "ytick.color": "#34393f"}
    with plt.rc_context(style):
        fig, (left, right) = plt.subplots(1, 2, figsize=(9.4, 3.78))
        fig.subplots_adjust(left=.09, right=.975, top=.86, bottom=.20, wspace=.25)
        for ax in (left, right):
            ax.set_axisbelow(True)
            ax.grid(color="#dce0e5", linewidth=.55, linestyle="--", dashes=(3, 3))
            ax.tick_params(length=3, width=.65, pad=4)
        left.set_title("(a)  Clearance over time", pad=9, fontsize=14)
        left.plot(time, base, c=gray, lw=1.6, ls=(0, (4, 2)), label=r"$h=h_0$")
        left.plot(time, fine, c=blue, lw=1.8, label=r"$h=h_0/32$")
        left.set(xlim=(0, 40), ylim=(0, 2100), xticks=[0, 10, 20, 30, 40],
                 yticks=[0, 500, 1000, 1500, 2000],
                 ylabel="Grains remaining", xlabel=r"Time $t$")
        left.legend(loc="upper right", frameon=False, handlelength=2,
                    handletextpad=.55, borderaxespad=.35)

        right.set_title(r"(b)  Grains remaining at $t=40$", pad=9, fontsize=14)
        right.set_xscale("log", base=2)
        right.set(xlim=(.83, 38.5), ylim=(-35, 845),
                  yticks=[0, 200, 400, 600, 800], xlabel=r"Step refinement $h_0/h$")
        right.set_xticks(factors, [str(x) for x in factors])
        right.plot(factors, totals, "o-", lw=1.7, color=blue, ms=6.5,
                   markeredgecolor="white", markeredgewidth=1)
        right.plot(factors, near, "D--", lw=1.45, color=orange, ms=5.8,
                   markeredgecolor="white", markeredgewidth=1)
        right.text(13, 457, "Total", ha="center", color=blue, fontsize=13)
        right.text(13, 134, "Near either star", ha="center", color=orange, fontsize=13)
        # Separate SVGs keep the panels legible when the README wraps on mobile.
        directory.mkdir(parents=True, exist_ok=True)
        width, height = fig.get_size_inches()
        for i, name in enumerate(("clearance_history", "timestep_check")):
            path = directory / f"{name}.svg"
            box = Bbox.from_bounds(i*width/2, 0, width/2, height)
            # Only export the artists for this panel.
            left.set_visible(i == 0)
            right.set_visible(i == 1)
            fig.savefig(path, bbox_inches=box, metadata={"Date": None})
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf-8")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true",
                        help="Redraw from the two checked-in CSV files")
    args = parser.parse_args()
    target = Path(__file__).resolve().parents[1] / "outputs" / "timestep_check.csv"
    history = target.with_name("remaining_over_time.csv")
    if not args.plot_only:
        with TemporaryDirectory() as tmp:
            rows = list(compare(Path(tmp), Params()))
            write_history(Path(tmp), rows, history)
        with target.open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with target.open(encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    plot_comparison(rows, history, target.parents[1] / "figures")
    print(target.read_text(encoding="utf-8"))
