"""Create figures and derived analysis products for the dust simulation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
NPZ_PATH = REPO_ROOT / "outputs" / "sim_results.npz"
FIG_DIR = REPO_ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)
OUTPUT_DIR = REPO_ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def rotation_matrix(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def barycenter(star1_pos: np.ndarray, star2_pos: np.ndarray, M1: float, M2: float) -> np.ndarray:
    return (M1 * star1_pos + M2 * star2_pos) / (M1 + M2)


def to_rotating_frame(
    points: np.ndarray,
    star1_pos: np.ndarray,
    star2_pos: np.ndarray,
    M1: float,
    M2: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate coordinates so the instantaneous binary axis lies on the x-axis."""
    com = barycenter(star1_pos, star2_pos, M1, M2)
    axis = star2_pos - star1_pos
    angle = float(np.arctan2(axis[1], axis[0]))
    rotation = rotation_matrix(-angle)
    points_rot = (rotation @ (points - com).T).T
    star1_rot = rotation @ (star1_pos - com)
    star2_rot = rotation @ (star2_pos - com)
    return points_rot, star1_rot, star2_rot


def radial_diagnostics(
    r0: np.ndarray,
    survived: np.ndarray,
    escaped_at_step: np.ndarray,
    dt: float,
    n_bins: int = 40,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return binned survival and escape-time diagnostics."""
    bins = np.linspace(r0.min(), r0.max(), n_bins)
    centers = 0.5 * (bins[:-1] + bins[1:])
    # Include the largest radius in the final interval, as in np.histogram.
    idx = np.minimum(np.digitize(r0, bins), len(bins) - 1)

    survival_fraction = np.full(len(centers), np.nan)
    escaped_count = np.zeros(len(centers), dtype=int)
    median_escape_time = np.full(len(centers), np.nan)
    lower_escape_time = np.full(len(centers), np.nan)
    upper_escape_time = np.full(len(centers), np.nan)

    escape_time = np.where(escaped_at_step >= 0, escaped_at_step * dt, np.nan)

    for b in range(1, len(bins)):
        mask = idx == b
        if not np.any(mask):
            continue

        survival_fraction[b - 1] = survived[mask].mean()

        escaped_times = escape_time[mask & ~survived]
        escaped_times = escaped_times[np.isfinite(escaped_times)]
        escaped_count[b - 1] = len(escaped_times)
        if len(escaped_times) == 0:
            continue

        median_escape_time[b - 1] = float(np.median(escaped_times))
        lower_escape_time[b - 1] = float(np.percentile(escaped_times, 25))
        upper_escape_time[b - 1] = float(np.percentile(escaped_times, 75))

    return (
        centers,
        survival_fraction,
        escaped_count,
        median_escape_time,
        np.column_stack([lower_escape_time, upper_escape_time]),
    )


def write_analysis_products(
    centers: np.ndarray,
    survival_fraction: np.ndarray,
    escaped_count: np.ndarray,
    median_escape_time: np.ndarray,
    escape_band: np.ndarray,
    survived: np.ndarray,
    escaped_at_step: np.ndarray,
    dt: float,
    M1: float,
    M2: float,
    binary_separation: np.ndarray,
) -> None:
    """Write CSV and JSON summaries for downstream use in README/reporting."""
    csv_path = OUTPUT_DIR / "radial_diagnostics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "initial_radius_center",
                "survival_fraction",
                "escaped_count",
                "median_escape_time",
                "escape_time_p25",
                "escape_time_p75",
            ]
        )
        for idx, center in enumerate(centers):
            writer.writerow(
                [
                    f"{center:.6f}",
                    (
                        f"{survival_fraction[idx]:.6f}"
                        if np.isfinite(survival_fraction[idx])
                        else ""
                    ),
                    int(escaped_count[idx]),
                    (
                        f"{median_escape_time[idx]:.6f}"
                        if np.isfinite(median_escape_time[idx])
                        else ""
                    ),
                    (
                        f"{escape_band[idx, 0]:.6f}"
                        if np.isfinite(escape_band[idx, 0])
                        else ""
                    ),
                    (
                        f"{escape_band[idx, 1]:.6f}"
                        if np.isfinite(escape_band[idx, 1])
                        else ""
                    ),
                ]
            )

    finite_survival = np.isfinite(survival_fraction)
    min_index = int(np.nanargmin(survival_fraction)) if np.any(finite_survival) else None

    escaped_times = escaped_at_step[escaped_at_step >= 0] * dt
    summary = {
        "mass_ratio_M1_over_M2": float(M1 / M2),
        "overall_survival_fraction": float(survived.mean()),
        "escaped_fraction": float((~survived).mean()),
        "escaped_particles": int((~survived).sum()),
        "surviving_particles": int(survived.sum()),
        "mean_binary_separation": float(np.mean(binary_separation)),
        "binary_separation_std": float(np.std(binary_separation)),
        "median_escape_time": (
            float(np.median(escaped_times)) if len(escaped_times) else None
        ),
        "most_unstable_radius_center": (
            float(centers[min_index]) if min_index is not None else None
        ),
        "minimum_survival_bin_centers": (
            centers[survival_fraction == survival_fraction[min_index]].tolist()
            if min_index is not None else []
        ),
        "minimum_survival_fraction": (
            float(survival_fraction[min_index]) if min_index is not None else None
        ),
    }

    json_path = OUTPUT_DIR / "analysis_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    if not NPZ_PATH.exists():
        raise FileNotFoundError(
            f"{NPZ_PATH} not found. Run: python src/simulate_dust.py"
        )

    dat = np.load(NPZ_PATH)
    r0 = dat["r0"]
    final_pos = dat["final_pos"]
    survived = dat["survived"]
    escaped_at_step = dat["escaped_at_step"]
    history_star1_pos = dat["history_star1_pos"]
    history_star2_pos = dat["history_star2_pos"]
    final_star1_pos = dat["final_star1_pos"]
    final_star2_pos = dat["final_star2_pos"]
    t_end = float(dat["t_end"])
    dt = float(dat["dt"])

    M1 = float(dat["M1"])
    M2 = float(dat["M2"])
    max_radius = float(dat["max_radius"])
    centers, survival_fraction, escaped_count, median_escape_time, escape_band = radial_diagnostics(
        r0, survived, escaped_at_step, dt
    )
    binary_separation = np.linalg.norm(history_star2_pos - history_star1_pos, axis=1)

    write_analysis_products(
        centers,
        survival_fraction,
        escaped_count,
        median_escape_time,
        escape_band,
        survived,
        escaped_at_step,
        dt,
        M1,
        M2,
        binary_separation,
    )


    ink, blue, rust = "#263c50", "#116398", "#b14b12"
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "font.size": 12})

    def format_axis(ax):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce0e5", linewidth=.65, ls="--")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#b6c3ce")
        ax.tick_params(length=0, pad=7, colors=ink, labelsize=11)

    def plot_survival(ax):
        format_axis(ax)
        ax.plot(centers, survival_fraction, "o-", color=blue, lw=1.7, ms=4.5)
        ax.set_ylim(-.035, 1.02)
        ax.set_ylabel(f"Fraction remaining at t = {t_end:g}", labelpad=12, fontsize=12)
        ax.set_xlim(r0.min() - .01, r0.max() + .01)

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    plot_survival(ax)
    ax.set_xlabel("Initial radius (D)", labelpad=10, fontsize=12)
    fig.savefig(FIG_DIR / "survival_fraction_vs_initial_radius.png", dpi=200)
    plt.close(fig)

    fig, (upper, lower) = plt.subplots(2, 1, figsize=(8, 6.1), sharex=True,
                                       layout="constrained")
    plot_survival(upper)
    format_axis(lower)
    lower.plot(centers, median_escape_time, "o-", color=rust, lw=1.7, ms=4.5)
    lower.fill_between(centers, escape_band[:, 0], escape_band[:, 1], color="#e49656",
                       alpha=.32, lw=0, label="25th–75th percentiles")
    lower.set_ylim(bottom=0)
    lower.set_xlabel("Initial radius (D)", labelpad=10, fontsize=12)
    lower.set_ylabel("Median first crossing time", labelpad=12, fontsize=12)
    lower.legend(loc="upper left", frameon=False, fontsize=11)
    fig.savefig(FIG_DIR / "instability_diagnostics.png", dpi=200)
    plt.close(fig)

    # Show grains that returned as well as those that never left the disk.
    pos, star1, star2 = to_rotating_frame(final_pos, final_star1_pos, final_star2_pos, M1, M2)
    returned = ~survived & (np.linalg.norm(pos, axis=1) <= max_radius)
    fig, ax = plt.subplots(figsize=(7, 6.7), layout="constrained")
    ax.add_patch(plt.Circle((0, 0), max_radius, fill=False, color="#94a8b9", ls="--"))
    for mask, color, label in [(survived, blue, "Never crossed"), (returned, rust, "Returned")]:
        ax.scatter(*pos[mask].T, s=14, color=color, edgecolors="none", alpha=.85,
                   label=f"{label} ({mask.sum()})")
    ax.scatter(*np.stack([star1, star2]).T, marker="*", s=[210, 135],
               c=ink, edgecolors="white", linewidth=.8, label="Stars")
    ax.set_title(f"Inside the boundary at t = {t_end:g}  ·  rotating frame", fontsize=14,
                 color=ink, pad=14)
    limit = 1.05 * max_radius
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal",
           xlabel="x (D)", ylabel="y (D)")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=ink)
    ax.legend(loc="upper center", frameon=False, ncol=3, bbox_to_anchor=(.5, -.075))
    fig.savefig(FIG_DIR / "final_positions_rotating_frame.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
