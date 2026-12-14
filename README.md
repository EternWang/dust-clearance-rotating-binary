# Dust around a rotating binary

In just over two orbits, 936 of the 2,000 dust grains cross the dashed circle.
Its radius is three times the distance *D* between the two stars.

<picture>
  <source type="image/avif" srcset="figures/orbit_evolution.avif">
  <img src="figures/orbit_evolution.gif" width="720" alt="Two stars orbit their common center as a disk of dust fans into curved streams. At t = 6.30, 1,064 grains have yet to cross the boundary.">
</picture>

The loop plays two orbits in 10 seconds. The clock in the upper left shows
simulation time, from *t* = 0 to *t* = 6.30.

The star colors distinguish the two bodies. Dust color records each grain’s
fate through *t* = 40. Blue grains stay inside. Orange grains disappear at
their first crossing. Of the 1,064 grains still visible when the loop ends,
585 are orange and cross later.

[Full animation (MP4)](https://raw.githubusercontent.com/EternWang/dust-clearance-rotating-binary/main/figures/orbit_evolution.mp4) · [Simulation](src/simulate_dust.py) · [Course report](report/final_project_129_updated.pdf)

## Time-step sensitivity

In the original run, 354 of the 479 remaining grains ended up almost exactly
on top of the smaller star. How much of that clustering depends on the time
step? The six runs below start from identical positions and velocities.

<img src="figures/clearance_history.svg" width="398" alt="The finest and coarsest runs switch order near time 20."> <img src="figures/timestep_check.svg" width="398" alt="The six runs retain 479, 757, 543, 368, 330 and 337 grains, of which 354, 592, 299, 24, 9 and 13 finish near a star.">

**(a)** The finest run initially retains more grains than the original run
(*h*₀ = 0.02). The curves cross near *t* = 20. By *t* = 40, the finest run
retains 142 fewer grains.

**(b)** Each step to the right halves the time step. The two finest runs
retain 330 and 337 grains. Only 9 and 13 of those grains, respectively,
finish within 0.05 *D* of either star.

[Time series](outputs/remaining_over_time.csv) · [Final counts](outputs/timestep_check.csv)

## The experiment

One star has three times the mass of the other. A fourth-order Runge–Kutta
integrator advances the stars and the grains together. The grains feel both
stars but exert no force on them or on one another. Gravity is softened within
0.05 *D* of each star. Initial grain radii range from 0.5 to 2 *D*.

The animation and [radial profiles](figures/instability_diagnostics.png) use
the original step of 0.02 and seed 42. Two neighboring bins, centered at
1.71 and 1.75 *D*, lost all 101 of their grains. A crossing can be temporary. Of the
1,521 grains that crossed, 144 were [back inside at the end](figures/final_positions_rotating_frame.png).

## Reproduce the figures

With Python 3.12, run the following from the repository root.

```bash
python -m pip install -r requirements.txt
python src/simulate_dust.py
python src/make_figures.py
python src/check_timestep.py
python -m unittest discover -s tests
```

To redraw the comparison from the CSV files without rerunning the simulations,
use `python src/check_timestep.py --plot-only`.

The [archived run](outputs/sim_results.npz) stores every twentieth step.
The animation script reruns the model and checks all 101 stored snapshots
and every first-crossing time before rendering. For the 1440 × 960, 60 fps
preview, the renderer linearly interpolates each position between consecutive
RK4 steps. The particle count uses the original crossing times. Browsers
without AVIF support use the 15 fps GIF.

Use FFmpeg with the animated AVIF muxer and libaom-av1, plus the Python
bindings for Skia.

```bash
python -m pip install skia-python==144.1
python src/make_animation.py
python src/make_animation.py --output figures/orbit_evolution.gif
python src/make_animation.py --output full.mp4 --width 1512 --fps 30 --end 40 --speed 1.25
ffmpeg -i full.mp4 -vf scale=1080:720 -c:v libx264 -crf 21 -movflags +faststart figures/orbit_evolution.mp4
```

Hongyu Wang · UCSB Physics · Course instructor David Berenstein
