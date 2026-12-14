.PHONY: all simulate figures animation timestep test

all: simulate figures

simulate:
	python src/simulate_dust.py --n_particles 2000 --steps 2000 --dt 0.02 --seed 42 --save_every 20

figures:
	python src/make_figures.py

animation:
	python src/make_animation.py

timestep:
	python src/check_timestep.py

test:
	python -m unittest discover -s tests
