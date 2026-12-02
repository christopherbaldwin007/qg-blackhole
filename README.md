# Quantum-corrected black holes: geometry, orbits, light and evaporation

Python project modelling a Planck-scale primordial black hole with a regular metric derived from
the running Newton coupling of asymptotically safe gravity (Hayward-type closure of Bonanno–Reuter).

    python run_all.py      # ~5 s: validation, 9 studies, figures/, results.json
    cd paper && pdflatex qg_blackhole.tex   # (run twice)

- `geometry.py`  metric-agnostic Christoffel / Riemann / Ricci / Kretschmann / geodesic engine
- `spacetime.py` model + full Bonanno–Reuter metric, closed-form geometry, orbits, thermodynamics
- `run_all.py`   validation and all studies
- `PROMPT.md`    the project spec
- `paper/`       full write-up with derivations

Libraries: numpy, scipy, matplotlib.
