# Sleep-Stage Transitions as Landau-Ginzburg Phenomenology — Supplementary Software

Reproduces the figures and numerical statements in the manuscript. All quantities
are dimensionless; Δt = 0.01 and the gradient/relaxation coefficients are unity by
choice of units.

## What each command reproduces
- `python figure1.py` — **Figure 1** (`media/image1.png`): the two-row potential
  families and bifurcation diagrams (solid = stable, dashed = unstable branches;
  cusp fold spinodals at h ≈ ±0.385). Seconds.
- `python simulation_figures.py` — **Figure 3** (`media/image3.png`) and the
  Table IV parameters (`params.json`): hysteresis, critical slowing at
  autocorrelation lag ℓ = 2, correlation length (five conditions), and onset
  exponents (measured 0.58 / 0.26). Typically 1-5 min; dominated by
  trajectory generation and longer on constrained CPUs.
- `python model_recovery.py` — **Figure 4** (`media/image4.png`) and
  `recovery.json`: the six-archetype signature-separability confusion matrices
  (5-fold cross-validation and shifted-noise held-out), 0.49 / 0.50 against a
  nominal balanced-class baseline of 1/6 (approx 0.17). Typically 2-10 min
  depending on CPU and BLAS/scikit-learn build; per-archetype progress is
  printed to stdout.

(`media/image2.png` is the schematic taxonomy figure, and `media/image5.png` the
validation-pipeline schematic; neither is produced by these scripts.)

## Seed sensitivity (reduced design)
- `python seed_uncertainty.py` — a **reduced-design** seed-sensitivity analysis
  (`seeds.json`). It recomputes the exponents, correlation lengths, and
  separability accuracy across independent master seeds at *smaller* sample sizes
  than the main scripts, to show seed-to-seed stability. It is **not** an exact
  rerun of the reported experiment; the reported point values come from
  `simulation_figures.py` and `model_recovery.py`. A precomputed `seeds.json`
  (and `params.json` / `recovery.json`) is provided in `expected_outputs/`.

## Requirements and reproducibility check
Python 3.11+ and the pinned packages in `requirements.txt`:
```
pip install -r requirements.txt
```
From a clean directory: install from `requirements.txt`, run each command above,
and compare `params.json` / `recovery.json` / `seeds.json` and the emitted PNGs
against `expected_outputs/` and the manuscript's reported numbers. Scripts are
deterministic (fixed seeds) and create their own `media/` directory.

**Threads.** The scripts set the BLAS/OpenMP thread count to 1 by default
(`OMP_NUM_THREADS`, etc.), because default multithreading can make them run
many times slower on some builds; the setting is applied with `setdefault`, so
you can override it in the environment. Thread count does not change the
(deterministic) results.

**Reference environment.** The reported numbers use the pinned versions above (NumPy 2.4.4, SciPy
1.17.1, scikit-learn 1.8.0, Matplotlib 3.10.8) on Python 3.11+ (x86-64 Linux;
verified on 3.12). The NumPy PCG64 bit-stream is stable across versions, so the numerical
results reproduce on other platforms; only minor figure-rendering details may differ.

## Expected values (for comparison)
A faithful run should reproduce, to rounding:
- onset exponents: 0.58 (ordinary, $b>0$) and 0.26 (tricritical, $b=0$);
- spatial correlation length, measured vs predicted:
  [1.98, 2.47, 2.92, 3.44, 3.73] vs [2.00, 2.36, 2.89, 3.54, 4.08];
- signature-separability accuracy: 0.49 (5-fold CV) and 0.50 (shifted-noise
  held-out), against a balanced-class baseline of 1/6 (approx 0.17);
- cusp spinodal fields h approx +/-0.385.
These are emitted to `params.json` / `recovery.json` and printed to stdout.
Runs are deterministic (fixed NumPy PCG64 seeds), so the PCG64 bit-stream is
stable across NumPy versions; small figure-rendering differences across
Matplotlib versions do not change the numbers.

## License
MIT (see `LICENSE`).
