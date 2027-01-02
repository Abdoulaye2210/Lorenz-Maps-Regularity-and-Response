# Regularity and response for Lorenz maps

Programs and data for the paper

> Abdoulaye Thiam, **Sharp regularity of invariant densities and higher-order response for expanding Lorenz maps**, preprint, 2026. The PDF (120 pages) is on [ResearchGate](https://www.researchgate.net/publication/420240823_Sharp_regularity_of_invariant_densities_and_higher-order_response_for_expanding_Lorenz_maps).

Author: Abdoulaye Thiam, School of Mathematics and Natural Sciences, Allen University, Columbia, SC 29204, USA, athiam@allenuniversity.edu

The companion paper has its own repository, [Lorenz-Attractor-Certified-Statistics](https://github.com/Abdoulaye2210/Lorenz-Attractor-Certified-Statistics):

> Abdoulaye Thiam, **Certified Lyapunov exponent, mixing, and central limit theorem for a model of the Lorenz attractor**, preprint, 2026. The PDF (72 pages) is on [ResearchGate](https://www.researchgate.net/publication/420168792_Certified_Lyapunov_exponent_mixing_and_central_limit_theorem_for_a_model_of_the_Lorenz_attractor).

<p align="center"><img src="paper/overview.png" width="720" alt="The map f_L and its invariant density"></p>

The curves of Figure 10.1 of the paper. (a) The map $`f_L`$, fitted to the quotient map of the Lorenz equations at $`\rho = 28`$. (b) Its invariant density $`h`$, and the histogram of $`4\cdot 10^{6}`$ crossings of the plane $`z = 27`$ by an orbit of the Lorenz equations, projected along the stable leaves. The program `paper/overview.py` draws this picture.

## Abstract of the paper

We determine how smooth the invariant density of an expanding Lorenz map is, and how smoothly it depends on the map. Near its discontinuity the map behaves like a power with exponent less than one, as the quotient maps of geometric Lorenz flows do, so its derivative blows up. The weight of the transfer operator vanishes there, so the ends of the branches create weak singularities of the density and no jumps. We prove that the density has exactly as many integrable derivatives as the reciprocal of the exponent, fractions included, and find its sharp Hölder and Besov regularity. The obstruction is a family of one-sided singularities carried along the orbits of the endpoints, with explicit, exponentially decaying amplitudes. As an integrable function, the density is differentiable in the parameter under every smooth perturbation of a mixing map in this class, even when the images of the endpoints move or the exponent changes, and we give a formula for its derivative. For maps of bounded derivative, moving these images destroys differentiability in general. The density has Taylor expansions in the parameter of every order below the reciprocal, which is also the exponent of the remainder, up to a logarithm. This is optimal when an endpoint orbit moves and the reciprocal is not an integer, and the logarithm cannot be omitted in general. The Lyapunov exponent and averages of bounded observables have expansions of the same order, and the variance in the central limit theorem is differentiable. We test the theorems on the explicit map of the companion paper, which reproduces the quotient map of the Lorenz equations and whose Lyapunov exponent and other statistics are enclosed there with proved error bounds. For this map the expansion has order four. The predicted dependence of the largest Lyapunov exponent on the Rayleigh number, to first and second order, agrees with long simulations.

## The paper in short

The invariant density of an expanding Lorenz map has exactly as many integrable derivatives as the reciprocal $`1/\alpha`$ of the exponent of the map at its discontinuity, fractions included. Along a smooth family of mixing maps the density and the Lyapunov exponent have Taylor expansions in the parameter of every order below $`1/\alpha`$, even when the images of the endpoints move or the exponent changes. The theorems are tested on the explicit map $`f_L`$, for which the expansion has order four.

The theorems (Sections 2 to 9 and Appendices B and C) do not depend on any computation. This repository contains what is used for the numerical part, Section 10 and Appendices D, E and F. Three kinds of numbers appear there, and only the first kind is proved:

1. Certified bounds (interval arithmetic): the constants of Table D.1, the bound $`\Theta = g(1)`$, the enclosure of $`G'(0)`$, and the bounds quoted from the companion paper.
2. Floating point solutions of discretised problems: all derivatives in the parameter, the correlations and the variance.
3. Monte Carlo estimates from simulations of the Lorenz flow.

## Contents

| Folder | Contents |
|---|---|
| `adapted_mesh/` | The programs behind Section 10 and most of Appendix E: solver on the mesh adapted to the orbit of 1, data, figures, tables |
| `splines/`, `splines_results/` | The older programs with splines on uniform grids and with interval arithmetic, and their saved results (Appendix D, Appendix E.1, Tables E.1 and E.2) |
| `model/` | `model.json`: Chebyshev coefficients of the map $`f_L`$, the roof $`r_L`$ and the observable $`Z_L`$ (Table F.1); `model_np.py`: evaluation of these functions |
| `flow/` | C programs for the Lorenz equations: `quotp.c` (quotient map at a given Rayleigh number), `lstatsp.c` (simulations with the Runge-Kutta method), `leafp.h` (shared code), `grid.txt` (the 1401 points s at which the quotient map is computed) |
| `data/quotient/` | Quotient maps at $`\rho`$ = 27.5, 27.75, 28, 28.25, 28.5 (`q_*`, `q8_*`) and at 27.98, 27.99, 28.01, 28.02 (`qd_*`), output of `quotp`, with the logs that record the first crossing of the unstable manifold; `test_points_28.txt`: 400 further points at $`\rho = 28`$ |
| `data/simulation/` | Simulations with the Runge-Kutta method at $`\rho = 27.5`$ and 28.5 (two runs of 1000 batches each); `rho28/` holds the 3200 batches at $`\rho = 28`$ with step $`5\cdot 10^{-4}`$ and the run of 1000 batches with step $`10^{-3}`$ |
| `data/simulation_taylor/` | Simulations with the Taylor method at five values of $`\rho`$ (Table 10.5): one file for each $`\rho`$, one row for each batch of 15000 time units, columns: largest Lyapunov exponent, mean of $`z`$ |
| `data/density/` | `w_1048576.bin`: the piecewise linear density of $`f_L`$ on $`2^{20}`$ cells from the companion paper (1048577 little-endian doubles, nodes -1 to 1); `certified.json`: its certified error bounds and the certified constants quoted in Section 10.1 and Appendix D |
| `paper/` | The figures of the paper (`figs/`, one PDF file for each panel), its tables (`tab_*.tex`) and the numbers used in the text (`nums*.tex`), as written by the programs. The manuscript itself is not included; its PDF is on [ResearchGate](https://www.researchgate.net/publication/420240823_Sharp_regularity_of_invariant_densities_and_higher-order_response_for_expanding_Lorenz_maps). |

## Figures and tables

All figures are drawn by `adapted_mesh/make_figures.py` from files in `adapted_mesh/data/`.

| Figure | Panels in `paper/figs/` | Data in `adapted_mesh/data/` |
|---|---|---|
| 10.1 | `model_a`, `model_b` | `model.npz`, `hist.npz` |
| 10.2 | `endpoint_a`, `endpoint_b` | `endpoint.npz` |
| 10.3 | `orbitsing_a`, `orbitsing_b` | `orbitsing.npz` |
| 10.4 | `derivs_A1` to `derivs_B3` | `derivs.npz` |
| 10.5 | `taylor_A`, `taylor_B` | `taylor.npz`, `norms.npz` |
| 10.6 | `cusps_a`, `cusps_b` | `cusps.npz` |
| 10.7 | `local_a`, `local_b` | `local.npz`, `special.npz` |
| 10.8 | `orders_a` to `orders_d` | `remainder.json` |
| 10.9 | `lamfour_a`, `lamfour_b` | `lamfour.npz`, `steps.npz` |
| 10.10 | `corr_a`, `corr_b` | `corr.npz` |
| 10.11 | `rho_a` to `rho_d` | `rho.npz` |
| E.1 | `branches` | `branches.npz` |
| E.2 | `steps_a`, `steps_b` | `steps.npz` |
| F.1 | `section` | `section.npz` |
| F.2 | `fit_a`, `fit_b`, `fit_c` | `fit.npz` |

| Table | File in `paper/` | Written by |
|---|---|---|
| 10.1, 10.2, 10.3 | `tab_dens`, `tab_derivs`, `tab_orders` | `adapted_mesh/make_tables.py` |
| 10.4 | `tab_var` | `adapted_mesh/make_tables.py`; the values with splines come from `splines/corr3.py` |
| 10.5, 10.6 | `tab_rho`, `tab_rhoderiv` | `adapted_mesh/simulations.py` and `make_tables.py`, from `data/simulation_taylor/` |
| D.1 | `tab_const` | `splines/check_constants.py`, `splines/table_constants.py` |
| E.1, E.2 | `tab_densspl`, `tab_derivsspl` | results of `splines/exact_resp.py` in `splines_results/exact_resp.json` |
| E.3, E.4, E.5 | `tab_quotients`, `tab_alpha`, `tab_budget` | `adapted_mesh/make_tables.py` |
| F.1, F.2 | `tab_coeffs`, `tab_compare` | `adapted_mesh/make_tables.py` |

## How to repeat the computations

Install the Python packages with `pip install -r requirements.txt`. The saved files in `adapted_mesh/data/` are those used in the paper, so the figures and tables can also be made without the long computations.

```
cd adapted_mesh
gcc -O3 -march=native -ffast-math -o crossings crossings.c -lm
gcc -O3 -march=native -ffast-math -o leafcoord leafcoord.c -lm
gcc -O3 -march=native -o lorenz_taylor lorenz_taylor.c -lm
python3 compute_data.py          (about half an hour on one core)
python3 simulations.py
python3 make_tables.py
python3 make_figures.py
python3 independent_check.py
python3 check_figures.py
python3 check_formulas.py
```

1. `orbitmesh.py`: the solver of Section 10.2. The mesh contains the points of the orbit of 1 and is graded towards them; the unknowns are all mixed derivatives in $`\varepsilon`$ and $`y`$ of total order at most four. A small C kernel is compiled at the first call (gcc is needed).
2. `flmodel.py`: the model map $`f_L`$, the families (A) and (B), averages and their derivatives, $`L^1`$ norms. `rho_family.py`: the models at five Rayleigh numbers and the family that interpolates them. `first_order.py`: distribution functions for exponents $`\alpha \ge 1/2`$ (Table E.4). `remainder_size.py`, `periodic_case.py`: the size of the remainder and the coefficients (10.3) and (10.4).
3. `compute_data.py`: computes the files in `data/`. `python3 compute_data.py` computes all parts except the two long ones; `python3 compute_data.py base taylor` computes only the parts named. The part `lamfour` (Figure 10.9) takes about two hours on one core. The part `hist` (Figure 10.1(b)) needs the programs `crossings` and `leafcoord`.
4. `simulations.py`: means and standard errors of the simulations and the comparison with the models (Tables 10.5 and 10.6).
5. `make_figures.py` with `plotstyle.py`: all figures of the paper, written to `adapted_mesh/figs/` (LaTeX is needed for the labels). `make_tables.py`: the tables, written to `adapted_mesh/tables/`.
6. `independent_check.py`: a second computation of the density, of its first two parameter derivatives and of the correlation functions with a program of its own (piecewise linear functions); it prints the differences from the saved data.
7. `check_figures.py`: compares every plotted curve and point with the tables and with computations that do not use the solver (about three minutes).
8. `check_formulas.py`: symbolic and numerical tests of formulas in the proofs. They are a check against misprints; no proof uses them.
9. `check_numbers.py PAPER.tex`: compares the numbers quoted in the text of the paper with the data. It needs the LaTeX source of the paper.
10. `lorenz_taylor.c`: the Lorenz equations and their linearisation, Taylor method of order 12 (usage: `lorenz_taylor RHO BATCHES TIME SEED`). `crossings.c`: crossings of the plane $`z = 27`$. `leafcoord.c`: the leaf coordinate of points of this plane. `leaves.txt`: the stable leaves of Figure F.1.

### splines

These programs were used for an earlier version of the numerical section. The paper keeps their results as an independent check in Appendix E.1, and the certified constants of Table D.1 come from here. `run_all.sh` runs them in the right order (about half an hour on two cores).

1. `check_constants.py`: certified bounds for the constants of Proposition 3.4 and for the norms of $`h^{(k)}`$, $`k = 2, 3, 4`$, in ball arithmetic (python-flint), and the certified enclosure of the constant $`\kappa`$ of Section 10.3; `table_constants.py` writes them into Table D.1. `constants.py`, `constants_sep.py`: an earlier program for the same constants with the interval arithmetic of mpmath, which gives larger bounds (Appendix D quotes them). `certify_theta.py`: certified check that $`\sup\,g = g(1)`$. `endpoint.py`: the constant $`\kappa`$ in floating point.
2. `lorenzmap.py`, `lorenzmap2.py`, `colloc5.py`: collocation with piecewise linear functions, cubic and quintic splines. `exact_ops.py`: exact parameter derivatives of the discretised operator. `resp3_common.py`: the map $`f_L`$ and the families (A) and (B).
3. `exact_resp.py`: response to fourth order (Tables E.1 and E.2). `resp3.py`: differences, and the response of order three with differenced operators. `resp2.py`: piecewise linear collocation. `endpoint_derivs.py`, `cusps.py`, `taylor_rem.py`, `local_structure.py`, `stepsize.py`, `stepsize_refine.py`, `corr3.py`, `gap.py`, `h4norm.py`, `orbit_speed.py`, `alpha_exp.py`: the same quantities as in Section 10 and Appendix E on uniform grids. `order_log.c`, `order_log.py`: the size of the remainder with the distribution function. `compare_adapted.py`: the third derivative of the density with cubic and quintic splines against the adapted mesh.
4. `rho3.py`, `rho_exact.py`, `rho_velocity.py`, `rho_models.py`, `extras.py`: the dependence on the Rayleigh number and the sensitivity to the degree of the fit. `simstats.py`: the simulations with the Runge-Kutta method.

### flow

```
gcc -O3 -march=native -o quotp quotp.c -lm
gcc -O3 -march=native -o lstatsp lstatsp.c -lm
./quotp RHO grid.txt NRET > q.txt 2> q.log
./lstatsp STEP BATCHES RETURNS_PER_BATCH SEED RHO > sim.txt
```

The quotient maps at $`\rho = 27.5`$ and 28.5 were computed with NRET = 8, those at 27.75, 28 and 28.25 with NRET = 5, and those at 27.98, 27.99, 28.01 and 28.02 with NRET = 4. The Runge-Kutta simulations used 20000 returns per batch; each batch line gives the mean return time, the largest Lyapunov exponent and the time average of $`z`$.

## Software

The results were computed on Linux (x86-64) with Python 3.13, NumPy 2.5, SciPy 1.18, Matplotlib 3.11, mpmath 1.3, SymPy 1.14, python-flint 0.9 and gcc 13.3. The figures need TeX Live 2023 or later. The solver uses the 80-bit extended precision of x86 processors (`numpy.longdouble`).

## How to cite

Please cite the paper, and this repository if you use the programs or the data.

```bibtex
@misc{Thiam2026Regularity,
  author = {Thiam, Abdoulaye},
  title  = {Sharp regularity of invariant densities and higher-order response for expanding
            {L}orenz maps},
  year   = {2026},
  note   = {Preprint},
  url    = {https://www.researchgate.net/publication/420240823}
}

@misc{Thiam2026RegularityCode,
  author       = {Thiam, Abdoulaye},
  title        = {Regularity and response for {L}orenz maps: programs and data},
  year         = {2026},
  howpublished = {\url{https://github.com/Abdoulaye2210/Lorenz-Maps-Regularity-and-Response}}
}
```

## Licence

© 2026 Abdoulaye Thiam. The programs, the data, the tables and the figures of this repository are under the [Creative Commons Attribution 4.0 International license](https://creativecommons.org/licenses/by/4.0/) (CC BY 4.0), see the file `LICENSE`. Everybody may use, change and share them, on the condition that the author is named.
