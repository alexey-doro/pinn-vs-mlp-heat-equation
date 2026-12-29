# Methodology

This document complements the [final report](paper/PINN_final_report.pdf). The report states the problem, the estimates
and the conclusions; this document records the protocol needed to check or repeat them.

## 1. Problem and models

`u_t = nu u_xx` on `[0, L] x [0, T]` with `u(0,t) = u(L,t) = 0`, `u(x,0) = u0(x)`; by default `L = T = 1`, `nu = 0.05`.
The exact solution is the sine series `u = sum_n c_n exp(-nu (n pi / L)^2 t) sin(n pi x / L)`, truncated at the smallest
`K` that reaches `problem.series_tol` (1e-10; 1e-9 for the parabola, whose series converges slowly).

Initial profiles: `A = sin(pi x/L)`, `B = sin(pi x/L) + 0.4 sin(3 pi x/L)`, `high_harmonic`, `parabola = x(L - x)`, or a
custom expression read by a restricted parser.

Both models are the same network, `(x, t) -> 32 -> 32 -> 32 -> u` with `tanh` (2241 parameters), Xavier-uniform weights and
zero biases. For a given seed they receive identical data, noise and initial weights. The loss is

`w_data L_data + w_ic L_IC + w_bc L_BC + w_pde L_PDE`,

each term a mean square on its own point set; `L_PDE` is the mean squared residual `u_t - nu u_xx` obtained by automatic
differentiation. MLP means `w_pde = 0`; PINN uses `w_pde = lambda`, by default 1.

## 2. Point sets

| set | default size | content | used for |
|---|---|---|---|
| P1 | N in {10, 20, 50, 200} | noisy observations inside the domain | training |
| P2 | 50 | initial condition, exact | training |
| P3 | 50 per boundary | boundary condition | training |
| P4 | 1000 | collocation points, fixed | training (PINN) |
| P5 | 100 x 100 | test grid | error metrics |
| P6 | 10000 | residual points, disjoint from P1 and P4 | residual RMS |
| P7 | 1000 | clean validation points | logged only; "oracle" record in the extensions |
| P8 | 200 | dense initial and boundary points | IC and BC errors |
| PV | 20 | noisy validation points (extensions) | early stopping, coefficient selection |
| PT | 10000 | independent test points (extensions) | additional test metric |

Each set has its own random generator seeded by the seed and a set identifier. In the `random` layout the observation sets
of a seed are nested in `N`. The `sensors` layout places `S` fixed positions `x_k = k L/(S+1)` and `M` times
`t_j = j T / M`; nesting does not hold there.

## 3. Training protocol

Full-batch Adam, 20000 steps, learning rate decayed by a cosine from 1e-3 to 1e-5, float32, CPU, one thread per training.
The final model is evaluated; no step is chosen on test data.

**Choice of the protocol.** It was fixed on pilot trainings with one seed. A first pilot (constant learning rate, 5000
steps) showed that Adam loss spikes can fall on the last step and distort the metrics, so the cosine schedule and 20000
steps were adopted. Two checks were set for the repeated pilot: the last step is not on a spike (passed), and the training
loss of the data-free model changes by less than 5 % over the last 20 % of steps (failed: 15.5 %). The second criterion was
dropped after the failure, because a loss of order 1e-6 keeps decreasing while the learning rate decays. The sensitivity to
the number of steps was then measured separately (experiment E-S, 5000 and 40000 steps). Results therefore refer to a fixed
optimisation budget, not to converged minima.

Pilot and superseded trainings are not part of this repository; they enter no table or figure. The run registries still
list them.

## 4. Metrics

On P5: RMSE, maximal error, relative L2 error `||u_theta - u*|| / ||u*||`. On P6: RMS of the residual (also computed for
the MLP). On P8: RMSE of the initial and boundary conditions. E5 reports the same metrics for `t <= 0.5` and `t > 0.5`.
Aggregates are means and standard deviations over seeds, with paired comparisons per seed.

## 5. Experiments

### 5.1 Baseline stage (`results/baseline/`, seeds 42, 43, 44)

| id | question | runs |
|---|---|---|
| E2 | number of observations and noise, MLP against PINN | `run_004` |
| E2s | fixed sensor layout | `run_012` |
| E3 | weight of the residual term, loss ablations | `run_005`, `run_008`, `run_009` |
| E4 | high-frequency profile B | `run_011` |
| E5 | extrapolation in time, with and without late boundary data (V1, V2) | `run_006`, `run_010` |
| E7 | wrong diffusivity in the residual term | `run_013` |
| E-S | number of training steps | `run_007` |

E6 is the post-processing that evaluates the residual-based error estimate and the energy of saved models.

Regimes: **R1** is `N = 20`, `sigma = 0.05` (scarce noisy data); **R2** is `N = 200`, `sigma = 0` (ample clean data).

### 5.2 Extension stage (`results/extensions/`)

The extensions have their own implementations (`heatpinn.extensions`). With all new options off a training is identical to
a baseline training; this is tested.

| id | question | runs |
|---|---|---|
| I1 | continuation from saved weights: L-BFGS against an Adam control | `run_005`, `run_006` |
| I2 | hard constraints for initial and boundary conditions | `run_004` |
| I3 | explicit L2, AdamW and early stopping | `run_003` |
| I7 | confirmation on seeds 45-51 | `run_008` |
| I21 | one 40000-step trajectory with checkpoints | `run_007` |
| I25 | independent loss weights | `run_002` |

Post-processing of saved models (no training): I9-I10 energy balance, I11-I13 and I24 corrected error bounds, I14-I15 wrong
diffusivity, I17-I18 amplitude model, I19 gradients, I20 paired statistics, I22 sensor observability, I23 sine modes.

In combined tables `run_NNN` denotes a baseline run and `s2_run_NNN` an extension run.

**Regularisation and early stopping (I3).** L2 penalty on all parameters in the loss, or AdamW decay, with coefficients
1e-6 to 1e-2; the two scales are not comparable. Early stopping: PV every 100 steps, patience 20; training still runs to the
end and both models are stored. The coefficient is selected by mean PV loss. "Regularized MLP" is the final model with the
selected L2 coefficient; "strengthened MLP" is the selected early-stopped model. Twenty noisy validation points are a weak
selector. The "oracle" record (best step on P7) is diagnostic only.

**L-BFGS (I1).** float64, history 50, 20 inner iterations, 2000 closure calls, zero tolerances. PyTorch discards curvature
pairs with `y.s <= 1e-10`, so with losses of order 1e-9 to 1e-6 the history stays empty. The reported continuation
(`run_006`) multiplies the loss by 1e6, which does not move the minimiser; the unscaled runs (`run_005`) are kept.

**Selection of configurations.** The seeds and configurations of I7 were fixed before its runs. The loss weights of I25 were
noticed on test errors of seeds 42-44; I25 is a diagnostic sweep, not a model selection.

**Error bounds.** A bound counts as violated only above a numerical tolerance fixed before the violations were computed:
twice the maximal difference between grids of 401 and 801 nodes plus 1e-10 (`configs/analysis/post.toml`).

### 5.3 Control experiments (`results/controls/`, seeds 42, 43, 44)

Additional controls, designed after the baseline results. They are a separate set of 183 trainings and enter none of the
counts of the baseline and extension stages (303 cases, 484 comparison trainings, 734 final and early-stopped entries,
1037 audited bound entries).

| run | folder | configuration in `configs/controls/` | trainings | content |
|---|---|---|---|---|
| `run_014` | `E7_short_budget/` | `E7_short.toml` | 135 | wrong diffusivity, 5000 steps |
| `run_017` | `short_budget_controls/` | `short_controls.toml` | 30 | matched MLP and correct-nu PINN, 5000 steps |
| `run_015` | `regularized_original/` | `regularized.toml` | 6 | original L2 control |
| `run_016` | `mode24/` | `harmonic.toml` | 6 | `u0 = sin(pi x) + 0.1 sin(24 pi x)`, N = 50, sigma = 0 |
| `run_018` | `equal_time/` | `equal_time.toml` | 6 | R1, 10 s of training for each model, constant learning rate 1e-3 |

The configurations are trained with `scripts/run_baseline.py`. They use two options of `heatpinn.train` that are off by
default; with both off the training is the baseline one bit for bit.

- `train.weight_decay`: coupled weight decay of Adam.
- `train.time_budget_s`: wall-clock budget, with a constant learning rate only; validation and logging are not counted.

```
.venv/bin/python scripts/run_baseline.py --config configs/controls/regularized.toml --results-dir outputs/controls
.venv/bin/python scripts/run_baseline.py --config configs/controls/equal_time.toml --results-dir outputs/controls --workers 1
```

**Two different L2 baselines.** They are not interchangeable.

| name | runs | penalty | selection | R1 mean RMSE |
|---|---|---|---|---|
| original L2 control | controls `run_015` | Adam weight decay 1e-4, equivalent to alpha = 5e-5 in `L + alpha \|\|theta\|\|^2` | none, one value | 0.03123 |
| strengthened L2 baseline | extensions `run_003` | explicit penalty alpha = 1e-3 | on validation data | 0.02226 |

The count "9 of 20 cells" of the wrong-diffusivity comparison refers to the strengthened L2 baseline only.

**Pairing of the wrong-diffusivity comparison.** 5000 steps: `run_014` against `run_017`. 20000 steps: baseline `run_013`
against `run_005`, `run_008` and `run_009`. The data and collocation points of each pair are identical; the analysis checks
this. E-S (`run_007`) also has 5000-step R1 trainings; they are not used here and not counted twice.

**Analyses** (`scripts/controls/`, settings in `configs/analysis/controls.toml`, tables in `results/controls/tables/`):

| script | content |
|---|---|
| `interior_grid.py` | RMSE on the 9604 test nodes without t = 0, t = T, the boundaries and the training points (E2 and mode 24) |
| `mode24.py` | signed sine coefficient of mode 24 at several times, 1201 nodes |
| `reduced_models.py` | the R1 plateau: amplitude only, and amplitude with decay rate, fitted on the training objective |
| `paired_controls.py` | wrong diffusivity at both budgets, L2, equal time, mode 24; figures F21 and F22 |
| `historical_audit.py` | the earlier 126-entry audit: both bounds on 200 x 201 and 399 x 401 nodes, energy balance, float64 |
| `evidence_ledger.py` | recomputes every entry of [evidence_ledger.csv](evidence_ledger.csv) from the files |
| `export_report_figures.py` | copies the figures into `docs/paper/fig/`, see [figure_sources.md](figure_sources.md) |

The historical audit is an earlier, separate check with its own tolerance; its 126 entries (114 different weight sets) are
not added to the later audits.

**Training times.** The 20000-step times (17.5 s MLP, 65.8 s PINN in R1) were recorded with 7 parallel workers and are not a
controlled comparison. The timed trainings of `run_018` ran one after another in a single worker; the largest overshoot of the
budget was 0.0013 s. The number of updates in a fixed time depends on hardware and load.

**Environments.** All stages ran on macOS arm64 CPU with torch 2.16.0 and pandas 3.1.2.

| saved runs | Python | numpy | macOS |
|---|---|---|---|
| baseline and extensions | 3.11.9 | 2.4.6 | 27.3 |
| controls (`run_014`-`run_018`) | 3.12.16 | 2.5.5 | 27.0.1 |

No model was retrained to unify the environments. Exact agreement is required of the post-processing of saved results, not of
repeated training, and in particular not of the timed trainings. Re-evaluating stored float32 weights in the other environment
changes the error and residual metrics of the 183 control models by at most 1.2e-5 in relative terms.

**Stored files.** As in the other stages, `points.npz` is rebuilt from the point store. The step logs `log.csv` are kept for
`run_015`, `run_016` and `run_018`; those of `run_014` and `run_017` are not part of the repository (their final losses are in
`metrics.json`). These logs have an additional column `lr`, which `heatpinn.train` does not write.

## 6. Status of the hypotheses

The hypotheses of the extension stage were formulated after the baseline results.

## 7. Limitations

One linear equation, one diffusivity, smooth profiles, one architecture and one test grid. Three seeds except I7 (ten). A
fixed Adam budget; the clean-data regime is not converged. Hard initial conditions give the network `u0` everywhere, which
soft constraints do not. Training times were recorded with parallel workers and are not a controlled comparison, except the timed trainings of
`run_018`, which cover one regime only. The wrong-`nu`
PINNs were not regularised, and extrapolation was not re-tested against a strengthened MLP.

## 8. Where the numbers are

| content | location |
|---|---|
| one training | `results/<stage>/<task>/run_NNN/cases/<case>/`: `config.json`, `metrics.json`, weights, `log.csv` |
| all cases of a run | `run_NNN/metrics.csv` |
| baseline summaries (loss weighting, wrong physics, bound violations) | `results/baseline/summary/` |
| extension tables | `results/extensions/tables/`, columns in [data_dictionary.md](data_dictionary.md) |
| mode amplitudes (E4) | `results/baseline/E4_high_frequency/run_011/e4_modes.csv` |
| point sets | `results/points_store/`, rebuilt into `points.npz` on demand |
| control tables | `results/controls/tables/`, columns in [data_dictionary.md](data_dictionary.md) |
| number-by-number sources of the control claims | [evidence_ledger.csv](evidence_ledger.csv) |

Time series of the bounds and of the energy balance are not stored; `scripts/reproduce.py` regenerates them.
