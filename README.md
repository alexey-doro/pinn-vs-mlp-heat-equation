# Can Neural Networks Learn Physical Laws?

**A mathematical and experimental study of physics-informed neural networks for the one-dimensional heat equation**

Final team project for the university course *AI Through the Lens of Mathematics* (December 2026).

**Authors:** Lev Svetlitskiy, Alexey Dorovskiy, Maxim Zverev

**Affiliation:** [HSE University](https://www.hse.ru/en/), Russia

When does a known partial differential equation (PDE) improve neural reconstruction of a temperature field from sparse or noisy observations? We compare a standard multilayer perceptron (MLP) with a physics-informed neural network (PINN) under a controlled experimental protocol, then investigate when the physical constraint helps, when it fails, and what a small PDE residual actually guarantees.

Our results support the use of **known physics as an inductive bias**, particularly in the tested sparse, noisy-data regime. They do not establish that a neural network discovers an unknown physical law. Accurate prediction also depends on the initial and boundary conditions, the validity of the supplied physics, the balance of loss terms and the effectiveness of optimisation.

## Start here

| Resource | What it contains |
| --- | --- |
| **[Final research report (PDF)](docs/paper/PINN_final_report.pdf)** | Complete mathematical derivations, experimental results, discussion and limitations |
| **Presentation:** *When Does the Heat Equation Improve a Neural Prediction?* — [PDF slides](docs/presentation/PINN_final_slides.pdf) · [PowerPoint](docs/presentation/PINN_final_slides.pptx) · [Original animated Gamma presentation](https://gamma.app/docs/When-Does-the-Heat-Equation-Improve-a-Neural-Prediction-tgansnml75f0gqx) | Companion talk delivered during the final project defence |
| [Experimental methodology](docs/methodology.md) | Training protocol, experiment identifiers, point sets and evaluation procedures |
| [Research figures](figures/) · [Figure sources](docs/figure_sources.md) | Plots and their generating scripts and inputs |
| [Data dictionary](docs/data_dictionary.md) · [Evidence ledger](docs/evidence_ledger.csv) | Table definitions and traceable numerical claims |
| [LaTeX report source](docs/paper/PINN_final_report.tex) | Source of the final report, with its figures in [docs/paper/fig/](docs/paper/fig/) |

[Mathematical problem](#mathematical-problem) · [Main findings](#main-findings) · [Experiment design](#experiment-design) · [Limitations](#limitations) · [Repository layout](#repository-layout) · [Reproduce the results](#reproduce-the-results) · [Run experiments](#run-experiments)

## Mathematical problem

We study the one-dimensional heat equation on a finite interval with homogeneous Dirichlet boundary conditions:

```math
\begin{aligned}
\partial_t u &= \nu\,\partial_{xx}u, \qquad (x,t)\in(0,L)\times(0,T),\\
u(x,0)&=u_0(x),\\
u(0,t)&=u(L,t)=0.
\end{aligned}
```

The main experiments use $L=T=1$ and true diffusivity $`\nu^{\ast}=0.05`$. The analytical reference solution is a Fourier sine expansion:

```math
\begin{aligned}
u^{\ast}(x,t) &= \sum_{n\geq 1} c_n\exp\!\left[-\nu^{\ast}\left(\frac{n\pi}{L}\right)^2t\right]\sin\!\left(\frac{n\pi x}{L}\right),\\
c_n &= \frac{2}{L}\int_0^L u_0(x)\sin\!\left(\frac{n\pi x}{L}\right)\,dx.
\end{aligned}
```

This provides a known ground truth for evaluating reconstruction errors without relying on a numerical reference solver. The two main initial profiles are $`u_0(x)=\sin(\pi x)`$ and $`u_0(x)=\sin(\pi x)+0.4\sin(3\pi x)`$ on the unit interval.

![Exact heat-equation solution for profile A and spatial profiles at successive times](figures/baseline/summary/F2_exact_solution.png)

*Exact reference field for profile A. Diffusion progressively reduces the amplitude while the endpoint temperatures remain fixed.*

### MLP versus PINN

Both baseline models have the same architecture: two inputs $(x,t)$, three hidden layers of width 32 with `tanh` activations, and a scalar output $`u_\theta(x,t)`$ (2,241 trainable parameters). The paired runs share observations, noise and initial network weights.

The standard MLP minimises the mean-squared errors on the interior observations, sampled initial condition (IC) and sampled boundary conditions (BC). The soft PINN adds a mean-squared PDE residual:

```math
\begin{aligned}
\mathcal L_{\mathrm{MLP}}&=\mathcal L_{\mathrm{data}}+\mathcal L_{\mathrm{IC}}+\mathcal L_{\mathrm{BC}},\\
\mathcal L_{\mathrm{PINN}}&=\mathcal L_{\mathrm{MLP}}+\lambda\mathcal L_{\mathrm{PDE}},\\
\mathcal L_{\mathrm{PDE}}&=\frac{1}{N_r}\sum_{k=1}^{N_r}\left|r_\theta(x_k^{(r)},t_k^{(r)})\right|^2,\\
r_\theta&=\partial_t u_\theta-\nu\,\partial_{xx}u_\theta.
\end{aligned}
```

Coordinate derivatives are computed by automatic differentiation. The collocation points do not require temperature labels. The baseline is not an interior-data-only regressor: it receives the same IC and BC samples as the standard PINN. Setting $`\lambda=0`$ recovers the original MLP objective.

## Main findings

### 1. Known physics improves reconstruction in the tested regimes

The standard PINN ($`\lambda=1`$) achieves lower test RMSE than the original MLP in **all 24 paired comparisons** of E2 (four sample sizes, two noise levels and three seeds). The ranking persists on a restricted interior test grid that excludes the initial and final time slices, spatial boundaries and training points. These are paired, partly dependent comparisons, not 24 independent statistical trials.

![Test RMSE and paired MLP-to-PINN error ratios across sample sizes and noise levels](figures/baseline/summary/F13_error_vs_N_rmse.png)

*E2: test RMSE versus the number of observations. The upper panels show mean errors and seed-level variation; the lower panels show paired MLP/PINN RMSE ratios. A lower error bar extending below zero represents variability, not a negative individual RMSE ratio. The relative advantage is not monotone in sample size.*

To test whether the original MLP is an overly weak baseline, we also examine regularisation and early stopping. On seven new seeds (45–51), with configurations fixed before those runs, the standard PINN retains its advantage in R1 (20 noisy interior observations, $`\sigma=0.05`$):

| Reference model | Geometric mean of paired RMSE ratios (reference / PINN) | PINN wins |
| --- | ---: | ---: |
| Original MLP | 10.83 | 7/7 |
| Strengthened MLP (early-stopped AdamW) | 3.65 | 7/7 |
| Strengthened L2 baseline (validation-selected explicit penalty, $`\alpha=10^{-3}`$) | 3.52 | 7/7 |

For the last comparison, the descriptive 95% Student-$`t`$ interval is [2.42, 5.14], assuming independent, approximately normal log ratios. See [the report, Section 3.1](docs/paper/PINN_final_report.pdf) and the [seed-extension figure](figures/extensions/summary/G21_extended_seeds.png), which shows both the development and confirmation seeds.

A separate 10-second equal-training-time control also favours the standard PINN over the original MLP in R1. It is limited to one regime and does not establish a general computational advantage or equal-time superiority against strengthened baselines.

### 2. A small PDE residual is not sufficient for a correct solution

The heat equation alone does not determine the initial-boundary value solution. For instance, the identically zero field has zero PDE residual but generally fails to match the initial profile. The loss ablation (E3c) illustrates the distinction: the PDE-only model has an independently evaluated residual RMS of $`3.09\times10^{-5}`$, but a test RMSE of $0.553$. Both initial and boundary information matter.

The report derives stability estimates that remain applicable when the neural approximation satisfies boundary conditions only approximately. Let $`e=u_\theta-u^{\ast}`$, $`r=\partial_t u_\theta-\nu^{\ast}\partial_{xx}u_\theta`$, and define the linear lifting of the actual boundary errors by

```math
b(x,t)=\left(1-\frac{x}{L}\right)e(0,t)+\frac{x}{L}e(L,t).
```

Using boundary lifting, an energy inequality and Poincaré's inequality gives the dissipative estimate

```math
\begin{aligned}
\|e(t)\|_{L^2} \leq {}& e^{-\alpha t}\|e(0)-b(0)\|_{L^2}+\|b(t)\|_{L^2}\\
&+\int_0^t e^{-\alpha(t-s)}\|r(s)-\partial_s b(s)\|_{L^2}\,ds,
\end{aligned}
```

where $`\alpha=\nu^{\ast}\pi^2/L^2`$ and the norms are spatial. The estimate assumes sufficient regularity and uses continuous quantities, not just the sampled training loss.

In the expanded numerical audit of **1,037 stored weight-set entries**, the original estimate (which assumes exact boundary values) exhibits 38 resolved violations when applied to the stored approximations. None of the three boundary-corrected estimates exhibits a violation above the prescribed numerical tolerance. This is numerical validation, not a rigorous continuous certificate for each trained network. The mathematical guarantee follows from the derivation under its assumptions.

See [the report, Section 4](docs/paper/PINN_final_report.pdf) and the [illustration of the seven original E6 violations and their corrected bounds](figures/extensions/summary/G11_original_e6_violations.png). The report also analyses physical energy dissipation and sources of nonphysical energy growth.

### 3. More physics weight is not always better

![Test RMSE as a function of the PDE weight in the scarce noisy and ample clean regimes](figures/baseline/summary/F14_error_vs_lambda_rmse.png)

*E3: accuracy versus physics weight at the original fixed Adam budget. Very large weights can degrade the soft PINN, and the response differs between the two data regimes.*

The extensions distinguish several mechanisms behind this behaviour. A reduced amplitude and decay-rate model explains part of the noisy-data error plateau. Corrected, loss-scaled L-BFGS continuation after Adam substantially reduces the large-weight degradation, but does not remove that plateau. In the clean-data regime, stronger optimisation improves accuracy; stronger optimisation of the noisy unregularised MLP can instead increase test error.

Hard IC/BC constraints and independent loss weights improve some tested configurations. Hard IC supplies the entire analytical initial profile rather than its sampled values, so it is not an equal-information comparison. The rebalanced weights were identified in a diagnostic sweep of development test errors, not by independent validation. These are mechanisms and tested configurations, not universally optimal prescriptions.

See [the report, Section 5](docs/paper/PINN_final_report.pdf), the [optimiser comparison](figures/extensions/summary/G01_optimizer_comparison.png) and the [amplitude decomposition](figures/extensions/summary/G13_amplitude_decomposition.png).

### 4. An inaccurate physical model can produce an inaccurate prediction

We deliberately use an incorrect diffusivity $`\nu_m`$ in the training residual. Writing $`r_m=\partial_t u_\theta-\nu_m\partial_{xx}u_\theta`$ and $`r^{\ast}=\partial_t u_\theta-\nu^{\ast}\partial_{xx}u_\theta`$, we obtain

```math
r^{\ast}=r_m+(\nu_m-\nu^{\ast})\partial_{xx}u_\theta.
```

A low residual for the assumed equation therefore does not certify a low residual for the true equation. The analytical solution of the wrong equation gives a benchmark for model misspecification, against which the physics-only networks are compared.

![Error against the exact true field for correct and incorrect diffusivity values](figures/extensions/summary/G16_wrong_physics_error.png)

*E7: analytical wrong-equation benchmark and neural prediction errors in R1 and R2. The dashed MLP reference in this figure is the original MLP, not the strengthened L2 baseline.*

In R1 at 20,000 Adam steps, wrong-diffusivity PINNs beat the original MLP in all 20 tested $`(\nu_m,\lambda)`$ cells, but the strengthened L2 baseline in only **9 of 20** cells, comparing cell-mean RMSE over three seeds. In R2, there are no wins against the original MLP at either tested budget. The wrong-physics advantage also depends on the training budget.

See [the report, Section 6](docs/paper/PINN_final_report.pdf) and the [training-budget comparison](figures/controls/F22_E7_budget.png).

### 5. Global error metrics can conceal failed recovery

The mode-24 stress test uses the initial profile $`\sin(\pi x)+0.1\sin(24\pi x)`$ and 50 noise-free interior observations. Neither network recovers the rapidly decaying mode: the mean signed initial coefficient is 0.000613 for the MLP and 0.000290 for the PINN, compared with the exact coefficient 0.100000. Yet both have relatively low global RMSE (0.00731 and 0.00709, respectively). Rapid physical decay can make a global space-time metric insensitive to missing early-time oscillations; it does not, by itself, explain why the models fail to learn the initial mode.

The temporal extrapolation experiments also favour PINN over the original MLP in the tested settings, but must be interpreted according to whether future boundary and collocation information is supplied. They have not been repeated against strengthened MLP baselines. See [the report, Section 7](docs/paper/PINN_final_report.pdf) and the [additional controls](figures/controls/F21_controls.png).

### Assessment of the research hypotheses

| Hypothesis | Assessment in the report |
| --- | --- |
| H1 — Physics improves accuracy with scarce or noisy observations | Supported in the tested regimes, including comparisons with stronger baselines |
| H2 — The relative benefit decreases as more observations become available | Inconclusive; the sampled dependence is nonmonotone |
| H3 — Excessive PDE weight can harm accuracy | Conditionally supported; optimisation and loss reweighting substantially reduce the degradation |
| H4 — A small residual alone does not guarantee a correct solution | Established by the mathematical nonuniqueness argument and illustrated by loss ablation |

## Experiment design

The original controlled protocol uses the following settings unless an experiment specifies otherwise.

| Component | Setting |
| --- | --- |
| Interior data | $`N\in\lbrace10,20,50,200\rbrace`$; independent Gaussian noise with $`\sigma\in\lbrace0,0.05\rbrace`$; nested random subsets |
| Initial and boundary data | 50 exact IC points and 50 BC times on each endpoint |
| Physics collocation | 1,000 fixed collocation points |
| Optimisation | Full-batch Adam, 20,000 steps, cosine learning rate from $`10^{-3}`$ to $`10^{-5}`$; CPU, float32 |
| Pairing | Shared data, noise and Xavier-uniform initialisation; development seeds 42–44 |
| Evaluation | $`100\times100`$ test grid; 10,000 independent residual points; dense IC/BC diagnostics |
| R1 | Scarce noisy observations: $N=20$, $`\sigma=0.05`$ |
| R2 | Ample clean observations: $N=200$, $`\sigma=0`$ |
| Confirmation | Seven new seeds, 45–51, with configurations fixed before these runs |

### Experiment stages

| Stage | Research questions and experiments |
| --- | --- |
| [Baseline](results/baseline/) | Data size and noise (E2), sensor layout (E2s), loss weights and ablations (E3), mode recovery (E4), temporal extrapolation (E5), residual bounds and energy (E6, post-processing), incorrect diffusivity (E7), training steps (E-S) |
| [Extensions](results/extensions/) | Optimiser continuation (I1), hard constraints (I2), regularisation and early stopping (I3), confirmation seeds (I7), training-budget checkpoints (I21), independent loss weights (I25), and further mathematical post-processing |
| [Additional controls](results/controls/) | Restricted interior evaluation, original L2 control, equal training time, mode 24, reduced models, wrong diffusivity at 5,000 steps and the historical bound audit |

The original series contains 303 cases. The extension summary contains 484 comparison trainings and 734 final/early-stopped weight-set entries, not 734 independent trainings. The expanded bound audit covers 1,037 entries across the two series. The 183 additional control trainings are separate from these counts.

The extension questions were formulated after the baseline results were known. The separate extension implementations in `heatpinn.extensions` are not interchangeable with the baseline modules.

**Baseline terminology.** The original L2 control uses Adam weight decay $`10^{-4}`$ (equivalent to an explicit penalty coefficient $`\alpha=5\times10^{-5}`$). The strengthened L2 baseline uses the validation-selected explicit penalty $`\alpha=10^{-3}`$. The strengthened MLP denotes a third configuration: the selected early-stopped AdamW model. These must not be conflated.

The complete experimental protocol, run identifiers, metrics and selection procedures are documented in [methodology.md](docs/methodology.md).

## Limitations

- The evidence concerns one linear PDE, one principal diffusivity, a fixed domain, a small smooth architecture and two main initial profiles. It does not establish general PINN superiority or discovery of unknown laws.
- Most experiments use three development seeds. The seven new confirmation seeds improve the evidence for the tested configurations, not for all experimental questions. The validation set has only 20 observations, and some configurations were identified retrospectively on development test errors.
- The original comparison uses a fixed Adam budget rather than converged minima. Equal iteration counts do not imply equal computational cost. The original timing measurements were obtained with parallel workers; only the separate, limited equal-time control was controlled for training time.
- The hard initial-condition parametrisation uses additional functional information. Wrong-diffusivity PINNs were not regularised, and extrapolation was not re-tested against stronger MLP baselines.
- Finite evaluation and quadrature grids cannot certify continuous residuals or errors. Low global RMSE need not imply recovery of all Fourier modes. The reduced models explain mechanisms but are not general proofs about the full network.

See Section 8 of the [final report](docs/paper/PINN_final_report.pdf) for the full discussion.

## Repository layout

| Path | Contents |
| --- | --- |
| [`src/heatpinn/`](src/heatpinn/) | Exact solutions, point sets, models, training, metrics and suite expansion |
| [`src/heatpinn/extensions/`](src/heatpinn/extensions/) | Separate extension implementations of configuration, data, models, training and experiments |
| [`scripts/`](scripts/) | Experiment launchers and `reproduce.py`; `baseline/`, `analysis/` and `controls/` contain post-processing scripts |
| [`configs/`](configs/) | TOML experiment parameters: `default.toml`, `baseline/`, `extensions/`, `controls/`, `analysis/` |
| [`tests/`](tests/) | Automated tests for the baseline, extensions and controls |
| [`results/`](results/) | Saved runs, weights, metrics, summary tables, run registries and shared point sets |
| [`figures/`](figures/) | Summary and comparison figures; some per-run illustrations remain in the run folders |
| [`docs/`](docs/) | Report, presentation, experimental methodology, data dictionary, evidence ledger and figure sources |
| [`docs/paper/`](docs/paper/) | Final research report (PDF), LaTeX source and report figures |
| [`docs/presentation/`](docs/presentation/) | Final project presentation (PDF and PowerPoint) |
| `outputs/` | Local, generated runs and reproduction outputs; excluded from Git |

### Find the numerical evidence

| Resource | Location |
| --- | --- |
| Baseline aggregate results | [`results/baseline/summary/`](results/baseline/summary/) |
| Extension result tables | [`results/extensions/tables/`](results/extensions/tables/) |
| Additional control tables | [`results/controls/tables/`](results/controls/tables/) |
| Run registries | [`results/registry/`](results/registry/) |
| Shared point sets | [`results/points_store/`](results/points_store/) |
| Table and metric definitions | [Data dictionary](docs/data_dictionary.md) |
| Traceable numerical claims | [Evidence ledger](docs/evidence_ledger.csv) |

Each stored run contains its resolved configuration and metrics; individual cases retain their configuration, trained weights and metrics, with training logs and additional diagnostics where available. Run identifiers are preserved so that the tables, figures and report can be traced back to the saved evidence.

The `source` field in the evidence ledger retains historical references to internal working documents. Those documents are not required to check the published claims: use the `report_section`, `files`, `filter`, `aggregation`, `observed` and `command` fields to identify and reproduce the supporting evidence. The report's appendix provides an additional source map.

## Reproduce the results

The repository preserves the trained weights and numerical evidence. You can read the report and inspect the saved figures without installing Python. To check the published numerical results, use the post-processing workflow below; **retraining is not required**.

### Installation

Use Python 3.11 on CPU. The installation and verification workflow was tested on macOS arm64 with Python 3.11.9. From the repository root, using a POSIX shell:

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-deps -e .
.venv/bin/python -m pytest -q
```

The dependencies are pinned in [`requirements.txt`](requirements.txt). Other operating systems and hardware have not been verified.

### Check the saved results (no training)

```bash
# Rebuild tables and reports and compare them with the saved files
.venv/bin/python scripts/reproduce.py

# Also regenerate the figures of every baseline run
.venv/bin/python scripts/reproduce.py --figures
```

The script rebuilds the results in `outputs/reproduction/` without changing the published files. Per-run figures that are not stored in the repository are regenerated under `outputs/reproduction/results/baseline/<task>/run_NNN/figures/`.

Point sets are stored once in `results/points_store/`. Scripts and tests reconstruct per-case `points.npz` files and automatically verify their checksums. To check the point store independently:

```bash
.venv/bin/python -m heatpinn.pointstore --check
```

**Verification of the publication copy** (macOS arm64, Python 3.11.9, PyTorch 2.16.0, NumPy 2.4.6):

| Check | Recorded result |
| --- | --- |
| `python -m pytest -q` | 118 passed, 2 skipped (the skipped tests repeat full trainings) |
| `python scripts/reproduce.py --figures` | 5,986 published files unchanged; 5,810 numerical files compared, no differences |
| Evidence ledger | All 104 numerical claims have status `ok` |
| Earlier clean-environment smoke test | 8 of 8 cases completed, no errors |
| Earlier clean-environment point-store check | 980 point files verified |

Section 8 of the report records 5,811 compared numerical files. That verification predates the removal of one internal merge log from the public copy; the current numerical-file count is 5,810. No experimental result was changed by this removal.

### Training environments

| Saved training series | Python | NumPy | PyTorch |
| --- | --- | --- | --- |
| Baseline and extensions | 3.11.9 | 2.4.6 | 2.16.0 |
| Additional controls | 3.12.16 | 2.5.5 | 2.16.0 |

Both series ran on macOS arm64, CPU. No model was retrained to unify the environments. Exact agreement is claimed for post-processing of the saved results, not for repeated training. Bit-for-bit repetition of training is expected only on the same platform and versions, and is not expected for time-budgeted runs.

## Run experiments

To train new models, first install the package as described above. New runs go to `outputs/`, never into the published `results/` directory.

### Quick start and experiment launchers

```bash
# Small end-to-end smoke suite
.venv/bin/python scripts/run_baseline.py --config configs/smoke.toml

# Inspect the cases in a baseline experiment without training
.venv/bin/python scripts/run_baseline.py --config configs/baseline/E2.toml --list

# Resume a previous baseline run (example run ID: 1)
.venv/bin/python scripts/run_baseline.py --resume 1

# Inspect an extension suite
.venv/bin/python scripts/run_extensions.py --config configs/extensions/I25.toml --list

# Inspect an additional control suite
.venv/bin/python scripts/run_baseline.py --config configs/controls/E7_short.toml --list
```

Use the run identifier of your own run when resuming. Full experiment suites are larger than the smoke suite; consult their configuration files and the [methodology](docs/methodology.md) before launching them.

### Change experiment parameters

Override a TOML setting with `--set section.key=value`. For example:

```bash
.venv/bin/python scripts/run_baseline.py --config configs/baseline/E1.toml --set problem.ic=high_harmonic
.venv/bin/python scripts/run_baseline.py --config configs/baseline/E1.toml --set problem.ic=parabola --set problem.series_tol=1e-9
.venv/bin/python scripts/run_baseline.py --config configs/baseline/E1.toml --set data.obs_layout=sensors
.venv/bin/python scripts/run_baseline.py --config configs/baseline/E1.toml --set problem.ic=custom --set 'problem.ic_expr="sin(pi*x/L)+0.3*sin(3*pi*x/L)"'
```

A custom initial profile must vanish at both endpoints, $x=0$ and $x=L$.

**Protect the saved evidence:** when run directly, individual scripts in `scripts/baseline/` and `scripts/analysis/` can write into `results/`, `figures/` and `docs/`. Prefer the isolated `reproduce.py` workflow for verification. For your own runs, add `--results-dir outputs/baseline` to `e6.py`, `visualization.py` or `compare.py`, as appropriate. Do not overwrite or rename the published results.

### Build the report from source

With a compatible LaTeX installation, copy the report source and its `fig/` directory to a separate working directory, then run pdfLaTeX twice there. From the repository root (POSIX shell):

```bash
mkdir -p outputs/report-build
cp docs/paper/PINN_final_report.tex outputs/report-build/
cp -R docs/paper/fig outputs/report-build/
(cd outputs/report-build && pdflatex PINN_final_report.tex && pdflatex PINN_final_report.tex)
```

This leaves the published report untouched. The figure-generation commands and source locations are listed in [figure_sources.md](docs/figure_sources.md).

## Authors and license

Lev Svetlitskiy, Alexey Dorovskiy and Maxim Zverev. Final team project for *AI Through the Lens of Mathematics*, 29 December 2026.

**Affiliation:** [HSE University](https://www.hse.ru/en/), Russia

The project's original source code is distributed under the MIT License; see [LICENSE](LICENSE) and the note on presentation materials below. References are included in the [research report](docs/paper/PINN_final_report.pdf).

If you use this project in your work, please cite the report using the metadata in [CITATION.cff](CITATION.cff).

### Presentation materials

The companion presentation was created with the assistance of [Gamma](https://gamma.app/), including AI-generated illustrations. The presentation is shared as a record of the original project defence.

The MIT License applies to the project's original source code. The presentation files in `docs/presentation/` are excluded from this license. Any third-party materials remain subject to their respective rights and applicable terms of use, including the [Gamma Terms of Use](https://gamma.app/terms).
