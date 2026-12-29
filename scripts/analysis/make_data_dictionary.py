"""Write docs/data_dictionary.md: the columns of the CSV files in results/extensions/tables and in
results/controls/tables, each defined once per folder. Fails on an undocumented column."""
import re
import sys

import pandas as pd

import common as C

COLUMNS = """
run|source run folder; "run_NNN" = series 1 (results/baseline/), "s2_run_NNN" = run_NNN of results/extensions/
id|case folder name; suffix "@es" = early-stopped weights of that case
block|suite block
variant|variant name within the suite (mlp, pinn, physics_only, pde_only or a series-specific name)
config|configuration name (loss weights in I25; model name in I7)
case|I1 parent case (regime and model)
role|I3 role of the model: original, regularized_final, best_l2_final, strengthened_es
model|model family (MLP, PINN, physics_only)
family|MLP, PINN or PINN with hard ansatz
constraint|soft, hard_ic, hard_bc or hard_ic_bc
reused|True: series-1 model reused as a reference, no new training
regime|R1 = (N 20, sigma 0.05), R2 = (N 200, sigma 0), A_nodata = no interior data, B_n20 = profile B
setting|E5 extrapolation setting V1 or V2
group|I7: development (seeds 42-44), confirmation (seeds 45-51) or all_ten
reference|model in the numerator of the RMSE ratio
mlp|MLP reference of the wrong-physics comparison
series|series1 or stage2
seed|seed of data, initialisation and collocation
n_seeds|number of seeds
n_pairs|number of seeds present in both models
n_models|number of models in the group
n_obs|number of interior observations N
sigma|standard deviation of the observation noise
w_data|loss weight of the data term
w_ic|loss weight of the initial condition term
w_bc|loss weight of the boundary term
w_pde|loss weight lambda of the PDE residual (0 = MLP)
nu_m|diffusion coefficient used in the physics term
nu_true|diffusion coefficient of the exact solution
ic|initial profile
profile|initial profile
architecture|layers and activation of the network
constraint_type|ansatz of the model (none, hard_ic, hard_bc, hard_ic_bc)
optimizer|adam, or the continuation optimizer (adam, lbfgs)
precision|floating point type of training
device|training device
N_IC|number of initial condition points
N_BC|number of boundary points
N_collocation|number of residual (collocation) points
lr_schedule|learning rate schedule of the Adam training
checkpoint|final or early_stopped weights
state|final or early_stopped weights
grid|sensor grid of the observations (empty = random points)
obs_t_range|time range of the observations
bc_t_range|time range of the boundary points
colloc_t_range|time range of the collocation points
steps|optimizer steps behind the stored weights
step|optimizer step (closure call for L-BFGS) of the row
lr|learning rate at the step
ansatz|hard-constraint ansatz
reg_type|parameter regularisation: none, l2 (penalty in the loss) or adamw (decoupled decay)
reg_weight|regularisation coefficient
continue_opt|optimizer of a continuation run (I1)
unique|False: copy of identical weights stored in another run
in_e6|model was part of the series-1 E6 analysis
main_series|row belongs to the lambda sweep used in the amplitude summary
train_time_s|training time in seconds, validation and diagnostics excluded; 7 parallel workers, not controlled
validation_s|time spent in validation, seconds
diagnostic_s|time spent in gradient diagnostics, seconds
loss_evals|number of loss evaluations
grad_evals|number of gradient evaluations
closure_calls|number of L-BFGS closure calls
stop_reason|why training stopped
history_len|number of L-BFGS curvature pairs at the end (0 = the method degenerated)
lbfgs_history_len|number of L-BFGS curvature pairs at the end
parent_run|run of the continued model
parent_id|case id of the continued model
timing|how the times were recorded
rmse|root mean square error against the exact solution on the test grid P5
pt_rmse|RMSE on 10000 random test points PT (not available for series-1 models: NA)
max_err|maximum absolute error on P5
rel_l2|relative L2 error on P5
pt_max_err|maximum absolute error on PT
pt_rel_l2|relative L2 error on PT
ic_rmse|RMSE on the dense initial-condition points P8
bc_rmse|RMSE on the dense boundary points P8
ic_max_err|maximum absolute initial-condition error on P8
bc_max_err|maximum absolute boundary error on P8
res_rms|root mean square PDE residual with the model coefficient nu_m on the points P6
res_rms_nustar|root mean square PDE residual with the true coefficient on P6
res_max_abs|maximum absolute residual on P6
res_rms_p4|root mean square residual on the collocation points P4
final_loss|training loss at the end, on the objective of the model (unscaled)
final_L_data|data term of the final loss
final_L_IC|initial-condition term of the final loss
final_L_BC|boundary term of the final loss
final_L_PDE|PDE term of the final loss
final_val_mse|series-1 validation MSE at the end
train_loss|training loss at the checkpoint
loss|training loss of the fitted model
pv_mse|mean squared error on the 20 noisy validation points PV
es_rmse|test RMSE of the early-stopped weights
es_step|step of the best PV check
es_pv_mse|PV error of the early-stopped weights
pv_mse_final|PV error of the final weights
es_pt_rmse|PT RMSE of the early-stopped weights
oracle_rmse|test RMSE of the step chosen with exact validation values (not a usable method)
es_triggered|number of seeds in which patience was exhausted before the last step
selected_final|smallest mean PV loss of the final models in its regime and model family
selected_es|smallest mean PV loss of the early-stopped models in its regime and model family
best_l2_final|as selected_final, among explicit L2 and no regularisation
best_l2_es|as selected_es, among explicit L2 and no regularisation
best_adamw_final|as selected_final, among AdamW and no regularisation
best_adamw_es|as selected_es, among AdamW and no regularisation
L_data|data loss term at the saved weights
L_ic|initial-condition loss term at the saved weights
L_bc|boundary loss term at the saved weights
L_pde|PDE loss term at the saved weights
gn_total|norm of the gradient of the full objective
gn_other|norm of the weighted data + IC + BC gradient
gn_reg|norm of the regulariser gradient
Gn_total|norm of the gradient of the full objective
Gn_other|norm of the weighted data + IC + BC gradient
cos_r_other|cosine between the weighted PDE gradient and the sum of the other weighted gradients
cos_pde_other|cosine between the weighted PDE gradient and the sum of the other weighted gradients
ratio_r_to_other|norm ratio of the weighted PDE gradient to the other weighted gradients
ratio_pde_other|norm ratio of the weighted PDE gradient to the other weighted gradients
total_over_sum_of_parts|total gradient norm divided by the sum of the norms of the weighted parts
gradient_step|step of the diagnostic row used
update_norm|norm of the optimizer update at the step (NA after the last step)
t|time
e_norm|spatial L2 norm of the error at time t
e_T|spatial L2 norm of the error at T
e_t0|spatial L2 norm of the error at t0
t0|start of the extrapolation interval
bound|which error bound: original (assumes zero boundary traces), simple, lift, lift_exp
B_T|value of the bound at T
B_original|original bound at time t
B_simple|bound with a simple boundary correction at time t
B_lift|bound with boundary lifting at time t
B_lift_exp|bound with lifting and exponential damping at time t
B_original_T|original bound at T
B_simple_T|simple bound at T
B_lift_T|lifting bound at T
B_lift_exp_T|lifting bound with damping at T
max_excess|maximum over t of (error - bound)
max_positive_excess|the same, clipped at zero
max_excess_original|maximum of (error - original bound)
max_excess_simple|maximum of (error - simple bound)
max_excess_lift|maximum of (error - lifting bound)
max_excess_lift_exp|maximum of (error - damped lifting bound)
t_max_excess|time of the maximum excess
max_ratio|maximum over t of error / bound
median_ratio|median over t of error / bound
ratio_T|error / bound at T
violation_fraction|share of times with error > bound + tol
tol|numerical tolerance from the comparison of two grids
violated|the bound is exceeded by more than tol at some time
violated_original|violated, original bound
violated_lift_exp|violated, damped lifting bound
violated_in_series1|bound_holds was False in the saved series-1 E6 summary
max_ratio_original|maximum of error / original bound
correction_abs_T|bound at T minus original bound at T
correction_rel_T|the same, relative to the original bound
exp_initial_T|initial-error part of the damped bound at T
exp_residual_minus_bt_T|part of the damped bound with the norm of r - b_t at T
exp_residual_T|part with the residual norm at T
exp_b_t_T|part with the time derivative of the lifting at T
exp_boundary_T|norm of the boundary lifting at T
abs_g0|absolute boundary error at x = 0
abs_g1|absolute boundary error at x = L
max_abs_g0|maximum over t of abs_g0
max_abs_g1|maximum over t of abs_g1
max_abs_g_t|maximum time derivative of the boundary errors
max_fd_minus_autograd_g_t|difference between finite-difference and autograd derivatives of the traces
rule|quadrature rule (trapz or simpson)
E|energy 1/2 integral u^2 dx at time t
dE|time derivative E'
D|dissipation nu* integral u_x^2
R|residual source integral u r*
B|boundary source nu* [u u_x]
defect|E' + D - R - B (quadrature error)
E_exact|energy of the exact solution
dE_exact|E' of the exact solution
D_exact|dissipation of the exact solution
E0|energy at t = 0
E_T|energy at T
E_T_exact|exact energy at T
max_abs_E_minus_exact|maximum energy error over t
P_E|integral of max(E', 0): accumulated energy growth
max_dE|maximum of E'
tol_dE|tolerance below which E' is treated as non-positive
growth_fraction|share of times with resolved growth
monotone|no resolved energy growth
int_D|time integral of D
int_R|time integral of R
int_B|time integral of B
growth_int_dE|integral of E' over times of growth
growth_int_minus_D|integral of -D over times of growth
growth_int_R|integral of R over times of growth
growth_int_B|integral of B over times of growth
growth_cause|source terms that are positive over the growth times (R, B, R+B, none)
max_abs_defect|maximum balance defect
a_theta|projection of the network on the exact solution (1 = correct amplitude)
a_theta_mean|mean of a_theta over seeds
norm_u_star|L2 norm of the exact solution on the test grid
mse|mean squared error
mse_amplitude|(a_theta - 1)^2 ||u*||^2
mse_non_amplitude|rest of the squared error
amplitude_fraction|mse_amplitude / mse
amplitude_fraction_mean|mean over seeds
decomposition_defect|mse - amplitude part - rest
S_d|mean of the squared exact values at the observation points
S_0|mean of the squared initial values at the IC points
Z|mean of exact value times noise
a_analytical|amplitude of the one-parameter model a u* for the realised noise
a_analytical_mean|mean over seeds
a_std_given_X|standard deviation of a given the points
rmse_analytical|RMSE of the one-parameter model
rmse_analytical_mean|mean over seeds
rmse_amplitude_pinn|amplitude part of the network RMSE
rmse_pinn|network RMSE
mse_ratio_analytical_to_pinn|MSE of the one-parameter model / MSE of the network
a|amplitude of the fitted two-parameter model
b|decay rate of the fitted two-parameter model
b_exact|exact decay rate nu pi^2
max_abs_grad|gradient at the optimum of the two-parameter fit
network_final_loss|training loss of the network
network_to_two_param_loss|network loss / loss of the two-parameter model
rmse_two_param|RMSE of the two-parameter model
rmse_two_param_mean|mean over seeds
rmse_two_param_to_pinn|RMS distance between the two-parameter model and the network
rmse_mean|mean RMSE over seeds
pinn_rmse|mean PINN RMSE over seeds
mlp_rmse|mean RMSE of the MLP reference over seeds
seeds_pinn_better|seeds in which the PINN has a lower RMSE
rmse_checkpoint|RMSE of the checkpoint of the 40000-step run
rmse_own_schedule|RMSE of a run whose schedule ends at that step
res_rms_checkpoint|residual RMS of the checkpoint
res_rms_own_schedule|residual RMS of the run with its own schedule
own_schedule_run|series-1 run of the comparison
delta_nu|nu_m - nu*
rmse_continuous|closed-form RMSE between u_m and u*
rmse_numeric_2001|numerical integral on a 2001 x 2001 grid
rmse_on_test_grid|RMSE of u_m on the test grid
rmse_mirrored_nu|RMSE for the coefficient mirrored around nu*
physics_only_rmse_s42|RMSE of physics_only, seed 42
physics_only_rmse_s43|RMSE of physics_only, seed 43
physics_only_rmse_s44|RMSE of physics_only, seed 44
physics_only_rmse_mean|mean over seeds
rmse_theta_star|RMSE of the network against the exact solution
rmse_theta_m|RMSE of the network against the wrong-model solution u_m
rmse_m_star|RMSE of u_m against the exact solution
mse_theta_star|square of rmse_theta_star
mse_theta_m|square of rmse_theta_m
mse_m_star|square of rmse_m_star
cross|cross term of the decomposition
cos_fit_model_error|cosine between fit error and model error
max_abs_identity_defect|max |r* - r_m - q|
error_decomposition_defect|defect of the error decomposition
residual_decomposition_defect|defect of the residual decomposition
rel_diff_rmse_vs_series1|relative difference to the RMSE saved in series 1
rms_r_m|RMS residual with nu_m
rms_r_star|RMS residual with nu*
rms_q|RMS of q = (nu_m - nu*) u_xx
ms_r_star|mean square of r*
ms_r_m|mean square of r_m
ms_q|mean square of q
metric|metric summarised (rmse or rmse_future)
mean|mean over seeds
std|sample standard deviation over seeds
median|median over seeds
min|minimum over seeds
values_by_seed|seed:value pairs
rmse_by_seed|seed:RMSE pairs
max|maximum over seeds
ratio_of_means|mean MLP RMSE / mean model RMSE
mean_of_ratios|mean over seeds of the RMSE ratio
geometric_mean_ratio|geometric mean over seeds of RMSE(reference) / RMSE(model); > 1 = model better
seeds_better_than_mlp|seeds with a lower RMSE than the MLP
d_by_seed|seed:difference of RMSE (MLP - model)
q_by_seed|seed:ratio of RMSE (MLP / model)
log_q_by_seed|seed:log ratio
min_ratio|smallest ratio over seeds
seeds_model_better|seeds in which the model beats the reference
mean_difference|mean of RMSE(reference) - RMSE(model)
ci95_low|lower end of the 95 % paired t-interval of the geometric mean ratio (confirmation seeds only; else NA)
ci95_high|upper end of that interval
mean_ic_rmse|mean IC RMSE
mean_bc_rmse|mean BC RMSE
mean_res_rms|mean residual RMS
train_time_mean_s|mean training time, seconds
train_time_min_s|minimum training time
train_time_max_s|maximum training time
train_time_total_s|sum of training times
rmse_median|median test RMSE of the group
res_rms_median|median residual RMS of the group
layout|arrangement of the measurement points
n_points|number of measurement points
n_distinct_x|distinct positions
n_distinct_t|distinct times
times|subset of times (all, early, late)
n_used|points used
mode_set|sine modes considered
n_modes|number of modes
rank|numerical rank of the design matrix
rank_threshold|singular value threshold of the rank
null_space_dim|dimension of the null space
full_column_rank|all modes distinguishable
s_max|largest singular value
s_min|smallest singular value (0 if fewer points than modes)
condition_number|s_max / s_min (NA if rank deficient)
n_singular_above_noise|singular values above the noise level
max_coeff_std_at_noise|largest coefficient standard deviation at the noise level
worst_mode|mode with that deviation
min_column_norm|smallest column norm of the design matrix
column_norm_highest_mode|column norm of the highest mode
index|position of the singular value
singular_value|singular value
nx|spatial grid points of the mode projection
K|number of sine modes in the expansion
err_l2_xt|space-time L2 error
a1_err_max|max error of the amplitude of mode 1
a1_err_T|error of mode 1 at T
a1_err_l2t|time-L2 error of mode 1
a1_rel_err_max|max relative error of mode 1
a3_err_max|max error of the amplitude of mode 3
a3_err_T|error of mode 3 at T
a3_err_l2t|time-L2 error of mode 3
a3_rel_err_max|max relative error of mode 3
spurious_energy|energy in modes absent from the exact solution
frac_mode1|share of the squared error in mode 1
frac_mode3|share in mode 3
frac_other_to_K|share in other modes up to K
frac_beyond_K|share beyond mode K
parseval_remainder_min|smallest Parseval remainder (numerical check)
"""
# Columns of results/controls/tables; a definition given here overrides the one above.
CONTROL_COLUMNS = """
run|source run folder: run_004-013 of results/baseline/ or run_014-018 of results/controls/
series|E2, E7, E7_short, regularized (original L2 control), harmonic (mode 24) or equal_time
seeds|number of seeds
nu|diffusion coefficient of the exact solution
n|number of interior observations N
n_interior|nodes of the restricted grid: the test grid without t = 0, t = T, both boundaries and the points P1, P4
interior|RMSE on the restricted grid
mlp|interior_pairs.csv: MLP RMSE on the restricted grid; E7_paired.csv: RMSE of the matched MLP
pinn|PINN RMSE on the restricted grid
pinn_wins|1 if the PINN has the lower RMSE of the pair
profile|initial profile
n_points|number of grid points of the check
max_abs_difference|largest difference between the series solution on the test grid and exp(-nu pi^2 t) sin(pi x)
t|time
exact|exact value of the signed coefficient of mode 24
predicted|signed coefficient of mode 24 of the network
mean_predicted|mean over seeds at t = 0
min_predicted|smallest value over seeds at t = 0
max_predicted|largest value over seeds at t = 0
max_abs_over_exact|largest absolute coefficient at t = 0 divided by the exact one
rmse_mean|mean global field RMSE over seeds
decay_time|1 / (nu (24 pi)^2), e-folding time of mode 24
test_time_step|spacing of the test grid in time
network|test RMSE of the network
a_fixed|amplitude of the reduced model with b = nu pi^2
conditional_var|variance of that amplitude for fixed points, from the noise
expected_mse|the variance times the mean square of the exact solution on the test grid
fixed_rmse|test RMSE of the amplitude-only model
a|amplitude of the model with free decay rate
b|fitted decay rate
free_rmse|test RMSE of the model with free decay rate
true_nu|RMSE of the matched PINN with the correct diffusivity
delta_true_nu|rmse - true_nu
delta_mlp|rmse - mlp
analytic_grid|physics_only rows: RMSE between the exact solutions for nu_m and nu on the test grid
analytic_continuous|the same difference in the continuum
pinn_rmse|mean RMSE of the wrong-diffusivity PINN over seeds
mlp_rmse|mean RMSE of the matched MLP
true_nu_rmse|mean RMSE of the matched correct-diffusivity PINN
seeds_better_than_mlp|seeds in which the PINN beats the MLP
seeds_better_than_true|seeds in which it beats the correct-diffusivity PINN
cell_beats_mlp|1 if the mean PINN RMSE is below the mean MLP RMSE
cases|number of pairs
beats_mlp|pairs in which the wrong-diffusivity PINN beats the MLP
beats_true|pairs in which it beats the correct-diffusivity PINN
weight_decay|coupled Adam weight decay (0 = off; 1e-4 in the original L2 control)
time_budget_s|wall-clock training budget in seconds (0 = fixed number of steps)
steps|optimizer steps performed (the mean over seeds in controls_summary.csv)
train_time_s|recorded training time in seconds, validation and diagnostics excluded; see the methodology for the conditions
overshoot_s|train_time_s - time_budget_s
sd|sample standard deviation of the RMSE over seeds
residual|mean residual RMS over seeds
seconds|mean recorded training time over seeds
weights_sha|first 16 hex digits of the SHA-256 of the weight arrays
e_T|spatial L2 norm of the error at T
B_T|original bound at T (assumes zero boundary traces)
B_corrected_T|bound with boundary lifting at T
max_ratio|maximum over t of error / original bound
max_excess|maximum over t of (error - original bound), clipped at zero
violated|1 if the original bound is exceeded by more than the tolerance
corrected_max_ratio|maximum over t of error / lifted bound
corrected_excess|maximum over t of (error - lifted bound), clipped at zero
corrected_fail|1 if the lifted bound is exceeded by more than the tolerance (a count in the summary)
balance_max_abs|maximum over t of |int u u_t - (diffusion + source + boundary)|
diffusion_T|-nu int u_x^2 at t = T
source_T|int u r at t = T
boundary_T|nu [u u_x] at t = T
rate_T|int u u_t at t = T, computed independently of the three terms
balance_sum_T|sum of the three terms at t = T
entries|number of audited model entries
unique_weights|number of different weight sets among them
violations|entries with violated = 1
"""
PATTERNS = [(r"gn_raw_(data|ic|bc|pde)", "norm of the unweighted gradient of the {0} term"),
            (r"gn_w_(data|ic|bc|pde)", "norm of the weighted gradient of the {0} term"),
            (r"gn_(data|ic|bc|pde)", "norm of the unweighted gradient of the {0} term"),
            (r"Gn_(data|ic|bc|pde)", "norm of the weighted gradient of the {0} term"),
            (r"cos_(data|ic|bc)_(ic|bc|pde)", "cosine between the gradients of the {0} and {1} terms"),
            (r"(rmse|max_err|rel_l2|res_rms)_w([01])", "{0} in evaluation time window {1}"),
            (r"(.+)_fine", "{0} on the refined grid (399 x 401)")]


def describe(col, table):
    for pat, text in PATTERNS:
        m = re.fullmatch(pat, col)
        if m:
            return text.format(*m.groups())
    return table.get(col)


def parse(text):
    return dict(line.split("|", 1) for line in text.strip().splitlines())


def section(folder, table):
    """Markdown lines of one table folder: the files with their columns, then every column once."""
    tables, meaning, missing = [], {}, []
    for path in sorted(folder.glob("*.csv")):
        if "timeseries" in path.name:          # regenerated on demand, not part of the repository
            continue
        cols = list(pd.read_csv(path, nrows=0).columns)
        for col in cols:
            text = describe(col, table)
            if text is None:
                missing.append((path.name, col))
            meaning[col] = text or ""
        tables.append(f"| `{path.name}` | " + ", ".join(f"`{c}`" for c in cols) + " |")
    if missing:
        sys.exit(f"undocumented columns: {missing}")
    out = ["## Tables", "", "| file | columns |", "|---|---|", *tables, "",
           "## Columns", "", "| column | meaning |", "|---|---|"]
    return out + [f"| `{c}` | {meaning[c].replace('|', chr(92) + '|')} |" for c in sorted(meaning, key=str.lower)]


def main():
    table = parse(COLUMNS)
    out = ["# Data dictionary of `results/extensions/tables`", "",
           "Generated by `scripts/analysis/make_data_dictionary.py`. L = T = 1, all quantities are dimensionless.",
           "An empty cell (NA) means that the quantity does not exist for that model or setting; NA is never zero.", "",
           *section(C.paths.TABLES, table), "",
           "# Data dictionary of `results/controls/tables`", "",
           *section(C.paths.CONTROLS / "tables", {**table, **parse(CONTROL_COLUMNS)})]
    (C.paths.DOCS / "data_dictionary.md").write_text("\n".join(out) + "\n")
    print("dictionary written")


if __name__ == "__main__":
    main()
