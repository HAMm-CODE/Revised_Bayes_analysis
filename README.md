# Revised Bayesian Analysis

## FI-Hyy data exploration

Open the project folder in VS Code. In `notebooks/01_data_exploration.ipynb`,
choose **Select Kernel → Python Environments → .venv**. Run the cells from
the notebook directory so that `../data/raw/` resolves correctly.

To recreate the environment on Windows with Python 3.13, run these commands
from the project root in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Running the forward check on CSC Roihu

The working directory is `/scratch/project_2020170/revised_bayesian_analysis`.
The fixed example uses the existing environment at
`/projappl/project_2020170/dalec-env/bin/python`. Keep a local copy of the
project and results because scratch is temporary.

From the extracted project root on Roihu, submit the check to a compute node.

```bash
sbatch jobs/check_forward.sh
```

Read `hyy-check-<job_id>.log` for the software versions, carbon balance and
comparison with the local fixed example. Notebook 03 retains the earlier
test values of 0.5625 for `c_lf`, day 183 for both `d_onset` and `d_fall`,
and 85 days for `cr_fall`.
If the example changes, review the reference
values in `jobs/package_roihu.py` before rebuilding.

To rebuild locally, save notebook 03 and run
`python jobs/package_roihu.py` from the project root. Upload
`data/processed/fi_hyy_roihu.zip` to a new folder on Roihu and extract it
with `unzip -n fi_hyy_roihu.zip`. The archive contains the notebook,
generated check script, batch script, local package list and daily CSV.
Only notebooks 01 and 02 need the raw FLUXNET files.

## Four parallel experiments on Roihu

For the planned run, build one archive with `python jobs/package_roihu.py --experiments`
from the project root. Upload `data/processed/fi_hyy_experiments.zip` to a new
Roihu run directory. From that directory run

```bash
unzip -n fi_hyy_experiments.zip
bash -n jobs/experiments.sh
sbatch jobs/experiments.sh
```

Submit the array once. It already includes the standalone revised run.
Roihu schedules the four tasks independently. Each requests one CPU, 8 GB
and up to two hours. Logs are named `hyy-<array_id>-<task_id>.log`.

| Task | Design | Folder under `data/processed/` |
|---|---|---|
| 1 | Revised stock log SD 0.40 | `prior_checks_revised/` |
| 2 | Narrow stock log SD 0.20 | `prior_checks_narrow/` |
| 3 | Wide stock log SD 0.60 | `prior_checks_wide/` |
| 4 | Morris sensitivity screening | `sensitivity/` |

Tasks 1–3 each draw 1,000 forests with seed 2026. Within each draw, keep
the other 21 inputs fixed. For initial foliage, root, wood and soil carbon,
keep the same standard normal quantile z and use median × exp(SD × z).
These alternative spreads are sensitivity scenarios. The calibration priors
stay unchanged. For each task check the numerical failures first, then compare
the six CSVs described below. Compare equal weights across scenarios to assess
the spread and compare equal weights with soft foliage weights within each
scenario to assess the constraint. Record the effective number of draws.

Task 4 uses the independent revised priors before foliage weighting. We chose
40 randomized Morris paths and eight quantile midpoints (0.0625 to 0.9375)
to screen the 25 inputs. Each path starts with one forest, then changes one
input by 0.5 in prior probability at each of 25 steps. Seed 2026 fixes the
design. The 1,040 simulations use the same 5,113 days as tasks 1–3.
The screen omits the extreme tails. It measures sensitivity within the chosen
priors and cannot establish whether NEE identifies a parameter.

Check `design.csv` for the physical input values and `effects.csv` for each
path. For every day we divide the change in output by the signed probability
step. We average the absolute values over days and then paths to obtain
`mu_star` in `ranking.csv`. This avoids cancellation between seasons.
`sd_across_paths` describes variation in those absolute effects among forests.
Rank inputs separately for each flux and stock because their units differ.
Check consistency across paths before interpreting small rank differences.

## Standalone prior predictive checks

The timing priors are normal for `d_onset` (mean day 165, SD 25 days) and
`d_fall` (mean day 260, SD 20 days). The leaf fall period (`cr_fall`) is
normal with mean 70 days and SD 20 days. Notebook 05 flags nonpositive
durations before simulation. The labile release period (`cr_onset`) remains
uniform from 10 to 100 days.
Leaf mass per area (`lma`) has a log-normal prior with median 130 g C per
m² of leaf area and log-scale SD 0.40. Canopy efficiency (`ceff`) has a
log-normal prior with median 17.5 and log-scale SD 0.40. Notebook 03 keeps
205 and 27.5, respectively, for the fixed Roihu comparison.
The current model uses independent Beta(1.5, 1.5) draws scaled to the original
bounds for `f_auto`, `frac_fol`, `frac_lab` and `frac_roo`. Annual leaf loss
(`c_lf`) uses Beta(2, 5) scaled to 0.125–1, with median 0.356. Fine-root turnover
now has a log-normal prior with median 0.001325 per day and log-scale SD 0.40.
Woody carbon turnover has a log-normal prior with median 0.0001581 per day
and log-scale SD 0.941. Its central 95% interval spans the previous bounds.
Litter respiration at 0 °C has a log-normal prior with median 0.001 per day
and log-scale SD 1.175. The central 95% interval is 0.0001 to 0.01 per day.
Soil organic matter respiration at 0 °C has a log-normal prior with median
0.00001 per day and log-scale SD 2.350. Litter transfer to soil at 0 °C
(`theta_min`) has a log-normal prior with median 0.0003162 per day and
log-scale SD 1.762. Its approximate central 95% interval is 0.00001 to
0.01 per day. Notebook 05 and its Roihu batch job give equal weight to all
valid simulations. Notebook 06 then compares them with the same simulations
weighted by the soft foliage constraint (R_s).
Earlier runs used log-uniform priors for all five rates. Notebook 04 gives
the rationale and prior intervals. The saved baseline from job 4193638 and
the recovery jobs documented below used uniform fractions. Preserve the
original baseline CSVs for notebook 08, which depends on that run's draw 47.
Save notebooks 03 and 05 and run `python jobs/package_roihu.py --priors-only`
locally. This builds the 1,000-draw run (seed 2026) in `data/processed/fi_hyy_priors_1000.zip` with the model
from notebook 03, the updated batch job and the daily drivers. Upload the ZIP
to a fresh directory on Roihu. From that directory run

```bash
unzip -n fi_hyy_priors_1000.zip
sbatch notebooks/check_priors.sh
```

Read `hyy-priors-<job_id>.log` for numerical failures first. The same job
checks pool changes, seasonality and annual fluxes, then runs the foliage
comparison. Save the log and all six CSVs in `data/processed/prior_checks_revised/`
before repeating the job. The original `prior_checks/` stays separate.
For interactive use, run notebooks 05 and 06 in order, or start at
“Investigating foliage collapse” in 05 to explore saved revised results.

## Foliage constraint (D44)

Notebook 06 compares valid revised simulations with equal weights and with
soft foliage weights. The batch job runs `check_foliage.py` automatically
and writes `foliage_weights.csv` and `foliage_comparison.csv` alongside
`draws.csv`, `warnings.csv`, `annual.csv` and `monthly.csv`.
For a future PyMC fit use `constrained_forward` from `foliage_edc.py` once
with calibration drivers only. The original `forward` stays unconstrained.

## Daily NEE likelihood

Notebook 07 builds the calibration model without sampling. It uses all 5,113
days for DALEC2 and 4,413 selected dates for the Normal likelihood. Use
`build_model(calibration, fake_nee)` for the recovery check before fitting
observed NEE. Both series must use the selected dates in chronological order.
The model adds the foliage constraint once and combines the daily RANDUNC
variance with the extra residual variance.

## Synthetic observations

Notebook 08 uses baseline job 4193638, draw 47 and noise seed 2026.
Draw 47 has onset day 331.38, 6.66 SD above the revised prior mean.
Treat recovery under the new prior as a test of this mismatch.
The three files under `data/processed/synthetic/draw_47/` are separate so
the fit can read only `observations.csv` alongside the drivers, mask and
RANDUNC. Reserve `parameters.csv` and `daily_truth.csv` for checking recovery.
Rerunning notebook 08 regenerates those files. It does not launch NUTS.

## Synthetic NUTS recovery

The first submission is job 4202954 in the separate Roihu directory
`/scratch/project_2020170/revised_bayesian_analysis/recovery47`.
Follow `hyy-fake-4202954.log` there. After sampling, the job automatically
writes the chains, diagnostics, recovery table, four PNGs and a PDF under
`data/processed/recovery/4202954/`. Copy that folder locally for notebook 09.
If plotting alone needs to be repeated, use `python plot_recovery.py 4202954`
from notebooks in the analysis environment. Check convergence before reporting
the number of true values inside the central 90% intervals.

For a separate replication, repackage after notebook 08, extract
`recovery47.zip` in a fresh directory, and submit `sbatch jobs/fit_synthetic.sh`
from the extracted root. Each submission uses its own job ID.

### Parallel checks for synthetic forest 47

The original job 4202954 had 771 divergences, including 743 in the fourth
chain. Two follow-up jobs use the same inputs, model, priors, seed and four
chains with 1,000 retained draws each. Both increase tuning from 1,000 to
2,000 and target_accept from 0.95 to 0.995.

| Roihu job | Starting draw IDs | Script in recovery47 on Roihu |
|---|---|---|
| 4244339 | 36, 158, 415, 216 | jobs/fit_tuned.sh |
| 4244340 | 36, 158, 483, 302 | jobs/fit_starts.sh |

The second run replaces two entire starting forests with eligible draws
whose onset dates are near year-end. This tests sensitivity to starting
conditions. It cannot isolate the effect of onset alone. Both scripts use
separate PyTensor cache directories and write results under their job IDs.
Job 4244345 collects the three log summaries in
`comparison-4244339-4244340.log` in the same Roihu directory after both end.

Check for zero divergences, all R-hat values below 1.01, and bulk and tail
ESS of at least 400 per quantity. Compare chain traces and agreement across
runs, especially onset near the year boundary, before interpreting recovery.
Do not select a run by counting how many intervals contain the truth.

Two more independent runs use the same starting draws and settings as
4244339, with one change each. Scripts are in the Roihu recovery47 directory.

| Job | Change relative to 4244339 | Script |
|---|---|---|
| 4244550 | Diagonal mass matrix adaptation (adapt_diag) | jobs/fit_diag.sh |
| 4244551 | Normal CDF coordinates for the 14 uniform parameters | jobs/fit_probit.sh |

For 4244551, priors_probit.py maps a standard normal z to low + (high - low)
times the standard normal CDF of z. This preserves the uniform prior on each
original scale. fit_probit.py uses the inverse CDF for initialisation.
Log-uniform rates and pools, lognormal stocks and sigma_m are unchanged.
After all four jobs end, job 4244554 writes comparison-all-4244554.log
including the original baseline. Check the individual logs for incomplete fits.

## Six synthetic recovery cases, 28 December 2026

The revised 1,000 draws came from task 1 of array 4360802. Draws 635 and
908 were the only two without warnings. For each, select the closest mean
annual NEE among forests below and above the GPP reference range, keeping
the stock, canopy, seasonality and NEE screens. Only the two reference cases
also meet both gross flux benchmarks. The six cases deliberately test whether
daily observations can separate different carbon fluxes when mean annual
NEE is similar. Daily signals can differ. These cases do not estimate the
frequency of convergence or interval coverage across the full prior.

| Array task | Draw | Scenario | GPP | Reco | NEE | Output job |
|---|---:|---|---:|---:|---:|---:|
| 4361073_1 | 635 | Reference A | 1072.0 | 853.5 | -218.5 | 4361081 |
| 4361073_2 | 27 | Lower GPP A | 664.3 | 441.9 | -222.5 | 4361082 |
| 4361073_3 | 593 | Higher GPP A | 1831.2 | 1609.8 | -221.3 | 4361083 |
| 4361073_4 | 908 | Reference B | 1099.1 | 860.1 | -239.1 | 4361084 |
| 4361073_5 | 756 | Lower GPP B | 922.2 | 688.0 | -234.1 | 4361085 |
| 4361073_6 | 795 | Higher GPP B | 1378.5 | 1140.3 | -238.2 | 4361073 |

Fluxes are 1997–2007 means in g C m⁻² yr⁻¹ before noise. Run
`python notebooks/make_six_forests.py` from the local project root only
to regenerate the inputs and `data/processed/six_4360802.zip`. Each
trajectory uses 5,113 days and reproduces the saved annual totals. Use the
same Gaussian errors on 4,413 dates in all six fits, with seed 2026 and
sigma_m set to the HalfNormal(1) median (0.67449) when generating the data.
This controls noise differences and makes the tests statistically dependent.
The likelihood estimates sigma_m. It reads no measured NEE or truth file.

The four starting draws 25, 606, 10 and 391 span four GPP groups, excluding
all six truths. Each fit uses the revised priors and soft foliage term,
adapt_full, target_accept 0.995, 2,000 tuning and 1,000 retained iterations
per chain, seed 4719. The Roihu environment used PyMC 6.2.0, PyTensor 3.2.4,
arviz-stats 1.3.1, NumPy 2.4.6, SciPy 1.18.0, pandas 3.0.5 and Matplotlib
3.11.1. The local requirements differ. Recreate the fitting environment
with `jobs/requirements.txt` on a new target.

The submitted directory is
`/scratch/project_2020170/revised_bayesian_analysis/six_4360802`.
Job 4361095 depends on all six tasks ending, including failures.
It writes `convergence-4361073.csv` and `recovery-4361073.zip` at the
run root. For a replication only, unpack the input ZIP in a fresh directory,
copy `jobs/compare_six.sh` to that directory, and run

```bash
array=$(sbatch --parsable jobs/fit_six.sh)
sbatch --dependency=afterany:$array compare_six.sh "$array"
```

Keep all six outcomes. Check zero divergences, all R-hat below 1.01 and
both bulk and tail ESS at least 400 for each of the 26 quantities. Inspect
tree depth and traces too. Report incomplete fits separately. For stable
fits compare estimates, uncertainty and known truth. A converged sampler
can still leave a quantity poorly constrained.

### Recovery of synthetic GPP, ecosystem respiration and NEE

From the project root, after extracting the six runs under
`data/processed/recovery/` alongside `convergence-4361073.csv`, run

```bash
python notebooks/flux_recovery.py
python notebooks/plot_flux_recovery.py
```

The first script uses the comparison table's passing runs. It checks each
forest against its saved noise-free trajectory, then runs DALEC2 with the
4,000 retained joint draws. Reco = Ra + Rh and NEE = Reco − GPP. The
comparison uses the latent fluxes, without adding observation noise.

Results are in `data/processed/recovery/flux_recovery_4361073/`. Use the
1997–2010 rows of `flux_summary.csv` for the whole calibration period.
The 1997–2007 rows match the shorter window used to select the forests.
Daily RMSE uses the posterior mean on every simulated day, including
days excluded from the likelihood. Annual values are the average of
calendar-year totals in g C per square metre per year. Bias is the
posterior mean minus truth. Each draw is aggregated before computing
the 5th and 95th percentiles. Daily interval inclusion is descriptive
because days within a forest are dependent.

### Longer reference fits, Roihu array 4410462

Both tasks started on 30 December 2026 at 18:19:38 EET. The inputs came
from the original six_4360802.zip. Each task repeats the original four
starts, seed 4719, 2,000 tuning iterations and target acceptance 0.995.
Analyse the longer fits separately. Do not concatenate with the original
draws because the random streams may overlap.

| Forest | Slurm task | Output folder name | Retained draws per chain |
|---|---|---|---|
| 635 | 4410462_1 | 4410466 | 4,000 |
| 908 | 4410462_4 | 4410462 | 2,000 |

The working directory is
`/scratch/project_2020170/revised_bayesian_analysis/refit_4361073`.
The recovery directory points to `~/refit_4361073`, which also holds
the logs and copies of the submitted scripts. Matching local scripts are
in `data/processed/recovery/refit_4410462/`. The jobs write partial
chain CSVs every 50 retained iterations after tuning. These are backups
of draws, not restartable sampler states. Look for partial-save errors
in the logs. Verify completion, expected chain lengths and diagnostics
using posterior.npz and sampler.npz before interpreting either refit.

## Measured FI-Hyy NEE calibration

Notebook 10 inspects the data and sampler settings without submitting a job.
All three fits use the existing DALEC2 equations, priors, soft foliage term and
Gaussian observation model. The extra error scale sigma_m is estimated
alongside the 25 forest quantities. All 5,113 calibration days drive the
model and 4,413 measured values enter the likelihood. The 810 eligible
observations in 2011–2013 remain reserved for prediction.

From the local project root, in a Python environment with the requirements
installed, run the checks and build the private input archive.

```bash
python notebooks/fit_real.py --check
python notebooks/fit_real.py --check --scenario replicate
python notebooks/fit_real.py --check --scenario probit
python jobs/package_roihu.py --real
```

Each check evaluates the joint log density at four starting points. The ZIP
contains only 1997-2010 data and eight prior draws for initialisation.
No synthetic observations are used. The
packaging command leaves the previous experiments and model files alone.
Keep the ZIP and outputs private under the ignored data/processed folder.

### Parallel checks of the same posterior

| Task | Fit | Starting draws | Seed | Purpose |
|---|---|---|---|---|
| 1 | main | 25, 606, 10, 391 | 4719 | Primary analysis |
| 2 | replicate | 496, 263, 70, 126 | 4720 | Check sensitivity to starting values and random variation |
| 3 | probit | 25, 606, 10, 391 | 4721 | Check mixing with different sampling coordinates |

The replicate uses one new draw per productivity bin from the same
screened prior sample as the synthetic experiment. Exclude the six
synthetic truths and the four main starts, then sample one draw per
bin with pandas random_state=2027. The IDs above are fixed before fitting.
Task 3 maps independent standard normals through the normal CDF to the
uniform priors for temperature_exponent, cr_onset, shutdown and full.
All results are saved in the usual physical units. Compare likelihoods
at matching physical values, since densities in sampler coordinates differ.
These checks do not address bias or residual dependence in the model.

### Running on Roihu when the new project has resources

Verify CPU and storage billing units for project_2023379 with `csc-projects`.
Use an empty working directory under `/scratch/project_2023379/$USER`.
Transfer `data/processed/fi_hyy_real.zip` there and extract it with
`unzip -n fi_hyy_real.zip`. Recreate the previous Python 3.13 environment
with the included `jobs/requirements.txt` at
`/projappl/project_2023379/dalec-env`. Check the executable and package
versions on the new project before submitting from the extracted root.

```bash
bash -n jobs/fit_real.sh
/projappl/project_2023379/dalec-env/bin/python -m pip check
sbatch --array=1-3 jobs/fit_real.sh
```

The tasks can run concurrently if scheduled together. Each requests four
CPU cores and 71 hours, up to 852 core-hours for three. If the allocation
is tight, use `--array=1-2` for the first two tasks or omit the array option
for the main fit alone. Submit only one of these alternatives.
Each task checks all four starts and writes `hyy-real-<job_id>.log`.
Each chain uses 2,000 tuning iterations and 2,000 retained draws, dense
adaptation and target acceptance 0.995. Keep the chain and draw
indices together for all subsequent calculations.

Copy the whole `data/processed/real_fit/<job_id>/` directory and the log
back to the local project. The run settings and starts are saved before
sampling. Partial CSVs contain the retained draws from each chain in
batches of 50. They cannot restart NUTS or establish convergence. The
complete arrays in `posterior.npz` and `sampler.npz` are written before
producing `summary.csv`, `chain_diagnostics.csv` and `traceplots.pdf`.
To regenerate these diagnostics, run
`python notebooks/diagnose_real.py <job_id>` with the numeric ID.

Check zero divergences across all chains, R-hat below 1.01 and both ESS
values at least 400 for each of the 26 quantities. The summary flag is
per quantity. Review the separate divergence and tree-depth counts,
trace plots and any sampling warnings before using the fit. Check seasonal
residuals and autocorrelation as part of model assessment.

After retrieving all tasks, use the array ID printed by sbatch to run
`python notebooks/compare_real.py <array_id>`. Add `--count 2` only for
an array originally submitted with tasks 1-2. The comparison requires
complete arrays. It saves `runs.csv` and `parameters.csv` under
`data/processed/real_fit/comparison_<array_id>/`. Inspect the individual
checks and joint diagnostics across chains from all jobs. The latter can
expose disagreement even if each job passes separately. Use the main
fit for reporting if supported by the checks. Investigate discrepancies,
low ESS or divergent transitions before drawing conclusions. Document
any failed fits. The comparison does not merge posterior estimates.
