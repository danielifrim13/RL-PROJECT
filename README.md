# Task-aware active matrix completion with reinforcement learning

**Question.** With a fixed number of rating queries, does the best choice of queries depend on
whether we want accurate predictions or reliable user groups?

Two independent REINFORCE policies choose which cells of a partially observed 12 x 12 rating
matrix to reveal. The **prediction policy P** is rewarded by the drop in holdout RMSE; the
**group policy G** by the rise in the adjusted Rand index (ARI) of the inferred two-group
partition. Each acts on its own private copy of the same starting matrix, both use the same
estimator, the same feature set and an externally fixed budget. Both are scored on both
metrics at the training noise level (sigma = 0.4) and with doubled noise (sigma = 0.8), with
exactly the same trained weights.

## Results at a glance (full run, B = 12; details in `docs/findings.md`)

| Contrast | Estimate | 97.5% CI | Seeds |
|---|---:|---|---:|
| H1 = RMSE(G) − RMSE(P), sigma 0.4 | +0.048 | [+0.031, +0.066] | 10/10 positive |
| H2 = ARI gap at 0.8 − gap at 0.4 | +0.110 | [+0.069, +0.150] | 10/10 positive |

The objectives call for different queries. P queries a few users deeply, G queries one
discriminative item for many users, and their query sets overlap by 25%. At the training noise
P's RMSE is 0.7350 against G's 0.7833 (a 6.2% reduction relative to G); doubling the noise
erases that edge (difference −0.002, interval includes zero) and widens G's ARI lead over P.
Uncertainty sampling matches G at high noise and at B = 24 (B = 12, sigma = 0.8: G − uncertainty
+0.008 [−0.004, +0.021] ARI).

**Update, 2026-12-16 (exploratory; `docs/update_report.md`).** An audit reproduced H1 and H2
exactly and found no defect (three descriptions in the handoff were corrected). Retraining the
same seeds to 500 updates changed P's own test RMSE only slightly and uncertainly, and H1 and H2
stayed positive at 150, 300 and 500 updates at both B = 12 and B = 24. The pilot discrepancy
remains unresolved without the starter archive; P's learning rate is a plausible contributor.

**Extension (exploratory).** A small neural network policy and a wider hyperparameter search were
added at B = 12 and scored on 2,000 new test tables. H1 and H2 stay positive for the original
linear, the retuned linear and the neural policies. The network's prediction error at the
training noise is 0.681 against 0.742 for the original linear P (−0.061 [−0.070, −0.053]), and
unlike the linear P it keeps an advantage at doubled noise. For grouping at doubled noise, the
network cannot be separated from uncertainty sampling (+0.004 [−0.014, +0.020] ARI).

## Setup

Python 3.12 with the pinned NumPy and Matplotlib versions:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -v
```

(One way to get Python 3.12 is `conda create -n rlqlab -c conda-forge python=3.12`, followed by
the pip line above. The notebook additionally needs `nbformat`, `nbclient` and `ipykernel` to be re-executed locally.)

## Commands

```bash
python study.py --config configs/smoke.json --out runs/smoke          # pipeline check (labelled SMOKE TEST)
python study.py --config configs/full.json  --out runs/full           # the study
python study.py --config configs/full.json  --out runs/full --resume  # continue an interrupted run
python analyze.py runs/full                                           # tables + results.md from saved arrays
python figures.py runs/full                                           # figures from saved arrays
python experiment.py --budget 12                                      # one quick demo pair (not part of the study)
```

`study.py` refuses to write into a directory that already holds a run unless `--resume` is
given, and refuses to resume when the configuration hash differs. Every fit is cached by a hash
of its full training specification, every evaluation by a hash of its inputs, so a resumed run
reuses completed work and reproduces an uninterrupted run exactly (tested).
`--stop-after N` stops after N new fits; it exists to test interruption.

`Rating_Queries_Study.ipynb` (Colab-compatible; regenerate with `python tools/make_notebook.py`)
runs the tests and the smoke profile and loads full results from `runs/full` (and the follow-up
from `runs/convergence_v1`, when present) without retraining.

### Audit and follow-up commands (exploratory; never write into `runs/full`)

```bash
python audit.py runs/full --out runs/audit_v1                               # read-only audit (~75 s)
python pilot_check.py runs/full --out runs/audit_v1/pilot_check             # pilot factor check (~2.5 min)
python convergence.py --config configs/convergence_smoke.json --out runs/convergence_smoke   # smoke (seconds)
python convergence.py --config configs/convergence_v1.json --out runs/convergence_v1 --workers 8   # ~7 min
python convergence.py --config configs/convergence_v1.json --out runs/convergence_v1 --resume      # continue
python convergence_analysis.py runs/convergence_v1                          # tables + figures only
python tools/hash_tree.py runs/full runs/audit_v1/full_hashes_after.json    # then --compare before/after
```

`convergence.py` re-trains the full run's final P and G fits (same seeds, frozen rates) to 500
updates with checkpoints at 150, 300 and 500 that store the complete Adam state, logs greedy
validation metrics every 25 updates, scores every checkpoint on the source test bank, and runs a
validation-only learning-rate check. It refuses a non-empty output directory without `--resume`,
refuses to resume when the configuration or the source run's files changed, and refuses an
output inside the source run. A resumed run is bit-identical to an uninterrupted one (tested;
`--stop-at-update N` interrupts every trajectory at update N).

### Neural network and wider tuning (exploratory; reads `runs/full`, writes elsewhere)

```bash
python extension.py --config configs/extension_smoke.json --out runs/extension_smoke              # quick check
python extension.py --config configs/extension_v1.json --out runs/extension_v1 --workers 8        # tuning, training, test
python tools/extension_figures.py                                                                 # report figure
```

`extension.py` compares the linear policy with a one-hidden-layer tanh network under the same
features, rewards and REINFORCE learner. It searches learning rate, entropy bonus, tables per
update, training length and hidden size (112 settings x 3 seeds), selects on the validation tables
only, saves the choices, trains ten new runs per choice and scores everything on new test tables.

### DQN compared with REINFORCE (exploratory; reads `runs/extension_v1`, writes elsewhere)

```bash
python dqn.py --config configs/dqn_smoke.json --out runs/dqn_smoke              # quick check
python dqn.py --config configs/dqn_v1.json --out runs/dqn_v1 --workers 10       # tuning, training, test (about 1 hour)
```

Run `extension.py` first: `dqn.py` compares its agents with the scores in `runs/extension_v1`.
It trains a deep Q-network of the same shape (one tanh hidden layer, plus an output bias and the
share of queries still to come as an extra input) with a replay buffer, a target network and
epsilon-greedy exploration. It searches learning rate, hidden size, discount, target-copy interval
and training length (32 settings x 3 seeds per goal, the same effort as for the REINFORCE network),
selects on the validation tables only, saves the choices, trains ten new runs per goal and scores
them on the same 2,000 test tables.

| 12 queries, mean over 10 runs | Linear, original | Network, REINFORCE | Network, DQN |
|---|---|---|---|
| Prediction agent: RMSE, training noise (lower is better) | 0.7422 | 0.6811 | 0.6683 |
| Prediction agent: RMSE, doubled noise | 1.2186 | 1.1842 | 1.1702 |
| Grouping agent: ARI, training noise (higher is better) | 0.9803 | 0.9889 | 0.9869 |
| Grouping agent: ARI, doubled noise | 0.7676 | 0.7632 | 0.7534 |

DQN predicts slightly better than the REINFORCE network (difference -0.0127, 95% interval
[-0.0201, -0.0058] at the training noise); for grouping the intervals include zero. H1 (0.0970)
and H2 (0.0305) stay above zero. The two methods differ in more than the learning rule, so this
compares complete methods and does not show which part caused the gain.

## Files

| File | Role |
|---|---|
| `experiment.py` | Simulator, shared estimator, features, scorers, linear softmax policy, REINFORCE + Adam, heuristics, greedy adaptive and fixed-order evaluation. |
| `study.py` | Runner: protocol manifest, screening, frozen validation selection, final paired fits, ablations, test scoring, controls, caching/resume. |
| `analyze.py` | Crossed bootstrap, primary H1/H2 contrasts, exploratory contrasts, summary, query behaviour, `results.md`. |
| `figures.py` | All figures; labels, budgets and settings are read from the run's manifest. |
| `test_experiment.py` | 37 tests: every check in the brief's section 8 plus the audit's regression tests (user offsets, paired noise, fixed-order refitting, return-to-go, checkpoint resume, information boundary, follow-up runner). |
| `configs/smoke.json`, `configs/full.json` | The two profiles. |
| `audit.py`, `pilot_check.py` | Read-only audit of a finished run; exploratory pilot-discrepancy factor check. |
| `convergence.py`, `convergence_analysis.py`, `configs/convergence_*.json` | Longer-training follow-up runner and its analysis-only regeneration. |
| `extension.py`, `test_extension.py`, `configs/extension_*.json` | Neural network policy and wider tuning, its 6 tests and its two profiles. |
| `dqn.py`, `test_dqn.py`, `configs/dqn_*.json` | Deep Q-network comparison, its 6 tests and its two profiles. |
| `tools/hash_tree.py`, `tools/compare_checkpoints.py` | File-hash snapshots / comparison; checkpoint equality of two follow-up runs. |
| `tools/report_figures.py` | Redraws the report's figures in `docs/report_figures/` from a finished run. |
| `tools/extension_figures.py` | Draws the report's neural network figure. |
| `docs/` | Findings write-up, update report and report figures. |

## Run directory contents

| Output | Contents |
|---|---|
| `manifest.json` | Resolved config and its hash, hypotheses, seed scheme, selection rule, software versions, SHA-256 of each source file (no git available on the build machine), data fingerprints, stage status, per-fit runtime, failures, sessions. Written *before* any test scoring. |
| `selection.json` | Frozen learning rates and heuristics per budget with all validation means; written before the test bank is generated. |
| `training.csv` | Every screening and final fit, every update: mean return, initial/final RMSE and ARI on the training episodes, gradient norm, weight norm, fit ID. |
| `validation.csv` | Validation endpoints of every screening fit and every heuristic, with the selection flags. |
| `weights.npz` | Weights of every fit (`screen__B{B}__{obj}__lr{lr}__r{r}`, `{variant}__B{B}__{obj}__r{r}`) and feature names per variant. |
| `cases.npz` | Validation and test latent draws, masks and matrix IDs (`validation_*`, `test_*`), with a schema string. Training cases are regenerated from seeds. |
| `scores.npz`, `queries.npz`, `schema.json` | Both metrics at every step and the ordered flat cell IDs (`user*12+item`) for every scenario/variant/budget/policy, axis 0 = training replicate (learned) or tie stream (heuristics). `schema.json` documents every key. |
| `summary.csv`, `contrasts.csv`, `contrasts_per_seed.csv`, `behavior.csv` | Endpoints with intervals, all contrasts with direction and replicate counts, per-seed primary contrasts, query coverage and overlap. |
| `figures/`, `results.md` | Plots and the generated results summary. |
| `fits/`, `evals/` | Resumability caches. |

Generated runs are kept out of Git (`.gitignore`); regenerate them with the commands above.

## Design notes and decisions

**Simulator.** `X[i,j] = a[i] + s z[i] b[j] + sigma eps[i,j]` with `a ~ N(0, 1.2^2)`, exactly six
users per group, `b` standardized (population SD), `s = 0.8`. Each row's columns are permuted
independently: 3 initial, 2 protected holdout, 7 queryable (36 / 24 / 84 per matrix). Every
matrix has its own `SeedSequence`, so matrix ID `m` is the same matrix in every bank size,
budget, policy and noise level; the two noise levels share all latent draws and masks
(`X(0.8) - X(0.4) = 0.4 eps`, tested).

**Information boundary.** Only `rollout` and the scorers see complete `X` and true labels.
`fit_estimator` takes `where(M, X, 0)` and `M` and raises if any unobserved entry is non-zero;
policies take the feature tensor and legal mask; heuristics take estimator outputs only.
Tests confirm that changing protected values or permuting the true labels leaves actions
unchanged, and that changing an unrevealed value cannot change the decision to reveal it.

**Estimator ties.** `eigh` (symmetric solver) returns ascending eigenvalues; the last column is
used. If the top eigenvalue is degenerate the LAPACK basis vector for that input is used
deterministically. The sign is fixed so the largest-magnitude entry is positive (lowest index
on equal magnitudes); every downstream quantity is sign-invariant. `w == 0` maps to group 1.

**Policy.** Linear scores over the eight features in the brief's order, masked softmax over all
legal cells, sampled during training, greedy (ties to the lowest row-major index) at
validation and test. REINFORCE with returns-to-go, discount 1, leave-one-out baseline over
K = 64 parallel episodes, Adam ascent with bias correction (0.9, 0.999, 1e-8), zero initial
weights. Training episodes are fresh matrices at sigma = 0.4. The **fixed-order** baseline is a
fixed query ranking with estimator refitting after every reveal: the learned policy ranks all
initially legal cells once at t = 0 and reveals them in that order, while the estimator is refit
on every newly revealed rating (it isolates the value of choosing the next question adaptively).

**Heuristics.** Random, coverage (min observed row + column count), leverage (max L),
uncertainty (max U). Exact ties (within 1e-12 relative) are broken uniformly by per-matrix,
per-stream pre-drawn keys, identical across noise levels; random is the all-tied case. Ten
streams in the full study are averaged per matrix before any comparison and never counted as
extra matrices. Heuristics are not trained, so their endpoint at budget B is the prefix of one
rollout to the largest budget needed.

**Streams.** `SeedSequence(root=20261214, spawn_key=...)`: data `(1, split, ...)`, action
sampling `(2, phase, replicate, update)`, heuristic ties `(3, split, stream, id)`, bootstrap
`(4, ...)`. Training cases depend only on `(phase, replicate, update)`, so objectives, rates,
budgets and ablation variants share them (paired); screening (phase 0) and final fitting
(phase 1) use different streams. Validation and test banks are generated from their own split
codes; the test bank is generated only after `selection.json` is frozen, and a test shows that
changing the test bank leaves selections and weights byte-identical.

**Selection.** Per budget and objective, the rate with the best mean greedy validation endpoint
of its own objective (3 seeds x 512 matrices, sigma = 0.4), ties to the lower rate; per budget
and metric the best heuristic, ties in table order.

**Ablations and controls.** At B = 12: drop U (7 features) and ridge 2 (heuristics recomputed
with ridge 2; the no-U variant shares the main estimator and hence the main heuristic results),
retrained with the main selected rates on the paired final seeds. Controls evaluate the frozen
main B = 12 policies on the same test matrices with `s = 0`, and with an added nuisance
`0.6 u[i] c[j]` (u, c drawn last from each test matrix's own stream), both at sigma = 0.4.

**Inference.** H1 = RMSE(G, 0.4) - RMSE(P, 0.4); H2 = gap(0.8) - gap(0.4) with
gap = ARI(G) - ARI(P), both at B = 12 from final-step scores, tested directly as paired
contrasts. Crossed bootstrap: each of 5,000 draws resamples the 10 training-pair IDs and the
1,000 matrix IDs with replacement, shared across objectives, noise levels and contrasts; the
statistic equals `contrast[np.ix_(seed_ids, matrix_ids)].mean()` (computed from resampling
counts; equivalence is tested). Primary intervals are 97.5% percentile intervals (1.25, 98.75);
exploratory intervals are descriptive 95%.

## Starter code and pilot

The brief refers to a starter archive (`RL_Query_Lab.zip`) and a notebook
(`Rating_Queries.ipynb`). Neither was available on this machine, so the project was built from
the specification and the starter's five tests and pilot arrays could not be kept or
re-run. The pilot's historical averages appear in `results.md` for orientation only; they were
not used for tuning or acceptance. `pilot_check.py` varies the protocol factors that differ
between the pilot and this study inside this implementation; replaying the pilot itself remains
unresolved until the archive is available.
