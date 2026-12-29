# Update report: audit of the full run and longer-training follow-up

Date: 2026-12-16. Scope: `RL_Query_Lab_Updates.md`.

The original study (`runs/full`, configuration hash `7a9c11777683b7dc9427f9d5`) stays the primary analysis. It was not modified: 1,027 files were hashed before and after this work, and all hashes are identical. Everything new is **exploratory** and lives in separate directories:

- `runs/audit_v1/`: audit and pilot check
- `runs/convergence_v1/`: 500-update follow-up

## Summary

- **No defect in the code or the published numbers was found.** Three descriptions in my handoff document were wrong:
  - the simulator's offset term
  - the meaning of "fixed order"
  - the form of the training return

  The code itself was right in all three places. No published number changes, so no corrected analysis was needed.
- **H1 and H2 reproduce exactly.** I recomputed them from the unrounded per-matrix endpoints using an independent `np.ix_` crossed bootstrap. The difference from the reported values is at most 4e-16.
- **Training longer than 150 updates does not change P materially.**
  - At B = 12, P's test RMSE at σ0.4 moves from 0.7350 to 0.7287 after 500 updates. The change is −0.0063, 95% CI [−0.0150, +0.0017].
  - At B = 24 there is no change: +0.0008 [−0.0058, +0.0071].
  - The intervals include zero. This does not show that training has converged: it shows that no material change was detected.
- **H1 is stable with training length; H2 stays positive at every checkpoint.**
  - H1 at B = 12 is 0.048, 0.044 and 0.048 at updates 150, 300 and 500.
  - H2 at B = 12 is 0.110, 0.146 and 0.100. It is positive throughout but not monotonic. The drop from 300 to 500 is −0.046 [−0.070, −0.022], driven by P's ARI, which is not the metric P is trained on.
  - The original interpretation is unchanged.
- **P's ARI is unstable across training.** At B = 12 and σ0.8, P's ARI is 0.604, 0.541 and 0.610 at the three checkpoints. G's ARI is stable at 0.753, 0.756 and 0.745.
- **Pilot discrepancy: partly explained, not resolved.** The starter archive is still unavailable, so the pilot replay and weight comparisons remain unresolved. Within this implementation, a pilot-like setup (P at lr 0.04, 100 updates, 3 fits) gives ARI(P, σ0.8) = 0.703 on the matched bank and 0.718 on an independent bank, close to the pilot's 0.709. The full study's P at lr 0.08 gives 0.604. Changing only the evaluation bank moves the value by under 0.02. The learning rate is therefore a plausible contributor, but not an established cause.

## Issues, evidence, changes and impact

| # | Issue checked | Evidence | Change made | Impact on published results |
|---|---|---|---|---|
| 1 | Simulator: user or item offset? | `experiment.py:96-131`: `a` has shape (12,) per matrix, added as `a[:, :, None]`. Fixture with distinct offsets, s = 0, σ = 0: every row is constant and equals its user's offset. Saved test and validation cases equal cases regenerated from their seeds, and their fingerprints match the manifest. `X(0.8) − X(0.4) − 0.4·ε` is at most 8.9e-16. (`runs/audit_v1/audit.md` §2) | Corrected the wrong "item main effect" wording in `docs/RESULTS_HANDOFF.md` and on slide 3 of the explainer deck. Added regression tests `test_user_offset_broadcasts_across_items` and `test_noise_conditions_differ_by_scaled_eps_only`. | None. The run used user offsets, as specified. |
| 2 | Fixed order: frozen ranking, or frozen estimator? | `experiment.py:389-398` and `rollout`: the ranking is frozen at t = 0, and the estimator is refit after every reveal. Across 120 saved budget × σ × policy × seed sets: 0 ranking mismatches, 0 first actions that differ from the adaptive policy, 0 duplicates, 0 protected or initial cells. Replaying the saved actions reproduces every RMSE and ARI trajectory exactly (difference 0.0). (§4) | Wording corrected to "fixed query ranking with estimator refitting after every reveal". Added regression test `test_fixed_order_refits_estimator_after_every_reveal`. | None. |
| 3 | Training return | `experiment.py: reinforce_gradient` uses `utility[B] − utility[t]` for every step, with a per-step leave-one-out baseline. This is the same form as the starter's. (§6) | Handoff wording corrected (it had said "terminal improvement"). Added regression test `test_return_is_reward_to_go_with_leave_one_out_baseline`. | None. |
| 4 | Headline contrasts and bootstrap | H1 = 0.048288 [0.031288, 0.065505] and H2 = 0.109660 [0.068566, 0.149869], both 10/10. Matches the reported values to ≤ 4e-16. Bootstrap details: 5,000 draws; percentiles 1.25 and 98.75; seed `SeedSequence(20261214, (4, 0, 10, 1000))`; draws shared across policies and noise levels. Test IDs are aligned across scores, queries and cases. (§3) | None. | None. |
| 5 | Information boundary | Changed protected ratings and true labels while holding fixed the observed values, weights, tie keys and action seeds. Compared 90 runs on 200 matrices at both noise levels: adaptive and fixed-order P and G for 10 seeds, 4 heuristics, and the stochastic sampler. All actions were identical. (§5) | Added regression test `test_hidden_values_do_not_change_actions_of_any_chooser`. | None. |
| 6 | Does P change after 150 updates? | `runs/convergence_v1/results.md`: 40 trajectories of 500 updates, with checkpoints at 150, 300 and 500 taken from one trajectory with full Adam state. Checkpoint 150 is bit-identical to all 43 source fits, and its test arrays are identical. | Added `experiment.train_policy(init_state=…, on_update=…)` (additive; the default path is bit-identical), `convergence.py`, `convergence_analysis.py`, and regression tests for checkpoint resume and the runner. | None to the primary results. New exploratory evidence: P's RMSE change is small and uncertain. |
| 7 | Is P's B = 24 learning rate at the edge of the grid? | Confirmed: 0.02 was the smallest rate screened and was selected for P (and also for G) at B = 24. On validation only (3 screening seeds, rates 0.005 / 0.01 / 0.02), 0.02 is best at 150 and 300 updates. At 500 updates 0.005 is best, with a validation RMSE of 0.6067 against 0.6122. That difference is smaller than the seed spread of about 0.01. | None. The grid was not extended further, and no rate was selected on test. | None. Whether a lower rate helps with longer training remains uncertain. |
| 8 | Pilot discrepancy, ARI(P, σ0.8): 0.709 vs 0.604 | Starter archive unavailable, so there was no replay, no array comparison and no common-bank scoring of pilot weights. Instead I ran a factor check within this implementation (`runs/audit_v1/pilot_check/pilot_check.md`). Bank: matched vs independent changes the value by at most 0.016. Learning rate: at 100 updates with the same 10 seeds, P scores 0.684 at lr 0.04 against 0.621 at lr 0.08. Pilot-like setup: 0.703 to 0.718. No 3-fit subset of the 10 full-study fits reaches 0.709 (maximum 0.7087). | Documented. | Unresolved. The learning rate is a plausible contributor, shown only inside this implementation. |
| 9 | Reporting rules | The relative RMSE reduction is computed against G, giving 6.2%. Comparisons of G against P are kept separate from G against uncertainty sampling. At B = 12 and σ0.8, G minus uncertainty is +0.0082 [−0.0040, +0.0209]. | `findings.md`, the handoff, the README, the deck and the outlines now use 6.2%, previously "about 7%". | Wording only. |
| 10 | Git | Git is not installed on this machine. | No repository was created. The source revision is recorded as per-file SHA-256 hashes in `runs/audit_v1/source_hashes_before.json` and `source_hashes_after.json`, and in each run's manifest. | n/a |

## Training-duration results (exploratory, 95% paired crossed bootstrap, 5,000 draws)

Checkpoint differences in each policy's own metric. For RMSE, a negative value is an improvement; for ARI, a positive value is.

| B | Policy | Metric | σ | 300 − 150 | 500 − 150 | 500 − 300 |
|---:|---|---|---|---|---|---|
| 12 | P | RMSE | 0.4 | −0.0041 [−0.0107, 0.0018] | −0.0063 [−0.0150, 0.0017] | −0.0022 [−0.0104, 0.0058] |
| 12 | P | RMSE | 0.8 | +0.0086 [−0.0025, 0.0207] | −0.0052 [−0.0126, 0.0018] | −0.0138 [−0.0244, −0.0040] |
| 24 | P | RMSE | 0.4 | −0.0006 [−0.0065, 0.0048] | +0.0008 [−0.0058, 0.0071] | +0.0014 [−0.0012, 0.0040] |
| 24 | P | RMSE | 0.8 | −0.0009 [−0.0110, 0.0087] | +0.0011 [−0.0120, 0.0138] | +0.0020 [−0.0056, 0.0102] |
| 12 | G | ARI | 0.4 | +0.0033 [−0.0012, 0.0087] | +0.0007 [−0.0049, 0.0067] | −0.0026 [−0.0061, 0.0004] |
| 12 | G | ARI | 0.8 | +0.0032 [−0.0074, 0.0139] | −0.0078 [−0.0337, 0.0121] | −0.0109 [−0.0363, 0.0064] |
| 24 | G | ARI | 0.4 | +0.0002 [−0.0007, 0.0011] | +0.0001 [−0.0010, 0.0011] | −0.0001 [−0.0010, 0.0006] |
| 24 | G | ARI | 0.8 | +0.0038 [−0.0016, 0.0103] | +0.0034 [−0.0021, 0.0093] | −0.0004 [−0.0050, 0.0041] |

What the follow-up shows:

- **Gains don't persist clearly from 300 to 500.** The one own-metric interval that excludes zero is P at B = 12, σ0.8, 500 − 300 (−0.014). It reverses an increase from 150 to 300, so the net change from 150 to 500 is uncertain.
- **The two metrics do not trade off monotonically.** For P at B = 12, RMSE drifts down slightly while ARI dips at 300 and recovers by 500.
- **The original interpretation is unchanged.** At every checkpoint and both budgets, H1 > 0 and H2 > 0, with every 95% interval above zero.

Training-set curves were still falling at 150 updates. Greedy validation curves (`runs/convergence_v1/figures/validation_trajectories.png`) flatten after about 150 updates for P at B = 24, and keep drifting slowly for P at B = 12. This illustrates that a falling training curve says little about greedy performance on unseen matrices.

Query behaviour:

- At B = 12, P's distinct users / items and the P–G Jaccard overlap move together with P's ARI. At update 300 the values are 4.1 users and 8.3 items, against 5.2 and 7.5 at 150, and the overlap is 0.17 against 0.25. At update 500 they are back to 5.0, 7.8 and 0.25.
- At B = 24, P concentrates on fewer users as training goes on: 7.7, 6.6 and 6.2 at the three checkpoints.
- G's pattern is stable throughout.

These are observed query patterns. Any mechanism behind them is a proposed explanation, not tested here.

## Fits completed

| Run | Fits | Notes |
|---|---|---|
| `runs/convergence_v1` | 49 trajectories × 500 updates, 147 checkpoints | 40 final trajectories (P and G × B 12, 24 × 10 seeds) plus 9 learning-rate check trajectories. 1,690 s of fit time; 3.9 min wall time on 8 workers; scoring and analysis about 3 min. |
| `runs/audit_v1/pilot_check` | 26 fits × 100 updates, plus scoring of 26 saved fits | Pilot factor check; 139 s. |
| `runs/audit_v1` | No training | Replay of all 120 fixed-order and 120 adaptive test trajectories; 75 s. |
| `runs/convergence_smoke`, `runs/convergence_smoke_uninterrupted` | Smoke profile | Pipeline check, not results. The interrupted-then-resumed run is bit-identical to the uninterrupted one. |

Tests: the baseline was 30 of 30 passing (`runs/audit_v1/baseline_tests.log`). The suite is now 37 tests, all passing (`runs/audit_v1/final_tests.log`). The 7 new regression tests are listed in rows 1–6 above.

## Unresolved

- **Pilot replay.** These steps all need `RL_Query_Lab.zip`:
  - running the starter's tests and commands
  - comparing its arrays and query traces with this implementation
  - passing identical inputs through both estimators
  - scoring pilot and full-study weights on common banks
- **Learning rate for P at B = 24 under long training.** The validation-only check is inconclusive at 500 updates: the best rate is on the lower boundary, by less than the seed spread. G's B = 24 rate (0.02) is also on the original grid's lower edge. It was not checked, because the brief limited the check to P.

## Commands (all tested)

```powershell
python -m unittest discover -v
python audit.py runs/full --out runs/audit_v1
python pilot_check.py runs/full --out runs/audit_v1/pilot_check
python convergence.py --config configs/convergence_smoke.json --out runs/convergence_smoke
python convergence.py --config configs/convergence_v1.json --out runs/convergence_v1 --workers 8
python convergence.py --config configs/convergence_v1.json --out runs/convergence_v1 --resume
python convergence_analysis.py runs/convergence_v1
python tools/hash_tree.py --compare runs/audit_v1/full_hashes_before.json runs/audit_v1/full_hashes_after.json
```

What each command does:

- **Tests:** about 15 s; 37 tests.
- **Audit:** read-only on `runs/full`; about 75 s.
- **Pilot factor check:** about 2.5 min.
- **Smoke follow-up:** pipeline check, a few seconds.
- **Full follow-up:** about 7 minutes.
- **Resume:** continues an interrupted run. It is refused if the configuration or the source files changed.
- **Analysis only:** rebuilds the tables and figures from saved outputs, without retraining.
- **Hash comparison:** shows that `runs/full` is unchanged.

`--stop-at-update N` interrupts every trajectory at update N; it exists to test resuming.

## Changed and new files

**New files:**

- `audit.py`, `pilot_check.py`, `convergence.py`, `convergence_analysis.py`
- `configs/convergence_v1.json`, `configs/convergence_smoke.json`
- `tools/hash_tree.py`, `tools/compare_checkpoints.py`
- `docs/update_report.md`

**Changed files:**

- `experiment.py`: optional checkpoint state and callback in `train_policy`. The default path is unchanged, which the bit-identical replay of all 43 fits confirms.
- `test_experiment.py`: 7 new tests.
- `README.md`, `docs/findings.md`, `docs/RESULTS_HANDOFF.md`, `docs/report_outline.md`, `docs/talk_outline.md`
- `tools/make_notebook.py` and `Rating_Queries_Study.ipynb`

**Source revision:** because `experiment.py` changed, its SHA-256 now differs from the one recorded in `runs/full/manifest.json`. The audit compared the original source (unchanged) before the edit. `runs/audit_v1/final_code/audit.md` repeats every check with the final code.
