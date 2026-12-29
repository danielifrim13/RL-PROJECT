# Findings: full study (`runs/full`, configuration hash `7a9c11777683b7dc9427f9d5`)

Source of every number: `runs/full/results.md`, `contrasts.csv`, `summary.csv`, `behavior.csv`,
`weights.npz`. Smoke results (`runs/smoke`) only check the pipeline and are not reported here. The
pilot could not be re-run (no starter archive), so its numbers appear only as a reference.

**Update (2026-12-16).** An audit (`runs/audit_v1/audit.md`) reproduced H1 and H2 exactly and found
no defect; a 500-update follow-up (`runs/convergence_v1/results.md`) and a pilot factor check
(`runs/audit_v1/pilot_check/pilot_check.md`) are summarised under "Follow-up (exploratory)" below
and in `docs/update_report.md`. The primary results below are unchanged.

## Answer to the question

**Yes. With the same 12 queries, the best queries for accurate prediction differ from the
best queries for recovering groups, and the difference matters more for grouping when noise
doubles.**

| Primary contrast (B = 12) | Estimate | 97.5% CI (crossed bootstrap) | Seeds in direction |
|---|---:|---|---:|
| H1 = RMSE(G, 0.4) − RMSE(P, 0.4) | **+0.048** | [+0.031, +0.066] | 10 / 10 |
| H2 = gap(0.8) − gap(0.4), gap = ARI(G) − ARI(P) | **+0.110** | [+0.069, +0.150] | 10 / 10 |

- **H1 supported.** At the training noise the prediction policy's holdout RMSE is 0.7350
  against 0.7833 for the group policy, a 6.2% reduction relative to G. Both started at 0.968.
- **H2 supported.** G's ARI lead over P grows from +0.039 (0.981 vs 0.942) at sigma = 0.4 to
  +0.149 (0.753 vs 0.604) at sigma = 0.8. The same weights were used at both noise levels.
- The two objectives call for different queries. P and G share only 25% of their query
  cells on the same matrix (Jaccard 0.246, range 0.09–0.52 across the ten training pairs).

## Secondary findings (exploratory, 95% intervals)

1. **The objectives pull apart differently with noise.** When noise doubles, P's RMSE advantage
   disappears (RMSE(G) − RMSE(P) = −0.002 [−0.013, +0.008]), while G's ARI advantage
   grows. A prediction-tuned policy does no better for prediction than a grouping-tuned one
   under unseen noise. The same pattern holds at B = 6 and B = 24.
2. **The size of the divergence depends on the budget.** At sigma = 0.4, the RMSE gap grows with
   the budget (+0.032, +0.048, +0.086 for B = 6, 12, 24). The ARI gap shrinks (+0.048, +0.039,
   +0.008) because with 24 queries both policies almost always recover the groups. H2 is
   positive at every budget (+0.051, +0.110, +0.068).
3. **Two clearly different strategies.** At B = 12, P queries on average 5.2 distinct users and 7.5
   distinct items (up to 5.9 queries on one user). G queries 9.2 users and only 3.5 items
   (observed). The learned weights are consistent with this: P has a large positive weight on
   the user's current observation count (+3.5) and a negative weight on the item's count (−3.6);
   G puts about zero weight on user depth and a positive weight on |v|; both put a negative weight
   on |w|. *Proposed explanation, not tested:* deepening a few users across under-sampled items
   sharpens the item direction that every prediction uses, while asking many users about the same
   discriminative items fixes each user's group sign.
4. **RL against the best heuristic (chosen on validation).** For prediction, P beats coverage at
   every budget and noise level, for example −0.067 RMSE at B = 12, sigma = 0.4. It also gives
   much higher ARI than coverage. For grouping, G beats uncertainty sampling at sigma = 0.4
   for B = 6 and 12 (ARI +0.020, +0.013), but G and uncertainty are **statistically
   indistinguishable** at B = 24 and at sigma = 0.8 for every budget; at B = 12, sigma = 0.8,
   G − uncertainty is +0.0082 [−0.0040, +0.0209] ARI. This is a different comparison from G versus
   P (+0.149 ARI at B = 12, sigma = 0.8): G clearly beats P on grouping, but not uncertainty
   sampling. Uncertainty sampling is effectively as good as the learned group policy except at
   low noise and small budgets.
   Uncertainty sampling also matches P's RMSE at sigma = 0.8 (P − uncertainty, B = 6:
   −0.002 [−0.009, +0.006]).
5. **Adaptivity helps.** Each adaptive policy beats its own fixed query ranking (ranking taken at
   t = 0, estimator still refit after every reveal) on its own metric
   at every budget and noise level, e.g. RMSE −0.041 for P and ARI +0.035 for G at B = 12,
   sigma = 0.4.
6. **Ablations (B = 12).** Removing U leaves P unchanged (RMSE +0.002 [−0.009, +0.015]) and
   slightly hurts G (ARI −0.009 [−0.015, −0.003]). H1 and H2 stay clearly positive (+0.063,
   +0.131). With ridge 2, the estimator itself is worse for prediction (P's RMSE +0.035).
   Both effects shrink (H1 +0.026, H2 +0.043) but stay above zero. The direction of the
   findings does not depend on these two choices.
7. **Controls.** With no group signal (s = 0), ARI is at chance for every policy (P −0.004,
   G −0.000, uncertainty −0.000), and G and P do not differ (+0.003 [−0.003, +0.010]). This is
   consistent with no label leakage. With an added nuisance factor (0.6 u c), the estimator's
   leading direction is contaminated. ARI falls to 0.63 (P) and 0.69 (G), but G keeps a lead
   (+0.068 [+0.036, +0.102]) and is about level with uncertainty sampling (0.682).

## Points to treat with care

- **Training length (now tested, exploratory).** P's training RMSE was still falling after 150
  updates. Training the same seeds to 500 updates changed P's own-metric test performance only
  slightly and uncertainly (B = 12, sigma = 0.4: −0.0063 [−0.0150, +0.0017]); H1 and H2 stayed
  positive at every checkpoint. See "Follow-up" below. This does not establish convergence.
- **Learning-rate grid edge at B = 24.** 0.02 was the smallest rate screened and was selected for
  both P and G. A validation-only check for P (0.005, 0.01, 0.02) favours 0.02 at 150 and 300
  updates and 0.005 at 500, by less than the seed spread; G was not checked.
- **Ten training pairs.** All ten seeds agree in sign for H1 and H2, but the per-seed spread is
  wide: H1 ranges from 0.023 to 0.079 and H2 from 0.020 to 0.178. Behaviour also varies with
  the seed: P's query sets overlap only 38% across seeds, against 68% for G.
- **The pilot differs on one cell.** P's ARI at sigma = 0.8 is 0.604 here against 0.709 in the
  pilot; the other three cells are within about 0.04. The starter archive is still unavailable,
  so a replay and a common-bank comparison remain unresolved. Within this implementation, P's
  ARI at sigma = 0.8 is sensitive to P's learning rate (0.684 at lr 0.04 against 0.621 at lr 0.08,
  same 10 seeds, 100 updates) and barely to the evaluation bank (≤ 0.016); a pilot-like setting
  (lr 0.04, 100 updates, 3 fits) gives 0.703–0.718. The learning rate is a plausible contributor,
  not an established cause.
- **The setting is narrow.** These are synthetic 12 x 12 matrices with exactly two balanced groups
  and an estimator that matches the generating model. The results do not show how
  this behaves on real data or with misspecified models.

## Follow-up (exploratory, 2026-12-16)

A follow-up on previously analysed data (same test bank); the primary analysis above stands.

- **Audit** (`runs/audit_v1/audit.md`): H1 and H2 recomputed with an independent `np.ix_`
  crossed bootstrap match the reported values to ≤ 4e-16. The simulator uses user offsets
  `a[i]`; the two noise levels share every draw (`X(0.8) − X(0.4) = 0.4 ε`). Fixed order means a
  fixed query ranking with the estimator refit after every reveal; all 120 saved fixed-order
  trajectories replay exactly. Changing hidden labels and protected ratings changes no action of
  any policy. The training return is the reward-to-go with a per-step leave-one-out baseline.
- **Longer training** (`runs/convergence_v1/results.md`): P and G retrained on the same 10 seed
  pairs to 500 updates at the frozen rates (checkpoint 150 bit-identical to the original fits).

  | B | Contrast | 150 | 300 | 500 |
  |---:|---|---|---|---|
  | 12 | H1 | 0.048 [0.033, 0.063] | 0.044 [0.033, 0.055] | 0.048 [0.036, 0.060] |
  | 12 | H2 | 0.110 [0.074, 0.144] | 0.146 [0.115, 0.177] | 0.100 [0.074, 0.130] |
  | 24 | H1 | 0.086 [0.073, 0.099] | 0.084 [0.070, 0.097] | 0.077 [0.063, 0.091] |
  | 24 | H2 | 0.068 [0.031, 0.104] | 0.084 [0.063, 0.106] | 0.096 [0.071, 0.121] |

  (95% intervals, exploratory.) P's own RMSE changes little (B = 12, sigma = 0.4: 0.7350 →
  0.7309 → 0.7287; B = 24: 0.6120 → 0.6114 → 0.6128); G's own ARI is flat. P's ARI, which P is not
  trained on, moves non-monotonically at B = 12 (sigma = 0.8: 0.604 → 0.541 → 0.610), together
  with its query pattern (P–G Jaccard 0.25 → 0.17 → 0.25). The original interpretation does not
  change; no checkpoint replaces the original results.

## Runtime

172 fits (72 screening, 60 final, 40 ablation), 0 failures, 13.8 min of training. The whole
run took about 19 minutes on one CPU, including scoring 1,000 test matrices in every condition
and the 5,000-draw crossed bootstrap.
