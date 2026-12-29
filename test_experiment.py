"""Checks required before launching the full study (brief, section 8).

    python -m unittest discover -v
"""
from __future__ import annotations

import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

import analyze as A
import experiment as E
import study as S

HERE = Path(__file__).resolve().parent
ROOT = 20261214


def tiny_config(**over):
    cfg = json.loads((HERE / "configs" / "smoke.json").read_text(encoding="utf-8"))
    cfg.update(dict(label="UNIT TEST", profile="unit", budgets=[3], primary_budget=3, updates=2,
                    episodes_per_update=4, validation_matrices=6, test_matrices=5,
                    heuristic_streams=2, bootstrap_draws=50, final_seeds=2))
    cfg.update(over)
    return cfg


def bank(n=8, split=E.SPLIT_TEST):
    return E.make_bank(ROOT, split, range(n))


def random_theta(seed=0, F=8):
    return np.random.default_rng(seed).normal(size=F)


class TestSimulator(unittest.TestCase):
    def test_groups_splits_and_masks(self):
        b = bank(20)
        self.assertTrue(np.all((b["z"] == 1).sum(1) == 6))
        self.assertTrue(np.all((b["z"] == -1).sum(1) == 6))
        self.assertTrue(np.all(b["init"].sum(2) == 3) and np.all(b["hold"].sum(2) == 2))
        self.assertTrue(np.all(b["init"].sum((1, 2)) == 36) and np.all(b["hold"].sum((1, 2)) == 24))
        eligible = ~b["init"] & ~b["hold"]
        self.assertTrue(np.all(eligible.sum((1, 2)) == 84))
        self.assertFalse(np.any(b["init"] & b["hold"]))
        np.testing.assert_allclose(b["b"].mean(1), 0, atol=1e-12)
        np.testing.assert_allclose(b["b"].std(1), 1, atol=1e-12)

    def test_budget_validation(self):
        for bad in (-1, 85, 1.5, True, "3"):
            with self.assertRaises(ValueError):
                E.validate_budget(bad)
        b = bank(3)
        X = E.ratings(b, 0.4)
        with self.assertRaises(ValueError):
            E.rollout(X, b["hold"], b["init"], b["z"], 85, E.heuristic_chooser("random", np.zeros((85, 3, 144))))

    def test_zero_and_all_eligible_queries(self):
        b = bank(3)
        keys = E.tie_keys(ROOT, E.SPLIT_TEST, 0, b["ids"], 84)
        t0 = E.evaluate_heuristic("random", b, 0, 0.4, keys)
        self.assertEqual(t0.rmse.shape, (1, 3))
        self.assertEqual(t0.queries.shape, (0, 3))
        t84 = E.evaluate_heuristic("random", b, 84, 0.4, keys)
        self.assertEqual(t84.queries.shape, (84, 3))
        np.testing.assert_array_equal(t84.final_mask, ~b["hold"])
        for n in range(3):
            self.assertEqual(len(set(t84.queries[:, n])), 84)

    def test_exact_budget_learned(self):
        b = bank(5)
        for B in (1, 6, 12):
            tr = E.evaluate_learned(random_theta(), range(8), "adaptive", b, B, 0.4)
            self.assertEqual(tr.queries.shape, (B, 5))
            self.assertTrue(np.all(tr.final_mask.sum((1, 2)) == 36 + B))

    def test_matrix_id_is_stable(self):
        a = E.make_bank(ROOT, E.SPLIT_TEST, range(10))
        b = E.make_bank(ROOT, E.SPLIT_TEST, [7, 3])
        for k in ("a", "z", "b", "eps", "init", "hold"):
            np.testing.assert_array_equal(a[k][[7, 3]], b[k])


class TestPairedNoise(unittest.TestCase):
    def test_paired_banks(self):
        b = bank(10)
        lo, hi = E.ratings(b, 0.4), E.ratings(b, 0.8)
        np.testing.assert_allclose(hi - lo, 0.4 * b["eps"], atol=1e-12)
        # identical masks, IDs and latent draws by construction (one bank, two noise levels)
        trl = E.evaluate_heuristic("coverage", b, 4, 0.4, E.tie_keys(ROOT, 2, 0, b["ids"], 4))
        trh = E.evaluate_heuristic("coverage", b, 4, 0.8, E.tie_keys(ROOT, 2, 0, b["ids"], 4))
        self.assertEqual(trl.rmse.shape, trh.rmse.shape)

    def test_controls(self):
        b = bank(4)
        X0 = E.ratings(b, 0.4, strength=0.0)
        np.testing.assert_allclose(X0, b["a"][:, :, None] + 0.4 * b["eps"])
        Xn = E.ratings(b, 0.4, 0.8, 0.6)
        np.testing.assert_allclose(Xn - E.ratings(b, 0.4), 0.6 * b["u"][:, :, None] * b["c"][:, None, :])


class TestIsolationAndBoundary(unittest.TestCase):
    def test_identical_start_and_no_mask_mutation(self):
        b = bank(6)
        init_copy = b["init"].copy()
        X = E.ratings(b, 0.4)
        t1 = E.rollout(X, b["hold"], b["init"], b["z"], 8, E.adaptive_chooser(random_theta(1), range(8)))
        t2 = E.rollout(X, b["hold"], b["init"], b["z"], 8, E.adaptive_chooser(random_theta(2), range(8)))
        np.testing.assert_array_equal(b["init"], init_copy)
        np.testing.assert_array_equal(t1.rmse[0], t2.rmse[0])  # same starting observations
        for tr in (t1, t2):
            for n in range(6):
                q = tr.queries[:, n]
                self.assertEqual(len(set(q)), len(q))
                self.assertFalse(np.any(b["hold"][n].ravel()[q]))
                self.assertFalse(np.any(b["init"][n].ravel()[q]))

    def test_estimator_rejects_hidden_values(self):
        b = bank(2)
        X = E.ratings(b, 0.4)
        with self.assertRaises(ValueError):
            E.fit_estimator(X, b["init"])

    def _sampled_actions(self, X, b, theta, B=10):
        rng = np.random.default_rng(123)
        pol = E.LinearPolicy(theta)

        def choose(t, fit, legal):
            return E.sample_categorical(pol.probs(E.build_features(fit), legal), rng)
        return E.rollout(X, b["hold"], b["init"], b["z"], B, choose)

    def test_protected_values_and_labels_do_not_change_actions(self):
        b = bank(6)
        theta = random_theta(3)
        X = E.ratings(b, 0.4)
        b2 = copy.deepcopy(b)
        b2["z"] = -b2["z"][:, ::-1].copy()  # permute true labels
        X2 = X.copy()
        X2[b["hold"]] += 5.0  # change protected values
        for mode in ("adaptive", "fixed"):
            ch = E.adaptive_chooser if mode == "adaptive" else E.fixed_order_chooser
            ta = E.rollout(X, b["hold"], b["init"], b["z"], 10, ch(theta, range(8)))
            tb = E.rollout(X2, b2["hold"], b2["init"], b2["z"], 10, ch(theta, range(8)))
            np.testing.assert_array_equal(ta.queries, tb.queries)
            self.assertFalse(np.allclose(ta.rmse, tb.rmse))
            self.assertFalse(np.allclose(ta.ari, tb.ari))
        sa = self._sampled_actions(X, b, theta)
        sb = self._sampled_actions(X2, b2, theta)
        np.testing.assert_array_equal(sa.queries, sb.queries)

    def test_unrevealed_value_cannot_affect_decision_to_reveal_it(self):
        b = bank(6)
        theta = random_theta(4)
        X = E.ratings(b, 0.4)
        base = E.rollout(X, b["hold"], b["init"], b["z"], 10, E.adaptive_chooser(theta, range(8)))
        t = 5
        for n in range(6):
            cell = base.queries[t, n]
            X2 = X.copy()
            X2[n].ravel()[cell] += 10.0
            alt = E.rollout(X2, b["hold"], b["init"], b["z"], 10, E.adaptive_chooser(theta, range(8)))
            np.testing.assert_array_equal(base.queries[:t + 1, n], alt.queries[:t + 1, n])


class TestScoring(unittest.TestCase):
    def test_rmse_hand_calculation(self):
        X = np.zeros((1, 12, 12))
        Xhat = np.zeros((1, 12, 12))
        H = np.zeros((1, 12, 12), dtype=bool)
        H[0, 0, 0] = H[0, 0, 1] = H[0, 5, 5] = H[0, 7, 2] = True
        Xhat[0, 0, 0], Xhat[0, 0, 1], Xhat[0, 5, 5] = 1.0, -2.0, 2.0
        Xhat[0, 3, 3] = 100.0  # outside holdout: ignored
        self.assertAlmostEqual(float(E.rmse_holdout(Xhat, X, H)[0]), np.sqrt((1 + 4 + 4 + 0) / 4))

    def test_ari(self):
        z = np.array([1] * 6 + [-1] * 6)
        self.assertAlmostEqual(float(E.ari((z > 0).astype(int), z)), 1.0)
        self.assertAlmostEqual(float(E.ari((z < 0).astype(int), z)), 1.0)  # label reversal
        self.assertAlmostEqual(float(E.ari(np.zeros(12, int), z)), 0.0)  # constant prediction
        self.assertAlmostEqual(float(E.ari(np.ones(12, int), z)), 0.0)
        # cross-check against the general pair-counting definition
        rng = np.random.default_rng(0)
        for _ in range(20):
            p = rng.integers(0, 2, 12)
            self.assertAlmostEqual(float(E.ari(p, z)), _ari_reference(p, z > 0), places=12)

    def test_telescoping_rewards(self):
        b = bank(6)
        tr = E.evaluate_learned(random_theta(5), range(8), "adaptive", b, 9, 0.4)
        for obj in E.OBJECTIVES:
            r = E.rewards(obj, tr)
            u = E.utility(obj, tr.rmse, tr.ari)
            np.testing.assert_allclose(r.sum(0), u[-1] - u[0], atol=1e-12)
        np.testing.assert_allclose(E.rewards("rmse", tr), tr.rmse[:-1] - tr.rmse[1:])
        np.testing.assert_allclose(E.rewards("ari", tr), tr.ari[1:] - tr.ari[:-1])
        u = E.utility("rmse", tr.rmse, tr.ari)
        G = u[-1] - u[:-1]
        np.testing.assert_allclose(G[0], -tr.rmse[-1] + tr.rmse[0])
        np.testing.assert_allclose(G, np.cumsum(E.rewards("rmse", tr)[::-1], axis=0)[::-1])


def _ari_reference(p, t):
    from math import comb
    n = len(p)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    tab = {}
    for a, c in zip(p, t):
        tab[(a, c)] = tab.get((a, c), 0) + 1
    idx = sum(comb(v, 2) for v in tab.values())
    sa = sum(comb(int(np.sum(p == a)), 2) for a in set(p))
    sb = sum(comb(int(np.sum(t == c)), 2) for c in set(t))
    exp = sa * sb / comb(n, 2)
    mx = 0.5 * (sa + sb)
    return 1.0 if mx == exp else (idx - exp) / (mx - exp)


class TestPolicy(unittest.TestCase):
    def setUp(self):
        b = bank(4)
        X = E.ratings(b, 0.4)
        fit = E.fit_estimator(np.where(b["init"], X, 0.0), b["init"])
        self.feats = E.build_features(fit)
        self.legal = (~b["init"] & ~b["hold"]).reshape(4, 144)

    def test_softmax_valid(self):
        for scale in (0.0, 1.0, 50.0, 1e3):
            p = E.masked_softmax(self.feats, scale * random_theta(6), self.legal)
            self.assertTrue(np.all(np.isfinite(p)))
            np.testing.assert_allclose(p.sum(1), 1.0)
            self.assertTrue(np.all(p[~self.legal] == 0.0))
            self.assertTrue(np.all(p >= 0))
            a = E.sample_categorical(p, np.random.default_rng(0))
            self.assertTrue(np.all(self.legal[np.arange(4), a]))

    def test_grad_log_prob_finite_differences(self):
        theta = random_theta(7)
        p = E.masked_softmax(self.feats, theta, self.legal)
        a = E.greedy_action(self.feats @ theta, self.legal)
        g = E.grad_log_prob(self.feats, p, a)
        self.assertTrue(np.all(np.isfinite(g)))
        h = 1e-6
        for f in range(8):
            d = np.zeros(8)
            d[f] = h
            lp = np.log(E.masked_softmax(self.feats, theta + d, self.legal)[np.arange(4), a])
            lm = np.log(E.masked_softmax(self.feats, theta - d, self.legal)[np.arange(4), a])
            np.testing.assert_allclose((lp - lm) / (2 * h), g[:, f], rtol=1e-5, atol=1e-7)

    def test_greedy_tie_rule(self):
        legal = np.zeros((1, 144), dtype=bool)
        legal[0, [5, 9, 40]] = True
        self.assertEqual(int(E.greedy_action(np.zeros((1, 144)), legal)[0]), 5)

    def test_reinforce_gradient_finite(self):
        spec = E.TrainSpec("ari", 4, 0.05, E.PHASE_SCREEN, 0, 3, 4, ROOT)
        theta, logs = E.train_policy(spec)
        self.assertTrue(np.all(np.isfinite(theta)))
        self.assertTrue(np.all(np.isfinite(logs["grad_norm"])))
        with self.assertRaises(ValueError):
            E.reinforce_gradient(np.zeros((3, 1)), np.zeros((2, 1, 8)))

    def test_baseline_is_leave_one_out(self):
        rng = np.random.default_rng(0)
        util = rng.normal(size=(4, 5))
        glp = rng.normal(size=(3, 5, 8))
        G = util[-1] - util[:-1]
        manual = np.zeros(8)
        for t in range(3):
            for k in range(5):
                b = np.mean([G[t, j] for j in range(5) if j != k])
                manual += (G[t, k] - b) * glp[t, k]
        np.testing.assert_allclose(E.reinforce_gradient(util, glp), manual / 5)


class TestOrdering(unittest.TestCase):
    def test_fixed_keeps_ranking_adaptive_may_change(self):
        b = bank(30)
        theta = random_theta(8)
        X = E.ratings(b, 0.4)
        fixed = E.evaluate_learned(theta, range(8), "fixed", b, 10, 0.4)
        fit0 = E.fit_estimator(np.where(b["init"], X, 0.0), b["init"])
        s0 = np.where((~b["init"] & ~b["hold"]).reshape(30, 144), E.build_features(fit0) @ theta, -np.inf)
        for n in range(30):
            expected = np.argsort(-s0[n], kind="stable")[:10]
            np.testing.assert_array_equal(fixed.queries[:, n], expected)
        adaptive = E.evaluate_learned(theta, range(8), "adaptive", b, 10, 0.4)
        self.assertFalse(np.array_equal(adaptive.queries, fixed.queries))
        np.testing.assert_array_equal(adaptive.queries[0], fixed.queries[0])

    def test_greedy_evaluation_never_changes_weights(self):
        theta = random_theta(9)
        before = theta.copy()
        E.evaluate_learned(theta, range(8), "adaptive", bank(3), 5, 0.4)
        E.evaluate_learned(theta, range(8), "fixed", bank(3), 5, 0.4)
        np.testing.assert_array_equal(theta, before)

    def test_deterministic_training_replay(self):
        spec = E.TrainSpec("rmse", 3, 0.05, E.PHASE_FINAL, 1, 3, 4, ROOT)
        t1, l1 = E.train_policy(spec)
        t2, l2 = E.train_policy(spec)
        np.testing.assert_array_equal(t1, t2)
        np.testing.assert_array_equal(l1["final_rmse"], l2["final_rmse"])

    def test_heuristic_ties_reproducible_and_paired(self):
        b = bank(4)
        k1 = E.tie_keys(ROOT, E.SPLIT_TEST, 0, b["ids"], 6)
        k2 = E.tie_keys(ROOT, E.SPLIT_TEST, 0, b["ids"], 6)
        np.testing.assert_array_equal(k1, k2)
        t1 = E.evaluate_heuristic("coverage", b, 6, 0.4, k1)
        t2 = E.evaluate_heuristic("coverage", b, 6, 0.8, k1)
        # coverage only uses counts, so paired streams give identical queries across noise levels
        np.testing.assert_array_equal(t1.queries, t2.queries)


class TestStreams(unittest.TestCase):
    def test_splits_are_disjoint(self):
        tr = E.make_bank(ROOT, E.SPLIT_TRAIN, range(4), extra=(1, 0, 0))
        va = E.make_bank(ROOT, E.SPLIT_VALIDATION, range(4))
        te = E.make_bank(ROOT, E.SPLIT_TEST, range(4))
        sc = E.make_bank(ROOT, E.SPLIT_TRAIN, range(4), extra=(0, 0, 0))
        banks = [tr, va, te, sc]
        for i in range(4):
            for j in range(i + 1, 4):
                for n in range(4):
                    for m in range(4):
                        self.assertFalse(np.array_equal(banks[i]["eps"][n], banks[j]["eps"][m]))

    def test_training_cases_shared_across_objectives_and_rates(self):
        s1 = E.TrainSpec("rmse", 6, 0.02, E.PHASE_FINAL, 3, 5, 4, ROOT)
        s2 = E.TrainSpec("ari", 12, 0.12, E.PHASE_FINAL, 3, 5, 4, ROOT, ridge=2.0)
        np.testing.assert_array_equal(E.training_bank(s1, 2)["eps"], E.training_bank(s2, 2)["eps"])
        np.testing.assert_array_equal(E.action_rng(s1, 2).random(5), E.action_rng(s2, 2).random(5))


class TestAnalysis(unittest.TestCase):
    def test_h1_h2_signs_and_zero(self):
        P = np.full((3, 4), 0.7)
        G = np.full((3, 4), 0.8)
        self.assertTrue(np.all(A.h1_contrast(G, P) > 0))  # G has higher error -> favours P
        self.assertTrue(np.all(A.h1_contrast(P, P) == 0))
        # gap 0.05 at low noise, 0.15 at high noise -> H2 = +0.10
        h2 = A.h2_contrast(np.full((3, 4), 0.75), np.full((3, 4), 0.60),
                           np.full((3, 4), 0.95), np.full((3, 4), 0.90))
        np.testing.assert_allclose(h2, 0.10)
        same = np.random.default_rng(0).random((3, 4))
        self.assertTrue(np.all(A.h2_contrast(same, same, same, same) == 0))
        boot = A.Bootstrapper(200, ROOT)
        est, lo, hi, _ = boot.interval(A.h1_contrast(same, same), 0.975)
        self.assertEqual((est, lo, hi), (0.0, 0.0, 0.0))

    def test_crossed_bootstrap_duplicates(self):
        c = np.arange(12, dtype=float).reshape(3, 4)
        sid = np.array([[0, 0, 2]])
        mid = np.array([[1, 1, 1, 3]])
        expected = c[np.ix_([0, 0, 2], [1, 1, 1, 3])].mean()
        self.assertAlmostEqual(float(A.crossed_bootstrap_means(c, sid, mid, "ix")[0]), expected)
        self.assertAlmostEqual(float(A.crossed_bootstrap_means(c, sid, mid, "counts")[0]), expected)
        rng = np.random.default_rng(1)
        c = rng.normal(size=(10, 50))
        sid, mid = A.crossed_bootstrap_ids(10, 50, 30, ROOT)
        np.testing.assert_allclose(A.crossed_bootstrap_means(c, sid, mid, "ix"),
                                   A.crossed_bootstrap_means(c, sid, mid, "counts"))
        sid2, mid2 = A.crossed_bootstrap_ids(10, 50, 30, ROOT)
        np.testing.assert_array_equal(sid, sid2)
        np.testing.assert_array_equal(mid, mid2)


class TestRunner(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="rlq_test_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run(self, cfg, out, **kw):
        r = S.Runner(cfg, out, kw.pop("resume", False), kw.pop("stop_after", None),
                     kw.pop("analyze", False), quiet=True)
        r.run(["test"])
        return r

    def test_test_data_cannot_change_selection_or_weights(self):
        a, b = self.tmp / "a", self.tmp / "b"
        self._run(tiny_config(), a)
        self._run(tiny_config(test_matrices=7), b)
        sa = json.loads((a / "selection.json").read_text())
        sb = json.loads((b / "selection.json").read_text())
        self.assertEqual(sa["rates"], sb["rates"])
        self.assertEqual(sa["heuristics"], sb["heuristics"])
        self.assertEqual(sa["validation_means"], sb["validation_means"])
        wa, wb = np.load(a / "weights.npz"), np.load(b / "weights.npz")
        self.assertEqual(sorted(wa.files), sorted(wb.files))
        for k in wa.files:
            np.testing.assert_array_equal(wa[k], wb[k])

    def test_resume_matches_uninterrupted_and_refuses_mismatch(self):
        cfg = tiny_config()
        full, part = self.tmp / "full", self.tmp / "part"
        self._run(cfg, full)
        with self.assertRaises(S.Interrupted):
            self._run(cfg, part, stop_after=3)
        man = json.loads((part / "manifest.json").read_text())
        self.assertEqual(man["status"], "interrupted")
        n_done = len(list((part / "fits").glob("*.npz")))
        self.assertEqual(n_done, 3)
        with self.assertRaises(SystemExit):  # restart without --resume is refused
            self._run(cfg, part)
        with self.assertRaises(SystemExit):  # incompatible configuration is refused
            self._run(tiny_config(updates=3), part, resume=True)
        self._run(cfg, part, resume=True)
        for name in ("scores.npz", "queries.npz", "weights.npz"):
            x, y = np.load(full / name), np.load(part / name)
            self.assertEqual(sorted(x.files), sorted(y.files))
            for k in x.files:
                np.testing.assert_array_equal(x[k], y[k])
        self.assertEqual(json.loads((full / "selection.json").read_text())["rates"],
                         json.loads((part / "selection.json").read_text())["rates"])

    def test_smoke_profile_end_to_end(self):
        cfg = S.load_config(HERE / "configs" / "smoke.json")
        out = self.tmp / "smoke"
        self._run(cfg, out, analyze=True)
        for f in ("manifest.json", "selection.json", "training.csv", "validation.csv", "weights.npz",
                  "cases.npz", "scores.npz", "queries.npz", "schema.json", "summary.csv",
                  "contrasts.csv", "behavior.csv", "results.md"):
            self.assertTrue((out / f).exists(), f)
        self.assertTrue(len(list((out / "figures").glob("*.png"))) >= 5)
        sc, q = np.load(out / "scores.npz"), np.load(out / "queries.npz")
        cases = np.load(out / "cases.npz")
        np.testing.assert_array_equal(sc["test_ids"], np.arange(cfg["test_matrices"]))
        np.testing.assert_array_equal(cases["test_ids"], sc["test_ids"])
        schema = json.loads((out / "schema.json").read_text())
        for e in schema["entries"]:
            B = e["budget"]
            r = sc[e["key"] + "__rmse"]
            qq = q[e["key"] + "__queries"]
            self.assertEqual(r.shape, (e["n_axis0"], B + 1, cfg["test_matrices"]))
            self.assertEqual(qq.shape, (e["n_axis0"], B, cfg["test_matrices"]))
            self.assertTrue(np.all(np.isfinite(r)))
            self.assertTrue(np.all((qq >= 0) & (qq < 144)))
            init = cases["test_init"].reshape(-1, 144)
            hold = cases["test_hold"].reshape(-1, 144)
            for n in range(cfg["test_matrices"]):
                cells = qq[:, :, n]
                self.assertFalse(np.any(init[n][cells]) or np.any(hold[n][cells]))
        man = json.loads((out / "manifest.json").read_text())
        self.assertEqual(man["status"], "complete")
        self.assertFalse(man["is_study_result"])
        self.assertIn("SMOKE", (out / "results.md").read_text(encoding="utf-8"))
        rows = A.read_csv(out / "contrasts.csv")
        self.assertEqual({r["name"] for r in rows if r["family"] == "primary"}, {"H1", "H2"})


class TestAuditRegressions(unittest.TestCase):
    """Regression tests added by the audit (runs/audit_v1, docs/update_report.md)."""

    def test_user_offset_broadcasts_across_items(self):
        M = 3
        fixture = {"a": np.arange(M * 12, dtype=float).reshape(M, 12) - 5.0,
                   "z": np.tile(np.repeat(np.array([1, -1], np.int8), 6), (M, 1)),
                   "b": np.linspace(-1, 1, 12)[None].repeat(M, 0), "eps": np.ones((M, 12, 12))}
        X = E.ratings(fixture, sigma=0.0, strength=0.0)
        self.assertTrue(np.all(X.std(axis=2) == 0))            # each user's row is constant
        np.testing.assert_array_equal(X[:, :, 0], fixture["a"])  # ... and equals that user's offset
        self.assertTrue(np.all(np.ptp(X[:, :, 0], axis=1) > 0))  # users differ
        case = E.generate_case(E.case_seedseq(ROOT, E.SPLIT_TEST, 0))
        self.assertEqual(case["a"].shape, (E.N_USERS,))

    def test_noise_conditions_differ_by_scaled_eps_only(self):
        b = bank(20)
        np.testing.assert_allclose(E.ratings(b, 0.8) - E.ratings(b, 0.4), 0.4 * b["eps"], atol=1e-12)

    def test_fixed_order_refits_estimator_after_every_reveal(self):
        b = bank(25)
        X = E.ratings(b, 0.4)
        for seed in (1, 2):
            theta = random_theta(seed)
            fixed = E.evaluate_learned(theta, range(8), "fixed", b, 8, 0.4)
            adaptive = E.evaluate_learned(theta, range(8), "adaptive", b, 8, 0.4)
            np.testing.assert_array_equal(fixed.queries[0], adaptive.queries[0])
            for n in range(25):
                self.assertEqual(len(set(fixed.queries[:, n])), 8)
            flat = (b["init"] | b["hold"]).reshape(25, 144)
            self.assertFalse(np.any(flat[np.arange(25)[None, :], fixed.queries.astype(int)]))
            # replaying the actions with a refit at every step reproduces the trajectory ...
            replay = E.rollout(X, b["hold"], b["init"], b["z"], 8, lambda t, fit, legal: fixed.queries[t])
            np.testing.assert_array_equal(replay.rmse, fixed.rmse)
            np.testing.assert_array_equal(replay.ari, fixed.ari)
            # ... and differs from a frozen estimator, whose holdout RMSE could never change
            self.assertTrue(np.any(np.abs(np.diff(fixed.rmse, axis=0)) > 0))

    def test_return_is_reward_to_go_with_leave_one_out_baseline(self):
        rng = np.random.default_rng(3)
        B, K, F = 4, 5, 3
        u = rng.normal(size=(B + 1, K))
        g = rng.normal(size=(B, K, F))
        G = u[-1] - u[:-1]  # utility[B] - utility[t] for every step t
        base = (G.sum(axis=1, keepdims=True) - G) / (K - 1)
        expected = sum((G[t, k] - base[t, k]) * g[t, k] for t in range(B) for k in range(K)) / K
        np.testing.assert_allclose(E.reinforce_gradient(u, g), expected, rtol=1e-12)

    def test_checkpoint_resume_is_bit_identical(self):
        spec = E.TrainSpec("ari", 3, 0.08, E.PHASE_FINAL, 2, 8, 4, ROOT)
        theta_plain, logs_plain = E.train_policy(spec)  # default path, as used for runs/full
        saved = {}
        theta_cb, _ = E.train_policy(spec, on_update=lambda n, st, lg: saved.setdefault(n, st))
        np.testing.assert_array_equal(theta_plain, theta_cb)
        resumed = {}
        theta_res, logs_res = E.train_policy(spec, init_state=saved[4],
                                             on_update=lambda n, st, lg: resumed.setdefault(n, st))
        np.testing.assert_array_equal(theta_res, theta_plain)
        self.assertEqual(sorted(resumed), [5, 6, 7, 8])
        saved[("r", 8)] = resumed[8]
        np.testing.assert_array_equal(saved[("r", 8)].m1, saved[8].m1)
        np.testing.assert_array_equal(saved[("r", 8)].m2, saved[8].m2)
        np.testing.assert_array_equal(logs_res["final_ari"], logs_plain["final_ari"][4:])
        # a longer configured run reproduces the shorter one's weights at the shorter length
        longer = E.TrainSpec("ari", 3, 0.08, E.PHASE_FINAL, 2, 12, 4, ROOT)
        at8 = {}
        E.train_policy(longer, on_update=lambda n, st, lg: at8.setdefault(n, st))
        np.testing.assert_array_equal(at8[8].theta, theta_plain)

    def test_hidden_values_do_not_change_actions_of_any_chooser(self):
        b = bank(12)
        X = E.ratings(b, 0.4)
        rng = np.random.default_rng(11)
        Xp = X.copy()
        Xp[b["hold"]] = rng.normal(9.0, 4.0, int(b["hold"].sum()))
        zp = -b["z"]
        keys = E.tie_keys(ROOT, E.SPLIT_TEST, 0, b["ids"], 6)
        choosers = [lambda: E.adaptive_chooser(random_theta(5), list(range(8))),
                    lambda: E.fixed_order_chooser(random_theta(5), list(range(8))),
                    lambda: E.heuristic_chooser("uncertainty", keys),
                    lambda: E.heuristic_chooser("random", keys)]
        for make in choosers:
            a = E.rollout(X, b["hold"], b["init"], b["z"], 6, make()).queries
            c = E.rollout(Xp, b["hold"], b["init"], zp, 6, make()).queries
            np.testing.assert_array_equal(a, c)


@unittest.skipUnless((HERE / "runs" / "full" / "manifest.json").exists(),
                     "needs the finished runs/full source run (read-only)")
class TestConvergenceRunner(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="rlq_conv_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _cfg(self, **over):
        cfg = json.loads((HERE / "configs" / "convergence_smoke.json").read_text(encoding="utf-8"))
        cfg.update(dict(label="UNIT TEST", final_seeds=1, updates=6, checkpoints=[2, 4, 6], validation_every=2,
                        episodes_per_update=4, validation_matrices=6, test_matrices=5, bootstrap_draws=20,
                        lr_check={"budget": 12, "objective": "rmse", "rates": [0.04], "screening_seeds": 1}))
        cfg.update(over)
        return cfg

    def test_resume_matches_uninterrupted_and_guards(self):
        import convergence as C
        cfg = self._cfg()
        a, b = self.tmp / "a", self.tmp / "b"
        with self.assertRaises(C.Interrupted):
            C.Runner(cfg, a, False, 1, stop_at_update=3, quiet=True).run(["test"])
        with self.assertRaises(SystemExit):  # non-empty without --resume
            C.Runner(cfg, a, False, 1, quiet=True).run(["test"])
        with self.assertRaises(SystemExit):  # configuration mismatch on resume
            C.Runner(self._cfg(updates=8, checkpoints=[2, 4, 8]), a, True, 1, quiet=True).run(["test"])
        C.Runner(cfg, a, True, 1, quiet=True).run(["test"])
        C.Runner(cfg, b, False, 1, quiet=True).run(["test"])
        for p in sorted((a / "checkpoints").glob("*.npz")):
            with np.load(p) as za, np.load(b / "checkpoints" / p.name) as zb:
                for k in ("theta", "m1", "m2", "step", "val_log"):
                    np.testing.assert_array_equal(za[k], zb[k])
        with np.load(a / "scores.npz") as sa, np.load(b / "scores.npz") as sb:
            for k in sa.files:
                np.testing.assert_array_equal(sa[k], sb[k])
        for f in ("results.md", "checkpoint_differences.csv", "contrasts_by_checkpoint.csv", "replay.json"):
            self.assertTrue((a / f).exists(), f)
        with self.assertRaises(SystemExit):  # output inside the source run is refused
            C.Runner(cfg, HERE / "runs" / "full" / "nested", False, 1, quiet=True).run(["test"])
        self.assertFalse((HERE / "runs" / "full" / "nested").exists())


if __name__ == "__main__":
    unittest.main()
