"""Tests for extension.py.  Run: python -m unittest test_extension"""
import unittest

import numpy as np

import experiment as E
import extension as X

CFG = {"budget": 4, "root_seed": 7, "checkpoints": [3]}


def job(kind="linear", hidden=0, **k):
    return dict(dict(kind=kind, hidden=hidden, lr=0.05, entropy=0.0, episodes=8, objective="rmse", replicate=0,
                     phase=E.PHASE_FINAL, updates=3), **k)


class TestExtension(unittest.TestCase):
    def test_linear_matches_original_trainer(self):
        for obj in E.OBJECTIVES:
            saved, _ = X.train(CFG, job(objective=obj))
            theta, _ = E.train_policy(E.TrainSpec(obj, 4, 0.05, E.PHASE_FINAL, 0, 3, 8, 7))
            np.testing.assert_allclose(saved[3], theta, rtol=1e-9, atol=1e-12)

    def test_gradient_matches_finite_differences(self):
        """Score-function gradient plus entropy gradient, for both policy classes."""
        rng = np.random.default_rng(0)
        x = rng.normal(size=(2, 3, E.N_CELLS, X.F))
        legal = rng.random((2, 3, E.N_CELLS)) < 0.5
        act = np.array([[np.flatnonzero(l)[4] for l in row] for row in legal])
        adv, ent = rng.normal(size=(2, 3)), 0.3
        for pol in (X.Linear(), X.MLP(5)):
            th = rng.normal(size=pol.size) * 0.4

            def f(t):
                p = X.softmax(pol.scores(t, x), legal)
                lp = np.log(np.where(p > 0, p, 1.0))
                return (adv * np.take_along_axis(lp, act[..., None], -1)[..., 0]).sum() - ent * (p * lp).sum()

            p = X.softmax(pol.scores(th, x), legal)
            g = pol.backward(th, x, X.score_cotangent(p, act, adv, ent))
            num = np.array([(f(th + h) - f(th - h)) / 2e-6 for h in np.eye(pol.size) * 1e-6])
            np.testing.assert_allclose(g, num, rtol=1e-5, atol=1e-6)

    def test_softmax_only_legal(self):
        p = X.softmax(np.zeros((1, 4)), np.array([[True, False, True, False]]))
        np.testing.assert_array_equal(p, [[0.5, 0, 0.5, 0]])

    def test_network_starts_uniform_and_training_repeats(self):
        pol = X.MLP(6)
        th = pol.init(np.random.default_rng(1))
        self.assertTrue(np.all(pol.scores(th, np.random.default_rng(2).normal(size=(3, X.F))) == 0))
        a, b = X.train(CFG, job("mlp", 6))[0][3], X.train(CFG, job("mlp", 6))[0][3]
        np.testing.assert_array_equal(a, b)
        self.assertTrue(np.any(a != th))

    def test_network_ignores_hidden_data(self):
        """Changing held-out ratings and true groups must not change a query."""
        bank = E.make_bank(7, E.SPLIT_TEST, range(20))
        th = np.random.default_rng(3).normal(size=X.MLP(6).size)
        pol, R = X.MLP(6), E.ratings(bank, 0.4)
        choose = lambda t, fit, legal: E.greedy_action(pol.scores(th, E.build_features(fit)), legal)
        q1 = E.rollout(R, bank["hold"], bank["init"], bank["z"], 6, choose).queries
        q2 = E.rollout(np.where(bank["hold"], 99.0, R), bank["hold"], bank["init"], -bank["z"][:, ::-1], 6, choose).queries
        np.testing.assert_array_equal(q1, q2)

    def test_bootstrap_means(self):
        x = np.arange(6.0).reshape(2, 3)
        self.assertAlmostEqual(X.bootstrap_means(x, np.ones((1, 2)), np.ones((1, 3)))[0], x.mean())
        self.assertAlmostEqual(X.bootstrap_means(x, np.array([[2., 0]]), np.array([[0, 0, 3.]]))[0], 2.0)


if __name__ == "__main__":
    unittest.main()
