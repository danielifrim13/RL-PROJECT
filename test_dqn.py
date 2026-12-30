"""Tests for dqn.py.  Run: python -m unittest test_dqn"""
import unittest

import numpy as np

import dqn as Q
import experiment as E

CFG = dict(budget=4, root_seed=7, checkpoints=[3], episodes=8, minibatch=16, steps_per_iteration=4,
           replay_iterations=2, epsilon_end=0.1, epsilon_iterations=2, validation_matrices=8)
JOB = dict(hidden=5, lr=0.01, gamma=0.9, sync=1, objective="rmse", replicate=0, phase=E.PHASE_FINAL, updates=3)


class TestDQN(unittest.TestCase):
    def test_gradient_matches_finite_differences(self):
        rng = np.random.default_rng(0)
        net = Q.QNet(5)
        th, x, y = rng.normal(size=net.size), rng.normal(size=(30, Q.F)), rng.normal(size=30) * 2
        g = net.loss_grad(th, x, y)[1]
        num = [(net.loss_grad(th + h, x, y)[0] - net.loss_grad(th - h, x, y)[0]) / 2e-6 for h in np.eye(net.size) * 1e-6]
        np.testing.assert_allclose(g, num, rtol=1e-5, atol=1e-7)

    def test_both_forward_passes_agree(self):
        """q() (used to act) and loss_grad() (used to learn) compute the same value."""
        rng = np.random.default_rng(1)
        net = Q.QNet(5)
        th, x, rem = rng.normal(size=net.size), rng.normal(size=(20, 8)), rng.random(20)
        q = net.q(th, x, rem)
        self.assertLess(net.loss_grad(th, np.column_stack([x, rem]), q)[0], 1e-20)
        np.testing.assert_allclose(net.q(th, x, 0.5), net.q(th, x, np.full(20, 0.5)))

    def test_targets_by_hand(self):
        """Best legal next value is used, illegal cells are ignored, and the last query has no future."""
        rng = np.random.default_rng(2)
        net, buf = Q.QNet(5), Q.Replay(2, 4, 3)
        buf.n = 2
        buf.x[:] = rng.normal(size=buf.x.shape)
        buf.legal[:] = rng.random(buf.legal.shape) < 0.3
        buf.r[:] = rng.normal(size=buf.r.shape)
        th = rng.normal(size=net.size)
        idx = tuple(np.array(v) for v in zip(*[(i, t, k) for i in range(2) for t in range(4) for k in range(3)]))
        y = Q.targets(net, th, buf, idx, 0.9, chunk=5)
        for n, (i, t, k) in enumerate(zip(*idx)):
            want = buf.r[i, t, k]
            if t < 3:
                q = net.q(th, buf.x[i, t + 1, k].astype(float), 1 - (t + 1) / 4)
                want = want + 0.9 * max(q[c] for c in range(E.N_CELLS) if buf.legal[i, t + 1, k, c])
            self.assertAlmostEqual(float(y[n]), float(want), places=4)

    def test_epsilon_schedule(self):
        self.assertEqual([Q.epsilon(CFG, u) for u in (0, 2, 9)], [1.0, 0.1, 0.1])
        self.assertAlmostEqual(Q.epsilon(CFG, 1), 0.55)

    def test_training_repeats_and_learns_something(self):
        a, b = Q.train(CFG, JOB)[0][3], Q.train(CFG, JOB)[0][3]
        np.testing.assert_array_equal(a, b)
        self.assertTrue(np.any(a[-6:] != 0))
        self.assertTrue(np.any(a != Q.train(CFG, dict(JOB, objective="ari"))[0][3]))

    def test_agent_ignores_hidden_data(self):
        """Changing held-out ratings and true groups must not change a query."""
        bank = E.make_bank(7, E.SPLIT_TEST, range(20))
        net, R = Q.QNet(6), E.ratings(bank, 0.4)
        th = np.random.default_rng(3).normal(size=net.size)
        choose = lambda t, fit, legal: E.greedy_action(net.q(th, E.build_features(fit), 1 - t / 6), legal)
        q1 = E.rollout(R, bank["hold"], bank["init"], bank["z"], 6, choose).queries
        q2 = E.rollout(np.where(bank["hold"], 99.0, R), bank["hold"], bank["init"], -bank["z"][:, ::-1], 6, choose).queries
        np.testing.assert_array_equal(q1, q2)
        np.testing.assert_array_equal(q1, Q.evaluate(6, th, bank, 6, 0.4).queries)


if __name__ == "__main__":
    unittest.main()
