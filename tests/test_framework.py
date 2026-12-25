"""Smoke tests for the unified framework (CPU, synthetic batches)."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from DEOMRL import DEOMRLLearner, DEOMRLModel, ResponseLearner, ResponseModel, UnifiedOfflineMORL
from DEOMRL.learner import default_auxiliary_preferences


def _context(batch, history, obs_dim, action_dim, reward_dim, discrete):
    if discrete:
        actions = torch.randint(action_dim, (batch, history))
    else:
        actions = torch.randn(batch, history, action_dim).tanh()
    return dict(
        obs=torch.randn(batch, history, obs_dim),
        next_obs=torch.randn(batch, history, obs_dim),
        actions=actions,
        rewards=torch.randn(batch, history, reward_dim),
        mask=torch.ones(batch, history),
    )


def _batch(model_config, discrete, batch_size=8, n_query=4, n_configs=2, seed=0):
    torch.manual_seed(seed)
    obs_dim = model_config["obs_dim"]
    action_dim = model_config["action_dim"]
    reward_dim = model_config["reward_dim"]
    history = model_config["context_len"]

    def actions(batch):
        if discrete:
            return torch.randint(action_dim, (batch,))
        return torch.randn(batch, action_dim).tanh()

    batch = dict(
        obs=torch.randn(batch_size, obs_dim),
        next_obs=torch.randn(batch_size, obs_dim),
        actions=actions(batch_size),
        rewards=torch.randn(batch_size, reward_dim),
        prefs=torch.softmax(torch.randn(batch_size, reward_dim), -1),
        terminated=torch.zeros(batch_size),
        task_ids=torch.arange(batch_size) % n_configs,
        context=_context(batch_size, history, obs_dim, action_dim, reward_dim, discrete),
        next_context=_context(batch_size, history, obs_dim, action_dim, reward_dim, discrete),
    )
    query = dict(
        obs=torch.randn(n_query, obs_dim),
        next_obs=torch.randn(n_query, obs_dim),
        actions=actions(n_query),
        rewards=torch.randn(n_query, reward_dim),
        terminated=torch.zeros(n_query),
        task_ids=torch.arange(n_query) % n_configs,
        next_context=_context(n_query, history, obs_dim, action_dim, reward_dim, discrete),
    )
    batch["representation"] = dict(
        query=query,
        first=_context(n_query, history, obs_dim, action_dim, reward_dim, discrete),
        second=_context(n_query, history, obs_dim, action_dim, reward_dim, discrete),
    )
    return batch


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        self.obs_dim, self.action_dim, self.reward_dim = 5, 3, 2
        self.history = 4

    def model(self, discrete=False):
        return UnifiedOfflineMORL(self.obs_dim, self.action_dim, self.reward_dim, discrete,
                                  hidden_dim=16, latent_dim=8, context_len=self.history)

    def test_encode_padding_and_permutation(self):
        model = self.model()
        context = _context(4, self.history, self.obs_dim, self.action_dim, self.reward_dim, False)
        z = model.encode(context)
        permutation = torch.tensor([3, 1, 0, 2])
        permuted = {key: value[:, permutation] for key, value in context.items()}
        torch.testing.assert_close(z, model.encode(permuted), atol=1e-7, rtol=1e-6)
        context["mask"][:, 2:] = 0
        expected = model.encode(context)
        for key in ("obs", "next_obs", "actions", "rewards"):
            context[key][:, 2:] = float("nan")
        torch.testing.assert_close(expected, model.encode(context))
        context["mask"].zero_()
        torch.testing.assert_close(model.encode(context), torch.zeros(4, 8))

    def test_shapes_for_both_action_spaces(self):
        for discrete in (False, True):
            model = self.model(discrete)
            obs = torch.randn(4, self.obs_dim)
            preference = torch.softmax(torch.randn(4, self.reward_dim), -1)
            context = _context(4, self.history, self.obs_dim, self.action_dim, self.reward_dim, discrete)
            z = model.encode(context)
            actions = (torch.randint(self.action_dim, (4,)) if discrete
                       else torch.randn(4, self.action_dim).tanh())
            action = model.act(obs, preference, z)
            self.assertEqual(action.shape, (4,) if discrete else (4, self.action_dim))
            q1, q2 = model.q(obs, preference, z, actions)
            self.assertEqual(q1.shape, (4,))
            self.assertEqual(q2.shape, (4,))
            self.assertEqual(model.value(obs, preference, z).shape, (4,))
            loss = model.awr_actor_loss(obs, preference, z, actions, torch.randn(4))
            loss.backward()
            self.assertTrue(any(p.grad is not None for p in model.actor.parameters()))
            for module in (model.encoder, model.q1, model.q2, model.v):
                self.assertTrue(all(p.grad is None for p in module.parameters()))


class LearnerTests(unittest.TestCase):
    def make(self, discrete=False):
        torch.manual_seed(7)
        config = dict(obs_dim=5, action_dim=3, reward_dim=3 if not discrete else 2,
                      discrete=discrete, hidden_dim=16, latent_dim=8, context_len=4)
        model = ResponseModel(**config)
        learner = ResponseLearner(model, value_warmup=0, value_ramp_end=1)
        batch = _batch(config, discrete, seed=3)
        return model, learner, batch

    def test_default_auxiliary_preferences(self):
        prefs = default_auxiliary_preferences(2)
        self.assertEqual(prefs.shape, (4, 2))
        np.testing.assert_allclose(prefs.sum(1), 1.0)
        self.assertEqual(default_auxiliary_preferences(4).shape, (5, 4))

    def test_representation_gradient_isolation(self):
        model, learner, batch = self.make()
        loss, metrics = learner.representation_loss(batch)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(metrics["value_preservation"], 0.0)
        loss.backward()
        self.assertTrue(any(p.grad is not None for p in model.encoder.parameters()))
        self.assertTrue(any(p.grad is not None for p in model.response_decoder.parameters()))
        for module in (model.q1, model.q2, model.actor, model.v):
            self.assertTrue(all(p.grad is None for p in module.parameters()))

        model.zero_grad(set_to_none=True)
        learner.optimizers["v"].zero_grad(set_to_none=True)
        with torch.no_grad():
            z = model.encode(batch["context"])
        q1, q2 = learner.target.q(batch["obs"], batch["prefs"], z, batch["actions"])
        value_loss = (torch.minimum(q1, q2) - model.value(batch["obs"], batch["prefs"], z)).square().mean()
        value_loss.backward()
        self.assertTrue(all(p.grad is None for p in model.encoder.parameters()))

    def test_update_runs_for_both_action_spaces(self):
        for discrete in (False, True):
            model, learner, batch = self.make(discrete)
            before = [p.detach().clone() for p in model.encoder.parameters()]
            metrics = learner.update(batch)
            for key in ("response_loss", "invariance_loss", "value_preservation",
                        "representation_loss", "actor_loss", "value_loss", "q_loss",
                        "encoder_grad", "q_abs"):
                self.assertIn(key, metrics)
                self.assertTrue(np.isfinite(metrics[key]), key)
            self.assertTrue(any(not torch.equal(a, b) for a, b in
                                zip(before, model.encoder.parameters())))
            self.assertEqual(learner.update_count, 1)

    def test_aliases_and_ablation_arms(self):
        self.assertIs(DEOMRLModel, ResponseModel)
        self.assertIs(DEOMRLLearner, ResponseLearner)
        config = dict(obs_dim=5, action_dim=3, reward_dim=2, discrete=False,
                      hidden_dim=16, latent_dim=8, context_len=4)
        batch = _batch(config, discrete=False, seed=11)
        for weights in (
            dict(prediction_weight=0.0, alignment_weight=0.1, value_weight=0.1),
            dict(prediction_weight=1.0, alignment_weight=0.0, value_weight=0.1),
            dict(prediction_weight=1.0, alignment_weight=0.1, value_weight=0.0),
        ):
            model = DEOMRLModel(**config)
            learner = DEOMRLLearner(model, value_warmup=0, value_ramp_end=1, **weights)
            metrics = learner.update(batch)
            self.assertTrue(all(np.isfinite(v) for v in metrics.values()))


if __name__ == "__main__":
    unittest.main()
