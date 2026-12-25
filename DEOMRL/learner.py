"""Training objectives for DEOMRL (Dynamic-Environment Offline Multi-Objective RL).

The learner combines a preference-conditioned MO-IQL controller with three
representation objectives for the history encoder:

* response prediction    -- predict the next-state delta and vector reward of
                           a query transition from two histories of the same
                           configuration;
* cross-preference alignment -- conditional MMD between the two history
                           representation groups within each configuration;
* multi-preference value preservation -- temporal-difference value targets
                           evaluated under a set of auxiliary preferences.

Control gradients are isolated from the encoder: control targets are computed
from detached representations, while the encoder is updated with the gradient
of the representation loss.
"""
from __future__ import annotations

import copy
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from .models import ResponseModel, frozen_parameters


def default_auxiliary_preferences(reward_dim: int) -> np.ndarray:
    """Default auxiliary preference set used by the value-preservation loss."""
    if reward_dim == 2:
        return np.array(
            [[0.0, 1.0], [1.0 / 3.0, 2.0 / 3.0], [2.0 / 3.0, 1.0 / 3.0], [1.0, 0.0]],
            dtype=np.float32,
        )
    vertices = np.eye(reward_dim, dtype=np.float32)
    uniform = np.full((1, reward_dim), 1.0 / reward_dim, dtype=np.float32)
    return np.concatenate([vertices, uniform], axis=0)


class ResponseLearner:
    """MO-IQL control update with the three representation objectives."""

    def __init__(
        self,
        model: ResponseModel,
        *,
        gamma: float = 0.99,
        lr: float = 3e-4,
        expectile: float = 0.7,
        advantage_temperature: float = 3.0,
        advantage_cap: float = 100.0,
        target_tau: float = 0.005,
        max_grad_norm: float = 10.0,
        prediction_weight: float = 1.0,
        alignment_weight: float = 0.1,
        value_weight: float = 0.1,
        value_warmup: int = 20000,
        value_ramp_end: int = 60000,
        auxiliary_preferences: Optional[np.ndarray] = None,
    ):
        if not (0.0 <= gamma <= 1.0 and lr > 0.0 and 0.0 < expectile < 1.0):
            raise ValueError("Invalid gamma/lr/expectile")
        if advantage_temperature <= 0.0 or advantage_cap <= 0.0:
            raise ValueError("advantage_temperature and advantage_cap must be positive")
        if min(prediction_weight, alignment_weight, value_weight, max_grad_norm) < 0.0:
            raise ValueError("Loss weights and grad-norm limit must be non-negative")
        if not (0 <= value_warmup < value_ramp_end):
            raise ValueError("Require 0 <= value_warmup < value_ramp_end")

        self.model = model
        self.target = copy.deepcopy(model).requires_grad_(False)
        self.gamma = float(gamma)
        self.expectile = float(expectile)
        self.advantage_temperature = float(advantage_temperature)
        self.advantage_cap = float(advantage_cap)
        self.target_tau = float(target_tau)
        self.max_grad_norm = float(max_grad_norm)
        self.prediction_weight = float(prediction_weight)
        self.alignment_weight = float(alignment_weight)
        self.value_weight = float(value_weight)
        self.value_warmup = int(value_warmup)
        self.value_ramp_end = int(value_ramp_end)

        if auxiliary_preferences is None:
            auxiliary_preferences = default_auxiliary_preferences(model.reward_dim)
        auxiliary_preferences = np.asarray(auxiliary_preferences, dtype=np.float32)
        if auxiliary_preferences.ndim != 2 or auxiliary_preferences.shape[1] != model.reward_dim:
            raise ValueError("auxiliary_preferences must have shape [K, reward_dim]")
        if np.any(auxiliary_preferences < 0) or not np.allclose(auxiliary_preferences.sum(1), 1.0, atol=1e-5):
            raise ValueError("auxiliary_preferences rows must be distributions")
        self.auxiliary_preferences = torch.as_tensor(auxiliary_preferences)

        self.optimizers = {
            "encoder": torch.optim.Adam(model.encoder.parameters(), lr=lr),
            "decoder": torch.optim.Adam(model.response_decoder.parameters(), lr=lr),
            "actor": torch.optim.Adam(model.actor.parameters(), lr=lr),
            "q": torch.optim.Adam(list(model.q1.parameters()) + list(model.q2.parameters()), lr=lr),
            "v": torch.optim.Adam(model.v.parameters(), lr=lr),
        }
        self.update_count = 0

    @property
    def value_coefficient(self) -> float:
        ramp = min(1.0, max(0.0, (self.update_count - self.value_warmup)
                            / (self.value_ramp_end - self.value_warmup)))
        return self.value_weight * ramp

    def representation_loss(self, batch):
        """Return (loss, metrics) for the three representation objectives."""
        model = self.model
        representation = batch["representation"]
        query = representation["query"]
        z1 = model.encode(representation["first"])
        z2 = model.encode(representation["second"])

        # 1. Response prediction on a real query transition.
        target_response = torch.cat((query["next_obs"] - query["obs"], query["rewards"]), dim=-1)
        query_actions = model.action_features(query["actions"])
        decoder_inputs = [torch.cat((query["obs"], query_actions, z), dim=-1) for z in (z1, z2)]
        response = torch.stack([
            F.smooth_l1_loss(model.response_decoder(inputs), target_response)
            for inputs in decoder_inputs
        ]).mean()

        # 2. Conditional MMD between cross-preference history groups per configuration.
        invariance = []
        for config_id in query["task_ids"].unique():
            same = query["task_ids"] == config_id
            a, b = z1[same], z2[same]
            kernel = lambda u, v: torch.exp(-torch.cdist(u, v).square() / model.latent_dim)
            invariance.append(
                kernel(a, a).mean() + kernel(b, b).mean() - 2.0 * kernel(a, b).mean()
            )
        invariance = torch.stack(invariance).mean()

        # 3. Multi-preference value preservation with frozen critics.
        preferences = self.auxiliary_preferences.to(device=z1.device, dtype=z1.dtype)
        n, k = len(z1), len(preferences)
        weights = preferences[None].expand(n, -1, -1).reshape(n * k, -1)

        def repeat(t: torch.Tensor) -> torch.Tensor:
            return t[:, None].expand(-1, k, *t.shape[1:]).reshape(n * k, *t.shape[1:])

        with torch.no_grad():
            next_z = self.target.encode(query["next_context"])
            target = (repeat(query["rewards"]) * weights).sum(-1) + self.gamma * (
                1.0 - repeat(query["terminated"])
            ) * self.target.value(repeat(query["next_obs"]), weights, repeat(next_z))
        with frozen_parameters(model.q1), frozen_parameters(model.q2):
            terms = []
            for z in (z1, z2):
                terms.extend(
                    F.smooth_l1_loss(v, target)
                    for v in model.q(repeat(query["obs"]), weights, repeat(z), repeat(query["actions"]))
                )
            value = torch.stack(terms).mean()

        coefficient = self.value_coefficient
        loss = (self.prediction_weight * response
                + self.alignment_weight * invariance
                + coefficient * value)
        metrics = dict(
            response_loss=float(response.detach()),
            invariance_loss=float(invariance.detach()),
            value_preservation=float(value.detach()),
            value_weight=coefficient,
            representation_loss=float(loss.detach()),
        )
        return loss, metrics

    def _step(self, name: str, loss: torch.Tensor, parameters) -> float:
        optimizer = self.optimizers[name]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(list(parameters), self.max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        return float(norm)

    def update(self, batch):
        """Perform one gradient update; return scalar diagnostics."""
        self.update_count += 1
        model = self.model
        for optimizer in self.optimizers.values():
            optimizer.zero_grad(set_to_none=True)

        # Encoder + response decoder (only the decoder is stepped here; the
        # encoder gradient is kept until the control updates have finished).
        loss, metrics = self.representation_loss(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.response_decoder.parameters(), self.max_grad_norm, error_if_nonfinite=True
        )
        self.optimizers["decoder"].step()

        obs, preferences, actions = batch["obs"], batch["prefs"], batch["actions"]
        with torch.no_grad():
            z = model.encode(batch["context"])
            next_z = model.encode(batch["next_context"])
            q1, q2 = self.target.q(obs, preferences, z, actions)
            q_min = torch.minimum(q1, q2)

        # State value: expectile regression against the target twin-Q minimum.
        difference = q_min - model.value(obs, preferences, z)
        value_loss = (torch.where(difference > 0, self.expectile, 1.0 - self.expectile)
                      * difference.square()).mean()
        self._step("v", value_loss, model.v.parameters())

        # Policy: advantage-weighted regression.
        with torch.no_grad():
            advantage = q_min - model.value(obs, preferences, z)
        actor_loss = model.awr_actor_loss(
            obs, preferences, z, actions, advantage,
            temperature=self.advantage_temperature, max_weight=self.advantage_cap,
        )
        self._step("actor", actor_loss, model.actor.parameters())

        # Twin action values: Bellman regression with the updated state value.
        with torch.no_grad():
            target = (batch["rewards"] * preferences).sum(-1) + self.gamma * (
                1.0 - batch["terminated"]
            ) * model.value(batch["next_obs"], preferences, next_z)
        q1, q2 = model.q(obs, preferences, z, actions)
        q_loss = ((q1 - target).square() + (q2 - target).square()).mean()
        self._step("q", q_loss, list(model.q1.parameters()) + list(model.q2.parameters()))

        # Encoder step using the gradient saved from the representation loss.
        encoder_norm = torch.nn.utils.clip_grad_norm_(
            model.encoder.parameters(), self.max_grad_norm, error_if_nonfinite=True
        )
        self.optimizers["encoder"].step()

        with torch.no_grad():
            for name in ("encoder", "v", "q1", "q2"):
                for current, target_param in zip(getattr(model, name).parameters(),
                                                 getattr(self.target, name).parameters()):
                    target_param.lerp_(current, self.target_tau)

        metrics.update(
            actor_loss=float(actor_loss.detach()),
            value_loss=float(value_loss.detach()),
            q_loss=float(q_loss.detach()),
            encoder_grad=float(encoder_norm),
            q_abs=float(q_min.abs().mean()),
        )
        if not all(np.isfinite(value) for value in metrics.values()):
            raise FloatingPointError("Non-finite training metrics")
        return metrics

    def state_dict(self):
        return dict(
            model=self.model.state_dict(),
            target=self.target.state_dict(),
            update_count=self.update_count,
            optimizers={name: optimizer.state_dict() for name, optimizer in self.optimizers.items()},
        )

    def load_state_dict(self, state):
        self.model.load_state_dict(state["model"])
        self.target.load_state_dict(state["target"])
        self.update_count = int(state["update_count"])
        for name, optimizer_state in state["optimizers"].items():
            self.optimizers[name].load_state_dict(optimizer_state)


DEOMRLLearner = ResponseLearner
