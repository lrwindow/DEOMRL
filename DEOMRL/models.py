"""Networks for DEOMRL (Dynamic-Environment Offline Multi-Objective RL)."""
from __future__ import annotations

from contextlib import contextmanager
import math
from typing import Dict, Mapping, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.distributions import Categorical, Normal
import torch.nn.functional as F


def _mlp(input_dim: int, output_dim: int, hidden_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim), nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        nn.Linear(hidden_dim, output_dim),
    )


@contextmanager
def frozen_parameters(module: nn.Module):
    """Freeze a module's parameters while keeping gradients w.r.t. its inputs."""
    flags = [parameter.requires_grad for parameter in module.parameters()]
    try:
        for parameter in module.parameters():
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, flag in zip(module.parameters(), flags):
            parameter.requires_grad_(flag)


class ContextEncoder(nn.Module):
    """Per-transition encoder with masked mean pooling; an empty history yields zero."""

    def __init__(self, input_dim: int, latent_dim: int, hidden_dim: int):
        super().__init__()
        self.transition_encoder = _mlp(input_dim, latent_dim, hidden_dim)

    def forward(self, features: Tensor, mask: Tensor) -> Tensor:
        weights = mask.to(dtype=features.dtype).unsqueeze(-1)
        encoded = self.transition_encoder(features)
        count = weights.sum(dim=1)
        pooled = (encoded * weights).sum(dim=1) / count.clamp_min(1.0)
        return pooled.tanh() * (count > 0).to(pooled.dtype)


class UnifiedOfflineMORL(nn.Module):
    """Preference-conditioned actor, twin Q and state value with a history encoder.

    The same model handles continuous and discrete action spaces; only the
    action distribution differs.

    Context mapping:
        obs, next_obs: [B, H, obs_dim]
        actions: continuous [B, H, action_dim], discrete [B, H] or [B, H, 1]
        rewards: [B, H, reward_dim] raw vector rewards
        mask: [B, H], 1 for completed transitions of the same configuration.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        reward_dim: int,
        discrete: bool = False,
        hidden_dim: int = 256,
        latent_dim: int = 32,
        context_len: int = 10,
        noise_dim: int = 16,
        encoder_hidden_dim: Optional[int] = None,
        critic_hidden_dim: Optional[int] = None,
    ):
        super().__init__()
        if min(obs_dim, action_dim, reward_dim, hidden_dim, latent_dim, context_len, noise_dim) < 1:
            raise ValueError("Dimensions and context_len must be positive")
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.reward_dim = int(reward_dim)
        self.discrete = bool(discrete)
        self.latent_dim = int(latent_dim)
        self.context_len = int(context_len)
        self.noise_dim = int(noise_dim)
        eh = hidden_dim if encoder_hidden_dim is None else encoder_hidden_dim
        qh = hidden_dim if critic_hidden_dim is None else critic_hidden_dim
        if any(int(x) != x or x < 1 for x in (eh, qh)):
            raise ValueError("Encoder/critic hidden widths must be positive integers")
        # Transition feature: [s, feat(a), r, s' - s].
        transition_dim = 2 * obs_dim + action_dim + reward_dim
        self.encoder = ContextEncoder(transition_dim, latent_dim, int(eh))
        decision_dim = obs_dim + reward_dim + latent_dim
        self.actor = _mlp(decision_dim, action_dim if discrete else 2 * action_dim, hidden_dim)
        self.q1 = _mlp(decision_dim + action_dim, 1, int(qh))
        self.q2 = _mlp(decision_dim + action_dim, 1, int(qh))
        self.v = _mlp(decision_dim, 1, int(qh))

    def action_features(self, actions: Tensor) -> Tensor:
        if self.discrete:
            return F.one_hot(actions.long(), self.action_dim).to(next(self.parameters()).dtype)
        if actions.shape[-1] != self.action_dim:
            raise ValueError("Last dimension of continuous actions must equal action_dim")
        return actions.to(dtype=next(self.parameters()).dtype)

    def encode(self, context: Mapping[str, Tensor]) -> Tensor:
        obs, next_obs = context["obs"], context["next_obs"]
        if obs.ndim != 3 or next_obs.shape != obs.shape or obs.shape[-1] != self.obs_dim:
            raise ValueError("context obs/next_obs must be [B, H, obs_dim]")
        mask = context.get("mask")
        if mask is None:
            mask = obs.new_ones(obs.shape[:2])
        if mask.shape != obs.shape[:2]:
            raise ValueError("context mask must be [B, H]")
        if not torch.isfinite(mask).all() or not ((mask == 0) | (mask == 1)).all():
            raise ValueError("context mask only allows 0/1")
        context_actions = context["actions"]
        if self.discrete and context_actions.ndim == 3 and context_actions.shape[-1] == 1:
            context_actions = context_actions.squeeze(-1)
        action_features = self.action_features(context_actions)
        rewards = context["rewards"]
        if rewards.shape != (*obs.shape[:2], self.reward_dim):
            raise ValueError("context rewards must be [B, H, reward_dim]")
        if action_features.shape != (*obs.shape[:2], self.action_dim):
            raise ValueError("context actions have the wrong dimension")
        features = torch.cat([obs, action_features, rewards, next_obs - obs], dim=-1)
        # Zero invalid positions so padding values cannot enter the MLP.
        features = torch.where(mask.unsqueeze(-1).bool(), features, torch.zeros_like(features))
        return self.encoder(features, mask)

    def append_context(
        self,
        context: Mapping[str, Tensor],
        obs: Tensor,
        actions: Tensor,
        rewards: Tensor,
        next_obs: Tensor,
    ) -> Dict[str, Tensor]:
        """Append one completed transition to the right end of a fixed-length history."""
        old_actions = context["actions"]
        if self.discrete:
            if old_actions.ndim == 3:
                old_actions = old_actions.squeeze(-1)
            actions = actions.reshape(obs.shape[0])
        result = {
            "obs": torch.cat([context["obs"][:, 1:], obs.unsqueeze(1)], dim=1),
            "next_obs": torch.cat([context["next_obs"][:, 1:], next_obs.unsqueeze(1)], dim=1),
            "actions": torch.cat([old_actions[:, 1:], actions.unsqueeze(1)], dim=1),
            "rewards": torch.cat([context["rewards"][:, 1:], rewards.unsqueeze(1)], dim=1),
        }
        mask = context.get("mask", obs.new_ones(context["obs"].shape[:2]))
        result["mask"] = torch.cat([mask[:, 1:], mask.new_ones(mask.shape[0], 1)], dim=1)
        return result

    def encode_next(self, context: Mapping[str, Tensor], obs: Tensor, actions: Tensor,
                    rewards: Tensor, next_obs: Tensor) -> Tensor:
        return self.encode(self.append_context(context, obs, actions, rewards, next_obs))

    def decision_features(self, obs: Tensor, preference: Tensor, z: Tensor) -> Tensor:
        return torch.cat([obs, preference, z], dim=-1)

    def distribution(self, obs: Tensor, preference: Tensor, z: Tensor):
        output = self.actor(self.decision_features(obs, preference, z))
        if self.discrete:
            return Categorical(logits=output)
        mean, log_std = output.chunk(2, dim=-1)
        return Normal(mean, log_std.clamp(-5.0, 2.0).exp())

    def actor_log_prob(self, obs: Tensor, preference: Tensor, z: Tensor, actions: Tensor) -> Tensor:
        distribution = self.distribution(obs, preference, z)
        if self.discrete:
            return distribution.log_prob(actions.long().reshape(obs.shape[:-1]))
        # Squashed Gaussian policy: clip boundary actions to keep atanh finite.
        action = actions.clamp(-1.0 + 1e-4, 1.0 - 1e-4)
        raw = torch.atanh(action)
        log_jacobian = 2.0 * (torch.log(action.new_tensor(2.0)) - raw - F.softplus(-2.0 * raw))
        return (distribution.log_prob(raw) - log_jacobian).sum(dim=-1)

    def act(self, obs: Tensor, preference: Tensor, z: Tensor, deterministic: bool = True) -> Tensor:
        distribution = self.distribution(obs, preference, z)
        if self.discrete:
            return distribution.logits.argmax(dim=-1) if deterministic else distribution.sample()
        return (distribution.mean if deterministic else distribution.rsample()).tanh()

    def q(self, obs: Tensor, preference: Tensor, z: Tensor, actions: Tensor) -> Tuple[Tensor, Tensor]:
        if self.discrete and actions.ndim == obs.ndim and actions.shape[-1] == 1:
            actions = actions.squeeze(-1)
        features = torch.cat([self.decision_features(obs, preference, z), self.action_features(actions)], dim=-1)
        return self.q1(features).squeeze(-1), self.q2(features).squeeze(-1)

    def value(self, obs: Tensor, preference: Tensor, z: Tensor) -> Tensor:
        return self.v(self.decision_features(obs, preference, z)).squeeze(-1)

    def awr_actor_loss(
        self,
        obs: Tensor,
        preference: Tensor,
        z: Tensor,
        actions: Tensor,
        advantage: Tensor,
        temperature: float = 3.0,
        max_weight: float = 100.0,
    ) -> Tensor:
        if temperature <= 0 or max_weight <= 0:
            raise ValueError("temperature and max_weight must be positive")
        weight = (advantage.detach() * temperature).clamp(max=math.log(max_weight)).exp()
        return -(weight * self.actor_log_prob(obs, preference, z.detach(), actions)).mean()


class ResponseModel(UnifiedOfflineMORL):
    """DEOMRL model with a masked history encoder, MO-IQL controller, and response decoder."""

    def __init__(self, **config):
        super().__init__(**config)
        hidden_dim = int(config.get("hidden_dim", 256))
        self.response_decoder = _mlp(
            self.obs_dim + self.action_dim + self.latent_dim,
            self.obs_dim + self.reward_dim,
            hidden_dim,
        )


DEOMRLModel = ResponseModel
