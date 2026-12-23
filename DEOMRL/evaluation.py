"""Frozen evaluation of trained policies on the MORL-GB benchmark configurations.

The policy receives the rolling history of completed transitions from the
current episode and the evaluation preference.  No parameters are updated and
no target-domain transitions are used for training.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from .envs import register_envs
from .models import UnifiedOfflineMORL
from .weights import equally_spaced_weights


DOMAINS = {
    "halfcheetah": dict(env_id="MOHalfCheetahDR-v5", reward_dim=2, discrete=False,
                        gamma=0.99, horizon=1000, reference=[-100.0, -500.0]),
    "hopper": dict(env_id="MOHopperDR-v5", reward_dim=3, discrete=False,
                   gamma=0.99, horizon=1000, reference=[-100.0, -100.0, -100.0]),
    "humanoid": dict(env_id="MOHumanoidDR-v5", reward_dim=2, discrete=False,
                     gamma=0.99, horizon=1000, reference=[-100.0, -100.0]),
    "lavagrid": dict(env_id="MOLavaGridDR-v0", reward_dim=2, discrete=True,
                     gamma=0.995, horizon=256, reference=[-1000.0, -500.0]),
    "lunarlander": dict(env_id="MOLunarLanderDR-v0", reward_dim=4, discrete=True,
                        gamma=0.99, horizon=1000, reference=[-101.0, -1001.0, -101.0, -101.0]),
}


def default_reference_dir() -> Path:
    explicit = os.environ.get("MORL_GB_REFERENCE_DIR")
    if explicit:
        return Path(explicit).expanduser().resolve()
    root = os.environ.get("MORL_GB_ROOT")
    if root:
        return Path(root).expanduser().resolve() / "experiments" / "plotting" / "data"
    raise RuntimeError("Set MORL_GB_ROOT (MORL-GB checkout) or pass reference_dir")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def object_hash(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    ).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
                         encoding="utf-8")
    temporary.replace(path)


@contextmanager
def preserve_rng():
    states = (random.getstate(), np.random.get_state(), torch.random.get_rng_state())
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        yield
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.random.set_rng_state(states[2])
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def make_env(domain, env_id):
    import gymnasium as gym

    register_envs()
    env = gym.make(env_id, disable_env_checker=True)
    spec = DOMAINS[domain]
    if isinstance(env.action_space, gym.spaces.Discrete) != spec["discrete"]:
        env.close()
        raise ValueError("Environment action space does not match the unified model")
    if env.unwrapped.reward_space.shape != (spec["reward_dim"],):
        env.close()
        raise ValueError("Environment vector reward dimension mismatch")
    return env


def nondominated_unique(points):
    points = np.asarray(points, np.float64)
    if points.ndim != 2 or not np.isfinite(points).all():
        raise ValueError("Front points must be a finite 2-D array")
    points = np.unique(points, axis=0)
    keep = np.ones(len(points), bool)
    for index, point in enumerate(points):
        keep[index] = not np.any(np.all(points >= point, axis=1) & np.any(points > point, axis=1))
    return points[keep]


def hypervolume(points, reference):
    from pymoo.indicators.hv import HV

    points = np.asarray(points, np.float64)
    reference = np.asarray(reference, np.float64)
    points = points[np.all(points >= reference, axis=1)]
    return 0.0 if not len(points) else float(HV(ref_point=-reference).do(-points))


def sparsity(points):
    """Per-objective squared gap sum divided by (number of points - 1)."""
    points = np.asarray(points, np.float64)
    if len(points) < 2:
        return None
    return float(np.square(np.diff(np.sort(points, axis=0), axis=0)).sum() / (len(points) - 1))


class OfficialMetrics:
    """MORL-GB style evaluation metrics on the named configurations."""

    def __init__(self, domain, n_preferences=100, reference_dir=None):
        self.domain = domain
        self.spec = DOMAINS[domain]
        if int(n_preferences) < self.spec["reward_dim"]:
            raise ValueError("Number of preferences must be at least the reward dimension")
        base = Path(reference_dir).expanduser().resolve() if reference_dir else default_reference_dir()
        self.minmax_path = base / "minmax_values" / (self.spec["env_id"] + ".json")
        self.specialist_path = base / "scores" / self.spec["env_id"] / "specialist.csv"
        self.minmax = json.loads(self.minmax_path.read_text(encoding="utf-8"))
        with self.specialist_path.open(encoding="utf-8", newline="") as stream:
            self.specialist = {row["metric"]: float(row["score"]) for row in csv.DictReader(stream)}
        self.preferences = np.asarray(
            equally_spaced_weights(self.spec["reward_dim"], int(n_preferences), seed=42), np.float32
        )
        self.utility_preferences = np.asarray(
            equally_spaced_weights(self.spec["reward_dim"], 100, seed=42), np.float64
        )

    @property
    def test_ids(self):
        return tuple(self.minmax)

    def score(self, discounted_returns, env_id):
        returns = np.asarray(discounted_returns, np.float64)
        if returns.ndim == 3:
            returns = returns.mean(axis=1)
        if returns.ndim != 2 or returns.shape[-1] != self.spec["reward_dim"] or not np.isfinite(returns).all():
            raise ValueError("Returns must be [P, S, R] or [P, R] and average over episodes first")
        mm = self.minmax[env_id]
        low = np.array([mm[str(i)][0] for i in range(returns.shape[-1])])
        high = np.array([mm[str(i)][1] for i in range(returns.shape[-1])])
        if (high <= low).any():
            raise ValueError("Invalid official normalization bounds")
        normalized_unclipped = (returns - low) / (high - low + 1e-8)
        normalized = (np.clip(returns, low, high) - low) / (high - low + 1e-8)
        front = nondominated_unique(returns)
        normalized_front = nondominated_unique(normalized)
        normalized_hv = hypervolume(normalized_front, np.zeros(returns.shape[-1]))
        eum = float(np.max(returns @ self.utility_preferences.T, axis=0).mean())
        specialist_hv = self.specialist["normalized_hypervolume/" + env_id]
        specialist_eum = self.specialist["eum/" + env_id]
        if specialist_hv <= 0 or specialist_eum <= 0:
            raise ValueError("Specialist reference must be positive")
        nhgr_raw, eugr_raw = normalized_hv / specialist_hv, eum / specialist_eum
        return dict(
            nhgr=float(np.clip(nhgr_raw, 0, 1)), eugr=float(np.clip(eugr_raw, 0, 1)),
            nhgr_raw=float(nhgr_raw), eugr_raw=float(eugr_raw), norm_hv=normalized_hv,
            normalized_hv_unclipped=hypervolume(nondominated_unique(normalized_unclipped), np.zeros(returns.shape[-1])),
            raw_hv=hypervolume(front, self.spec["reference"]), raw_hv_reference=self.spec["reference"],
            eum=eum, cardinality=len(front), unique_return_count=len(np.unique(returns, axis=0)),
            sparsity_raw=sparsity(front), sparsity_normalized=sparsity((front - low) / (high - low + 1e-8)),
            objective_spans=np.ptp(front, axis=0).tolist(),
            normalization_clipped_values=int(np.count_nonzero((returns < low) | (returns > high))),
            specialist_norm_hv=float(specialist_hv), specialist_eum=float(specialist_eum),
            minmax_sha256=sha256(self.minmax_path), specialist_sha256=sha256(self.specialist_path),
        )


class CausalContext:
    """Rolling history of completed transitions in the current episode."""

    def __init__(self, manifest, model_config, device):
        self.mu = np.asarray(manifest["obs_mu"], np.float32)
        self.sd = np.asarray(manifest["obs_sd"], np.float32)
        if (self.mu.ndim != 1 or self.mu.shape != self.sd.shape
                or not np.isfinite(self.sd).all() or np.any(self.sd <= 0)):
            raise ValueError("Invalid source observation statistics")
        self.reward_multiplier = float(manifest["reward_multiplier"])
        if not np.isfinite(self.reward_multiplier) or self.reward_multiplier <= 0:
            raise ValueError("Invalid source reward scale")
        self.length = int(model_config.get("context_len", 10))
        self.action_dim = int(model_config["action_dim"])
        self.reward_dim = int(model_config["reward_dim"])
        self.discrete = bool(model_config["discrete"])
        self.device = device
        self.rows = deque(maxlen=self.length)

    def norm(self, obs):
        obs = np.asarray(obs, np.float32)
        if obs.shape != self.mu.shape or not np.isfinite(obs).all():
            raise ValueError("Observation shape does not match source statistics")
        return (obs - self.mu) / self.sd

    def append(self, obs, action, reward, next_obs):
        reward = np.asarray(reward, np.float32)
        if reward.shape != (self.reward_dim,) or not np.isfinite(reward).all():
            raise ValueError("Invalid vector reward")
        self.rows.append((self.norm(obs), action, reward * self.reward_multiplier, self.norm(next_obs)))

    def tensors(self):
        count = len(self.rows)
        obs = np.zeros((self.length, len(self.mu)), np.float32)
        next_obs = np.zeros_like(obs)
        actions = (np.zeros((self.length,), np.int64) if self.discrete
                   else np.zeros((self.length, self.action_dim), np.float32))
        rewards = np.zeros((self.length, self.reward_dim), np.float32)
        mask = np.zeros(self.length, bool)
        for index, row in enumerate(self.rows, start=self.length - count):
            obs[index], actions[index], rewards[index], next_obs[index] = row
            mask[index] = True
        return {name: torch.as_tensor(value[None], device=self.device)
                for name, value in dict(obs=obs, actions=actions, rewards=rewards,
                                        next_obs=next_obs, mask=mask).items()}


def _model_fingerprint(model):
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def evaluate_environment(model, manifest, model_config, env_id, preferences, seeds, horizon):
    domain = manifest["domain"]
    spec = DOMAINS[domain]
    und = np.zeros((len(preferences), len(seeds), spec["reward_dim"]), np.float64)
    disc = np.zeros_like(und)
    lengths = np.zeros(und.shape[:2], np.int32)
    terminated = np.zeros(und.shape[:2], bool)
    truncated = np.zeros_like(terminated)
    device = next(model.parameters()).device
    env = make_env(domain, env_id)
    task_before = (np.asarray(env.unwrapped.get_task(), np.float64)
                   if hasattr(env.unwrapped, "get_task") else None)
    low = getattr(env.action_space, "low", None)
    high = getattr(env.action_space, "high", None)
    if not spec["discrete"]:
        if not (np.allclose(low, manifest["action_low"]) and np.allclose(high, manifest["action_high"])):
            env.close()
            raise ValueError("Source action bounds do not match the environment")
    try:
        for p_index, preference in enumerate(preferences):
            for s_index, seed in enumerate(seeds):
                random.seed(int(seed))
                np.random.seed(int(seed))
                env.unwrapped.np_random = np.random.default_rng(int(seed))
                raw, _ = env.reset(seed=int(seed))
                if task_before is not None and not np.allclose(env.unwrapped.get_task(), task_before,
                                                               atol=1e-6, rtol=0):
                    raise RuntimeError("Environment reset changed the registered configuration")
                history = CausalContext(manifest, model_config, device)
                for step in range(int(horizon)):
                    obs_tensor = torch.as_tensor(history.norm(raw)[None], device=device)
                    pref_tensor = torch.as_tensor(np.asarray(preference, np.float32)[None], device=device)
                    z = model.encode(history.tensors())
                    action_tensor = model.act(obs_tensor, pref_tensor, z, deterministic=True)
                    if spec["discrete"]:
                        action = int(action_tensor.reshape(-1)[0].item())
                        if not env.action_space.contains(action):
                            raise ValueError("Policy returned an invalid discrete action")
                        physical_action = action
                    else:
                        action = action_tensor[0].cpu().numpy()
                        if (action.shape != env.action_space.shape or not np.isfinite(action).all()
                                or np.max(np.abs(action)) > 1.00001):
                            raise ValueError("Policy must return normalized [-1, 1] continuous actions")
                        physical_action = low + (action + 1.0) * 0.5 * (high - low)
                    next_raw, reward, term, trunc, _ = env.step(physical_action)
                    reward = np.asarray(reward, np.float64)
                    und[p_index, s_index] += reward
                    disc[p_index, s_index] += spec["gamma"] ** step * reward
                    history.append(raw, action, reward, next_raw)
                    raw = next_raw
                    lengths[p_index, s_index] = step + 1
                    terminated[p_index, s_index] = bool(term)
                    truncated[p_index, s_index] = bool(trunc)
                    if term or trunc:
                        break
                if task_before is not None and not np.allclose(env.unwrapped.get_task(), task_before,
                                                               atol=1e-6, rtol=0):
                    raise RuntimeError("Configuration changed during an episode")
    finally:
        env.close()
    return dict(undiscounted_returns=und, discounted_returns=disc, episode_lengths=lengths,
                terminated=terminated, truncated=truncated, preferences=np.asarray(preferences),
                eval_seeds=np.asarray(seeds, np.int64))


def plot_front(path, values, env_id):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    points = np.asarray(values).mean(axis=1)
    front = nondominated_unique(points)
    if points.shape[1] > 3:
        from itertools import combinations
        pairs = list(combinations(range(points.shape[1]), 2))
        fig, axes = plt.subplots((len(pairs) + 2) // 3, 3, figsize=(12, 7), squeeze=False)
        for axis, (i, j) in zip(axes.flat, pairs):
            axis.scatter(points[:, i], points[:, j], s=10, alpha=.25, label="measured returns")
            axis.scatter(front[:, i], front[:, j], s=22, label="4D non-dominated returns")
            axis.set_xlabel(f"Discounted objective {i + 1}")
            axis.set_ylabel(f"Discounted objective {j + 1}")
        for axis in list(axes.flat)[len(pairs):]:
            axis.set_visible(False)
        axes.flat[0].legend(fontsize=7)
        fig.suptitle(env_id + " (2D projections of 4D front)")
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)
        return
    fig = plt.figure(figsize=(6, 5))
    if points.shape[1] == 3:
        axis = fig.add_subplot(111, projection="3d")
        axis.scatter(*points.T, s=12, alpha=.35, label="measured returns")
        axis.scatter(*front.T, s=30, label="non-dominated unique returns")
        axis.set_zlabel("Discounted objective 3")
    else:
        axis = fig.add_subplot(111)
        axis.scatter(*points.T, s=12, alpha=.35, label="measured returns")
        axis.scatter(*front.T, s=30, label="non-dominated unique returns")
    axis.set_xlabel("Discounted objective 1")
    axis.set_ylabel("Discounted objective 2")
    axis.set_title(env_id)
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def evaluate_checkpoint(checkpoint_path, out_dir, env_ids=None, n_preferences=100,
                        eval_seeds=(101, 202, 303), device="cpu", max_steps=None,
                        reference_dir=None):
    checkpoint_path, out_dir = Path(checkpoint_path).resolve(), Path(out_dir).resolve()
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    manifest, config = payload["source_manifest"], payload["model_config"]
    domain = manifest["domain"]
    if domain not in DOMAINS:
        raise ValueError("Domain not registered")
    if (bool(config["discrete"]) != DOMAINS[domain]["discrete"]
            or int(config["reward_dim"]) != DOMAINS[domain]["reward_dim"]):
        raise ValueError("Model dimensions do not match the environment")
    if not eval_seeds or int(n_preferences) < 2 or (max_steps is not None and int(max_steps) < 1):
        raise ValueError("Invalid evaluation seeds, preference count or step limit")
    model = UnifiedOfflineMORL(**config).to(device)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    initial_fingerprint = _model_fingerprint(model)
    metrics = OfficialMetrics(domain, n_preferences, reference_dir=reference_dir)
    env_ids = list(metrics.test_ids if env_ids is None else env_ids)
    if not env_ids or len(env_ids) != len(set(env_ids)) or any(eid not in metrics.test_ids for eid in env_ids):
        raise ValueError("Only official named test configurations are accepted")
    horizon = (DOMAINS[domain]["horizon"] if max_steps is None
               else min(int(max_steps), DOMAINS[domain]["horizon"]))
    protocol = dict(
        checkpoint_sha256=sha256(checkpoint_path), model_sha256=initial_fingerprint,
        source_manifest=manifest, n_preferences=int(n_preferences),
        preferences=metrics.preferences.tolist(), eval_seeds=list(map(int, eval_seeds)),
        horizon=horizon, gamma=DOMAINS[domain]["gamma"],
        minmax_sha256=sha256(metrics.minmax_path), specialist_sha256=sha256(metrics.specialist_path),
    )
    protocol_sha = object_hash(protocol)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = {}
    started = time.time()
    with preserve_rng():
        for env_id in env_ids:
            summary_path, raw_path = out_dir / (env_id + ".json"), out_dir / (env_id + ".npz")
            if summary_path.exists():
                existing = json.loads(summary_path.read_text(encoding="utf-8"))
                if existing.get("protocol_sha256") != protocol_sha or not raw_path.is_file() \
                        or existing.get("raw_sha256") != sha256(raw_path):
                    raise ValueError(f"Existing evaluation record does not match: {env_id}")
                rows[env_id] = existing
                continue
            if raw_path.exists():
                raise FileExistsError(f"Raw returns exist without a completion record: {raw_path}")
            tick = time.time()
            arrays = evaluate_environment(model, manifest, config, env_id, metrics.preferences,
                                          eval_seeds, horizon)
            row = metrics.score(arrays["discounted_returns"], env_id)
            row.update(env_id=env_id, protocol_sha256=protocol_sha,
                       environment_steps=int(arrays["episode_lengths"].sum()),
                       wall_seconds=time.time() - tick)
            np.savez_compressed(raw_path, **arrays,
                                discounted_front=nondominated_unique(arrays["discounted_returns"].mean(axis=1)),
                                undiscounted_front=nondominated_unique(arrays["undiscounted_returns"].mean(axis=1)))
            row["raw_sha256"] = sha256(raw_path)
            write_json(summary_path, row)
            plot_front(out_dir / (env_id + "_front.png"), arrays["discounted_returns"], env_id)
            rows[env_id] = row
            print(f"[{domain}] {env_id} NHGR={row['nhgr']:.6f} EUGR={row['eugr']:.6f} "
                  f"CARD={row['cardinality']}", flush=True)
    if _model_fingerprint(model) != initial_fingerprint:
        raise RuntimeError("Evaluation modified model parameters or buffers")
    summary = dict(protocol=protocol, protocol_sha256=protocol_sha,
                   checkpoint=str(checkpoint_path), domain=domain, environments=rows,
                   model_unchanged=True, total_wall_seconds=time.time() - started,
                   mean={key: float(np.mean([r[key] for r in rows.values()]))
                         for key in ("nhgr", "eugr", "norm_hv", "raw_hv", "cardinality")})
    write_json(out_dir / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Frozen evaluation on MORL-GB configurations")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--env-ids", nargs="+")
    parser.add_argument("--n-preferences", type=int, default=100)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--reference-dir", default=None)
    args = parser.parse_args()
    evaluate_checkpoint(args.checkpoint, args.out, args.env_ids, args.n_preferences,
                        args.eval_seeds, args.device, args.max_steps, args.reference_dir)


if __name__ == "__main__":
    main()
