"""Offline data sampling for the unified framework.

Contexts are built from completed transitions of the same episode and
configuration.  Configuration labels and collection preferences are used for
grouping and auxiliary objectives only; they are never appended to the
history encoding inputs.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .dataset import DatasetV3, DatasetV31

ENV_ID_TO_DOMAIN = {
    "MOHalfCheetahDR-v5": "halfcheetah",
    "MOHopperDR-v5": "hopper",
    "MOHumanoidDR-v5": "humanoid",
    "MOLunarLanderDR-v0": "lunarlander",
    "MOLavaGridDR-v0": "lavagrid",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class OfflineSource:
    """Balanced sampler over configurations, collection preferences and steps."""

    def __init__(self, data_root, context_len: int = 10):
        if int(context_len) != context_len or context_len < 1:
            raise ValueError("context_len must be a positive integer")
        self.data_root = Path(data_root)
        self.metadata = json.loads((self.data_root / "metadata.json").read_text(encoding="utf-8"))
        qa_path = self.data_root / "qa_report.json"
        if qa_path.is_file():
            qa = json.loads(qa_path.read_text(encoding="utf-8"))
            if qa.get("passed") is not True:
                raise ValueError(f"Dataset did not pass QA: {self.data_root}")
        env_id = self.metadata["env"]["id"]
        if env_id not in ENV_ID_TO_DOMAIN:
            raise ValueError(f"Unknown environment id: {env_id}")
        self.domain = ENV_ID_TO_DOMAIN[env_id]
        self.context_len = int(context_len)
        self.ds = (DatasetV31(self.data_root, history=False)
                   if self.metadata.get("version") == "3.1.0"
                   else DatasetV3(self.data_root, history=False))
        try:
            self._initialize()
        except Exception:
            self.ds.close()
            raise

    def _initialize(self):
        ds, env = self.ds, self.metadata["env"]
        self.fields = ds.fields
        self.episodes = {key: np.asarray(value) for key, value in ds.episodes.items()}
        self.obs_mu = np.asarray(ds.obs_mu, dtype=np.float32)
        self.obs_sd = np.asarray(ds.obs_sd, dtype=np.float32)
        self.reward_multiplier = float(ds.reward_multiplier)
        self.discrete = not env.get("continuous", self.domain != "lavagrid")
        self.obs_dim = int(env["obs_dim"])
        self.reward_dim = int(env["reward_dim"])
        self.action_dim = int(env["action_n"] if self.discrete else env["action_dim"])
        if (self.obs_mu.shape != (self.obs_dim,) or self.obs_sd.shape != self.obs_mu.shape
                or not np.isfinite(self.obs_mu).all() or not np.isfinite(self.obs_sd).all()
                or np.any(self.obs_sd <= 0) or not np.isfinite(self.reward_multiplier)
                or self.reward_multiplier <= 0):
            raise ValueError("Invalid training normalization statistics")
        if self.discrete:
            self.action_low = np.zeros(self.action_dim, dtype=np.float32)
            self.action_high = np.ones(self.action_dim, dtype=np.float32)
        else:
            self.action_low = np.asarray(env["action_low"], dtype=np.float32)
            self.action_high = np.asarray(env["action_high"], dtype=np.float32)
            if (self.action_low.shape != (self.action_dim,)
                    or self.action_high.shape != self.action_low.shape
                    or not np.isfinite(self.action_low).all()
                    or not np.isfinite(self.action_high).all()
                    or np.any(self.action_high <= self.action_low)):
                raise ValueError("Invalid native action bounds")
        if ds.stats.get("fitted_on") not in ("train_main_only", "train_split_main_preference_rows"):
            raise ValueError("Normalization must be fitted on training main-preference rows only")
        ep = self.episodes
        allowed = (ep["split_id"] == 0) & (ep["preference_group"] == 0)
        self.train_config_ids = np.asarray(sorted(ds.train_config_ids), dtype=np.int64)
        self.train_episode_indices = np.flatnonzero(allowed)
        self.episodes_by_config = {}
        self.main_preferences = len(self.metadata["preferences"]["main"])
        if not self.main_preferences or not len(self.train_config_ids):
            raise ValueError("No training configurations or main preferences")
        for config_id in self.train_config_ids:
            selected = np.flatnonzero(allowed & (ep["config_id"] == config_id))
            preferences = ep["preference_index"][selected]
            if (len(selected) != self.main_preferences
                    or set(map(int, preferences)) != set(range(self.main_preferences))):
                raise ValueError(f"Incomplete or duplicated main-preference episodes for config {config_id}")
            selected = selected[np.argsort(preferences)]
            if np.any(ep["length"][selected] <= 0):
                raise ValueError("Training episode lengths must be positive")
            self.episodes_by_config[int(config_id)] = selected
        if not np.array_equal(np.sort(np.unique(ep["config_id"][allowed])), self.train_config_ids):
            raise ValueError("Training episodes do not match the training configuration split")
        self.train_rows = ds.train_rows
        self.n_train = len(self.train_rows)
        if self.n_train != int(ds.stats["train_rows"]):
            raise ValueError("Training row count does not match training statistics")

        total = int(self.metadata["n_transitions"])
        expected_widths = {
            "obs": self.obs_dim, "next_obs": self.obs_dim,
            "rewards": self.reward_dim, "omegas": self.reward_dim,
            "actions": 1 if self.discrete else self.action_dim,
            "teacher_actions": 1 if self.discrete else self.action_dim,
            "task_vectors": int(env["task_dim"]),
        }
        field_headers = {}
        for key, array in self.fields.items():
            expected = ((total, expected_widths[key]) if key in expected_widths else (total,))
            if array.shape != expected:
                raise ValueError(f"Field shape mismatch: {key}: {array.shape} != {expected}")
            path = self.data_root / "transitions" / f"{key}.npy"
            stat = path.stat()
            offset = int(array.offset)
            if stat.st_size != offset + array.nbytes:
                raise ValueError(f"Unexpected NPY file length: {key}")
            with path.open("rb") as handle:
                header_digest = hashlib.sha256(handle.read(offset)).hexdigest()
            field_headers[key] = dict(shape=list(array.shape), dtype=str(array.dtype),
                                      file_bytes=stat.st_size, header_bytes=offset,
                                      header_sha256=header_digest)
        small_files = ("metadata.json", "stats.json", "splits.json", "episodes.npz",
                       "qa_report.json", "plan/dataset_plan.json", "plan/sha256.json")
        hashes = {name: _sha(self.data_root / name) for name in small_files
                  if (self.data_root / name).is_file()}
        self.manifest = dict(
            domain=self.domain, data_root=str(self.data_root),
            env_id=env["id"], schema_version=self.metadata["schema_version"],
            obs_mu=self.obs_mu.tolist(), obs_sd=self.obs_sd.tolist(),
            action_low=self.action_low.tolist(), action_high=self.action_high.tolist(),
            action_coordinates="native_categories" if self.discrete else "normalized_-1_1",
            reward_multiplier=self.reward_multiplier, reward_representation="scaled_vector",
            train_rows=self.n_train, train_episodes=len(self.train_episode_indices),
            train_config_ids=self.train_config_ids.tolist(),
            train_config_count=len(self.train_config_ids),
            main_preferences=self.main_preferences, split_id=0, preference_group=0,
            plan_sha256=self.metadata.get("plan_sha256"),
            published_transitions_sha256=self.metadata.get("transitions_sha256"),
            file_sha256=hashes, field_headers=field_headers, context_len=self.context_len,
        )

    @property
    def model_config(self) -> dict:
        return dict(obs_dim=self.obs_dim, action_dim=self.action_dim, reward_dim=self.reward_dim,
                    discrete=self.discrete, hidden_dim=256, latent_dim=32,
                    context_len=self.context_len, noise_dim=16)

    def norm(self, values):
        return (np.asarray(values, dtype=np.float32) - self.obs_mu) / self.obs_sd

    def normalized_actions(self, actions):
        raw = np.asarray(actions)
        if self.discrete:
            if raw.shape[-1:] != (1,):
                raise ValueError("Native discrete actions must have a trailing dimension of 1")
            if (not np.isfinite(raw).all() or np.any(raw != raw.astype(np.int64))
                    or np.any(raw < 0) or np.any(raw >= self.action_dim)):
                raise ValueError("Illegal discrete action in the dataset")
            return raw[..., 0].astype(np.int64)
        raw = np.asarray(raw, dtype=np.float32)
        if (not np.isfinite(raw).all() or np.any(raw < self.action_low - 1e-5)
                or np.any(raw > self.action_high + 1e-5)):
            raise ValueError("Continuous action outside native bounds")
        return 2.0 * (raw - self.action_low) / (self.action_high - self.action_low) - 1.0

    def environment_action(self, action):
        """Map a policy action to the environment action."""
        value = np.asarray(action)
        if self.discrete:
            if value.size != 1 or not np.isfinite(value).all() or np.any(value != value.astype(np.int64)):
                raise ValueError("Discrete action must be a single integer class")
            result = int(value.reshape(-1)[0])
            if not 0 <= result < self.action_dim:
                raise ValueError("Discrete action out of range")
            return result
        value = np.asarray(action, dtype=np.float32)
        if value.shape != (self.action_dim,) or not np.isfinite(value).all() or np.any(np.abs(value) > 1.00001):
            raise ValueError("Policy continuous action must be in [-1, 1]")
        return self.action_low + (value + 1.0) * 0.5 * (self.action_high - self.action_low)

    def _context(self, rows, *, next_state):
        fields, H = self.fields, self.context_len
        step = np.asarray(fields["step_index"][rows], dtype=np.int64)
        start = rows - step
        offsets = np.arange(-H, 0, dtype=np.int64)
        relative = step[:, None] + int(next_state) + offsets[None]
        mask = relative >= 0
        indices = start[:, None] + np.maximum(relative, 0)
        if (not np.all(fields["episode_id"][indices][mask]
                       == np.broadcast_to(fields["episode_id"][rows, None], indices.shape)[mask])
                or not np.all(fields["config_id"][indices][mask]
                              == np.broadcast_to(fields["config_id"][rows, None], indices.shape)[mask])):
            raise ValueError("Context crosses an episode or configuration boundary")
        result = dict(
            obs=self.norm(fields["obs"][indices]),
            actions=self.normalized_actions(fields["actions"][indices]),
            rewards=np.asarray(fields["rewards"][indices], np.float32) * self.reward_multiplier,
            next_obs=self.norm(fields["next_obs"][indices]),
            mask=mask.astype(np.float32),
        )
        for key in ("obs", "actions", "rewards", "next_obs"):
            result[key][~mask] = 0
        return result

    def batch_for_rows(self, rows, device="cpu"):
        """Build a training batch for explicit dataset rows."""
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        fields = self.fields
        if not len(rows) or np.any(rows < 0) or np.any(rows >= len(fields["obs"])):
            raise ValueError("Row indices are empty or out of range")
        if (np.any(fields["split_id"][rows] != 0) or np.any(fields["preference_group"][rows] != 0)
                or not np.isin(fields["config_id"][rows], self.train_config_ids).all()):
            raise ValueError("Held-out rows cannot be used for training batches")
        arrays = dict(
            obs=self.norm(fields["obs"][rows]),
            actions=self.normalized_actions(fields["actions"][rows]),
            rewards=np.asarray(fields["rewards"][rows], np.float32) * self.reward_multiplier,
            next_obs=self.norm(fields["next_obs"][rows]),
            prefs=np.asarray(fields["omegas"][rows], np.float32),
            terminated=np.asarray(fields["terminated"][rows], np.float32),
            task_ids=np.asarray(fields["config_id"][rows], np.int64),
            config_id=np.asarray(fields["config_id"][rows], np.int64),
            episode_id=np.asarray(fields["episode_id"][rows], np.int64),
            preference_index=np.asarray(fields["preference_index"][rows], np.int64),
            row_indices=rows.copy(),
        )

        def tensorize(mapping):
            return {key: torch.as_tensor(np.ascontiguousarray(value), device=device)
                    for key, value in mapping.items()}

        result = tensorize(arrays)
        result["context"] = tensorize(self._context(rows, next_state=False))
        result["next_context"] = tensorize(self._context(rows, next_state=True))
        return result

    def sample(self, batch_size, rng, device, tasks_per_batch=8):
        """Sample control transitions balanced over configurations and preferences."""
        if (int(batch_size) != batch_size or batch_size < 1
                or int(tasks_per_batch) != tasks_per_batch or tasks_per_batch < 1):
            raise ValueError("batch_size and tasks_per_batch must be positive integers")
        count = min(int(tasks_per_batch), int(batch_size), len(self.train_config_ids))
        selected = rng.choice(self.train_config_ids, size=count, replace=False)
        sizes = np.full(count, int(batch_size) // count, dtype=np.int64)
        sizes[:int(batch_size) % count] += 1
        rows = []
        episodes = self.episodes
        for config_id, size in zip(selected, sizes):
            choices = self.episodes_by_config[int(config_id)]
            balanced = np.concatenate([
                rng.permutation(choices)
                for _ in range((int(size) + len(choices) - 1) // len(choices))
            ])[:size]
            lengths = np.asarray(episodes["length"][balanced], np.int64)
            steps = rng.integers(0, lengths)
            rows.append(np.asarray(episodes["start_row"][balanced], np.int64) + steps)
        all_rows = np.concatenate(rows)
        rng.shuffle(all_rows)
        return self.batch_for_rows(all_rows, device=device)

    def _episode_rows(self, episode, n, rng, nonempty=False):
        length = int(self.episodes["length"][episode])
        if length <= int(nonempty):
            raise ValueError("Episode is too short for a non-empty context")
        return int(self.episodes["start_row"][episode]) + rng.integers(int(nonempty), length, size=n)

    def sample_candidate(self, rng, device, batch_size=256, tasks_per_batch=8, queries_per_config=8):
        """Sample one training batch with representation query pairs.

        For each configuration in the batch, the query transitions come from
        one collection-preference episode and the two history contexts come
        from two other collection-preference episodes of the same configuration.
        """
        batch = self.sample(batch_size, rng, device, tasks_per_batch=tasks_per_batch)
        configs = np.unique(batch["task_ids"].detach().cpu().numpy())
        if self.main_preferences < 3:
            raise ValueError("At least three main preferences are required for query pairing")
        query_pref, first_pref, second_pref = rng.choice(self.main_preferences, 3, replace=False)
        query_rows, first_rows, second_rows = [], [], []
        for config_id in configs:
            episodes = self.episodes_by_config[int(config_id)]
            query_rows.extend(self._episode_rows(episodes[query_pref], queries_per_config, rng))
            first_rows.extend(self._episode_rows(episodes[first_pref], queries_per_config, rng, nonempty=True))
            second_rows.extend(self._episode_rows(episodes[second_pref], queries_per_config, rng, nonempty=True))
        query_rows, first_rows, second_rows = map(np.asarray, (query_rows, first_rows, second_rows))
        for donor in (first_rows, second_rows):
            if not np.array_equal(self.fields["config_id"][donor], self.fields["config_id"][query_rows]):
                raise ValueError("History and query must share the same configuration")
            if np.any(self.fields["episode_id"][donor] == self.fields["episode_id"][query_rows]):
                raise ValueError("History and query must come from different episodes")

        query = self.batch_for_rows(query_rows, device)

        def tensor_context(rows):
            return {key: torch.as_tensor(np.ascontiguousarray(value), device=device)
                    for key, value in self._context(rows, next_state=False).items()}

        batch["representation"] = dict(
            query=query, first=tensor_context(first_rows), second=tensor_context(second_rows)
        )
        preferences = rng.dirichlet(np.ones(self.reward_dim), size=batch_size).astype(np.float32)
        vertices = rng.random(batch_size) < 0.2
        if vertices.any():
            preferences[vertices] = np.eye(self.reward_dim, dtype=np.float32)[
                rng.integers(0, self.reward_dim, size=int(vertices.sum()))
            ]
        batch["prefs"] = torch.as_tensor(preferences, device=device)
        return batch

    def close(self):
        self.ds.close()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()
