"""Memory-mapped reader for the offline dataset format (v3 / v3.1)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FIELDS = (
    "obs", "next_obs", "actions", "teacher_actions", "rewards", "omegas",
    "task_vectors", "dones", "terminated", "truncated", "episode_id",
    "step_index", "config_id", "preference_index", "preference_group", "split_id",
)


class DatasetV3:
    """Read an offline dataset directory.

    The dataset directory contains ``metadata.json``, ``stats.json``,
    ``splits.json``, ``episodes.npz`` and ``transitions/<field>.npy``.
    """

    def __init__(self, root, history: bool = False):
        self.root = Path(root)
        self.metadata = json.loads((self.root / "metadata.json").read_text(encoding="utf-8"))
        self.stats = json.loads((self.root / "stats.json").read_text(encoding="utf-8"))
        self.splits = json.loads((self.root / "splits.json").read_text(encoding="utf-8"))
        episodes = np.load(self.root / "episodes.npz")
        self.episodes = {key: episodes[key] for key in episodes.files}
        self.history = bool(history)
        self.history_len = int(self.metadata.get("history", {}).get("len", 2))
        self.fields = {
            name: np.load(self.root / "transitions" / (name + ".npy"), mmap_mode="r")
            for name in FIELDS
        }
        self.obs_mu = np.asarray(self.stats["obs_mu"], dtype=np.float32)
        self.obs_sd = np.asarray(self.stats["obs_sd"], dtype=np.float32)
        self.reward_multiplier = float(self.stats["reward_multiplier"])
        self.train_config_ids = [int(c) for c in self.splits["train"]["config_ids"]]
        mask = (self.episodes["split_id"] == 0) & (self.episodes["preference_group"] == 0)
        rows = [np.arange(int(start), int(start) + int(length), dtype=np.int64)
                for start, length in zip(self.episodes["start_row"][mask], self.episodes["length"][mask])]
        self.train_rows = np.concatenate(rows) if rows else np.empty(0, dtype=np.int64)

    def close(self):
        for array in self.fields.values():
            mmap = getattr(array, "_mmap", None)
            if mmap is not None:
                mmap.close()

    def norm(self, obs):
        return (np.asarray(obs, dtype=np.float32) - self.obs_mu) / self.obs_sd


class DatasetV31(DatasetV3):
    """Reader for the v3.1 layout (same on-disk fields as v3)."""
