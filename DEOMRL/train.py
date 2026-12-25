"""Train DEOMRL (Dynamic-Environment Offline Multi-Objective RL) on an offline dataset."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .data import OfflineSource
from .learner import ResponseLearner
from .models import ResponseModel


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path,
                        help="offline dataset directory (metadata.json, stats.json, transitions/, ...)")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--updates", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None,
                        help="device for training (default: cuda if available else cpu)")
    parser.add_argument("--context-len", type=int, default=256, help="history window length H")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--tasks-per-batch", type=int, default=8)
    parser.add_argument("--queries-per-config", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--checkpoint-every", type=int, default=2000,
                        help="interval for saving the resumable latest.pt")
    parser.add_argument("--eval-steps", type=int, nargs="*", default=[],
                        help="updates at which model_<step>.pt is saved for evaluation "
                             "(the final update is always saved)")
    parser.add_argument("--resume", action="store_true", help="resume from output-dir/latest.pt")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--expectile", type=float, default=0.7)
    parser.add_argument("--advantage-temperature", type=float, default=3.0)
    parser.add_argument("--advantage-cap", type=float, default=100.0)
    parser.add_argument("--target-tau", type=float, default=0.005)
    parser.add_argument("--prediction-weight", type=float, default=1.0)
    parser.add_argument("--alignment-weight", type=float, default=0.1)
    parser.add_argument("--value-weight", type=float, default=0.1)
    parser.add_argument("--value-warmup", type=int, default=20000)
    parser.add_argument("--value-ramp-end", type=int, default=60000)
    return parser


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
                         encoding="utf-8")
    temporary.replace(path)


def base_model_state(model: ResponseModel) -> dict:
    """State dict of the control/encoder model without the response decoder."""
    return {key: value for key, value in model.state_dict().items()
            if not key.startswith("response_decoder.")}


def save_eval_checkpoint(path: Path, model: ResponseModel, model_config: dict,
                         source_manifest: dict, update: int) -> None:
    payload = dict(
        model=base_model_state(model),
        response_decoder=model.response_decoder.state_dict(),
        model_config=model_config,
        source_manifest=source_manifest,
        update=int(update),
    )
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train(args) -> None:
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with OfflineSource(args.data_root, context_len=args.context_len) as source:
        model_config = dict(
            obs_dim=source.obs_dim, action_dim=source.action_dim, reward_dim=source.reward_dim,
            discrete=source.discrete, hidden_dim=args.hidden_dim, latent_dim=args.latent_dim,
            context_len=args.context_len,
        )
        model = ResponseModel(**model_config).to(device)
        learner = ResponseLearner(
            model,
            gamma=args.gamma, lr=args.lr, expectile=args.expectile,
            advantage_temperature=args.advantage_temperature, advantage_cap=args.advantage_cap,
            target_tau=args.target_tau,
            prediction_weight=args.prediction_weight,
            alignment_weight=args.alignment_weight,
            value_weight=args.value_weight,
            value_warmup=args.value_warmup, value_ramp_end=args.value_ramp_end,
        )
        rng = np.random.default_rng(args.seed)
        protocol = dict(
            data_root=str(args.data_root), domain=source.domain,
            model_config=model_config, seed=int(args.seed), updates=int(args.updates),
            batch_size=int(args.batch_size), tasks_per_batch=int(args.tasks_per_batch),
            queries_per_config=int(args.queries_per_config),
            lr=args.lr, gamma=args.gamma, expectile=args.expectile,
            advantage_temperature=args.advantage_temperature, advantage_cap=args.advantage_cap,
            target_tau=args.target_tau, prediction_weight=args.prediction_weight,
            alignment_weight=args.alignment_weight, value_weight=args.value_weight,
            value_warmup=int(args.value_warmup), value_ramp_end=int(args.value_ramp_end),
        )
        start = 0
        latest = args.output_dir / "latest.pt"
        if args.resume and latest.exists():
            saved = torch.load(latest, map_location=device, weights_only=False)
            learner.load_state_dict(saved["learner"])
            rng.bit_generator.state = saved["rng"]
            start = int(saved["update"])
            print(json.dumps(dict(event="resume", update=start)), flush=True)
        write_json(args.output_dir / "protocol.json", protocol)

        checkpoints = set(int(step) for step in args.eval_steps)
        elapsed = 0.0
        tick = time.monotonic()
        for step in range(start + 1, args.updates + 1):
            batch = source.sample_candidate(
                rng, device, batch_size=args.batch_size,
                tasks_per_batch=args.tasks_per_batch,
                queries_per_config=args.queries_per_config,
            )
            metrics = learner.update(batch)
            if step == 1 or step % args.log_every == 0:
                row = dict(update=step, seconds=elapsed + time.monotonic() - tick, **metrics)
                with (args.output_dir / "losses.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                print(json.dumps(row), flush=True)
            if step % args.checkpoint_every == 0 or step in checkpoints or step == args.updates:
                temporary = args.output_dir / "latest.tmp"
                torch.save(dict(learner=learner.state_dict(), update=step, rng=rng.bit_generator.state,
                                model_config=model_config), temporary)
                temporary.replace(latest)
            if step in checkpoints or step == args.updates:
                save_eval_checkpoint(args.output_dir / f"model_{step}.pt", model, model_config,
                                     source.manifest, step)
        write_json(args.output_dir / "train_done.json", dict(update=args.updates))


def main():
    args = build_parser().parse_args()
    train(args)


if __name__ == "__main__":
    main()
