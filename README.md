# DEOMRL: Unified Offline Multi-Objective Reinforcement Learning

Implementation of a unified framework for offline multi-objective reinforcement
learning under changing environment dynamics. A preference-conditioned
multi-objective IQL controller is coupled with a history encoder trained by
three objectives:

1. **Response prediction** — a shared encoder maps histories of completed
   transitions to a latent representation; a response decoder predicts the
   next-state delta and vector reward of a real query transition from two
   histories of the same configuration.
2. **Cross-preference alignment** — conditional MMD aligns the two history
   representation groups within each configuration.
3. **Multi-preference value preservation** — temporal-difference value targets
   under a set of auxiliary preferences constrain the encoder through frozen
   critics.

Control updates use the history representation as an input; the encoder is
updated by the representation objectives only.

## Layout

| Path | Description |
| --- | --- |
| `DEOMRL/models.py` | `UnifiedOfflineMORL` (history encoder, actor, twin Q, state value) and `ResponseModel` (adds the response decoder) |
| `DEOMRL/learner.py` | `ResponseLearner`: the three representation losses and the MO-IQL control update |
| `DEOMRL/data.py` | `OfflineSource`: balanced sampler, context builder and query-pair sampling |
| `DEOMRL/dataset.py` | Memory-mapped reader for the offline dataset layout |
| `DEOMRL/evaluation.py` | Frozen evaluation on MORL-GB configurations: NHGR, EUGR, HV, NHV, EUM, sparsity, cardinality |
| `DEOMRL/envs.py` | Registration helper for the MORL-GB environments |
| `DEOMRL/weights.py` | Riesz s-energy preference weights |
| `DEOMRL/train.py` | Training entry point |
| `tests/test_framework.py` | CPU smoke tests with synthetic batches |

## Setup

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

The multi-objective benchmark environments (`MOHalfCheetahDR-v5`,
`MOHopperDR-v5`, `MOHumanoidDR-v5`, `MOLunarLanderDR-v0`) and the official
evaluation reference data are provided by
[MORL-GB](https://github.com/JaydenTeoh/MORL-Generalization). Clone MORL-GB and
point `MORL_GB_ROOT` to its checkout:

```bash
export MORL_GB_ROOT=/path/to/MORL-GB
```

- Environments are registered through `$MORL_GB_ROOT/envs/register_envs.py`.
- Reference files are read from `$MORL_GB_ROOT/experiments/plotting/data`
  (`minmax_values/` and `scores/`). Set `MORL_GB_REFERENCE_DIR` to override
  this location.

## Dataset

`OfflineSource` reads an offline dataset directory with the v3 / v3.1 layout:

```text
<data-root>/
├── metadata.json
├── stats.json
├── splits.json
├── episodes.npz
├── qa_report.json
└── transitions/
    ├── obs.npy
    ├── next_obs.npy
    ├── actions.npy
    ├── rewards.npy
    ├── omegas.npy
    ├── task_vectors.npy
    ├── terminated.npy
    ├── truncated.npy
    ├── episode_id.npy
    ├── step_index.npy
    ├── config_id.npy
    ├── preference_index.npy
    ├── preference_group.npy
    └── split_id.npy
```

`stats.json` contains the training statistics `obs_mu`, `obs_sd` and
`reward_multiplier`. Training uses main-preference episodes of the training
configuration split (`split_id == 0`, `preference_group == 0`).

## Training

```bash
python -m DEOMRL.train \
    --data-root /path/to/data_halfcheetah_sb_dr_v3 \
    --output-dir runs/halfcheetah \
    --updates 100000 \
    --context-len 256 \
    --device cuda
```

Default hyperparameters:

| Parameter | Value |
| --- | --- |
| Representation dim `D_z` | 32 |
| Hidden width | 256 |
| History window `H` | 256 |
| Batch size | 256 |
| Configurations per batch | 8 |
| Queries per configuration | 8 |
| Loss weights (response / alignment / value) | 1.0 / 0.1 / 0.1 |
| Value weight ramp | 20k → 60k updates |
| Discount `gamma` | 0.99 |
| Expectile `tau` | 0.7 |
| AWR temperature / cap | 3.0 / 100.0 |
| Target smoothing | 0.005 |
| Optimizer / learning rate | Adam / 3e-4 |
| Gradient norm clip | 10.0 |

Outputs written to `--output-dir`:

- `model_<step>.pt` — evaluation checkpoint (`model`, `response_decoder`,
  `model_config`, `source_manifest`, `update`), saved at `--eval-steps` and at
  the final update
- `latest.pt` — resumable training state, saved every `--checkpoint-every`
  updates (use `--resume` to continue)
- `losses.jsonl` — training diagnostics logged every `--log-every` updates
- `protocol.json` — training configuration

## Evaluation

```bash
python -m DEOMRL.evaluation \
    --checkpoint runs/halfcheetah/model_100000.pt \
    --out runs/halfcheetah/eval_100000 \
    --device cpu
```

Optional arguments: `--env-ids` (subset of named test configurations),
`--n-preferences` (default 100), `--eval-seeds` (default 101 202 303),
`--max-steps`, `--reference-dir`.

The evaluation reports NHGR, EUGR, normalized HV, raw HV, EUM, sparsity and
front cardinality in `summary.json`, together with per-configuration files and
front plots.

## Tests

```bash
python -m unittest discover -s tests -v
```
