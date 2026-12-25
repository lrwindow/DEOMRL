# DEOMRL: Dynamic-Environment Offline Multi-Objective Reinforcement Learning

Official implementation of **DEOMRL** for the paper *"Dynamic-Environment Offline Multi-Objective Reinforcement Learning via Aligned Dynamics Representation"*.

DEOMRL couples a masked mean history encoder with a preference-conditioned multi-objective implicit Q-learning (MO-IQL) controller under strict gradient isolation. The history encoder is updated exclusively by three complementary representation objectives:

1. **Response prediction ($\mathcal{L}_{\mathrm{pred}}$)** — a shared encoder maps causal histories of completed transitions to latent dynamics embeddings $z^{(1)}, z^{(2)}$; a response decoder $D_\xi$ predicts the state delta and vector reward of an independent query transition from the same configuration using a Huber loss.
2. **Within-configuration cross-preference alignment ($\mathcal{L}_{\mathrm{align}}$)** — conditional RBF maximum mean discrepancy (MMD) aligns the two cross-preference embedding distributions within each configuration to suppress behavioral distribution bias.
3. **Multi-preference value preservation ($\mathcal{L}_{\mathrm{mo}}$)** — temporal-difference value targets evaluated under an auxiliary preference set backpropagate long-horizon decision signals into the encoder through frozen twin critics (linearly ramped over 20k–60k updates).

Routine MO-IQL control updates ($\mathcal{L}_V, \mathcal{L}_Q, \mathcal{L}_\pi$) receive stop-gradient embeddings $\operatorname{sg}(z)$, and test-time evaluation keeps all network parameters frozen while rolling the history online from the policy's own transitions.

## Repository Layout

| Path | Description |
| --- | --- |
| `DEOMRL/models.py` | `ContextEncoder`, `UnifiedOfflineMORL`, `ResponseModel` (`DEOMRLModel`) |
| `DEOMRL/learner.py` | `ResponseLearner` (`DEOMRLLearner`): the three representation objectives and gradient-isolated MO-IQL updates |
| `DEOMRL/data.py` | `OfflineSource`: balanced configuration/preference sampler, causal history builder, and cross-preference query pairing |
| `DEOMRL/dataset.py` | Memory-mapped reader for the `v3` / `v3.1` offline dataset layout |
| `DEOMRL/evaluation.py` | Frozen-parameter evaluation on MORL-GB test configurations (HV, NHV, NHGR, EUGR, SP, cardinality) |
| `DEOMRL/envs.py` | Environment registration helper for the MORL-GB benchmarks |
| `DEOMRL/weights.py` | Riesz s-energy preference weight generator |
| `DEOMRL/train.py` | CLI entry point for training and ablations |
| `tests/test_framework.py` | CPU unit tests covering padding invariance, gradient isolation, ablations, and continuous/discrete action spaces |

## Installation

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

The four benchmark environments evaluated in the paper (`MOHopperDR-v5`, `MOHumanoidDR-v5`, `MOHalfCheetahDR-v5`, `MOLunarLanderDR-v0`) and the official normalization/specialist reference files are provided by [MORL-GB](https://github.com/JaydenTeoh/MORL-Generalization). Clone MORL-GB and set `MORL_GB_ROOT`:

```bash
export MORL_GB_ROOT=/path/to/MORL-GB
```

- Environments are registered via `$MORL_GB_ROOT/envs/register_envs.py`.
- Official reference files are loaded from `$MORL_GB_ROOT/experiments/plotting/data` (`minmax_values/` and `scores/`). Set `MORL_GB_REFERENCE_DIR` to override this path.

## Dataset Protocol & Layout

Because the full four-domain offline datasets total ~17.8 GB (Hopper ~2.0 GB, Humanoid ~12.4 GB, HalfCheetah ~3.0 GB, LunarLander ~0.4 GB), raw transition arrays are not stored in this Git repository. Datasets are collected from the publicly available MORL-GB benchmark using pre-trained MORL/D-SB+PSA policy populations across 400 training configurations × 7 main collection preferences (2,800 episodes per domain), with normalization statistics (`obs_mu`, `obs_sd`, `reward_multiplier`) fitted strictly on training-split main-preference rows (`split_id == 0`, `preference_group == 0`). Full offline datasets are available from the corresponding author upon reasonable request.

`OfflineSource` expects the following `v3` / `v3.1` directory layout:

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

## Training & Ablations

### Full DEOMRL

```bash
python -m DEOMRL.train \
    --data-root /path/to/data_hopper_dr_v31 \
    --output-dir runs/hopper_s42 \
    --updates 100000 \
    --seed 42 \
    --context-len 256 \
    --device cuda
```

### Component Ablations (Paper Section 5.4)

```bash
# w/o Response Prediction
python -m DEOMRL.train --data-root <DATA> --output-dir runs/ablation_no_pred --prediction-weight 0.0

# w/o Cross-Preference Alignment
python -m DEOMRL.train --data-root <DATA> --output-dir runs/ablation_no_align --alignment-weight 0.0

# w/o Multi-Preference Value Preservation
python -m DEOMRL.train --data-root <DATA> --output-dir runs/ablation_no_value --value-weight 0.0
```

### Default Hyperparameters (Matches Table 2 of the Paper)

| Parameter | Symbol | Value |
| --- | --- | --- |
| History window | $H$ | 256 |
| Latent dimension | $D_z$ | 32 |
| MLP hidden layers | — | 2 layers × 256 units, ReLU |
| Control batch / configs / query pairs | — | 256 / 8 / 64 (8 per config) |
| Loss weights (prediction / alignment / value) | — | 1.0 / 0.1 / 0.1 |
| Value preservation weight ramp | $\lambda_{\mathrm{mo}}(n)$ | 0 (0–20k) → linear to 0.1 (20k–60k) → 0.1 (>60k) |
| Discount / expectile | $\gamma$ / $\tau$ | 0.99 / 0.7 |
| AWR temperature / weight cap | $\beta$ / $\omega_{\max}$ | 3.0 / 100.0 |
| Target EMA smoothing | — | 0.005 |
| Optimizer / learning rate / grad clip | — | Adam / 3e-4 / 10.0 |
| Offline updates / training seeds | $N$ | 100,000 / 3 seeds |

Outputs written to `--output-dir`:
- `model_<step>.pt` — frozen evaluation checkpoints (always saved at the final update and any `--eval-steps`)
- `latest.pt` — resumable training state saved every `--checkpoint-every` updates (resume with `--resume`)
- `losses.jsonl` — training diagnostics logged every `--log-every` updates
- `protocol.json` — complete training configuration manifest

## Frozen-Parameter Evaluation

```bash
python -m DEOMRL.evaluation \
    --checkpoint runs/hopper_s42/model_100000.pt \
    --out runs/hopper_s42/eval_100000 \
    --n-preferences 100 \
    --eval-seeds 101 202 303 \
    --device cpu
```

The evaluation reports HV, NHV, NHGR, EUGR, SP, and front cardinality in `summary.json`, together with per-configuration metrics and Pareto front plots.

## Tests

```bash
python -m unittest discover -s tests -v
```
