# Using the code

[Back to README](../README.md)

The training code uses Linux/CUDA with PyTorch, Ray, vLLM, FlashAttention, and Hydra.
The modified `verl` implementation is in `src/verl`; expose `src` on `PYTHONPATH`
so that recipe imports use this implementation:

```bash
# From the repository root, in your training environment.
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

| Method | Entry point / implementation |
| --- | --- |
| **PAPO** | [`recipe.papo.main_ppo`](../src/recipe/papo/main_ppo.py) |
| DAPO | [`recipe.papo.main_ppo`](../src/recipe/papo/main_ppo.py) with `trainer.entropy_mask.policy=vanilla` |
| Ent-Reg | [`actor.entropy_coeff`](../src/recipe/papo/dp_actor.py), with polarity control disabled |
| 80/20 | [`entropy_topk`](../src/recipe/papo/control_policy.py), with `keep_ratio=0.2` |
| STEER | [`recipe.steer.main_ppo`](../src/recipe/steer/main_ppo.py) |
| Clip-Cov | [`recipe.clip_v.main_ppo`](../src/recipe/clip_v/main_ppo.py) |
| KL-Cov | [`recipe.kl_cov.main_ppo`](../src/recipe/kl_cov/main_ppo.py) |

Select a [training configuration](../src/recipe/papo/config) with `--config-name`.
For example, to train PAPO on Qwen2.5-7B-Base, run the following command from
the repository root on the Ray head node.

```bash
python3 -m recipe.papo.main_ppo --config-name papo_7b \
  data.root="$PWD/data" trainer.output_root="$PWD/outputs"
```

Use `papo_14b` for PAPO on 14B or `dapo_7b` and `dapo_14b` for the DAPO baselines.
Append `--cfg job --resolve` to preview the configuration without starting training.

For custom runs, the [PAPO launch template](../src/recipe/papo/train_singlenode.sh)
accepts `MODEL_PATH`, `TRAIN_DATA`, `VAL_DATA`, `SAVE_BASE_DIR`, and `LOG_DIR`,
plus trailing Hydra overrides.

The [evaluation directory](../src/evaluation) contains AIME24/AIME25 generation and
grading utilities. Their relative data paths assume execution from `src`.
The [reported results](results.md) cover six math and three OOD benchmarks.

## Configuration

The paper uses a top-$k$ polarity approximation with $k=2048$, eight responses per
training prompt, and a maximum completion length of 8,192 tokens.

| PAPO controller setting | 7B | 14B |
| --- | ---: | ---: |
| Negative-branch weight bounds | [0.99, 1.03] | [0.89, 1.04] |
| Neutral warmup | 15 steps | 28 steps |
| Entropy-slope EMA, warmup / after warmup | 0.95 / 0.9 | 0.95 / 0.9 |
| Entropy gate, relative to warmup reference | 0.25 | 0.3 |

**Warmup tip.** Check `entropy_mask/adaptive/s_ref` after warmup. A zero or
positive reference slope can distort the controller's response to entropy decay.
If this happens, adjust `adaptive.warmup` to end while entropy is steadily declining.

The additional baselines use the following settings:

| Baseline | Settings |
| --- | --- |
| STEER | Linear token-weight mapping; weights in [0.8, 1.2] |
| Clip-Cov | Token-selection ratio 0.0002 (0.02%); covariance bounds [1, 5] |
| KL-Cov | Selected-token ratio 0.0002 (0.02%); KL coefficient 1 |

See [configuration details](configuration.md) for the corresponding Hydra
keys and shared training settings.
