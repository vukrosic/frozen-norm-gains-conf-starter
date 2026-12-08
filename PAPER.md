# Under Muon, Only Narrow Models Need Trained Norm Gains

## Abstract

Under Muon, the RMSNorm gains of a transformer can stay frozen at 1 in wide models but not in narrow ones. Xu et al. (2019) found that removing LayerNorm's gain and bias often costs nothing, and OLMo (Groeneveld et al., 2024) trained with no norm parameters at all; neither measured how the cost depends on model width or on the gain learning rate, and neither used Muon. In small-scale language-model runs, with Muon on the block matrices and Adam on the gains, we vary width, depth, run length, attention heads and the gain learning rate. Against gains trained at their best learning rate, freezing every gain costs 0.13 loss at width 64 and nothing measurable from width 128 to 256. The best gain learning rate falls as width grows, and at width 192 frozen gains beat every rate we tried. Freezing one group of gains costs little; training only the final gain recovers about half of the cost. A norm-free baseline, DyT, beats every RMSNorm variant here. All models have at most 3.7M parameters, and no GPU check was run.

![](figs/fig1_width.png)

**Figure 1.** Narrow models need trained norm gains; from width 128 frozen gains are as good as the best trained ones. (a) Loss cost of freezing every RMSNorm gain at 1, against model width: blue, against gains trained at the best gain learning rate we found; orange, against gains trained at a gain learning rate equal to the Muon learning rate (the testbed default). Each point is the best loss over a Muon learning rate sweep, frozen minus trained; below 0 means frozen is better. (b) The gain learning rate of the best trained run at each width; "0 (frozen)" means frozen gains beat every trained setting. 4 layers, 4 heads, 200 steps, batch 8, 119,136 to 3,738,368 parameters.

## 1 Introduction

Every RMSNorm layer multiplies its normalized input by a learned vector, the gain, one number per channel, starting at 1. A transformer with 4 layers has 17 such vectors: two pre-norms per block, a query and a key norm per block, and the final norm. Under Muon (Jordan et al., 2024) the block matrices get orthogonalized updates, while the gains stay with Adam and need their own learning rate. Most Muon code ties it to the Muon or Adam learning rate without tuning it.

So does the gain matter? Xu et al. (2019) removed LayerNorm's gain and bias and saw no loss on most tasks. OLMo (Groeneveld et al., 2024) and OLMoE (Muennighoff et al., 2024) used norms with no parameters. If frozen gains are free, Muon code has one fewer group to tune.

We measure what freezing every RMSNorm gain at 1 costs under Muon, across width, depth, run length and heads, and against gains trained at a tuned learning rate. We find:

1. **Narrow models need trained gains, wide ones do not.** Freezing costs 0.14 loss at width 32 and 0.13 at width 64, and between -0.018 and +0.003 at width 128-256 (Section 3.1).
2. **The best gain learning rate falls with width.** It is 0.1 at width 32-64 (10x the best Muon learning rate) and 0.02 at width 128; at width 192 frozen gains beat every rate we tried (Section 3.2).
3. **The gain groups stand in for each other.** Freezing any one group costs at most 0.017; training only the final gain recovers 55% of the cost at width 64 (Section 3.3).
4. **At width 64 the cost holds across depth, run length and heads**, and returns in part at width 96 with twice the tokens (Section 3.4).

Who it is for: anyone writing Muon training code who wants to know whether the norm gains need their own tuned learning rate, and at what width they stop mattering.

## 2 Setup

**Model and optimizers.** A decoder-only transformer with RMSNorm pre-norms, rotary position embeddings, RMSNorm on queries and keys, a SwiGLU MLP, no biases and an untied output head. Muon (Nesterov momentum 0.95, 5 Newton-Schulz steps, update scale 0.2·sqrt(max dimension)) updates the block matrices; Adam (betas 0.9, 0.95) updates the embeddings, the output head and the gains. Text is FineWeb-Edu with a BPE vocabulary of 1,024 tokens. Learning rates follow a cosine schedule with 5% warmup. Unless stated, models have 4 layers and 4 heads, sequence length 64, batch 8 and 200 steps; validation loss is measured on 16,384 held-out tokens.

**Arms.** *Frozen*: every gain stays at 1 (gain learning rate 0). *Trained, gain lr = Muon lr*: the testbed default, where the gains use the Muon learning rate. *Trained, tuned*: gain learning rate 0.03, 0.1 or 0.3 at Muon learning rate 0.01 and 0.02. We also freeze one group at a time: the query-key gains, the final gain, or the block pre-norm gains.

**Cost.** For each setting we sweep the Muon learning rate over {0.005, 0.01, 0.02, 0.04}, adding 0.08 where the best sat at 0.04, and take the best validation loss per arm. The cost of freezing is the best frozen loss minus the best trained loss. Each run takes 2-8 s alone on a laptop CPU (up to 20 s when the CPU was shared) and repeats to five decimals.

## 3 Results

**Table 1.** Best validation loss per width (4 layers, 4 heads, 200 steps). Tuned gain learning rates were run at widths 32, 64, 128 and 192.

| Width | Parameters | Frozen | Trained, gain lr = Muon lr | Best trained (gain lr) | Cost of freezing |
|---|---|---|---|---|---|
| 32 | 119,136 | 4.978 | 4.933 | 4.834 (0.1) | **+0.144** |
| 64 | 344,768 | 4.957 | 4.912 | 4.829 (0.1) | **+0.129** |
| 96 | 640,032 | 4.915 | 4.913 | not tuned | +0.002 |
| 128 | 1,066,368 | 4.869 | 4.866 | 4.866 (0.02) | +0.003 |
| 192 | 2,164,800 | 4.766 | 4.784 | 4.784 (0.01) | -0.018 |
| 256 | 3,738,368 | 4.729 | 4.737 | not tuned | -0.008 |

### 3.1 Narrow models need trained gains, wide ones do not

At width 32 and 64, the best trained gains beat frozen ones by 0.144 and 0.129 loss (Table 1, Figure 1a). From width 128 to 256, frozen gains are within 0.003 of the best trained gains or better. The default tie of gain and Muon learning rates hides most of the narrow-model cost: against it, freezing costs only 0.045 at width 32 and 64. At width 128, tuning made no difference: the best trained run used the default tie.

### 3.2 The best gain learning rate falls with width

At width 32 and 64 the best gain learning rate is 0.1, ten times the best Muon learning rate of 0.01 (Figure 1b). At width 128, gain learning rate 0.1 or 0.3 raises the loss by up to 0.6, and the best is 0.02. At width 192, 0.03 gives 4.817, 0.01 gives 4.784, and frozen gains give 4.766, the best of all; rates below 0.01 were not tried there. A coarse grid with steps of about 3x sets the precision of these values.

### 3.3 The gain groups stand in for each other

![](figs/fig2_groups.png)

**Figure 2.** Freezing any one group of gains costs at most 0.017; freezing all of them costs 0.045. Each bar is the best loss with that group frozen at 1 minus the best loss with all gains trained, both at gain lr = Muon lr; width 32 (119,136 parameters) and width 64 (344,768 parameters).

Freezing only the query-key gains costs 0.002 at both widths; only the final gain, 0.001 and 0.017; only the block pre-norm gains, 0.004 and 0.012 (Figure 2). Freezing everything except the query-key gains still costs 0.031 and 0.020. So no single group carries the effect: any trained group makes up for most of the others. Training only the final gain at learning rate 0.1, with every other gain frozen, gives 4.886 at width 64, which recovers 55% of the 0.129 gap between frozen and best trained gains.

### 3.4 Depth, run length and heads

![](figs/fig3_stability.png)

**Figure 3.** At width 64 the cost of freezing stays at 0.034-0.053 across depth, run length and heads; at width 96 it grows from 0.002 to 0.023 with twice the tokens. Cost against gains trained at gain lr = Muon lr. Left three panels: width 64, changing one setting from 4 layers, 200 steps and 4 heads (237,952 to 558,400 parameters). Right: width 96 (640,032 parameters), base setting, batch 16, or 400 steps.

At width 64, against the default tie, freezing costs 0.053, 0.046 and 0.045 at 2, 4 and 8 layers; 0.049, 0.046 and 0.042 at 100, 200 and 400 steps; and 0.034 to 0.049 from 1 to 8 heads (Figure 3). At width 96, doubling the tokens raises the cost from 0.002 to 0.013 (batch 16) and 0.023 (400 steps). Tokens per parameter do not explain the width effect alone: at about 0.15 tokens per parameter, width 64 at 100 steps costs 0.049 while width 96 at 200 steps costs 0.002. Longer runs may still bring the cost back at larger widths.

### 3.5 Baselines

**Table 2.** Best validation loss over the Muon learning rate sweep, width 64 (about 345k parameters) and width 128 (about 1.07M parameters). DyT and Peri-LN keep the rest of the model and the optimizer split unchanged.

| Method | Width 64 | Width 128 |
|---|---|---|
| RMSNorm, frozen gains | 4.957 | 4.869 |
| RMSNorm, gain lr = Muon lr | 4.912 | 4.866 |
| RMSNorm, tuned gain lr | 4.829 | 4.866 |
| Peri-LN (Kim et al., 2025), trained gains | 5.177 | |
| Peri-LN, frozen gains | 5.100 | |
| DyT (Zhu et al., 2025) | **4.628** | **4.568** |

DyT replaces each pre-norm with a scaled tanh and beats the best RMSNorm by 0.20 at width 64 and 0.30 at width 128 (Table 2). Its best Muon learning rate is 0.04, higher than RMSNorm's 0.01-0.02. This gap is larger than any effect of the gains, so at this scale the choice of norm matters more than whether its gains train. Peri-LN, which adds a norm after each sublayer, is worse than plain pre-norm here, and freezing its gains helps it.

## 4 Related work

**Removing norm parameters.** Xu et al. (2019) found that LayerNorm without gain and bias matches or beats the full version on most of their tasks, and argued that the gain and bias can overfit. OLMo (Groeneveld et al., 2024) and OLMoE (Muennighoff et al., 2024) train with parameter-free norms. These works used Adam-family optimizers at one width; we add the width dependence and the gain learning rate under Muon.

**Norms and replacements.** RMSNorm (Zhang and Sennrich, 2019) drops LayerNorm's mean subtraction and bias. DyT (Zhu et al., 2025) replaces the norm with a learned tanh. Peri-LN (Kim et al., 2025) places norms around each sublayer.

**Muon.** Muon (Jordan et al., 2024) orthogonalizes the update of each matrix; Liu et al. (2025) scaled it to large language models and kept vector parameters, the norm gains among them, on an Adam-family optimizer. Our result is about that second group.

## 5 Limits and next steps

- All models have 119,136 to 3,738,368 parameters and train for 100-400 steps on CPU; no GPU check was run, and no model above 3.7M parameters was trained.
- DyT is 0.20-0.30 better than every RMSNorm variant in Table 2, so this is a study of RMSNorm gains, not a recommendation of RMSNorm.
- At width 96, twice the tokens brought back up to 0.023 of the cost; longer runs at width 128 and above are untested.
- Tuned gain learning rates were run at four widths with a grid of about 3x steps; widths 96 and 256 were compared only against the default tie.
- Two of ten frozen predictions held (Appendix B). The first mechanism we proposed, that the query-key gains set attention temperature, failed all four of its tests.


## References

- Groeneveld, D. et al. (2024). OLMo: accelerating the science of language models. arXiv:2402.00838.
- Jordan, K. et al. (2024). Muon: an optimizer for hidden layers in neural networks. github.com/KellerJordan/Muon.
- Kim, J. et al. (2025). Peri-LN: revisiting normalization layer in the transformer architecture. arXiv:2502.02732.
- Liu, J. et al. (2025). Muon is scalable for LLM training. arXiv:2502.16982.
- Muennighoff, N. et al. (2024). OLMoE: open mixture-of-experts language models. arXiv:2409.02060.
- Xu, J., Sun, X., Zhang, Z., Zhao, G., Lin, J. (2019). Understanding and improving layer normalization. NeurIPS 2019. arXiv:1911.07013.
- Zhang, B. and Sennrich, R. (2019). Root mean square layer normalization. NeurIPS 2019. arXiv:1910.07467.
- Zhu, J., Chen, X., He, K., LeCun, Y., Liu, Z. (2025). Transformers without normalization. CVPR 2025. arXiv:2503.10622.

## Appendix A. Run commands

The main protocol (9 runs of 3-11 s, 119,136 to 1,066,368 parameters) checks each loss against the study's row:

```bash
./reproduce.sh
python3 analysis/make_figs.py    # figures 1-3 and every number in Tables 1-2
python3 analysis/table.py runs/g1.jsonl runs/g2.jsonl runs/g2b.jsonl runs/g2c.jsonl   # cost per setting and arm
```

One run with frozen gains:

```bash
python3 testbed/train.py --data data/fineweb_v1024 --d 64 --layers 4 --heads 4 --seq 64 --batch 8 \
  --steps 200 --lr 0.01 --norm_lr 0 --eval_tokens 16384
```

Other flags: `--norm_lr x` sets the gain learning rate (default: the Muon lr); `--qk_gain_lr` and `--final_gain_lr` override it for the query-key gains and the final gain; `--norm_type dyt` gives DyT; `--peri 1` gives Peri-LN.

**Table 3.** Validation loss from `reproduce.sh`; a rerun matched all 9 study rows to four decimals.

| Width | Frozen | Gain lr = Muon lr | Gain lr 0.1 | Final gain only |
|---|---|---|---|---|
| 32 | 4.9784 (Muon lr 0.02) | 4.9330 (0.01) | 4.8342 (0.01) | |
| 64 | 4.9572 (0.01) | 4.9116 (0.01) | 4.8285 (0.01) | 4.8862 (0.01) |
| 128 | 4.8686 (0.01) | 4.8660 (0.02) | | |

## Appendix B. Frozen predictions

Each prediction was written and hashed (sha256) before its runs. Costs are against gains trained at gain lr = Muon lr, except P9 and P10.

**Table 4.** The frozen predictions and their outcomes.

| # | Prediction | Result | Held |
|---|---|---|---|
| P1 | At width 64, cost >= 0.04 with 8 heads and <= 0.015 with 1 head | 0.049 and 0.034 | no |
| P2 | Training only the query-key gains removes at least 2/3 of the cost (width 32, 64) | removes 32% and 56% | no |
| P3 | Freezing only the query-key gains costs at least 2/3 of the full cost | 0.002 at both widths | no |
| P4 | Width 128 with 8 heads costs >= 0.03 | -0.011 | no |
| P5 | Cost <= 0.015 at width 192 and 256 | -0.018 and -0.008 | yes |
| P6 | Freezing only the final gain costs <= 0.015 at width 32 and 64 | 0.001 and 0.017 | no |
| P7 | Freezing only the block pre-norm gains costs >= 0.03 | 0.004 and 0.012 | no |
| P8 | Cost <= 0.015 at width 96 with twice the tokens, in both runs | 0.013 and 0.023 | no |
| P9 | With a tuned gain lr, cost >= 0.05 at every width 32-192 | 0.003 at width 128 | no |
| P10 | Training only the final gain recovers at least half the tuned cost at width 64 | 55% | yes |
