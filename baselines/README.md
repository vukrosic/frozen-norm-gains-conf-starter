# Baselines: what does freezing every RMSNorm gain at 1 cost under Muon?

Score on this pack's test: best validation loss over the Muon learning rate sweep {0.005, 0.01, 0.02, 0.04, 0.08}, width 64, 4 layers, 4 heads, sequence 64, batch 8, 200 steps (about 345k parameters). Lower is better. Rows are in `runs/baselines.jsonl`, `runs/g1.jsonl` and `runs/g3.jsonl`; `python3 analysis/make_figs.py` prints them.

| # | Method | Source | What it predicts | How to run it here | Score (width 64) |
|---|---|---|---|---|---|
| 1 | RMSNorm, gains trained at gain lr = Muon lr | Zhang and Sennrich 2019 (arXiv:1910.07467); the common Muon default | Trained gains help a little | `train.py ... --lr 0.01` (default: norm_lr = lr) | 4.912 |
| 2 | RMSNorm, gains at a tuned learning rate | Liu et al. 2025 (arXiv:2502.16982): vector parameters on their own Adam-family group | Tuning the gain group helps | `--lr 0.01 --norm_lr 0.1` | **4.829 (best RMSNorm)** |
| 3 | Parameter-free norm (gains frozen at 1) | Xu et al. 2019 (arXiv:1911.07013); Groeneveld et al. 2024, OLMo (arXiv:2402.00838) | Gains are not needed | `--lr 0.01 --norm_lr 0` | 4.957 |
| 4 | DyT: tanh with a learned scale instead of the norm | Zhu et al. 2025 (arXiv:2503.10622) | Norms can be replaced | `--norm_type dyt --lr 0.04` | **4.628 (best overall)** |
| 5 | Peri-LN: norms before and after each sublayer | Kim et al. 2025 (arXiv:2502.02732) | Output norms stabilize training | `--peri 1 --lr 0.02` | 5.177 (frozen gains: 5.100) |

At width 128 (about 1.07M parameters): rows 1 and 2 give 4.866 (the best gain lr is the default tie), row 3 gives 4.869, DyT gives 4.568.

DyT beats every RMSNorm row by 0.20 at width 64 and 0.30 at width 128. The paper's claims are about RMSNorm gains only; a study of DyT's own scale parameters under Muon is question 1 in `direction/IDEAS.md`.

Common flags for all rows: `python3 testbed/train.py --data data/fineweb_v1024 --d 64 --layers 4 --heads 4 --seq 64 --batch 8 --steps 200 --eval_tokens 16384`.
