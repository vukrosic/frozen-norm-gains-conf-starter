# Closest published work

. Verdict: **PARTLY KNOWN**. Removing norm gains is known to cost little under Adam-family optimizers at one size; no paper measures how the cost changes with width or with the gain learning rate, or under Muon.

Closest paper: Xu et al. 2019, arXiv:1911.07013: LayerNorm without gain and bias ("LayerNorm-simple") matches or beats full LayerNorm on most of their tasks, at one model size per task, with Adam-family training.

Gap this starter takes: how the cost of frozen RMSNorm gains depends on width (it is 0.13-0.14 loss at width 32-64 and about 0 from width 128), measured against a tuned gain learning rate, under Muon; plus which gain groups matter.

## Other close work

| Paper | arXiv | What it shows | Overlap |
|---|---|---|---|
| Groeneveld et al. 2024, OLMo | 2402.00838 | Trained 1B and 7B models with parameter-free LayerNorm | Uses frozen gains at scale; no ablation across width |
| Muennighoff et al. 2024, OLMoE | 2409.02060 | Mixture-of-experts model; discusses norm choices | Adam-family, one size |
| Zhang and Sennrich 2019, RMSNorm | 1910.07467 | RMSNorm keeps the gain, drops mean and bias | Defines the norm we freeze |
| Zhu et al. 2025, DyT | 2503.10622 | tanh with a learned scale replaces the norm | Baseline 4 |
| Kim et al. 2025, Peri-LN | 2502.02732 | Norms around each sublayer | Baseline 5 |
| Liu et al. 2025, Muon is scalable | 2502.16982 | Muon at LLM scale, vector parameters on an Adam-family optimizer | Our optimizer split |
| Jordan et al. 2024, Muon | github.com/KellerJordan/Muon | The optimizer | Our optimizer |
