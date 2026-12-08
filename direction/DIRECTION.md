# Research direction

- Question (one sentence): What does freezing every RMSNorm gain at 1 cost in loss under Muon, across width, depth and run length?
- One-sentence result: Under Muon, narrow models need trained norm gains (freezing costs 0.13-0.14 loss at width 32-64 against a tuned gain learning rate), while from width 128 to 256 frozen gains match the best trained ones, because the best gain learning rate falls toward zero as width grows.
- Findings (numbers, runs, how they were checked):
  - 228 runs, 119,136 to 3,738,368 parameters, CPU, each repeating to five decimals; Table 1 and Figures 1-3 come from `python3 analysis/make_figs.py`.
  - Best gain lr: 0.1 at width 32-64, 0.02 at width 128, at width 192 frozen gains beat gain lr 0.01 and 0.03 (lower rates untried).
  - Freezing one group (query-key, final, or block pre-norm gains) costs at most 0.017; training only the final gain recovers 55% of the cost at width 64.
  - At width 64 the cost (against the default tie) stays at 0.034-0.053 over 2-8 layers, 100-400 steps and 1-8 heads.
  - At width 96, twice the tokens raised the cost from 0.002 to 0.013-0.023.
  - Ten predictions frozen with sha256 before their runs (`runs/prereg/`); two held.
- Who it is for (one sentence): people writing Muon training code who must decide whether the norm gains need a tuned learning rate.
- What is not shown yet: any GPU run; models above 3.7M parameters; runs longer than 400 steps at width 128 and above; other data; DyT's own scale parameters.
