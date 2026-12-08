# Open questions

Each starts the same day. Base command: `python3 testbed/train.py --data data/fineweb_v1024 --layers 4 --heads 4 --seq 64 --batch 8 --eval_tokens 16384` plus the flags shown. Sweep `--lr` over 0.005-0.04 for each arm.

1. **Does DyT's scale behave like the RMSNorm gain?** Freeze DyT's weight and alpha (`--norm_type dyt --norm_lr 0`) at width 64 and 128. Changes the claim if frozen DyT costs more than 0.05 at width 128: then the width effect is specific to RMSNorm.
2. **Does the cost return at width 128 in longer runs?** `--d 128 --steps 800` (and 1600), frozen vs `--norm_lr 0.02`. Changes the claim if the cost exceeds 0.03: then "free at width 128" is a short-run effect.
3. **Where exactly does the best gain lr fall?** `--d 96` and `--d 256`, `--norm_lr` in {0.003, 0.01, 0.03, 0.1} at the best Muon lr. Pass bar: the best gain lr falls monotonically with width; a fitted power of width with exponent below -1 would give a transfer rule.
4. **Is it width or head dimension?** Width 128 with 16 heads (head dim 8) against width 32 with 1 head (head dim 32). Changes the claim if head dimension, not width, predicts the cost.
5. **Why does the final gain matter most?** Train only the final gain at width 32-128 (`--norm_lr 0 --qk_gain_lr 0 --final_gain_lr 0.1`). Pass bar: it recovers at least half the cost at every width where the cost exceeds 0.05.
6. **Does a larger Adam lr for the head replace the final gain?** Frozen gains with `--head_lr` at 2x and 4x the Muon lr, width 64. Changes the claim if this closes more than half the 0.129 gap.
7. **Is the effect Muon's?** Rerun width 32, 64 and 128 with Adam on every matrix (testbed flag for an all-Adam run, if added). If narrow models lose nothing from frozen gains under Adam, the result is about Muon's update shape.
8. **More data per parameter.** Width 64 at `--batch 32 --steps 400`. Changes the claim if the cost against the tuned gain lr grows past 0.2 or vanishes.
