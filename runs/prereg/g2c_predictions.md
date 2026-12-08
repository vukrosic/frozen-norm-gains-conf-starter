# G2c control, written 2026-11-30 before the runs

Wider models here also see fewer tokens per parameter (width 64: 0.30 tokens per parameter; width 96: 0.16).
Control: width 96 with twice the tokens (batch 16, or 400 steps), about 0.32 tokens per parameter, like width 64.
P8. If width (not tokens per parameter) sets the cost, freezing every gain still costs <= 0.015 at width 96 in both runs.
