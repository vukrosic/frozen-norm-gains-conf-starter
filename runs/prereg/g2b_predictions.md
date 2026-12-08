# G2b predictions, written 2026-11-30 14:30 SGT after G2 and before the G2b runs

G2 result: freezing only the QK-norm gains costs 0.002; head dimension does not set the cost; width 128 costs about 0.
New guess: the cost sits in the block pre-norm gains, whose job must be learned by the next matrix (trained by Muon),
not in the final gain, which folds exactly into the output head (trained by Adam). The cost falls with width.

P5. Freezing every gain costs <= 0.015 at width 192 and 256 (heads 4), against 0.045 at width 32 and 64.
P6. Freezing only the final norm gain costs <= 0.015 at width 32 and 64.
P7. Freezing only the block pre-norm gains (QK gains and final gain trained) costs >= 0.03 at width 32 and 64.
