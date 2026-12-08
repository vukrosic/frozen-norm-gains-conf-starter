# G2 predictions, written 2026-11-30 before the G2 runs

Mechanism guess: with QK-norm gains frozen at 1, q and k have unit RMS, so an attention logit q.k/sqrt(dh) is at most sqrt(dh).
At small head dimension dh this caps how sharp attention can be. The other gains fold into the next matrix.

Cost = best val loss over Muon lr {0.005, 0.01, 0.02, 0.04} with gains frozen minus the same with gains trained (batch 8, seq 64, 200 steps, 4 layers).

P1. At width 64, the cost of freezing every gain falls with head dimension: heads 8 (dh 8) cost >= 0.04; heads 1 (dh 64) cost <= 0.015.
P2. Freezing every gain except the QK-norm gains removes at least 2/3 of the cost at width 32 and 64 (heads 4).
P3. Freezing only the QK-norm gains costs at least 2/3 of the all-frozen cost at width 32 and 64 (heads 4).
P4. Width 128 with heads 8 (dh 16) costs >= 0.03, unlike width 128 with heads 4 (dh 32, cost 0.003 in G1).
