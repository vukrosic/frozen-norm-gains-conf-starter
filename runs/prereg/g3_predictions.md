# G3 predictions, written 2026-11-30 ~14:55 SGT before the runs

Baseline runs showed the trained-gain reference was under-tuned: at width 64, gain lr 0.1 gives 4.829 vs 4.912 at gain lr = Muon lr 0.01.
New test: trained gains with gain lr in {0.03, 0.1, 0.3}, Muon lr in {0.01, 0.02}, widths 32, 64, 128, 192, against the frozen sweeps.
P9. With a tuned gain lr, freezing every gain costs >= 0.05 at every width 32-192 (the "free at width >= 96" result came from a slow gain lr).
P10. Training only the final norm gain (lr 0.1; block and QK gains frozen) recovers at least half of that cost at width 64.
