<!-- starter-top:start -->
# Under Muon, Only Narrow Models Need Trained Norm Gains

**Paper starter** · LLM architecture · no GPU needed · reproduce check: 9 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_width.png)

**Question:** What does freezing every RMSNorm gain at 1 cost in loss under Muon, across width, depth and run length?

**Result:** Under Muon, narrow models need trained norm gains (freezing costs 0.13-0.14 loss at width 32-64 against a tuned gain learning rate), while from width 128 to 256 frozen gains match the best trained ones, because the best gain learning rate falls toward zero as width grows.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/frozen-norm-gains-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/frozen-norm-gains-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/frozen-norm-gains-conf-starter
cd frozen-norm-gains-conf-starter
pip install -r requirements-train.txt
./reproduce.sh
```

The first run downloads one FineWeb-Edu shard (about 95 MB) once and builds the token files. If the download stops, run it again: it resumes where it stopped.

## Your first experiment

Each starts the same day. Base command: `python3 testbed/train.py --data data/fineweb_v1024 --layers 4 --heads 4 --seq 64 --batch 8 --eval_tokens 16384` plus the flags shown. Sweep `--lr` over 0.005-0.04 for each arm.

**Does DyT's scale behave like the RMSNorm gain?** Freeze DyT's weight and alpha (`--norm_type dyt --norm_lr 0`) at width 64 and 128. Changes the claim if frozen DyT costs more than 0.05 at width 128: then the width effect is specific to RMSNorm.

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "Under Muon, Only Narrow Models Need Trained Norm Gains".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
Paper starter. Under Muon, freezing every RMSNorm gain at 1 costs 0.13-0.14 loss at width 32-64 against gains trained at a tuned learning rate, and nothing measurable from width 128 to 256: the best gain learning rate falls toward zero as width grows. 228 runs on CPU, 119,136 to 3,738,368 parameters; no GPU check yet.

The paper is `PAPER.pdf` (source `PAPER.md`).

## What is inside

| Path | What it is |
|---|---|
| `testbed/` | Decoder-only transformer (RMSNorm, RoPE, QK-norm, SwiGLU, no biases, untied head); Muon on block matrices, Adam on embeddings, head and norm gains. Flags for this study: `--norm_lr`, `--qk_gain_lr`, `--final_gain_lr`, `--norm_type dyt`, `--peri 1`. |
| `data/` | FineWeb-Edu token files, vocabulary 1,024 (`testbed/prepare_data.py`). |
| `runs/` | Every run row (`g1`, `g2`, `g2b`, `g2c`, `g3`, `baselines`), the grids that made them (`runs/grids/`), frozen predictions with sha256 (`runs/prereg/`). |
| `analysis/` | `make_figs.py` (figures and every paper number), `table.py` (cost per setting and arm), `run_grid.py`, `check_repro.py`. |
| `figs/` | Figures 1-3. |
| `baselines/README.md` | The 5 baselines with sources, commands and scores. |
| `direction/` | `DIRECTION.md`, `IDEAS.md` (8 open questions with commands), `LITERATURE.md` (verdict, closest paper). |
| `grid.jsonl`, `reproduce.sh` | 9 runs of 3-11 s that recheck Table 3 of the paper. |

## Quick start

```bash
pip install -r requirements-train.txt
./reproduce.sh                   # builds the data if missing, reruns 9 rows, compares losses
python3 analysis/make_figs.py    # figures + numbers
python3 paper/build_pdf.py "$PWD"   # PAPER.md -> PAPER.pdf
```

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
