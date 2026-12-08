"""Make the paper figures and print every number the paper uses.

    python3 analysis/make_figs.py        (reads runs/*.jsonl, writes figs/*.png)

Gain learning rate of a run = norm_lr when set, else the Muon lr (the testbed default ties them).
Cost of freezing = best frozen loss minus best trained loss, each the minimum over every run of that setting.
"""
import glob, json, os, collections
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
BLUE, ORANGE, GREEN, GREY, RED, PURPLE = "#2a6fb0", "#d0802a", "#3b8f5a", "#888888", "#b03030", "#7a4fa0"

rows = [json.loads(l) for f in sorted(glob.glob(os.path.join(ROOT, "runs", "*.jsonl"))) for l in open(f) if l.strip()]
rows = [r for r in rows if r.get("val_loss") is not None]


def setting(c):
    return (c.get("norm_type", "rms"), c.get("peri", 0), c["d"], c["layers"], c["heads"], c["steps"], c["batch"])


def arm(c):
    nl, ql, fl = c.get("norm_lr"), c.get("qk_gain_lr"), c.get("final_gain_lr")
    if nl == 0 and ql == 0 and fl: return "finalonly"
    if fl == 0: return "finalfrozen"
    if nl == 0 and ql and fl: return "blockfrozen"
    if nl == 0 and ql: return "keepqk"
    if nl == 0: return "frozen"
    if ql == 0: return "qkfrozen"
    return "tuned" if nl is not None else "tied"


by = collections.defaultdict(list)
for r in rows:
    by[(setting(r["config"]), arm(r["config"]))].append(r)


def best(s, *arms, lrs=None):
    rs = [r for a in arms for r in by.get((s, a), []) if lrs is None or r["config"]["lr"] in lrs]
    return min(rs, key=lambda r: r["val_loss"]) if rs else None


def S(d, layers=4, heads=4, steps=200, batch=8, norm="rms", peri=0):
    return (norm, peri, d, layers, heads, steps, batch)


def tied_cost(s, a="frozen"):
    """Frozen arm vs gains tied to the Muon lr, both over the Muon lrs they share."""
    t = by.get((s, "tied"), []); f = by.get((s, a), [])
    lrs = {r["config"]["lr"] for r in t} & {r["config"]["lr"] for r in f}
    return best(s, a, lrs=lrs)["val_loss"] - best(s, "tied", lrs=lrs)["val_loss"]


def gain_lr(r):
    c = r["config"]; return c["lr"] if c.get("norm_lr") is None else c["norm_lr"]


# ---- Claim 1 and 2: width ----
W = [32, 64, 96, 128, 192, 256]
TUNED_W = [32, 64, 128, 192]
print("width  params     frozen   tied    cost_tied | best_trained (gain lr, muon lr) cost_best")
w_tied, w_best, w_glr = [], [], []
for d in W:
    s = S(d); f = best(s, "frozen"); t = best(s, "tied")
    ct = tied_cost(s); w_tied.append(ct)
    line = f"d{d:<4} {t['params']:>9,} {f['val_loss']:.4f} {t['val_loss']:.4f} {ct:+.4f}"
    if d in TUNED_W:
        b = best(s, "tied", "tuned")
        cb = f["val_loss"] - b["val_loss"]
        g = gain_lr(b) if b["val_loss"] < f["val_loss"] else 0.0
        w_best.append(cb); w_glr.append(g)
        line += f" | {b['val_loss']:.4f} (gain {gain_lr(b)}, muon {b['config']['lr']}) {cb:+.4f}  best gain lr incl. frozen: {g}"
    print(line)

fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
ax[0].axhline(0, color=GREY, lw=0.8)
ax[0].plot(W, w_tied, "o-", color=ORANGE, label="vs gains at gain lr = Muon lr")
ax[0].plot(TUNED_W, w_best, "s-", color=BLUE, label="vs gains at the best gain lr")
ax[0].set_xscale("log", base=2); ax[0].set_xticks(W); ax[0].set_xticklabels(W)
ax[0].set_xlabel("model width"); ax[0].set_ylabel("loss cost of freezing all gains")
ax[0].set_title("(a) cost of frozen gains vs width", fontsize=8.5)
ax[0].legend(frameon=False, fontsize=7, loc="center right", bbox_to_anchor=(1.02, 0.72))
y = [g if g > 0 else 0.003 for g in w_glr]
ax[1].plot(TUNED_W, y, "s-", color=BLUE)
for x, g, yy in zip(TUNED_W, w_glr, y):
    ax[1].annotate("0 (frozen)" if g == 0 else f"{g:g}", (x, yy), textcoords="offset points", xytext=(4, 5), fontsize=7.5)
ax[1].set_xscale("log", base=2); ax[1].set_yscale("log"); ax[1].set_xticks(TUNED_W); ax[1].set_xticklabels(TUNED_W)
ax[1].set_ylim(0.002, 0.3)
ax[1].set_xlabel("model width"); ax[1].set_ylabel("best gain learning rate")
ax[1].set_title("(b) best gain lr vs width", fontsize=8.5)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "figs", "fig1_width.png"), dpi=200); plt.close(fig)

# ---- Claim 3: which gains ----
groups = [("QK gains", "qkfrozen"), ("final gain", "finalfrozen"), ("block gains", "blockfrozen"),
          ("all but QK", "keepqk"), ("all gains", "frozen")]
print("\nfreeze one group (cost vs tied gains)")
fig, ax = plt.subplots(figsize=(7.0, 2.3))
xs = range(len(groups))
for i, (d, col) in enumerate([(32, ORANGE), (64, BLUE)]):
    cs = [tied_cost(S(d), a) for _, a in groups]
    print(f"d{d}", " ".join(f"{n}={c:+.4f}" for (n, _), c in zip(groups, cs)))
    ax.bar([x + (i - 0.5) * 0.38 for x in xs], cs, 0.38, color=col, label=f"width {d}")
ax.axhline(0, color=GREY, lw=0.8)
ax.set_xticks(list(xs)); ax.set_xticklabels([n for n, _ in groups]); ax.set_xlabel("gains frozen at 1 (all others trained)")
ax.set_ylabel("loss cost vs trained gains")
ax.set_title("Cost of freezing one group of gains, vs all gains trained at gain lr = Muon lr", fontsize=8.5)
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "figs", "fig2_groups.png"), dpi=200); plt.close(fig)
s64 = S(64)
fo = best(s64, "finalonly"); f64 = best(s64, "frozen"); b64 = best(s64, "tied", "tuned")
print(f"d64 final gain only trained (gain lr 0.1): {fo['val_loss']:.4f} recovers {(f64['val_loss'] - fo['val_loss']) / (f64['val_loss'] - b64['val_loss']):.0%}")

# ---- Claim 4: stable across depth, length, heads at width 64; tokens control at width 96 ----
print("\nwidth 64, cost vs tied gains")
panels = [("layers", [(2, S(64, layers=2)), (4, S(64)), (8, S(64, layers=8))]),
          ("steps", [(100, S(64, steps=100)), (200, S(64)), (400, S(64, steps=400))]),
          ("heads", [(1, S(64, heads=1)), (2, S(64, heads=2)), (4, S(64)), (8, S(64, heads=8))])]
fig, ax = plt.subplots(1, 4, figsize=(7.0, 2.2), sharey=True)
for a, (name, pts) in zip(ax, panels):
    cs = [tied_cost(s) for _, s in pts]
    print(name, " ".join(f"{v}:{c:+.4f} ({best(s, 'tied')['params']:,})" for (v, s), c in zip(pts, cs)))
    a.plot([str(v) for v, _ in pts], cs, "o-", color=BLUE); a.axhline(0, color=GREY, lw=0.8)
    a.set_xlabel(name); a.set_title(f"width 64, {name}", fontsize=8)
ax[0].set_ylabel("cost of freezing")
tok = [("base", S(96)), ("batch\n16", S(96, batch=16)), ("400\nsteps", S(96, steps=400))]
cs = [tied_cost(s) for _, s in tok]
print("width 96 tokens", " ".join(f"{n.split()[0]}:{c:+.4f}" for (n, _), c in zip(tok, cs)))
ax[3].bar(range(3), cs, color=ORANGE); ax[3].set_xticks(range(3)); ax[3].set_xticklabels([n for n, _ in tok], fontsize=7)
ax[3].axhline(0, color=GREY, lw=0.8); ax[3].set_title("width 96, 2x tokens", fontsize=8)
for a in ax: a.set_ylim(-0.005, 0.06)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "figs", "fig3_stability.png"), dpi=200); plt.close(fig)

# ---- baselines ----
print("\nbaselines (best over Muon lr)")
for d in (64, 128):
    out = {"RMSNorm, frozen gains": best(S(d), "frozen"), "RMSNorm, gain lr = Muon lr": best(S(d), "tied"),
           "RMSNorm, tuned gain lr": best(S(d), "tied", "tuned"),
           "Peri-LN, trained": best(S(d, peri=1), "tied"), "Peri-LN, frozen": best(S(d, peri=1), "frozen"),
           "DyT": best(S(d, norm="dyt"), "tied")}
    for k, v in out.items():
        if v: print(f"d{d} {k:28s} {v['val_loss']:.4f} (muon lr {v['config']['lr']}, gain lr {gain_lr(v)}, {v['params']:,} params, {v['seconds']} s)")
print("\nall runs:", len(rows), "params", min(r["params"] for r in rows), "-", max(r["params"] for r in rows))
