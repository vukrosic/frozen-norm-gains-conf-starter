"""Per setting and arm: best val loss over the Muon lr sweep, and its gap to trained gains (same setting, same lrs)."""
import json, sys, collections
rows = [json.loads(l) for f in sys.argv[1:] for l in open(f)]


def arm_of(c):
    nl, ql, fl = c.get("norm_lr"), c.get("qk_gain_lr"), c.get("final_gain_lr")
    if fl == 0: return "finalfrozen"
    if nl == 0 and ql and fl: return "blockfrozen"
    if nl == 0 and ql: return "keepqk"
    if nl == 0: return "frozen"
    if ql == 0: return "qkfrozen"
    return "trained"


g = collections.defaultdict(lambda: collections.defaultdict(dict))
for r in rows:
    c = r["config"]
    g[(c["d"], c["heads"], c["layers"], c["steps"], c["batch"])][arm_of(c)][c["lr"]] = (r["val_loss"], r["params"], r["seconds"])
out = []
for k in sorted(g):
    t = g[k].get("trained")
    if not t: continue
    for arm, v in g[k].items():
        lrs = sorted(set(v) & set(t))
        bv = min(lrs, key=lambda x: v[x][0]); bt = min(lrs, key=lambda x: t[x][0])
        out.append(dict(d=k[0], heads=k[1], head_dim=k[0] // k[1], layers=k[2], steps=k[3], batch=k[4], params=t[bt][1],
                        arm=arm, best=v[bv][0], best_lr=bv, trained_best=t[bt][0], trained_lr=bt,
                        cost=round(v[bv][0] - t[bt][0], 4), lrs=lrs, max_s=max(v[x][2] for x in lrs)))
if __name__ == "__main__":
    for o in out:
        if o["arm"] != "trained":
            print(f"d{o['d']:<4} h{o['heads']} dh{o['head_dim']:<3} L{o['layers']} T{o['steps']:<4} b{o['batch']:<3} {o['params']:>8} {o['arm']:9} "
                  f"best {o['best']:.3f} ({o['best_lr']})  trained {o['trained_best']:.3f} ({o['trained_lr']})  cost {o['cost']:+.3f}  max {o['max_s']}s")
