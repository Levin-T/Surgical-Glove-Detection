import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
rows = pickle.load(open(OUT / "rows.pkl", "rb"))
lines = []


def say(text=""):
    print(text)
    lines.append(text)


def rate(group):
    return 100 * np.mean([r["found"] for r in group]) if group else float("nan")


say("# Detector miss analysis (zero-shot, every labeled hand that was evaluated)")
for glove in ("bare", "gloved"):
    g = [r for r in rows if r["glove"] == glove]
    say(f"{glove}: {len(g)} labels, found {rate(g):.2f}%, missed {sum(not r["found"] for r in g)}")
gl = [r for r in rows if r["glove"] == "gloved"]
bare = [r for r in rows if r["glove"] == "bare"]
missed = [r for r in gl if not r["found"]]
say(f"\n## Why gloved hands are missed ({len(missed)})")
causes = Counter(r["cause"] for r in missed)
for c, n in causes.most_common():
    say(f"- {c}: {n} ({100 * n / len(missed):.1f}% of misses, {100 * n / len(gl):.2f} points of the gloved rate)")
say("\nconfidence of the best same-side box that overlaps the label (when it exists):")
same = np.array([r["same_conf"] for r in missed if not np.isnan(r["same_conf"])])
for lo, hi in ((0.2, 0.3), (0.1, 0.2), (0.05, 0.1), (0.01, 0.05), (0, 0.01)):
    say(f"  {lo}-{hi}: {int(((same >= lo) & (same < hi)).sum())}")
say("\nrecoverable by lowering the threshold (same-side box with IoU>=0.3 exists):")
for t in (0.2, 0.1, 0.05, 0.02, 0.01):
    n = int((same >= t).sum())
    say(f"  conf>={t}: +{100 * n / len(gl):.2f} points gloved ({n} hands)")
alt = np.array([r["other_conf"] for r in missed if not np.isnan(r["other_conf"])])
say(f"  wrong-side box >=0.3 present: {int((alt >= 0.3).sum())} hands (+{100 * (alt >= 0.3).sum() / len(gl):.2f} points if left/right were ignored)")

say("\n## Gloved miss rate by gesture")
for k in sorted({r["gesture"] for r in gl}):
    g = [r for r in gl if r["gesture"] == k]
    say(f"- {k}: n={len(g)}, miss {100 - rate(g):.1f}%")
say("\n## Gloved miss rate by subject")
for k in sorted({r["subject"] for r in gl}):
    g = [r for r in gl if r["subject"] == k]
    say(f"- {k}: n={len(g)}, miss {100 - rate(g):.1f}%  (bare: {100 - rate([r for r in bare if r["subject"] == k]):.2f}%)")
say("\n## Gloved miss rate by subject x gesture")
for s in sorted({r["subject"] for r in gl}):
    for k in sorted({r["gesture"] for r in gl}):
        g = [r for r in gl if r["subject"] == s and r["gesture"] == k]
        if g:
            say(f"- {s} {k}: n={len(g)}, miss {100 - rate(g):.1f}%")
say("\n## Gloved miss rate by camera / side")
for c in sorted({r["camera"] for r in gl}):
    g = [r for r in gl if r["camera"] == c]
    say(f"- cam{c}: n={len(g)}, miss {100 - rate(g):.1f}% (bare {100 - rate([r for r in bare if r["camera"] == c]):.2f}%)")
for side in (True, False):
    g = [r for r in gl if r["is_right"] == side]
    say(f"- {'right' if side else 'left'} hand: miss {100 - rate(g):.1f}%")
say("\n## Hand size (shorter side of keypoint box, px)")
for name, g in (("gloved found", [r for r in gl if r["found"]]), ("gloved missed", missed), ("bare all", bare)):
    s = np.array([r["size"] for r in g])
    say(f"- {name}: median {np.median(s):.0f}, p10 {np.percentile(s, 10):.0f}, p90 {np.percentile(s, 90):.0f}")
for lo, hi in ((0, 60), (60, 100), (100, 150), (150, 1e9)):
    g = [r for r in gl if lo <= r["size"] < hi]
    if g:
        say(f"  gloved, size {lo}-{int(min(hi, 9999))}px: n={len(g)}, miss {100 - rate(g):.1f}%")
say("\n## Missed by frame position (bursts?)")
runs = defaultdict(list)
for r in missed:
    runs[(r["session"], r["camera"], r["is_right"])].append(r["frame"])
longest = []
for key, frames in runs.items():
    frames = sorted(frames)
    best = cur = 1
    for a, b in zip(frames, frames[1:]):
        cur = cur + 1 if b - a <= 3 else 1
        best = max(best, cur)
    longest.append(best)
say(f"- (session,cam,hand) groups with misses: {len(runs)}; longest run of consecutive missed evaluated frames: max {max(longest)}, median {int(np.median(longest))}")

say("\n## Rescue test: WiLoR on weak same-side boxes (sample)")
res = np.array([r["rescue_e2d"] for r in missed if "rescue_e2d" in r])
fd = np.array([r["e2d"] for r in gl if r["found"]])
if len(res):
    say(f"- {len(res)} rescued hands: median 2D error {np.median(res):.1f}px, mean {res.mean():.1f}px, <20px {100 * (res < 20).mean():.0f}%")
    say(f"- already found gloved hands: median {np.median(fd):.1f}px, mean {np.nanmean(fd):.1f}px, <20px {100 * np.nanmean(fd < 20):.0f}%")

say("\n## Found but with a clearly wrong box? (2D error > 50 px)")
for name, g in (("bare", bare), ("gloved", gl)):
    e = np.array([r["e2d"] for r in g if r["found"]])
    say(f"- {name}: {100 * np.nanmean(e > 50):.2f}% of found hands, >100px: {100 * np.nanmean(e > 100):.2f}%")
for k in sorted({r["gesture"] for r in gl}):
    e = np.array([r["e2d"] for r in gl if r["found"] and r["gesture"] == k])
    say(f"  gloved {k}: >50px {100 * np.nanmean(e > 50):.2f}%")
(OUT / "report.md").write_text("\n".join(lines) + "\n")
