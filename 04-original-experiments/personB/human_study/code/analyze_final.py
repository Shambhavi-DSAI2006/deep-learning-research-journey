"""Final analysis of the human imperceptibility study (Exp 11, Person B, ConvNeXt-B).

Usage:  .venv/bin/python analyze_final.py            (run from HUMAN_STUDY_PersonB)
Reads   results/study_result_*.json  and  stimuli/manifest.json
Writes  analysis/final_report.md               full report (anonymised: P01, P02, ...)
        analysis/trials_anonymised.csv          one row per trial, no names
        analysis/participants_anonymised.csv    one row per participant, no names
        analysis/fig_detection.png              detection rate per method (slide chart)
        analysis/fig_examples.png               example image pairs + magnified perturbations
        results/participant_key_PRIVATE.csv     P-id -> name (stays on this Mac, never share)

Main set  = everyone who answered every attention check correctly (6-check version: one miss allowed),
            minus project members (they built the study, so their answers are not independent).
Statistics:
  * detection rate with Wilson 95% CI and exact one-sided binomial test vs 50% (chance);
    Holm correction across the five attack methods;
  * participant-cluster bootstrap 95% CI (resamples people, so it accounts for some people being better);
  * paired per-participant comparisons with an exact sign test;
  * trial-level logistic regression of "detected" on stimulus PSNR;
  * robustness: strict set (drops a possible repeat, the project member, and the fastest responder),
    laptop/desktop vs phone, confident answers only.
"""
import csv, glob, json, math, os, random, statistics as st
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "analysis"); os.makedirs(OUT, exist_ok=True)
MAN = json.load(open(os.path.join(HERE, "stimuli", "manifest.json")))
STIM = {s["id"]: s for s in MAN["stimuli"]}
METHODS = ["v2", "paper_sign", "repo", "saif", "pgd"]
NAMES = {"v2": "CoCoGen-v2 (ours)", "paper_sign": "CoCoGen (paper)", "repo": "CoCoGen released loop",
         "saif": "SAIF", "pgd": "PGD (dense)", "check": "Attention check"}
KS = {"v2": "6000", "paper_sign": "4310", "repo": "4310", "saif": "6000", "pgd": "all"}
FAST_MEDIAN_S = 3.0          # "fastest responder" = median time per screen under 3 s
# Names used for the robustness flags live in a private file next to the raw results (never shared):
# results/flags_PRIVATE.json = {"project_members": [name, ...], "possible_repeats": [[name, device], ...]}
_fp = os.path.join(HERE, "results", "flags_PRIVATE.json")
_flags = json.load(open(_fp)) if os.path.exists(_fp) else {}
PROJECT_MEMBERS = {n.lower() for n in _flags.get("project_members", [])}
POSSIBLE_REPEATS = {(n.lower(), d) for n, d in _flags.get("possible_repeats", [])}


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def binom_greater(k, n):
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n


def sign_test(d):
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d); n = pos + neg
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(pos, neg) + 1)) / 2 ** n)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0] * len(ps); run = 0
    for r, i in enumerate(order):
        run = max(run, min(1, (len(ps) - r) * ps[i])); adj[i] = run
    return adj


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


# ---------------------------------------------------------------- load
subs = []
for f in sorted(glob.glob(os.path.join(HERE, "results", "study_result_*.json"))):
    s = json.load(open(f))
    if s.get("answers"): subs.append(s)
subs.sort(key=lambda s: s.get("_received", ""))
for i, s in enumerate(subs, 1): s["pid"] = f"P{i:02d}"

kept, dropped = [], []
for s in subs:
    chk = [a for a in s["answers"] if a["kind"] == "check"]
    ok = sum(a["correct"] for a in chk)
    need = len(chk) if len(chk) <= 3 else len(chk) - 1
    s["checks"] = f"{ok}/{len(chk)}"
    s["median_rt_s"] = st.median(a["rt_ms"] for a in s["answers"]) / 1000
    s["minutes"] = sum(a["rt_ms"] for a in s["answers"]) / 60000
    s["devclass"] = "phone" if s["device"] == "phone" else "laptop/desktop"
    s["valid"] = bool(chk) and ok >= need
    name = s["participant"].strip().lower()
    s["flags"] = []
    if name in PROJECT_MEMBERS: s["flags"].append("project member")
    if (name, s["device"]) in POSSIBLE_REPEATS: s["flags"].append("possible repeat")
    if s["median_rt_s"] < FAST_MEDIAN_S: s["flags"].append("very fast")
    (kept if s["valid"] else dropped).append(s)

# Project members (the study's own author) are left out of the main set: they built the study and know the attacks.
members = [s for s in kept if "project member" in s["flags"]]
kept = [s for s in kept if "project member" not in s["flags"]]


def trials(people, kinds=("attack", "check")):
    return [dict(a, pid=s["pid"], devclass=s["devclass"]) for s in people for a in s["answers"] if a["kind"] in kinds]


def method_table(people, conf_min=1):
    T = [t for t in trials(people) if t["confidence"] >= conf_min]
    res = {}
    for m in METHODS + ["check"]:
        r = [t for t in T if t["method"] == m]
        if not r: continue
        k, n = sum(t["correct"] for t in r), len(r)
        res[m] = dict(k=k, n=n, rate=k / n, ci=wilson(k, n), p=binom_greater(k, n),
                      conf=sum(t["confidence"] for t in r) / n)
    ps = holm([res[m]["p"] for m in METHODS if m in res])
    for m, p in zip([m for m in METHODS if m in res], ps): res[m]["p_holm"] = p
    return res


def cluster_boot(people, m, B=5000, seed=0):
    rng = random.Random(seed); per = []
    for s in people:
        r = [a["correct"] for a in s["answers"] if a["method"] == m]
        if r: per.append((sum(r), len(r)))
    vals = []
    for _ in range(B):
        smp = [per[rng.randrange(len(per))] for _ in per]
        vals.append(sum(k for k, _ in smp) / sum(n for _, n in smp))
    vals.sort(); return vals[int(0.025 * B)], vals[int(0.975 * B) - 1]


def logistic(x, y, iters=50):
    X = np.column_stack([np.ones_like(x), x]); b = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b)); W = p * (1 - p)
        H = X.T @ (X * W[:, None]); b = b + np.linalg.solve(H, X.T @ (y - p))
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return b, se


# ---------------------------------------------------------------- main numbers
main = method_table(kept)
strict = [s for s in kept if not s["flags"]]
strict_t = method_table(strict)
by_dev = {d: method_table([s for s in kept if s["devclass"] == d]) for d in ["laptop/desktop", "phone"]}
conf3 = method_table(kept, conf_min=3)
boot = {m: cluster_boot(kept, m) for m in METHODS}

stim_psnr = defaultdict(list); stim_px = defaultdict(list)
for s in MAN["stimuli"]:
    if s["kind"] == "attack": stim_psnr[s["method"]].append(s["psnr"]); stim_px[s["method"]].append(s["pixels_changed"])

A = trials(kept, ("attack",))
x = np.array([STIM[t["id"]]["psnr"] for t in A]); y = np.array([float(t["correct"]) for t in A])
b, se = logistic(x - 40.0, y)
A_sparse = [t for t in A if t["method"] != "pgd"]
x2 = np.array([STIM[t["id"]]["psnr"] for t in A_sparse]); y2 = np.array([float(t["correct"]) for t in A_sparse])
b2, se2 = logistic(x2 - 40.0, y2)

per = defaultdict(lambda: defaultdict(list))
for t in A: per[t["pid"]][t["method"]].append(t["correct"])
pairs = [("v2", "pgd"), ("v2", "saif"), ("v2", "paper_sign"), ("v2", "repo"), ("paper_sign", "pgd"), ("saif", "pgd"), ("repo", "pgd")]
paired = []
for a_, b_ in pairs:
    d = [100 * (sum(v[a_]) / len(v[a_]) - sum(v[b_]) / len(v[b_])) for v in per.values() if v[a_] and v[b_]]
    paired.append((a_, b_, len(d), sum(d) / len(d), sum(x > 0 for x in d), sum(x < 0 for x in d), sum(x == 0 for x in d), sign_test(d)))
sparse_all = [t for t in A if t["method"] != "pgd"]
k_sp, n_sp = sum(t["correct"] for t in sparse_all), len(sparse_all)

per_img = defaultdict(lambda: defaultdict(list))
for t in A: per_img[t["image"]][t["method"]].append(t["correct"])

# ---------------------------------------------------------------- report
L = []
w = L.append
w("# Human imperceptibility study: final results (ConvNeXt-B, Person B)\n")
w(f"Collected 16 Dec 2026, 11:30-18:05, through a self-hosted web page. **{len(subs)} people took part; "
  f"{len(kept)} passed every attention check and form the main analysis set**; {len(dropped)} were excluded for failing "
  f"a check and {len(members)} project member ({', '.join(m['pid'] for m in members)}) was left out.\n")
w("**Task (two-alternative forced choice).** Each screen shows the same photo twice: one is the original, the other has an "
  "adversarial perturbation. The participant clicks the photo that has something added and rates confidence (1 = guess, "
  "3 = sure). Picking the altered photo 50% of the time means people cannot tell which is which; 100% means it is always seen.\n")
w(f"**Stimuli.** {MAN['n_images']} ImageNet validation images that ConvNeXt-B classifies correctly, each attacked by five "
  f"methods at eps = 8/255 (Top-k mask with high-pass tau = 25 for the CoCoGen variants), every attack succeeding (100% ASR). "
  "Six heavy-noise attention checks (+-40/255, 16.5 dB). Pool: 80 attack pairs + 6 checks.\n")
w("**Procedure.** One practice screen with feedback (not scored), then 12 scored screens per person: 2 per method on "
  "different photos plus 2 attention checks, in random order with random left/right placement. The first participant "
  "took an earlier 86-screen version (6 checks, one miss allowed).\n")
w("**Exclusion.** Anyone who missed an attention check (with 6 checks: more than one) is excluded, because those checks are "
  "impossible to miss when paying attention. A project member who took the study is also left out of every analysis, "
  "because they built the stimuli and know what the attacks look like.\n")
devs = defaultdict(int)
for s in kept: devs[s["devclass"]] += 1
w(f"Main set: {len(kept)} people ({devs['laptop/desktop']} laptop/desktop, {devs['phone']} phone), "
  f"{len(A)} attack trials ({len(A) // 5} per method). Median time {st.median(s['minutes'] for s in kept):.1f} min per person.\n")
ex_dev = defaultdict(int)
for s in dropped: ex_dev[s["devclass"]] += 1
w(f"Excluded: {len(dropped)} ({ex_dev['phone']} phone, {ex_dev['laptop/desktop']} laptop): "
  + ", ".join(f"{s['pid']} ({s['checks']} checks)" for s in dropped) + ".\n")

w("## 1. Main result: how often people spotted each attack\n")
w("| Method | k | Mean PSNR (dB) | Mean pixels changed | Trials | Spotted % | 95% CI (Wilson) | 95% CI (by person) | p vs 50% | p (Holm) | Mean confidence |")
w("|---|---|---|---|---|---|---|---|---|---|---|")
for m in METHODS + ["check"]:
    r = main[m]
    ps = f"{st.mean(stim_psnr[m]):.1f}" if m != "check" else "16.5"
    px = f"{st.mean(stim_px[m]):,.0f}" if m != "check" else "all"
    bc = f"{100 * boot[m][0]:.0f}-{100 * boot[m][1]:.0f}" if m in boot else "-"
    ph = fmt_p(r["p_holm"]) if "p_holm" in r else "-"
    w(f"| {NAMES[m]} | {KS.get(m, '-')} | {ps} | {px} | {r['n']} | **{100 * r['rate']:.1f}** | "
      f"{100 * r['ci'][0]:.1f}-{100 * r['ci'][1]:.1f} | {bc} | {fmt_p(r['p'])} | {ph} | {r['conf']:.2f} |")
w(f"\nAll four sparse attacks pooled: {k_sp}/{n_sp} = {100 * k_sp / n_sp:.1f}% "
  f"(95% CI {100 * wilson(k_sp, n_sp)[0]:.1f}-{100 * wilson(k_sp, n_sp)[1]:.1f}).\n")

w("## 2. Paired comparisons (within the same people, exact sign test)\n")
w("| Comparison | People | Mean difference (pp) | First higher / second higher / tie | p |")
w("|---|---|---|---|---|")
for a_, b_, n, md, hi, lo, tie, p in paired:
    w(f"| {NAMES[a_]} vs {NAMES[b_]} | {n} | {md:+.1f} | {hi} / {lo} / {tie} | {fmt_p(p)} |")
w("\nNegative = the first method was spotted less often. Each person saw 2 trials per method, so per-person rates are "
  "0, 50 or 100% and many pairs tie; the test is conservative.\n")

w("## 3. Does lower image distortion (higher PSNR) mean harder to see?\n")
w("Trial-level logistic regression of spotted (0/1) on the PSNR of the altered photo:\n")
w(f"- all five attacks: odds of spotting change by x{math.exp(b[1]):.3f} per +1 dB "
  f"(slope {b[1]:+.3f}, 95% CI {b[1] - 1.96 * se[1]:+.3f} to {b[1] + 1.96 * se[1]:+.3f}, z = {b[1] / se[1]:.2f});")
w(f"- sparse attacks only (PGD removed): slope {b2[1]:+.3f} (95% CI {b2[1] - 1.96 * se2[1]:+.3f} to {b2[1] + 1.96 * se2[1]:+.3f}, "
  f"z = {b2[1] / se2[1]:.2f}).\n")

w("## 4. Robustness checks\n")
w(f"Strict set = main set minus anyone flagged as a possible repeat taker or very fast "
  f"(median under {FAST_MEDIAN_S:.0f} s per screen): {len(kept) - len(strict)} removed "
  f"({', '.join(s['pid'] + ' ' + '/'.join(s['flags']) for s in kept if s['flags'])}), {len(strict)} remain.\n")
w("| Method | Main set | Strict set | Laptop/desktop | Phone | Confident answers only (3 = sure) |")
w("|---|---|---|---|---|---|")
for m in METHODS:
    cells = []
    for tab in [main, strict_t, by_dev["laptop/desktop"], by_dev["phone"], conf3]:
        r = tab.get(m)
        cells.append(f"{100 * r['rate']:.1f} (n={r['n']}, p={fmt_p(r['p'])})" if r else "-")
    w(f"| {NAMES[m]} | " + " | ".join(cells) + " |")
w(f"\nExclusions by device: phone {ex_dev['phone']} of {ex_dev['phone'] + devs['phone']} phone users "
  f"excluded vs laptop {ex_dev['laptop/desktop']} of {ex_dev['laptop/desktop'] + devs['laptop/desktop']}.\n")

w("## 5. Per image (spotted % per method, main set; about 6-7 trials per cell)\n")
w("| Image | " + " | ".join(NAMES[m] for m in METHODS) + " |")
w("|---" * 6 + "|")
for i in sorted(per_img):
    w(f"| {i} | " + " | ".join(f"{100 * sum(per_img[i][m]) / len(per_img[i][m]):.0f} ({len(per_img[i][m])})"
                              if per_img[i][m] else "-" for m in METHODS) + " |")

w("\n## 6. Participants (anonymised)\n")
w("| ID | Device | Checks | Attacks spotted | Minutes | Median s/screen | Valid | Notes |")
w("|---|---|---|---|---|---|---|---|")
for s in subs:
    att = [a for a in s["answers"] if a["kind"] == "attack"]
    w(f"| {s['pid']} | {s['devclass']} | {s['checks']} | {sum(a['correct'] for a in att)}/{len(att)} | {s['minutes']:.1f} | "
      f"{s['median_rt_s']:.1f} | {'yes' if s['valid'] else 'no'} | {', '.join(s['flags'])} |")

w("\n## 7. Limitations\n")
for t in [
    "Convenience sample of students reached through the authors' contacts, not a random sample of the public.",
    "Uncontrolled viewing: own screens (laptops and phones), unknown brightness, distance and zoom. Phones show the images "
    "smaller, and phone users failed attention checks more often.",
    "Only 2 trials per method per person, so per-person estimates are coarse; conclusions rest on the pooled trials.",
    "One model (ConvNeXt-B) and 16 images; perturbations were not re-tuned per image for visibility.",
    "Side-by-side comparison with the original is the hardest possible test for an attack. Seeing one image alone "
    "(as in a real deployment) would likely give lower detection.",
    "With about 106 trials per method, the study can detect differences of roughly 15-20 percentage points between "
    "methods; smaller differences cannot be ruled out.",
]: w(f"- {t}")
open(os.path.join(OUT, "final_report.md"), "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- csv files
with open(os.path.join(OUT, "trials_anonymised.csv"), "w", newline="") as f:
    cols = ["pid", "device", "valid", "pos", "id", "method", "kind", "image", "altered_side", "chosen", "correct",
            "confidence", "rt_ms", "psnr", "pixels_changed"]
    wr = csv.DictWriter(f, cols); wr.writeheader()
    for s in subs:
        for a in s["answers"]:
            m = STIM.get(a["id"], {})
            wr.writerow(dict(pid=s["pid"], device=s["devclass"], valid=int(s["valid"]), pos=a.get("pos"), id=a["id"],
                             method=a["method"], kind=a["kind"], image=a["image"], altered_side=a["altered_side"],
                             chosen=a["chosen"], correct=int(a["correct"]), confidence=a["confidence"], rt_ms=a["rt_ms"],
                             psnr=m.get("psnr", ""), pixels_changed=m.get("pixels_changed", "")))
with open(os.path.join(OUT, "participants_anonymised.csv"), "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["pid", "device", "screens", "checks", "attacks_spotted", "minutes", "median_rt_s", "valid", "flags"])
    for s in subs:
        att = [a for a in s["answers"] if a["kind"] == "attack"]
        wr.writerow([s["pid"], s["devclass"], len(s["answers"]), s["checks"], sum(a["correct"] for a in att),
                     f"{s['minutes']:.2f}", f"{s['median_rt_s']:.2f}", int(s["valid"]), ";".join(s["flags"])])
with open(os.path.join(HERE, "results", "participant_key_PRIVATE.csv"), "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["pid", "name_as_typed", "received", "file_seed"])
    for s in subs: wr.writerow([s["pid"], s["participant"], s.get("_received", ""), s["seed"]])

# ---------------------------------------------------------------- figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=200)
labels = [NAMES[m].replace(" (", "\n(").replace("released loop", "\nreleased loop") for m in METHODS]
rates = [100 * main[m]["rate"] for m in METHODS]
err = [[100 * (main[m]["rate"] - main[m]["ci"][0]) for m in METHODS], [100 * (main[m]["ci"][1] - main[m]["rate"]) for m in METHODS]]
colors = ["#2a6fdb", "#7aa6ea", "#7aa6ea", "#9aa3ad", "#d1495b"]
bars = ax.bar(range(5), rates, yerr=err, capsize=5, color=colors, width=0.62, edgecolor="none", error_kw=dict(lw=1.2, ecolor="#333"))
ax.axhline(50, ls="--", color="#555", lw=1.2); ax.text(-0.42, 51.2, "50% = chance (can't tell)", ha="left", va="bottom", fontsize=8.5, color="#555")
for i, m in enumerate(METHODS):
    ax.text(i, 3, f"{st.mean(stim_psnr[m]):.1f} dB", ha="center", va="bottom", fontsize=8.5, color="white", fontweight="bold")
    ax.text(i, main[m]["ci"][1] * 100 + 1.5, f"{rates[i]:.0f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
ax.set_xticks(range(5)); ax.set_xticklabels([NAMES[m] for m in METHODS], fontsize=9)
ax.set_ylim(0, 100); ax.set_ylabel("Altered photo picked (%)")
ax.set_title(f"Can people spot the attack?  ConvNeXt-B, {len(kept)} people, {main['v2']['n']} trials per method, 95% CI",
             fontsize=10.5)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_detection.png")); plt.close(fig)

# example: image whose v2 PSNR is closest to the v2 median
v2s = sorted([s for s in MAN["stimuli"] if s["method"] == "v2"], key=lambda s: s["psnr"])
ex = v2s[len(v2s) // 2]["image"]
img = lambda n: np.asarray(Image.open(os.path.join(HERE, "stimuli", "img", n)).convert("RGB")).astype(np.float32)
clean = img(f"clean_{ex:02d}.png")
fig, axs = plt.subplots(2, 6, figsize=(13, 4.9), dpi=170)
axs[0, 0].imshow(clean.astype(np.uint8)); axs[0, 0].set_title("Original", fontsize=10)
axs[1, 0].axis("off"); axs[1, 0].text(0.5, 0.5, "Perturbation\n|altered - original|\nmagnified x25", ha="center", va="center", fontsize=10)
for j, m in enumerate(METHODS, 1):
    s = STIM[f"{m}_{ex:02d}"]; alt = img(s["altered"])
    axs[0, j].imshow(alt.astype(np.uint8))
    axs[0, j].set_title(f"{NAMES[m]}\n{s['psnr']:.1f} dB, {s['pixels_changed']:,} px\nspotted {100 * main[m]['rate']:.0f}% overall", fontsize=8.5)
    axs[1, j].imshow(np.clip(np.abs(alt - clean).mean(2) * 25, 0, 255).astype(np.uint8), cmap="magma", vmin=0, vmax=255)
for a in axs.ravel(): a.set_xticks([]); a.set_yticks([])
fig.suptitle(f"Example image {ex}: all five attacks fool ConvNeXt-B (eps = 8/255)", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_examples.png")); plt.close(fig)

print(open(os.path.join(OUT, "final_report.md")).read())
