"""Aggregate summary.jsonl files into mean +- SD tables (one row per model and config).
Usage: python src/cocogen_repro/summarize.py 03-reproduction/personA/harness/K2 --skip-fold0
Fold 0 (offset 0) is used to choose k, so --skip-fold0 reports only the held-out folds."""
import argparse, collections, json, math, statistics as st
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("folders", nargs="+")
ap.add_argument("--skip-fold0", action="store_true")
ap.add_argument("--metrics", default="asr,asr_8bit,psnr,ssim,linf255,lpips,fid,musiq")
a = ap.parse_args()
metrics = a.metrics.split(",")

for folder in a.folders:
    rows = [json.loads(l) for l in open(Path(folder) / "summary.jsonl") if l.strip()]
    groups = collections.defaultdict(list)
    for r in rows:
        if a.skip_fold0 and r.get("offset", 0) == 0:
            continue
        groups[(r["model"].split(":")[0], r["id"])].append(r)
    print(f"\n## {folder}\n")
    print("| model | config | folds | " + " | ".join(metrics) + " |")
    print("|---|---|---|" + "---|" * len(metrics))
    for (model, cid), rs in sorted(groups.items()):
        cells = []
        for m in metrics:
            v = [r[m] for r in rs if isinstance(r.get(m), (int, float)) and not math.isnan(r[m])]
            if not v:
                cells.append("-")
            elif len(v) == 1:
                cells.append(f"{v[0]:.3g}")
            else:
                cells.append(f"{st.mean(v):.3g} +- {st.stdev(v):.2g}")
        print(f"| {model} | {cid} | {len(rs)} | " + " | ".join(cells) + " |")
