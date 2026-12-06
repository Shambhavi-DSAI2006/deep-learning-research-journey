"""Run a list of attack configs on one model / one image subset.
Usage: python run.py --model resnet50 --n 200 --seed 0 --configs configs.json --out results/EXP
Each config: {"id":..., "attack": "paper"|"repo"|"pgd"|"mim"|"clean", "normalize": bool, ...kwargs}
Writes <out>/<id>__<model>__s<seed>.csv (per image) and appends to <out>/summary.jsonl.
"""
import argparse, json, time, sys, os, subprocess
from pathlib import Path
import pandas as pd
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cocogen_repro.core import *

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--source", default="pytorchcv")
ap.add_argument("--data", default="data/imagenet-sample-images")
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--offset", type=int, default=0, help="skip first `offset` images of the shuffled order (disjoint folds)")
ap.add_argument("--seed", type=int, default=0, help="image-order seed AND attack RNG seed")
ap.add_argument("--configs", required=True)
ap.add_argument("--only", default=None, help="comma list of config ids")
ap.add_argument("--out", required=True)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--device", default="cpu")
ap.add_argument("--layout", default="flat", choices=["flat", "folder"])
ap.add_argument("--order", default="random", choices=["random", "official"])
ap.add_argument("--extra_metrics", action="store_true", help="LPIPS, MUSIQ, FID (needs internet + GPU recommended)")
a = ap.parse_args()

torch.set_num_threads(a.threads)
torch.manual_seed(a.seed)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
cfgs = json.load(open(a.configs))
if a.only:
    keep = set(a.only.split(","))
    cfgs = [c for c in cfgs if c["id"] in keep]

xs, ys, names = load_subset(a.data, a.offset + a.n, a.seed, a.layout, a.order)
xs, ys, names = xs[a.offset:], ys[a.offset:], names[a.offset:]
models = {}
dev = torch.device(a.device)
extra = ExtraMetrics(dev) if a.extra_metrics else None

for cfg in cfgs:
    cfg = dict(cfg)
    cid = cfg.pop("id"); attack = cfg.pop("attack"); norm = cfg.pop("normalize", True)
    tag = f"{cid}__{a.model.replace(':', '-')}__s{a.seed}_o{a.offset}_n{a.n}"
    csv = out / f"{tag}.csv"
    if csv.exists():
        print("skip", tag); continue
    if norm not in models:
        models[norm] = load_model(a.model, normalize=norm, source=a.source)
    model = models[norm].to(dev)
    if extra: extra.reset()
    gen = torch.Generator().manual_seed(a.seed)
    rows, t0 = [], time.time()
    for i in range(0, len(xs), a.bs):
        x, y = xs[i:i + a.bs].to(dev), ys[i:i + a.bs].to(dev)
        if attack == "paper":
            xa = cocogen_paper(model, x, y, **cfg)
        elif attack == "repo":
            # repo attacks one image at a time with mean CE; per-sample CE sum is identical for batch=1
            xa = torch.cat([repo_main_attack(model, x[j:j+1], y[j:j+1], gen=gen, **cfg) for j in range(len(x))]) \
                if cfg.pop("per_image", False) else repo_main_attack(model, x, y, gen=gen, **cfg)
        elif attack == "pgd":
            xa = pgd_linf(model, x, y, gen=gen, **cfg)
        elif attack == "mim":
            xa = pgd_linf(model, x, y, momentum=1.0, gen=gen, **cfg)
        elif attack == "clean":
            xa = x.clone()
        else:
            raise ValueError(attack)
        r = per_image_metrics(model, x, xa, y)
        if extra:
            lp, mu = extra.update(x, xa)
            for j, rr in enumerate(r): rr["lpips"], rr["musiq"] = lp[j], mu[j]
        for j, rr in enumerate(r):
            rr["image"] = names[i + j]
        rows += r
        print(f"{tag}: {len(rows)}/{len(xs)}  {time.time()-t0:.0f}s", flush=True)
    el = time.time() - t0
    pd.DataFrame(rows).to_csv(csv, index=False)
    s = summarize(rows)
    if extra:
        cc = [r for r in rows if r["clean_correct"]]
        s["lpips"] = float(np.mean([r["lpips"] for r in cc])); s["musiq"] = float(np.mean([r["musiq"] for r in cc])); s["fid"] = extra.compute_fid()
    s.update(id=cid, attack=attack, normalize=norm, model=a.model, source=a.source, seed=a.seed,
             offset=a.offset, n=a.n, cfg=cfg, seconds=el, sec_per_img=el / len(xs), env=env_record())
    with open(out / "summary.jsonl", "a") as f:
        f.write(json.dumps(s) + "\n")
    print("DONE", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items() if k not in ("env",)}), flush=True)
