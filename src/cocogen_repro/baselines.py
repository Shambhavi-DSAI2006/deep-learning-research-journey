"""Baselines from Tables 2-3 that the official repo does not ship: C&W (l2, kappa sweep)
and DeepFool, via torchattacks. Same images, folds and metrics as run.py.
Usage: python baselines.py --model resnet50:IMAGENET1K_V1 --source torchvision --layout folder
       --data <val dir> --n 200 --offset 200 --device cuda --out results/BASE
"""
import argparse, json, sys, time
from pathlib import Path
import pandas as pd, torch, torchattacks
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cocogen_repro.core import *

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--source", default="pytorchcv")
ap.add_argument("--data", default="data/imagenet-sample-images")
ap.add_argument("--layout", default="flat"); ap.add_argument("--order", default="random")
ap.add_argument("--n", type=int, default=200); ap.add_argument("--offset", type=int, default=0)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--device", default="cpu"); ap.add_argument("--out", required=True)
ap.add_argument("--kappas", default="0,5,10,20"); ap.add_argument("--cw_steps", type=int, default=100)
ap.add_argument("--extra_metrics", action="store_true")
a = ap.parse_args()
torch.manual_seed(a.seed)
dev = torch.device(a.device)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
xs, ys, names = load_subset(a.data, a.offset + a.n, a.seed, a.layout, a.order)
xs, ys, names = xs[a.offset:], ys[a.offset:], names[a.offset:]
model = load_model(a.model, normalize=True, source=a.source).to(dev)
extra = ExtraMetrics(dev) if a.extra_metrics else None
attacks = {f"cw_kappa{k}": torchattacks.CW(model, c=1, kappa=float(k), steps=a.cw_steps, lr=0.01)
           for k in a.kappas.split(",")}
attacks["deepfool"] = torchattacks.DeepFool(model, steps=50, overshoot=0.02)
for cid, atk in attacks.items():
    tag = f"{cid}__{a.model.replace(':', '-')}__s{a.seed}_o{a.offset}_n{a.n}"
    if (out / f"{tag}.csv").exists():
        print("skip", tag); continue
    if extra: extra.reset()
    rows, t0 = [], time.time()
    for i in range(0, len(xs), a.bs):
        x, y = xs[i:i + a.bs].to(dev), ys[i:i + a.bs].to(dev)
        xa = atk(x, y).detach()
        r = per_image_metrics(model, x, xa, y)
        if extra:
            lp, mu = extra.update(x, xa)
            for j, rr in enumerate(r): rr["lpips"], rr["musiq"] = lp[j], mu[j]
        for j, rr in enumerate(r): rr["image"] = names[i + j]
        rows += r
        print(f"{tag}: {len(rows)}/{len(xs)} {time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(out / f"{tag}.csv", index=False)
    s = summarize(rows)
    if extra:
        cc = [r for r in rows if r["clean_correct"]]
        s.update(lpips=float(np.mean([r["lpips"] for r in cc])), musiq=float(np.mean([r["musiq"] for r in cc])), fid=extra.compute_fid())
    s.update(id=cid, model=a.model, seed=a.seed, offset=a.offset, n=a.n, seconds=time.time() - t0, env=env_record())
    with open(out / "summary.jsonl", "a") as f: f.write(json.dumps(s) + "\n")
    print("DONE", cid, round(s["asr"], 2), round(s["psnr"], 2), round(s["ssim"], 4), flush=True)
