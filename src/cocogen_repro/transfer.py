"""Black-box transfer check (paper Table 7). Generates adversarial images on a source
model with the released-style loop, then scores targets three ways:
  code_asr   = 100 - adversarial accuracy over ALL images (what transferability_cocogen.py does)
  clean_err  = 100 - clean accuracy of the target (no attack at all)
  proper_asr = fooled / images that BOTH source-attacked and target classify correctly when clean
"""
import argparse, json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cocogen_repro.core import *

ap = argparse.ArgumentParser()
ap.add_argument("--source", default="resnet50")
ap.add_argument("--targets", default="mobilenetv2_w1,shufflenetv2_w1,densenet121,efficientnet_b0")
ap.add_argument("--ks", default="100,1000,5000")
ap.add_argument("--tau", type=float, default=20)
ap.add_argument("--normalize", type=int, default=0)
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--data", default="data/imagenet-sample-images")
ap.add_argument("--out", required=True)
a = ap.parse_args()
torch.set_num_threads(2)
x, y, _ = load_subset(a.data, a.n, a.seed)
norm = bool(a.normalize)
src = load_model(a.source, normalize=norm)
tgts = {t: load_model(t, normalize=norm) for t in a.targets.split(",")}
with torch.no_grad():
    src_ok = torch.cat([src(x[i:i+50]).argmax(1) for i in range(0, a.n, 50)]) == y
    tgt_ok = {t: torch.cat([m(x[i:i+50]).argmax(1) for i in range(0, a.n, 50)]) == y for t, m in tgts.items()}
gen = torch.Generator().manual_seed(a.seed)
for k in [int(v) for v in a.ks.split(",")]:
    t0 = time.time()
    xa = torch.cat([repo_main_attack(src, x[i:i+16], y[i:i+16], k=k, tau=a.tau, gen=gen) for i in range(0, a.n, 16)])
    with torch.no_grad():
        src_fool = torch.cat([src(xa[i:i+50]).argmax(1) for i in range(0, a.n, 50)]) != y
    rec = dict(source=a.source, k=k, tau=a.tau, normalize=norm, n=a.n, seed=a.seed,
               whitebox_asr=100 * src_fool[src_ok].float().mean().item(), seconds=time.time() - t0)
    for t, m in tgts.items():
        with torch.no_grad():
            pa = torch.cat([m(xa[i:i+50]).argmax(1) for i in range(0, a.n, 50)])
        both = src_ok & tgt_ok[t]
        rec[t] = dict(code_asr=100 - 100 * (pa == y).float().mean().item(),
                      clean_err=100 - 100 * tgt_ok[t].float().mean().item(),
                      proper_asr=100 * (pa[both] != y[both]).float().mean().item(), n_both=int(both.sum()))
    print(json.dumps(rec), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
