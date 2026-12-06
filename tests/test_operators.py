"""Unit checks on our own implementation (the official code is read, not executed):
Prop. 1 operator properties, sparsity after P_f, l_inf of the repo update order."""
import sys, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cocogen_repro.core import *

torch.manual_seed(0)
mf = highpass_mask(224, 224, 25)
a = torch.randn(1, 3, 224, 224); b = torch.randn(1, 3, 224, 224)
print("idempotent ||PfPf a - Pf a|| =", (proj_f(proj_f(a, mf), mf) - proj_f(a, mf)).norm().item())
print("self-adjoint <Pf a,b>-<a,Pf b> =", ((proj_f(a, mf) * b).sum() - (a * proj_f(b, mf)).sum()).item())
print("fraction of DFT bins removed, tau=25:", 1 - mf.mean().item())
for tau in [10, 25, 55]:
    print(f"  tau={tau}: removed {100*(1-highpass_mask(224,224,tau).mean().item()):.2f}% of bins")
ms = torch.zeros(1, 224 * 224); ms[0, torch.randperm(224 * 224)[:4310]] = 1
ms = ms.view(1, 1, 224, 224).expand(1, 3, 224, 224)
d = torch.sign(torch.randn(1, 3, 224, 224)) * 8 / 255 * ms
pd_ = proj_f(d, mf)
print("k=4310 support: nonzero pixels after Pf:", int((pd_.abs().amax(1) > 1e-6).sum()),
      "| >=0.5/255:", int((pd_.abs().amax(1) > 0.5 / 255).sum()),
      "| energy kept:", round((pd_.norm() / d.norm()).item() ** 2, 4),
      "| linf*255 w/o reclip:", round(pd_.abs().max().item() * 255, 2))
