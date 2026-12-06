"""Independent re-implementation of CoCoGen (Desai, Tiwari, Shinde, TMLR 2026)
written from the paper's equations (Sec. 2), plus our own reimplementation of the attack
loop that the official repo's main/ablation scripts actually run, so the two
can be compared side by side. Every deviation is a named switch.

Images are in [0,1]; models are wrapped so normalisation is explicit.
"""
import math, time, os, json, random, platform
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from skimage.metrics import structural_similarity

IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------- data
def wnid_list(sample_dir):
    """1000 ImageNet wnids sorted lexicographically = standard class index."""
    files = sorted(p for p in Path(sample_dir).glob("n*.JPEG"))
    wnids = sorted({p.name.split("_")[0] for p in files})
    return wnids, files


TRANSFORM = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])


def load_subset(sample_dir, n, seed, layout="flat", order="random"):
    """Deterministic subset of n images.
    layout='flat'  : EliSchwartz sample set, files named <wnid>_<name>.JPEG
    layout='folder': ImageNet-style <root>/<wnid>/*.JPEG (Kaggle imagenet-mini val)
    order='random' : shuffle with `seed` (our protocol); 'official': first files of
                     sorted class folders, as the official loader does."""
    if layout == "folder":
        root = Path(sample_dir)
        wnids = sorted(d.name for d in root.iterdir() if d.is_dir())
        idx = {w: i for i, w in enumerate(wnids)}
        files = [f for w in wnids for f in sorted((root / w).glob("*.JPEG"))]
        if order == "random":
            random.Random(seed).shuffle(files)
        files = files[:n]
        xs = torch.stack([TRANSFORM(Image.open(f).convert("RGB")) for f in files])
        ys = torch.tensor([idx[f.parent.name] for f in files])
        return xs, ys, [f"{f.parent.name}/{f.name}" for f in files]
    wnids, files = wnid_list(sample_dir)
    idx = {w: i for i, w in enumerate(wnids)}
    rng = random.Random(seed)
    files = list(files)
    rng.shuffle(files)
    files = files[:n]
    xs = torch.stack([TRANSFORM(Image.open(f).convert("RGB")) for f in files])
    ys = torch.tensor([idx[f.name.split("_")[0]] for f in files])
    return xs, ys, [f.name for f in files]


# ------------------------------------------------------------------- models
class Normalized(nn.Module):
    def __init__(self, net, normalize=True):
        super().__init__()
        self.net, self.normalize = net, normalize
        self.register_buffer("m", torch.tensor(IMNET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("s", torch.tensor(IMNET_STD).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.m) / self.s if self.normalize else x)


def load_model(name, normalize=True, source="pytorchcv"):
    if source == "pytorchcv":
        from pytorchcv.model_provider import get_model
        net = get_model(name, pretrained=True)
    elif source == "torchvision":
        import torchvision
        arch, _, w = name.partition(":")          # e.g. resnet50:IMAGENET1K_V1 (= pretrained=True)
        net = getattr(torchvision.models, arch)(weights=w or "IMAGENET1K_V1")
    elif source == "timm":
        import timm
        net = timm.create_model(name, pretrained=True)
    else:
        raise ValueError(source)
    m = Normalized(net.eval(), normalize).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


# ------------------------------------------------------- operators (Sec 2.3-2.4)
def highpass_mask(H, W, tau, device="cpu"):
    """m_f (Eq. 11) on the *centred* spectrum (what the code does: fftshift)."""
    y, x = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij")
    d = torch.sqrt((x - W // 2).float() ** 2 + (y - H // 2).float() ** 2)
    return (d > tau).float().view(1, 1, H, W)


def proj_f(delta, mf):
    """P_f = F* M_f F (Eq. 13), per channel."""
    if mf is None:
        return delta
    Fd = torch.fft.fftshift(torch.fft.fft2(delta), dim=(-2, -1)) * mf
    return torch.fft.ifft2(torch.fft.ifftshift(Fd, dim=(-2, -1))).real


def margin(logits, y, c=None):
    """M(x) = f_y - max_{c!=y} f_c (Eq. 3). If c is given, use fixed runner-up."""
    fy = logits.gather(1, y[:, None]).squeeze(1)
    if c is None:
        other = logits.clone()
        other.scatter_(1, y[:, None], -float("inf"))
        return fy - other.max(1).values
    return fy - logits.gather(1, c[:, None]).squeeze(1)


def runner_up(model, x, y):
    with torch.no_grad():
        lg = model(x).clone()
    lg.scatter_(1, y[:, None], -float("inf"))
    return lg.argmax(1)


def topk_mask(model, x, y, k, c=None, mode="pixel_l2", score="margin"):
    """M_s (Eq. 5-8). mode='entry': Top-k over all N=HWC entries (paper Eq. 5-6).
    mode='pixel_l2': Top-k spatial locations by channel-L2 of grad, all 3
    channels unmasked (official code). mode='random': random k locations."""
    B, C, H, W = x.shape
    if k is None or k >= H * W * (C if mode == "entry" else 1):
        return torch.ones_like(x)
    if mode == "random":
        m = torch.zeros(B, H * W, device=x.device)
        for b in range(B):
            m[b, torch.randperm(H * W, device=x.device)[:k]] = 1
        return m.view(B, 1, H, W).expand(B, C, H, W).contiguous()
    xx = x.clone().requires_grad_(True)
    lg = model(xx)
    obj = margin(lg, y, c).sum() if score == "margin" else F.cross_entropy(lg, y, reduction="sum")
    g, = torch.autograd.grad(obj, xx)
    if mode == "entry":
        s = g.abs().view(B, -1)
        m = torch.zeros_like(s)
        m.scatter_(1, s.topk(k, dim=1).indices, 1.0)
        return m.view_as(x)
    s = g.norm(dim=1).view(B, -1)
    m = torch.zeros_like(s)
    m.scatter_(1, s.topk(k, dim=1).indices, 1.0)
    return m.view(B, 1, H, W).expand(B, C, H, W).contiguous()


# ------------------------------------------------------------------ attacks
def cocogen_paper(model, x, y, k, tau=25, eps=8 / 255, alpha=2 / 255, T=40, mu=1.0,
                  step="raw", target="fixed", mask_mode="pixel_l2", loss="margin",
                  use_freq=True, recompute_mask=False):
    """Eq. 14-17 as written in the paper.
    step='raw'  : delta -= alpha * M_s v      (Eq. 15 literally, also the HP script)
    step='sign' : delta -= alpha * sign(M_s v) (standard MIM, Dong et al. 2018)
    target='fixed' uses c* from the clean image (code); 'dynamic' uses max_{c!=y} (Eq. 3).
    loss='ce' is the paper's 'W/O counterfactual guidance' ablation (CE maximisation)."""
    B = x.shape[0]
    c = runner_up(model, x, y) if target == "fixed" else None
    mf = highpass_mask(x.shape[2], x.shape[3], tau, x.device) if use_freq else None
    ms = topk_mask(model, x, y, k, c, mask_mode)
    delta = torch.zeros_like(x)
    v = torch.zeros_like(x)
    for t in range(T):
        d = delta.clone().requires_grad_(True)
        lg = model(x + d)
        obj = margin(lg, y, c).sum() if loss == "margin" else -F.cross_entropy(lg, y, reduction="sum")
        g, = torch.autograd.grad(obj, d)
        g = g / (g.abs().view(B, -1).sum(1).view(B, 1, 1, 1) + 1e-12)
        v = mu * v + g
        if recompute_mask and t > 0:
            ms = topk_mask(model, x + delta, y, k, c, mask_mode)
        upd = ms * v
        delta = delta - alpha * (upd.sign() if step == "sign" else upd)
        delta = proj_f(delta, mf).clamp(-eps, eps)          # Eq. 16
        delta = (x + delta).clamp(0, 1) - x                 # valid pixel range
    return (x + delta).detach()


def repo_main_attack(model, x, y, k, tau=25, eps=8 / 255, alpha=2 / 255, T=40,
                     mask_mode="pixel_l2", use_freq=True, gen=None):
    """Exact behaviour of HighFreqSpatialPGD.attack + get_ccg_mask in the official
    experiments/cocogen.py and ablation_cocogen.py: CE loss, sign-gradient ascent,
    uniform random init, clip(eps) -> mask -> P_f -> clip to [0,1]; no eps re-clip
    after P_f. Margin is used ONLY to pick the mask."""
    c = runner_up(model, x, y)
    mf = highpass_mask(x.shape[2], x.shape[3], tau, x.device) if use_freq else None
    ms = topk_mask(model, x, y, k, c, mask_mode) if k is not None else None
    delta = (torch.rand(x.shape, generator=gen) * 2 - 1).to(x) * eps
    if ms is not None:
        delta = delta * ms
    delta = proj_f(delta, mf)
    for _ in range(T):
        d = delta.clone().requires_grad_(True)
        loss = F.cross_entropy(model(x + d), y)  # mean over batch (batch=1 in repo)
        g, = torch.autograd.grad(loss, d)
        delta = (delta + alpha * g.sign()).clamp(-eps, eps)
        if ms is not None:
            delta = delta * ms
        delta = proj_f(delta, mf)
        delta = (x + delta).clamp(0, 1) - x
    return (x + delta).detach()


def pgd_linf(model, x, y, eps=8 / 255, alpha=2 / 255, T=40, loss="ce", momentum=None, gen=None):
    """PGD (Madry) / MIM (Dong, momentum=1.0) baselines, untargeted, l_inf."""
    B = x.shape[0]
    delta = torch.zeros_like(x) if momentum is not None else (torch.rand(x.shape, generator=gen) * 2 - 1).to(x) * eps
    delta = (x + delta).clamp(0, 1) - x
    v = torch.zeros_like(x)
    for _ in range(T):
        d = delta.clone().requires_grad_(True)
        lg = model(x + d)
        obj = F.cross_entropy(lg, y, reduction="sum") if loss == "ce" else -margin(lg, y).sum()
        g, = torch.autograd.grad(obj, d)
        if momentum is not None:
            v = momentum * v + g / (g.abs().view(B, -1).sum(1).view(B, 1, 1, 1) + 1e-12)
            g = v
        delta = (delta + alpha * g.sign()).clamp(-eps, eps)
        delta = (x + delta).clamp(0, 1) - x
    return (x + delta).detach()


# ------------------------------------------------------------------ metrics
def per_image_metrics(model, x, xadv, y):
    with torch.no_grad():
        pc = model(x).argmax(1).cpu()
        pa = model(xadv).argmax(1).cpu()
        xq = torch.round(xadv * 255) / 255                       # saved as 8-bit PNG
        pq = model(xq).argmax(1).cpu()
    x, xadv, y = x.cpu(), xadv.cpu(), y.cpu()
    d = (xadv - x)
    rows = []
    for i in range(x.shape[0]):
        di = d[i]
        mse = di.pow(2).mean().item()
        a = x[i].permute(1, 2, 0).numpy(); b = xadv[i].permute(1, 2, 0).numpy()
        rows.append(dict(
            y=int(y[i]), pred_clean=int(pc[i]), pred_adv=int(pa[i]), pred_adv_8bit=int(pq[i]),
            clean_correct=int(pc[i] == y[i]), fooled=int(pa[i] != y[i]), fooled_8bit=int(pq[i] != y[i]),
            psnr=float("inf") if mse == 0 else 10 * math.log10(1.0 / mse),
            ssim=float(structural_similarity(a, b, channel_axis=2, data_range=1.0)),
            linf255=di.abs().max().item() * 255, l2=di.norm().item(),
            l0_pix_any=int((di.abs().amax(0) > 1e-6).sum()),
            l0_pix_8bit=int((di.abs().amax(0) > 0.5 / 255).sum()),
            l0_entries_any=int((di.abs() > 1e-6).sum()),
        ))
    return rows


def summarize(rows):
    cc = [r for r in rows if r["clean_correct"]]
    n = len(cc)
    out = dict(n_images=len(rows), n_clean_correct=n,
               clean_acc=100 * n / max(len(rows), 1),
               asr=100 * np.mean([r["fooled"] for r in cc]) if n else float("nan"),
               asr_8bit=100 * np.mean([r["fooled_8bit"] for r in cc]) if n else float("nan"))
    # paper/code average perceptual metrics over ALL attacked images
    for key in ["psnr", "ssim", "linf255", "l2", "l0_pix_any", "l0_pix_8bit", "l0_entries_any"]:
        vals = [r[key] for r in cc if np.isfinite(r[key])]
        out[key] = float(np.mean(vals)) if vals else float("nan")
    return out


def env_record():
    import torchvision, skimage
    return dict(python=platform.python_version(), torch=torch.__version__, torchvision=torchvision.__version__,
                numpy=np.__version__, skimage=skimage.__version__, platform=platform.platform(),
                cpu_count=os.cpu_count(), cuda=torch.cuda.is_available(), dtype="float32",
                threads=torch.get_num_threads())


# ------------------------------------------------- GPU-only extra metrics (Kaggle)
class ExtraMetrics:
    """LPIPS (alex, as in the official code), MUSIQ (pyiqa, koniq), FID (torchmetrics,
    standard pytorch-fid Inception weights). Requires internet for weights."""
    def __init__(self, device):
        import lpips, pyiqa
        from torchmetrics.image.fid import FrechetInceptionDistance
        self.device = device
        self.lp = lpips.LPIPS(net="alex").to(device).eval()
        self.musiq = pyiqa.create_metric("musiq", device=device)
        self.FID = FrechetInceptionDistance
        self.reset()

    def reset(self):
        self.fid = self.FID(feature=2048, normalize=True).to(self.device)

    @torch.no_grad()
    def update(self, x, xadv):
        x, xadv = x.to(self.device), xadv.to(self.device)
        lp = self.lp(x * 2 - 1, xadv * 2 - 1).flatten().cpu().tolist()
        mu = self.musiq(xadv).flatten().cpu().tolist()
        self.fid.update(x, real=True); self.fid.update(xadv, real=False)
        return lp, mu

    def compute_fid(self):
        return float(self.fid.compute())
