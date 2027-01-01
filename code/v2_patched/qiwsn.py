#!/usr/bin/env python3
"""
QIWSN - Quantum-Inspired Wavelet Steganography Network
Reproducible training / evaluation / ablation script (PyTorch >= 2.1).

One call = one experiment. Example (Kaggle):
  python qiwsn.py --name full --seed 0 \
      --cover_dir /kaggle/input/alzhemer/steganogrph_data/roses \
      --secret_dir /kaggle/input/alzhemer/steganogrph_data/brain

What it does that the original notebook did not:
  * leakage-free train / val / test split (70/10/20, fixed split seed; test = same images for every run)
  * random cover<->secret pairing in training, fixed pairing at test time
  * 8-bit quantisation of the stego image (straight-through in training, hard rounding at test)
  * residual embedding  I_stego = C + beta * tanh(.)  (Eq. 1 of the paper)
  * Haar-DWT latent branch + wavelet loss (the parts the paper describes)
  * whole-image AND MRI-foreground (ROI) metrics, entropy, spectral distortion
  * robustness to Gaussian noise / JPEG / blur / resize applied to the stego image
  * independent CNN steganalyser (fixed KV high-pass front-end) trained on cover-vs-stego
  * params, FLOPs, latency, peak memory
  * ablation switches: --quantum {orthogonal,gaussian,none} --wavelet --wave_w --adv --residual --arch --base
"""
import argparse, json, os, time, io, random
import numpy as np
from PIL import Image, ImageFilter
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import vgg16, VGG16_Weights
from skimage.metrics import structural_similarity as sk_ssim
from scipy.stats import rankdata

EXT = ('png', 'jpg', 'jpeg', 'bmp', 'webp', 'tif', 'tiff')


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ----------------------------------------------------------------------------- data
def list_imgs(d):
    """Recursive, content-deduplicated, sorted image list (duplicates would leak between train and test)."""
    import hashlib
    seen, out = set(), []
    for root, _, files in os.walk(d):
        for f in sorted(files):
            if f.lower().endswith(EXT):
                p = os.path.join(root, f)
                with open(p, 'rb') as fh:
                    h = hashlib.md5(fh.read()).hexdigest()
                if h not in seen:
                    seen.add(h); out.append(p)
    return sorted(out)


def make_splits(n, split_seed=1234, ratios=(0.7, 0.1, 0.2)):
    idx = np.random.RandomState(split_seed).permutation(n)
    a = int(ratios[0] * n); b = a + int(ratios[1] * n)
    return idx[:a], idx[a:b], idx[b:]


_CACHE = {}


def load_img(path, size):
    """Decode + resize once, keep the small RGB image in memory (the roses are 6-megapixel photos; decoding and
    augmenting them at full size every epoch made training ~10x slower than necessary)."""
    k = (path, size)
    if k not in _CACHE:
        im = Image.open(path)
        if im.format == 'JPEG':
            im.draft('RGB', (size * 2, size * 2))          # fast DCT-domain downscale for big JPEGs
        _CACHE[k] = im.convert('RGB').resize((size, size), Image.BILINEAR)
    return _CACHE[k].copy()


class PairSet(Dataset):
    """cov / sec are already-split path lists. Length = max(len(cov), len(sec)); training draws random covers and
    secrets, evaluation uses a fixed cyclic pairing (cover i % n_cov, secret i % n_sec) so every run sees the same pairs."""
    def __init__(self, cov, sec, size, train):
        self.cov, self.sec, self.train, self.size = list(cov), list(sec), train, size
        for p in self.cov + self.sec: load_img(p, size)      # preload in the main process (inherited by workers)
        self.tf = transforms.ToTensor()
        self.aug = transforms.Compose([transforms.RandomRotation(10),
                                       transforms.ColorJitter(.1, .1, .1, .05),
                                       transforms.RandomHorizontalFlip(.5)])

    def __len__(self):
        return max(len(self.cov), len(self.sec))

    def __getitem__(self, i):
        if self.train:
            ic, js = random.randrange(len(self.cov)), random.randrange(len(self.sec))
        else:
            ic, js = i % len(self.cov), i % len(self.sec)
        c = load_img(self.cov[ic], self.size); s = load_img(self.sec[js], self.size)
        if self.train and random.random() > 0.3:
            c = self.aug(c); s = self.aug(s)
        return self.tf(c), self.tf(s)


# ----------------------------------------------------------------------------- modules
class HaarDWT(nn.Module):
    """Fixed depth-wise 2x2 Haar analysis (stride 2). Returns LL, LH, HL, HH, each (B,C,H/2,W/2)."""
    def __init__(self, C=3):
        super().__init__(); self.C = C
        k = torch.tensor([[[1, 1], [1, 1]], [[1, 1], [-1, -1]], [[1, -1], [1, -1]], [[1, -1], [-1, 1]]],
                         dtype=torch.float32) / 2
        self.register_buffer('w', k.unsqueeze(1).repeat(C, 1, 1, 1))     # (4C,1,2,2)

    def forward(self, x):
        B, C, H, W = x.shape
        y = F.conv2d(x, self.w, stride=2, groups=C).view(B, C, 4, H // 2, W // 2)
        return y[:, :, 0], y[:, :, 1], y[:, :, 2], y[:, :, 3]


class QuantumInspiredMap(nn.Module):
    """Patch-wise fixed orthogonal (real-unitary) mixing of 4x4x3 patches + learnable gain.
    'gaussian' = same-scale non-orthogonal control (used in the ablation)."""
    def __init__(self, patch=4, C=3, mode='orthogonal', seed=42):
        super().__init__(); self.p = patch
        d = patch * patch * C
        A = np.random.RandomState(seed).normal(size=(d, d)).astype(np.float32)
        M = np.linalg.qr(A)[0] if mode == 'orthogonal' else A / np.sqrt(d)
        self.register_buffer('Q', torch.from_numpy(M.astype(np.float32)))
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        B, C, H, W = x.shape; p = self.p
        t = x.unfold(2, p, p).unfold(3, p, p)                              # B,C,nH,nW,p,p
        nH, nW = t.shape[2], t.shape[3]
        t = t.permute(0, 2, 3, 1, 4, 5).reshape(B, nH, nW, C * p * p)
        t = (t @ self.Q.T) * self.scale
        return t.reshape(B, nH, nW, C, p, p).permute(0, 3, 1, 4, 2, 5).reshape(B, C, H, W)


class CBAM(nn.Module):
    def __init__(self, c, r=16):
        super().__init__(); h = max(c // r, 4)
        self.mlp = nn.Sequential(nn.Conv2d(c, h, 1, bias=False), nn.ReLU(inplace=True), nn.Conv2d(h, c, 1, bias=False))
        self.sp = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x):
        a = self.mlp(F.adaptive_avg_pool2d(x, 1)) + self.mlp(F.adaptive_max_pool2d(x, 1))
        x = x * torch.sigmoid(a)
        m = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)
        return x * torch.sigmoid(self.sp(m))


class Res(nn.Module):
    def __init__(self, c, attn=True):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1); self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1); self.b2 = nn.BatchNorm2d(c)
        self.att = CBAM(c) if attn else nn.Identity()

    def forward(self, x):
        o = F.relu(self.b1(self.c1(x)))
        o = self.att(self.b2(self.c2(o)))
        return F.relu(o + x)


class UNet(nn.Module):
    def __init__(self, cin, b=16, attn=True):
        super().__init__()
        R = lambda c, n: nn.Sequential(*[Res(c, attn) for _ in range(n)])
        self.inc = nn.Conv2d(cin, b, 3, padding=1)
        self.e1 = R(b, 2);            self.d1 = nn.Conv2d(b, 2 * b, 3, stride=2, padding=1)
        self.e2 = R(2 * b, 2);        self.d2 = nn.Conv2d(2 * b, 4 * b, 3, stride=2, padding=1)
        self.e3 = R(4 * b, 3)
        self.u2 = nn.ConvTranspose2d(4 * b, 2 * b, 4, stride=2, padding=1)
        self.g2 = R(4 * b, 2);        self.r2 = nn.Conv2d(4 * b, 2 * b, 1)
        self.u1 = nn.ConvTranspose2d(2 * b, b, 4, stride=2, padding=1)
        self.g1 = R(2 * b, 2);        self.r1 = nn.Conv2d(2 * b, b, 1)
        self.att = CBAM(b) if attn else nn.Identity()
        h = max(b // 2, 1)
        self.out = nn.Sequential(nn.Conv2d(b, h, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(h, 3, 1))

    def forward(self, x):
        x = F.relu(self.inc(x)); e1 = self.e1(x)
        x = F.relu(self.d1(e1)); e2 = self.e2(x)
        x = F.relu(self.d2(e2)); x = self.e3(x)
        x = F.relu(self.u2(x)); x = self.r2(self.g2(torch.cat([x, e2], 1)))
        x = F.relu(self.u1(x)); x = self.r1(self.g1(torch.cat([x, e1], 1)))
        return torch.tanh(self.out(self.att(x)))


class DDHNet(nn.Module):
    """DDH-style hiding/reveal network (5 stride-2 convs + 5 transposed convs, skips), after Zhang et al.,
    NeurIPS 2020, supplementary Table 1. Re-implemented as a heavy baseline under the same protocol."""
    def __init__(self, cin):
        super().__init__()
        ch = [cin, 64, 128, 256, 512, 512]
        self.down = nn.ModuleList([nn.Sequential(nn.Conv2d(ch[i], ch[i + 1], 4, 2, 1),
                                                 nn.BatchNorm2d(ch[i + 1]) if i > 0 else nn.Identity(),
                                                 nn.LeakyReLU(0.2, True)) for i in range(5)])
        ui, uo = [512, 1024, 512, 256, 128], [512, 256, 128, 64, 3]
        self.up = nn.ModuleList([nn.Sequential(nn.ConvTranspose2d(ui[i], uo[i], 4, 2, 1),
                                               nn.BatchNorm2d(uo[i]) if i < 4 else nn.Identity(),
                                               nn.ReLU(True) if i < 4 else nn.Identity()) for i in range(5)])

    def forward(self, x):
        f = []
        for d in self.down:
            x = d(x); f.append(x)
        x = self.up[0](x)
        for u, s in zip(self.up[1:], f[3::-1]):
            x = u(torch.cat([x, s], 1))
        return torch.tanh(x)


class QIWSN(nn.Module):
    def __init__(self, base=16, quantum='orthogonal', wavelet=True, residual=True, beta=0.1, attn=True, arch='unet'):
        super().__init__()
        self.q = QuantumInspiredMap(mode=quantum) if quantum != 'none' else None
        self.w = HaarDWT(3) if wavelet else None
        self.residual, self.beta = residual, beta
        cin = 6 + (3 if self.q is not None else 0) + (9 if wavelet else 0)
        if arch == 'unet':
            self.enc, self.dec = UNet(cin, base, attn), UNet(3, base, attn)
        else:
            self.enc, self.dec = DDHNet(cin), DDHNet(3)

    def latent(self, sec):
        f = []
        if self.q is not None:
            f.append(self.q(sec))
        if self.w is not None:
            _, lh, hl, hh = self.w(sec)
            f += [F.interpolate(t, size=sec.shape[-2:], mode='bilinear', align_corners=False) for t in (lh, hl, hh)]
        return f

    def embed(self, cover, secret):
        r = self.enc(torch.cat([cover, secret] + self.latent(secret), 1))
        return cover + self.beta * r if self.residual else (r + 1) / 2

    def extract(self, stego):
        return (self.dec(stego) + 1) / 2


class Steganalyzer(nn.Module):
    """Training-time adversary (as in the notebook, but returns logits)."""
    def __init__(self):
        super().__init__()
        def blk(i, o): return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
                               nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True), nn.MaxPool2d(2)]
        self.f = nn.Sequential(*blk(3, 32), *blk(32, 64), *blk(64, 128), CBAM(128))
        self.c = nn.Sequential(nn.Dropout(.5), nn.Linear(128, 64), nn.ReLU(True), nn.Dropout(.3), nn.Linear(64, 1))

    def forward(self, x):
        return self.c(F.adaptive_avg_pool2d(self.f(x), 1).flatten(1))


class Perc(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        v = vgg16(weights=VGG16_Weights.DEFAULT if pretrained else None).features[:23].eval()
        for p in v.parameters():
            p.requires_grad = False
        self.v = v; self.ids = {3, 8, 15, 22}
        self.register_buffer('m', torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer('sd', torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, a, b):
        a = (a - self.m) / self.sd; b = (b - self.m) / self.sd; l = 0
        for i, layer in enumerate(self.v):
            a = layer(a); b = layer(b)
            if i in self.ids:
                l = l + F.mse_loss(a, b)
        return l


def wave_l1(dwt, a, b):
    return sum(F.l1_loss(x, y) for x, y in zip(dwt(a), dwt(b))) / 4


def quant8_ste(x):
    x = x.clamp(0, 1); return x + (torch.round(x * 255) / 255 - x).detach()


def quant_train(x, mode):
    """mode 1: straight-through rounding; mode 2: uniform noise of one quantisation step (differentiable proxy)."""
    x = x.clamp(0, 1)
    if mode == 2:
        return x + (torch.rand_like(x) - 0.5) / 255
    return x + (torch.round(x * 255) / 255 - x).detach()


def quant8(x):
    return torch.round(x.clamp(0, 1) * 255) / 255


# ----------------------------------------------------------------------------- metrics
def psnr_t(a, b):
    mse = ((a - b) ** 2).flatten(1).mean(1).clamp_min(1e-10); return 10 * torch.log10(1 / mse)


def ncc_t(a, b):
    a, b = a.flatten(1), b.flatten(1); return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + 1e-12)


def ssim_t(a, b):
    A, B = a.permute(0, 2, 3, 1).cpu().numpy(), b.permute(0, 2, 3, 1).cpu().numpy()
    return torch.tensor([sk_ssim(x, y, channel_axis=-1, data_range=1.0) for x, y in zip(A, B)])


def gray(x):
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])


def entropy_t(x):
    g = torch.round(gray(x) * 255).long().clamp(0, 255).flatten(1); out = []
    for r in g:
        p = torch.bincount(r, minlength=256).float(); p = p[p > 0] / p.sum()
        out.append(-(p * torch.log2(p)).sum())
    return torch.stack(out)


def roi_psnr(sec, rec):
    m = (gray(sec) > 0.05).float().expand_as(sec); out = []
    for s, r, k in zip(sec, rec, m):
        mse = (((s - r) ** 2) * k).sum() / k.sum().clamp_min(1)
        out.append(10 * torch.log10(1 / mse.clamp_min(1e-10)))
    return torch.stack(out)


def spectral(dwt1, cover, stego):
    wc = torch.cat([t for t in dwt1(gray(cover))], 1).flatten(1)
    ws = torch.cat([t for t in dwt1(gray(stego))], 1).flatten(1)
    hc = torch.cat([t for t in dwt1(gray(cover))[1:]], 1).flatten(1)
    hs = torch.cat([t for t in dwt1(gray(stego))[1:]], 1).flatten(1)
    sd_all = (wc - ws).norm(dim=1) / wc.norm(dim=1)
    sd_high = (hc - hs).norm(dim=1) / hc.norm(dim=1).clamp_min(1e-12)
    sc = (wc * ws).sum(1) / (wc.norm(dim=1) * ws.norm(dim=1))
    return sd_all, sd_high, sc


def ms(t):
    t = torch.as_tensor(t).float(); return [float(t.mean()), float(t.std(unbiased=True)) if len(t) > 1 else 0.0]


def distort(x, kind, level):
    out = []
    for im in x:
        arr = (im.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8); pil = Image.fromarray(arr)
        if kind == 'jpeg':
            buf = io.BytesIO(); pil.save(buf, 'JPEG', quality=int(level)); buf.seek(0); pil = Image.open(buf).convert('RGB')
        elif kind == 'blur':
            pil = pil.filter(ImageFilter.GaussianBlur(level))
        elif kind == 'noise':
            a = arr.astype(np.float32) + np.random.randn(*arr.shape) * level
            pil = Image.fromarray(np.clip(a.round(), 0, 255).astype(np.uint8))
        elif kind == 'resize':
            s = int(arr.shape[0] * level); pil = pil.resize((s, s), Image.BILINEAR).resize((arr.shape[1], arr.shape[0]), Image.BILINEAR)
        out.append(torch.from_numpy(np.asarray(pil).copy()).permute(2, 0, 1).float() / 255)
    return torch.stack(out).to(x.device)


ROBUST = [('jpeg', 95), ('jpeg', 90), ('jpeg', 75), ('jpeg', 50), ('noise', 1), ('noise', 2), ('noise', 4), ('noise', 8),
          ('blur', 0.5), ('blur', 1.0), ('resize', 0.75), ('resize', 0.5)]


# ----------------------------------------------------------------------------- independent steganalyser
class Detector(nn.Module):
    """Xu/Ye-Net-flavoured detector with a FIXED 5x5 KV high-pass front-end (not the adversary used for training)."""
    def __init__(self):
        super().__init__()
        kv = torch.tensor([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]],
                          dtype=torch.float32) / 12
        self.register_buffer('kv', kv.view(1, 1, 5, 5).repeat(3, 1, 1, 1))
        def blk(i, o): return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True), nn.AvgPool2d(2)]
        self.f = nn.Sequential(*blk(3, 16), *blk(16, 32), *blk(32, 64), *blk(64, 128))
        self.fc = nn.Linear(128, 2)

    def forward(self, x):
        x = F.conv2d(x, self.kv, padding=2, groups=3)
        return self.fc(F.adaptive_avg_pool2d(self.f(x), 1).flatten(1))


@torch.no_grad()
def make_stego_set(model, ds, dev, bs=16):
    model.eval(); C, S = [], []
    for c, s in DataLoader(ds, batch_size=bs, shuffle=False):
        c, s = c.to(dev), s.to(dev); C.append(c.cpu()); S.append(quant8(model.embed(c, s)).cpu())
    return torch.cat(C), torch.cat(S)


def run_steganalysis(model, tr_ds, te_ds, dev, epochs=40):
    model.eval()
    trC, trS = make_stego_set(model, tr_ds, dev); teC, teS = make_stego_set(model, te_ds, dev)
    X = torch.cat([trC, trS]); Y = torch.cat([torch.zeros(len(trC)), torch.ones(len(trS))]).long()
    det = Detector().to(dev); opt = torch.optim.Adam(det.parameters(), 1e-3, weight_decay=1e-5)
    for ep in range(epochs):
        det.train(); perm = torch.randperm(len(X))
        for i in range(0, len(X), 32):
            b = perm[i:i + 32]; x = X[b].to(dev); y = Y[b].to(dev)
            if random.random() < .5: x = x.flip(-1)
            opt.zero_grad(); F.cross_entropy(det(x), y).backward(); opt.step()
    det.eval()
    with torch.no_grad():
        Xt = torch.cat([teC, teS]); Yt = torch.cat([torch.zeros(len(teC)), torch.ones(len(teS))]).numpy()
        sc = torch.cat([F.softmax(det(Xt[i:i + 32].to(dev)), 1)[:, 1].cpu() for i in range(0, len(Xt), 32)]).numpy()
    acc = float(((sc > .5) == Yt).mean())
    r = rankdata(sc); pos = Yt == 1
    auc = float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))
    o = np.argsort(-sc); tpr = np.cumsum(Yt[o] == 1) / pos.sum(); fpr = np.cumsum(Yt[o] == 0) / (~pos).sum()
    pe = float(np.min(0.5 * (fpr + 1 - tpr)))                       # minimum average error, 0.5 = undetectable
    k = np.linspace(0, len(o) - 1, 60).astype(int)
    return {'acc': acc, 'auc': auc, 'pe': pe, 'roc_fpr': fpr[k].tolist(), 'roc_tpr': tpr[k].tolist()}


# ----------------------------------------------------------------------------- efficiency
def efficiency(model, size, dev):
    model.eval(); res = {'params': int(sum(p.numel() for p in model.parameters()))}
    c = torch.rand(1, 3, size, size, device=dev); s = torch.rand_like(c)
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            model.extract(model.embed(c, s))
        res['gflops'] = fc.get_total_flops() / 1e9
    except Exception as e:
        res['gflops'] = None
    with torch.no_grad():
        for _ in range(5): model.extract(model.embed(c, s))
        if dev == 'cuda': torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t = []
        for _ in range(50):
            t0 = time.perf_counter(); model.extract(model.embed(c, s))
            if dev == 'cuda': torch.cuda.synchronize()
            t.append((time.perf_counter() - t0) * 1e3)
    res['latency_ms'] = float(np.median(t))
    res['peak_mem_mb'] = torch.cuda.max_memory_allocated() / 2 ** 20 if dev == 'cuda' else None
    return res


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(model, ds, dev, robust=True, save_samples=None):
    model.eval(); d1 = HaarDWT(1).to(dev)
    acc = {k: [] for k in ['psnr_st', 'ssim_st', 'ncc_st', 'psnr_de', 'ssim_de', 'ncc_de', 'psnr_de_roi',
                           'H_cover', 'H_stego', 'dH', 'H_secret', 'H_dec', 'sd_all', 'sd_high', 'sc', 'res_mean', 'res_max']}
    rob = {f'{k}_{l}': {'psnr': [], 'ssim': [], 'ncc': []} for k, l in ROBUST}; samples = None
    for bi, (c, s) in enumerate(DataLoader(ds, batch_size=8, shuffle=False)):
        c, s = c.to(dev), s.to(dev); st = quant8(model.embed(c, s)); rc = model.extract(st)
        acc['psnr_st'] += psnr_t(c, st).cpu().tolist(); acc['ssim_st'] += ssim_t(c, st).tolist(); acc['ncc_st'] += ncc_t(c, st).cpu().tolist()
        acc['psnr_de'] += psnr_t(s, rc).cpu().tolist(); acc['ssim_de'] += ssim_t(s, rc).tolist(); acc['ncc_de'] += ncc_t(s, rc).cpu().tolist()
        acc['psnr_de_roi'] += roi_psnr(s, rc).cpu().tolist()
        hc, hs = entropy_t(c), entropy_t(st)
        acc['H_cover'] += hc.cpu().tolist(); acc['H_stego'] += hs.cpu().tolist(); acc['dH'] += (hc - hs).abs().cpu().tolist()
        acc['H_secret'] += entropy_t(s).cpu().tolist(); acc['H_dec'] += entropy_t(rc).cpu().tolist()
        a, h, r = spectral(d1, c, st); acc['sd_all'] += a.cpu().tolist(); acc['sd_high'] += h.cpu().tolist(); acc['sc'] += r.cpu().tolist()
        acc['res_mean'] += (st - c).abs().flatten(1).mean(1).cpu().tolist(); acc['res_max'] += (st - c).abs().flatten(1).amax(1).cpu().tolist()
        if robust:
            for k, l in ROBUST:
                rr = model.extract(distort(st, k, l)); e = rob[f'{k}_{l}']
                e['psnr'] += psnr_t(s, rr).cpu().tolist(); e['ssim'] += ssim_t(s, rr).tolist(); e['ncc'] += ncc_t(s, rr).cpu().tolist()
        if bi == 0 and save_samples:
            n = min(4, len(c)); res = ((st - c)[:n] * 10 + .5).clamp(0, 1)
            np.savez_compressed(save_samples, cover=c[:n].cpu().numpy(), secret=s[:n].cpu().numpy(), stego=st[:n].cpu().numpy(),
                                rec=rc[:n].cpu().numpy(), residual10x=res.cpu().numpy())
    out = {k: ms(v) for k, v in acc.items()}
    out['n_test'] = len(acc['psnr_st'])
    out['payload_bpp'] = 24.0                                     # one full 24-bit RGB secret per 24-bit RGB cover pixel
    robd = {k: {m: ms(v) for m, v in e.items()} for k, e in rob.items()} if robust else {}
    return out, robd


@torch.no_grad()
def quick_val(model, ds, dev):
    model.eval(); a, b = [], []
    for c, s in DataLoader(ds, batch_size=16):
        c, s = c.to(dev), s.to(dev); st = quant8(model.embed(c, s))
        a += psnr_t(c, st).cpu().tolist(); b += psnr_t(s, model.extract(st)).cpu().tolist()
    return float(np.mean(a)), float(np.mean(b))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cover_dir', required=True); ap.add_argument('--secret_dir', required=True)
    ap.add_argument('--out', default='results'); ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch', type=int, default=4); ap.add_argument('--size', type=int, default=128)
    ap.add_argument('--lr', type=float, default=5e-4); ap.add_argument('--base', type=int, default=16)
    ap.add_argument('--arch', default='unet', choices=['unet', 'ddh'])
    ap.add_argument('--quantum', default='orthogonal', choices=['orthogonal', 'gaussian', 'none'])
    ap.add_argument('--wavelet', type=int, default=1); ap.add_argument('--wave_w', type=float, default=0.2)
    ap.add_argument('--adv', type=int, default=1); ap.add_argument('--residual', type=int, default=1)
    ap.add_argument('--attn', type=int, default=1); ap.add_argument('--beta', type=float, default=0.1)
    ap.add_argument('--ste', type=int, default=1, help='training-time 8-bit quantisation: 0 none, 1 straight-through rounding, 2 uniform-noise proxy')
    ap.add_argument('--adv_w', type=float, default=0.05, help='weight of the adversarial (fool-the-discriminator) term')
    ap.add_argument('--adv_warm', type=int, default=-1, help='adversarial term on only after this epoch (-1 = epochs//4)')
    ap.add_argument('--ste_warm', type=int, default=-1, help='first N epochs train WITHOUT quantisation (-1 = epochs//10)')
    ap.add_argument('--ramp', type=int, default=-1, help='fidelity-loss warm-up: weight of the stego-vs-cover terms rises 0->1 over this many epochs (-1 = epochs//5)')
    ap.add_argument('--max_tries', type=int, default=3); ap.add_argument('--stuck_psnr', type=float, default=18.0, help='restart if val decoded PSNR is below this at the check epoch (0 = never)')
    ap.add_argument('--stuck_epoch', type=int, default=0, help='check epoch (0 = max(10, epochs//5))')
    ap.add_argument('--train_noise', type=float, default=0.0, help='max Gaussian sigma (0-255 scale) on stego during training')
    ap.add_argument('--split_mode', default='independent', choices=['independent', 'paired'])
    ap.add_argument('--train_only', type=int, default=0, help='tuning: stop after training, skip final evaluation')
    ap.add_argument('--no_pretrained', type=int, default=0, help='smoke tests only: skip VGG16 weight download')
    ap.add_argument('--steg_epochs', type=int, default=40); ap.add_argument('--workers', type=int, default=2)
    a = ap.parse_args()
    if a.ramp < 0: a.ramp = a.epochs // 5
    if a.ste_warm < 0: a.ste_warm = a.ramp
    if a.adv_warm < 0: a.adv_warm = a.epochs // 4
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; seed_all(a.seed); os.makedirs(a.out, exist_ok=True)

    cov, sec = list_imgs(a.cover_dir), list_imgs(a.secret_dir)
    cov = [cov[i] for i in np.random.RandomState(777).permutation(len(cov))]      # random (not alphabetical) cover subset
    sec = [sec[i] for i in np.random.RandomState(778).permutation(len(sec))]
    if a.split_mode == 'paired':      # old protocol: i-th cover with i-th secret, one shared split
        n = min(len(cov), len(sec)); cov, sec = cov[:n], sec[:n]
        tr, va, te = make_splits(n); parts = [(tr, tr), (va, va), (te, te)]
    else:                             # 'independent': split roses and MRIs separately (no image shared between splits)
        parts = list(zip(make_splits(len(cov), 1234), make_splits(len(sec), 4321)))
    tr_ds, va_ds, te_ds = (PairSet([cov[i] for i in ci], [sec[i] for i in si], a.size, t)
                           for (ci, si), t in zip(parts, (True, False, False)))
    print(f'covers={len(cov)} secrets={len(sec)}  split cover/secret: train {len(parts[0][0])}/{len(parts[0][1])} '
          f'val {len(parts[1][0])}/{len(parts[1][1])} test {len(parts[2][0])}/{len(parts[2][1])}  '
          f'-> train pairs/epoch {len(tr_ds)}, test pairs {len(te_ds)}  device={dev}')
    loader = DataLoader(tr_ds, batch_size=a.batch, shuffle=True, drop_last=True, num_workers=a.workers)

    perc, dwt3 = Perc(not a.no_pretrained).to(dev), HaarDWT(3).to(dev)
    mse, l1, bce = nn.MSELoss(), nn.L1Loss(), nn.BCEWithLogitsLoss()
    ck = os.path.join(a.out, f'{a.name}_seed{a.seed}.pt')
    chk = a.stuck_epoch if a.stuck_epoch > 0 else max(10, a.epochs // 5)
    chk = int(np.ceil(chk / 5) * 5)                       # must be an epoch at which validation is run
    attempts, t0 = [], time.time()

    for attempt in range(a.max_tries):
        # Self-healing schedule: the hide/reveal task can sit on a "hide nothing" plateau (stego ~ cover, decoded ~ blank).
        # If the decoded PSNR is still below --stuck_psnr at epoch `chk`, restart with a new seed and a gentler recipe:
        #   try 0: as configured | try 1: new seed, adversary x0.5 | try 2: adversary x0.25, longer warm-ups | try 3: adversary off
        last = attempt == a.max_tries - 1
        advw = a.adv_w * (1.0, 0.5, 0.0, 0.0)[min(attempt, 3)]
        rp = a.ramp * (1, 1, 2, 2)[min(attempt, 3)]                 # longer warm-up on later tries
        sw, aw = max(a.ste_warm, rp), max(a.adv_warm, rp + 5)
        if attempt >= 2: aw = a.epochs + 1                         # last resort: no adversary at all
        seed_all(a.seed + 1000 * attempt)
        model = QIWSN(a.base, a.quantum, bool(a.wavelet), bool(a.residual), a.beta, bool(a.attn), a.arch).to(dev)
        D = Steganalyzer().to(dev) if a.adv else None
        optG = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        schG = torch.optim.lr_scheduler.CosineAnnealingLR(optG, T_max=a.epochs)
        if D is not None:
            optD = torch.optim.AdamW(D.parameters(), lr=a.lr, weight_decay=1e-4)
            schD = torch.optim.lr_scheduler.CosineAnnealingLR(optD, T_max=a.epochs)
        best, best_ep, hist, stuck, dec_chk = -1, 0, [], False, None
        print(f'--- attempt {attempt + 1}/{a.max_tries}: seed {a.seed + 1000 * attempt}, adv_w {advw}, '
              f'ste_warm {sw}, adv_warm {aw}, ramp {rp}', flush=True)
        for ep in range(1, a.epochs + 1):
            model.train(); tot = []
            for c, s in loader:
                c, s = c.to(dev), s.to(dev)
                st = model.embed(c, s); qm = 0 if ep <= sw else a.ste; sq = quant_train(st, qm) if qm else st
                if a.train_noise > 0:
                    sq = sq + torch.randn_like(sq) * (random.random() * a.train_noise / 255)
                rc = model.extract(sq)
                if D is not None:
                    optD.zero_grad(); ld = bce(D(c), torch.zeros(len(c), 1, device=dev)) + bce(D(sq.detach()), torch.ones(len(c), 1, device=dev))
                    ld.backward(); optD.step()
                optG.zero_grad()
                fid = min(1.0, (ep - 1) / rp) if rp > 0 else 1.0          # 0 -> 1 over the first rp epochs
                loss = fid * ((mse(sq, c) + 0.5 * l1(sq, c)) + 0.2 * perc(sq, c)) + (2.0 * mse(rc, s) + l1(rc, s)) + 0.1 * perc(rc, s)
                if a.wave_w > 0: loss = loss + fid * a.wave_w * wave_l1(dwt3, sq, c)
                if D is not None and ep > aw and advw > 0: loss = loss + advw * bce(D(sq), torch.zeros(len(c), 1, device=dev))
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optG.step(); tot.append(loss.item())
            schG.step()
            if D is not None: schD.step()
            if ep % 5 == 0 or ep == a.epochs:
                ps, pd_ = quick_val(model, va_ds, dev); hist.append({'epoch': ep, 'loss': float(np.mean(tot)), 'val_psnr_stego': ps, 'val_psnr_dec': pd_})
                print(f'ep {ep:3d} loss {np.mean(tot):.4f}  val PSNR stego {ps:.2f}  decoded {pd_:.2f}  t={time.time() - t0:.0f}s', flush=True)
                score = min(ps, pd_) + 0.01 * (ps + pd_)      # balanced criterion: a "hide nothing" model (stego 60 dB, decoded 15 dB) must not win
                if score > best: best, best_ep = score, ep; torch.save(model.state_dict(), ck)
                if ep in (chk, 2 * chk) and a.stuck_psnr > 0 and not last and pd_ < a.stuck_psnr:
                    stuck, dec_chk = True, pd_
                    print(f'!!! decoded PSNR {pd_:.2f} < {a.stuck_psnr} at epoch {ep}: training is stuck, restarting', flush=True)
                    break
        attempts.append({'attempt': attempt + 1, 'seed': a.seed + 1000 * attempt, 'adv_w': advw, 'ste_warm': sw, 'adv_warm': aw, 'ramp': rp,
                         'stuck': stuck, 'decoded_at_check': dec_chk})
        if not stuck: break
    train_time = time.time() - t0
    if a.train_only: return

    model.load_state_dict(torch.load(ck, map_location=dev)); model.eval()
    test, rob = evaluate(model, te_ds, dev, robust=True, save_samples=os.path.join(a.out, f'samples_{a.name}_seed{a.seed}.npz'))
    tr_plain = PairSet([cov[i] for i in parts[0][0]], [sec[i] for i in parts[0][1]], a.size, False)   # no augmentation / fixed pairing
    steg = run_steganalysis(model, tr_plain, te_ds, dev, a.steg_epochs)
    eff = efficiency(model, a.size, dev)
    json.dump({'name': a.name, 'seed': a.seed, 'args': vars(a), 'best_epoch': best_ep, 'attempts': attempts, 'train_time_s': train_time, 'history': hist,
               'test': test, 'robust': rob, 'steganalysis': steg, 'efficiency': eff},
              open(os.path.join(a.out, f'{a.name}_seed{a.seed}.json'), 'w'), indent=1)
    print(json.dumps({'test': {k: test[k] for k in ('psnr_st', 'psnr_de', 'ssim_st', 'ssim_de')}, 'steg': {k: steg[k] for k in ('acc', 'auc', 'pe')}, 'eff': eff}, indent=1))


if __name__ == '__main__':
    main()
