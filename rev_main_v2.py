"""
rev_main_v2.py — ASOC-D-26-12202 Major Revision: Main Experiment Matrix (v2)
============================================================================

Same experiment matrix as rev_main.py (sum merge rule, CIFAR-10/100, STL-10,
Tiny-ImageNet; ResNet-18/56, VGG-16; seeds 0-2), with six fixes:

 1. DETERMINISTIC CALIBRATION. Calibration batches come from their own
    generator (seeded by baseline seed + calib_seed), so FICA-DD and every
    K-Means variant see exactly the same images, independent of whether
    the baseline was trained in the same Colab session.
 2. NO TEST-SET MODEL SELECTION. Reported accuracies are LAST-EPOCH
    accuracies (cosine LR ends near zero). The best-on-test value is kept
    only as an informational column (ft_best_test_info).  -> R1.3
 3. "BASELINE + SAME FINE-TUNING" CONTROL. Every (dataset, arch, seed)
    gets an `ft_only` row: the uncompressed baseline fine-tuned with the
    identical schedule.  -> R1.7 / STL-10 gain
 4. BN RE-ESTIMATION. After merging, the running statistics of the merged
    BN layers are re-estimated on training data (the mixture formula of
    Eq. 20 overestimates the variance of a merged filter). Both pre-FT
    numbers are reported; fine-tuning starts from the re-estimated model.
 5. PER-UNIT LOG. rev_main_v2_units.csv stores rho, alpha, beta, tau
    (initial/final), C, C', the binding constraint and floor violations
    for every compressed unit.  -> Table 6, R1.6, tau/beta discussion
 6. FEATURE STATISTICS FROM ALL CALIBRATION BATCHES. Instead of keeping
    only the last batch's feature map, the channel Gram matrix F F^T is
    accumulated over all n_b batches. rho (singular values), the cosine
    similarity and K-Means (exact isometric embedding of the unit
    vectors) are computed from it, so n_b actually affects rho and the
    similarity.  FEATURE_AGG = "last" reproduces the submitted paper.

Also included: a cheap calibration-sensitivity sweep (n_b x calib_seed,
no fine-tuning) for R1.3 / R2.4 / R3.1 / R3.2.

RESUME SUPPORT: finished runs are appended to the CSV and skipped next time;
baselines are cached in ckpt_v2/. Run repeatedly until "ALL RUNS COMPLETE".
NOTE: checkpoints of rev_main.py (ckpt/) are NOT reused, because they were
selected on the test set.

Requirements: torch, torchvision, numpy, scikit-learn
"""

import copy
import csv
import math
import os
import urllib.request
import zipfile
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import datasets, transforms
from sklearn.cluster import KMeans

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS_CSV = "rev_main_v2_results.csv"
UNITS_CSV = "rev_main_v2_units.csv"
CKPT_DIR = "ckpt_v2"
os.makedirs(CKPT_DIR, exist_ok=True)

FEATURE_AGG = "all"        # "all" = Gram over all n_b batches; "last" = paper
BN_RECAL_BATCHES = 32      # batches used to re-estimate merged BN stats
CALIB_SEED_BASE = 10_000   # calibration RNG = CALIB_SEED_BASE + 100*seed + calib_seed
BNRECAL_SEED_BASE = 20_000


# ============================================================================
# STRUCTURAL CONSTANTS (identical to the submitted paper)
# ============================================================================
@dataclass
class FicaConst:
    n_calibration_batches: int = 8
    min_retention_ratio: float = 0.25
    min_filters_abs: int = 8
    max_reduction_ratio: float = 0.60
    tau_lower: float = 0.50
    tau_upper: float = 0.90
    max_cluster_ratio: float = 0.25
    tau_relax_step: float = 0.05
    tau_relax_max_iters: int = 10

CONST = FicaConst()

PROTO = {
    "cifar10":      dict(input=32, batch=128, base_ep=30, ft_ep=15,
                         lr=0.05, ft_lr=0.005, classes=10),
    "cifar100":     dict(input=32, batch=128, base_ep=40, ft_ep=20,
                         lr=0.05, ft_lr=0.005, classes=100),
    "stl10":        dict(input=64, batch=64,  base_ep=40, ft_ep=20,
                         lr=0.01, ft_lr=0.002, classes=10),
    "tinyimagenet": dict(input=64, batch=128, base_ep=40, ft_ep=15,
                         lr=0.05, ft_lr=0.005, classes=200),
}

WD = 5e-4
GRAD_CLIP = 1.0


# ============================================================================
# DATA
# ============================================================================
_STATS = {
    "cifar10":  ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    "cifar100": ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    "stl10":    ((0.4467, 0.4398, 0.4066), (0.2603, 0.2566, 0.2713)),
    "tinyimagenet": ((0.4802, 0.4481, 0.3975), (0.2770, 0.2691, 0.2821)),
}

TINY_URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
TINY_DIR = "./data/tiny-imagenet-200"


def _prepare_tinyimagenet():
    """Download Tiny-ImageNet and restructure val/ into ImageFolder layout."""
    if not os.path.isdir(TINY_DIR):
        os.makedirs("./data", exist_ok=True)
        zpath = "./data/tiny-imagenet-200.zip"
        if not os.path.exists(zpath):
            print("  Downloading Tiny-ImageNet (237 MB) ...")
            urllib.request.urlretrieve(TINY_URL, zpath)
        print("  Extracting ...")
        with zipfile.ZipFile(zpath) as z:
            z.extractall("./data")
    val_img = os.path.join(TINY_DIR, "val", "images")
    if os.path.isdir(val_img):
        print("  Restructuring val/ for ImageFolder ...")
        ann = os.path.join(TINY_DIR, "val", "val_annotations.txt")
        with open(ann) as f:
            for line in f:
                p = line.strip().split("\t")
                if len(p) < 2:
                    continue
                img, cls = p[0], p[1]
                d = os.path.join(TINY_DIR, "val", cls)
                os.makedirs(d, exist_ok=True)
                src = os.path.join(val_img, img)
                if os.path.exists(src):
                    os.replace(src, os.path.join(d, img))
        try:
            os.rmdir(val_img)
        except OSError:
            pass


def get_datasets(ds):
    p = PROTO[ds]
    mean, std = _STATS[ds]
    size = p["input"]
    tr_aug = [transforms.RandomCrop(size, padding=size // 8),
              transforms.RandomHorizontalFlip(),
              transforms.ToTensor(),
              transforms.Normalize(mean, std)]
    te_tf = [transforms.ToTensor(), transforms.Normalize(mean, std)]

    if ds == "cifar10":
        tr = datasets.CIFAR10("./data", True, download=True,
                              transform=transforms.Compose(tr_aug))
        te = datasets.CIFAR10("./data", False, download=True,
                              transform=transforms.Compose(te_tf))
    elif ds == "cifar100":
        tr = datasets.CIFAR100("./data", True, download=True,
                               transform=transforms.Compose(tr_aug))
        te = datasets.CIFAR100("./data", False, download=True,
                               transform=transforms.Compose(te_tf))
    elif ds == "stl10":
        tr = datasets.STL10("./data", split="train", download=True,
                            transform=transforms.Compose(
                                [transforms.Resize(size)] + tr_aug))
        te = datasets.STL10("./data", split="test", download=True,
                            transform=transforms.Compose(
                                [transforms.Resize(size)] + te_tf))
    elif ds == "tinyimagenet":
        _prepare_tinyimagenet()
        tr = datasets.ImageFolder(os.path.join(TINY_DIR, "train"),
                                  transform=transforms.Compose(tr_aug))
        te = datasets.ImageFolder(os.path.join(TINY_DIR, "val"),
                                  transform=transforms.Compose(te_tf))
    else:
        raise ValueError(ds)
    return tr, te


def get_dataloaders(ds):
    p = PROTO[ds]
    tr, te = get_datasets(ds)
    train_ld = torch.utils.data.DataLoader(tr, p["batch"], shuffle=True,
                                           num_workers=2, pin_memory=True)
    test_ld = torch.utils.data.DataLoader(te, p["batch"], shuffle=False,
                                          num_workers=2, pin_memory=True)
    return train_ld, test_ld


def fixed_batches(dataset, batch_size, n_batches, rng_seed):
    """Yield n_batches training batches that depend ONLY on rng_seed:
    a private generator drives the shuffling and the global RNG is forked
    so augmentation is reproducible and the caller's RNG is untouched."""
    g = torch.Generator()
    g.manual_seed(rng_seed)
    ld = torch.utils.data.DataLoader(dataset, batch_size, shuffle=True,
                                     generator=g, num_workers=0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(rng_seed)
        for i, (x, y) in enumerate(ld):
            if i >= n_batches:
                break
            yield x, y


# ============================================================================
# MODELS
# ============================================================================
class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, inp, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inp, planes, 3, stride, 1, bias=False)
        self.bn1   = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2   = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return F.relu(out + identity, inplace=True)


class ResNetCIFAR(nn.Module):
    """ResNet-18 (stages [2,2,2,2], widths 64..512) or
    ResNet-56 (stages [9,9,9], widths 16/32/64, CIFAR standard)."""
    def __init__(self, arch="resnet18", num_classes=10):
        super().__init__()
        if arch == "resnet18":
            stages, widths, w0 = [2, 2, 2, 2], [64, 128, 256, 512], 64
        elif arch == "resnet56":
            stages, widths, w0 = [9, 9, 9], [16, 32, 64], 16
        else:
            raise ValueError(arch)
        self.in_planes = w0
        self.conv1 = nn.Conv2d(3, w0, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(w0)
        self.stage_names = []
        for si, (n, w) in enumerate(zip(stages, widths), start=1):
            stride = 1 if si == 1 else 2
            setattr(self, f"layer{si}", self._make_layer(w, n, stride))
            self.stage_names.append(f"layer{si}")
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(widths[-1], num_classes)
        self._init_weights()

    def _make_layer(self, planes, n, stride):
        ds = None
        if stride != 1 or self.in_planes != planes:
            ds = nn.Sequential(
                nn.Conv2d(self.in_planes, planes, 1, stride, bias=False),
                nn.BatchNorm2d(planes))
        layers = [BasicBlock(self.in_planes, planes, stride, ds)]
        self.in_planes = planes
        for _ in range(1, n):
            layers.append(BasicBlock(planes, planes))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        for s in self.stage_names:
            x = getattr(self, s)(x)
        return self.fc(torch.flatten(self.avgpool(x), 1))


VGG16_CFG = [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M',
             512, 512, 512, 'M', 512, 512, 512, 'M']


class VGG16(nn.Module):
    def __init__(self, num_classes=10, input_size=32):
        super().__init__()
        layers, in_ch = [], 3
        for v in VGG16_CFG:
            if v == 'M':
                layers.append(nn.MaxPool2d(2, 2))
            else:
                layers += [nn.Conv2d(in_ch, v, 3, 1, 1, bias=False),
                           nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
                in_ch = v
        self.features = nn.Sequential(*layers)
        fmap = input_size // 32
        self.classifier = nn.Sequential(
            nn.Linear(512 * fmap * fmap, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x.view(x.size(0), -1))


def build_model(arch, ds):
    p = PROTO[ds]
    if arch in ("resnet18", "resnet56"):
        return ResNetCIFAR(arch, p["classes"])
    if arch == "vgg16":
        return VGG16(p["classes"], p["input"])
    raise ValueError(arch)


# ============================================================================
# TRAIN / EVAL  (fix 2: last-epoch accuracy is the reported number)
# ============================================================================
def train_one_epoch(model, loader, opt):
    model.train()
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        opt.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    c, t = 0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        c += model(x).argmax(1).eq(y).sum().item()
        t += x.size(0)
    return c / t


def train_model(model, train_ld, test_ld, epochs, lr, tag):
    """Returns (last_epoch_acc, best_test_acc_info). The model keeps its
    LAST-epoch weights; no selection on the test set."""
    model.to(DEVICE)
    opt = optim.SGD(model.parameters(), lr=lr, momentum=0.9,
                    weight_decay=WD)
    sched = CosineAnnealingLR(opt, T_max=epochs)
    best, acc = 0.0, 0.0
    for ep in range(1, epochs + 1):
        train_one_epoch(model, train_ld, opt)
        acc = evaluate(model, test_ld)
        best = max(best, acc)
        sched.step()
        if ep % max(1, epochs // 5) == 0 or ep == epochs:
            print(f"      [{tag}] ep {ep:3d}/{epochs}  test {acc:.4f}")
    return acc, best


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# ============================================================================
# CALIBRATION  (fix 1 + fix 6)
# ============================================================================
class FeatureExtractor:
    """Collects, per conv layer: the channel Gram matrix G = F F^T
    (accumulated over all calibration batches, or last batch only when
    FEATURE_AGG == 'last') and the Taylor importance |a * dL/da|."""

    def __init__(self, model, agg=FEATURE_AGG):
        self.model = model
        self.agg = agg
        self.gram: Dict[str, torch.Tensor] = {}
        self.importance: Dict[str, torch.Tensor] = {}
        self._act: Dict[str, torch.Tensor] = {}
        self._hooks = []

    def _fwd(self, name):
        def hook(_, __, out):
            o = out.detach()
            self._act[name] = o
            C = o.shape[1]
            Fm = o.transpose(0, 1).reshape(C, -1).double()
            G = Fm @ Fm.T
            if self.agg == "last" or name not in self.gram:
                self.gram[name] = G
            else:
                self.gram[name] += G
        return hook

    def _bwd(self, name):
        def hook(_, __, grad_out):
            if name in self._act:
                act = self._act[name]
                g = grad_out[0].detach() if grad_out[0] is not None \
                    else torch.zeros_like(act)
                imp = (act * g).abs().mean(dim=(0, 2, 3))
                self.importance[name] = self.importance.get(
                    name, torch.zeros_like(imp)) + imp
        return hook

    @torch.enable_grad()
    def extract(self, batches):
        for n, m in self.model.named_modules():
            if isinstance(m, nn.Conv2d) and m.weight.shape[0] > 1:
                self._hooks.append(m.register_forward_hook(self._fwd(n)))
                self._hooks.append(
                    m.register_full_backward_hook(self._bwd(n)))
        self.model.train()
        for x, y in batches:
            x, y = x.to(DEVICE), y.to(DEVICE)
            self.model.zero_grad()
            F.cross_entropy(self.model(x), y).backward()
        for n in self.importance:
            mx = self.importance[n].max()
            self.importance[n] = self.importance[n] / mx.clamp(min=1e-8)
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._act.clear()
        return self.gram, self.importance


# ============================================================================
# FICA-DD DERIVATIONS (from the Gram matrix; identical maths to the paper)
# ============================================================================
def cosine_from_gram(G):
    d = G.diag().clamp(min=1e-16).sqrt()
    return G / (d.unsqueeze(1) * d.unsqueeze(0))


def feat_similarity(G):
    return ((cosine_from_gram(G) + 1.0) / 2.0).float()


def score_matrix(sim, imp, a, b):
    C = sim.shape[0]
    ii = imp.unsqueeze(1).expand(C, C)
    jj = imp.unsqueeze(0).expand(C, C)
    return a * sim + b * (1.0 - (ii - jj).abs())


def spectral_redundancy(G):
    """Singular values of F are sqrt(eig(F F^T)); same as svdvals(F)."""
    C = G.shape[0]
    if C <= 1:
        return 0.0
    s = torch.linalg.eigvalsh(G).clamp(min=0).sqrt().clamp(min=1e-12)
    p = s / s.sum()
    H = -(p * p.log()).sum().item()
    return max(0.0, min(1.0 - math.exp(H) / C, 1.0 - 1e-6))


def derive_params(G, imp):
    C = G.shape[0]
    imp = imp.to(G.device).float()
    rho = spectral_redundancy(G)
    a = 1.0 / (1.0 + math.exp(-math.log(max(C, 2)) * (rho - 0.5)))
    q = imp.clamp(min=1e-12)
    q = q / q.sum()
    H = -(q * q.log()).sum().item()
    U = min(H / math.log(C), 1.0) if C > 1 else 1.0
    b = (1.0 - a) * (1.0 - U) + 0.01
    sim = feat_similarity(G)
    M = score_matrix(sim, imp, a, b)
    idx = torch.triu_indices(C, C, offset=1)
    v = M[idx[0], idx[1]].float()
    mu, sd = v.mean().item(), v.std().item()
    g = ((v - mu) ** 3).mean().item() / (sd ** 3) if sd > 1e-8 else 0.0
    tau_raw = mu + sd * math.tanh(g)
    tau = max(CONST.tau_lower, min(CONST.tau_upper, tau_raw))
    info = dict(rho=rho, alpha=a, beta=b, mu=mu, sd=sd, skew=g,
                tau_unclamped=tau_raw, tau_init=tau)
    return M, imp, tau, info


# ============================================================================
# CLUSTERING
# ============================================================================
def _min_clusters(C):
    floor = max(CONST.min_filters_abs,
                math.ceil(CONST.min_retention_ratio * C))
    red = math.ceil((1.0 - CONST.max_reduction_ratio) * C)
    return max(floor, red)


def fica_clustering(M, imp, tau, C):
    """Returns (clusters, info). info['binding'] says what fixed C':
       'tau'         - the adaptive threshold alone
       'max_cluster' - tau, but at least one cluster hit the size cap
       'floor'       - tau had to be relaxed to reach the retention floor
       'C<=floor'    - layer too narrow, left untouched"""
    minc = _min_clusters(C)
    max_cs = max(2, int(CONST.max_cluster_ratio * C))
    if C <= minc:
        return [[i] for i in range(C)], dict(
            minc=minc, tau_final=tau, relax_iters=0,
            binding="C<=floor", violated=False)
    sc = M.cpu().numpy()
    order = np.argsort(-imp.cpu().numpy())
    t = tau
    clusters, t_used, it_used = [[i] for i in range(C)], tau, 0
    for it in range(CONST.tau_relax_max_iters + 1):
        assigned, clusters = set(), []
        for seed in order:
            if seed in assigned:
                continue
            cl = [int(seed)]
            assigned.add(int(seed))
            cands = sorted(((int(j), sc[seed, j]) for j in range(C)
                            if j not in assigned), key=lambda x: -x[1])
            for j, s in cands:
                if s >= t and j not in assigned:
                    if len(cl) >= max_cs:
                        break
                    cl.append(j)
                    assigned.add(j)
            clusters.append(cl)
        t_used, it_used = t, it
        if len(clusters) >= minc:
            break
        t = min(t + CONST.tau_relax_step, CONST.tau_upper)
    cap_hit = any(len(c) >= max_cs for c in clusters)
    if it_used > 0:
        binding = "floor"
    elif cap_hit:
        binding = "max_cluster"
    else:
        binding = "tau"
    violated = len(clusters) < minc
    if violated:
        print(f"      WARNING: floor violated ({len(clusters)} < {minc})")
    return clusters, dict(minc=minc, tau_final=t_used, relax_iters=it_used,
                          binding=binding, violated=violated)


def kmeans_clustering(G, retention):
    """K-Means on the unit-normalised channel vectors. The embedding
    X = V sqrt(Lambda) of the cosine matrix has exactly the same pairwise
    distances as the unit vectors, so K-Means sees the same geometry
    without storing the raw feature maps."""
    C = G.shape[0]
    k = max(CONST.min_filters_abs, int(C * retention))
    k = min(k, C)
    if k >= C:
        return [[i] for i in range(C)]
    K = cosine_from_gram(G)
    lam, V = torch.linalg.eigh(K)
    X = (V * lam.clamp(min=0).sqrt().unsqueeze(0)).cpu().numpy()
    lab = KMeans(n_clusters=k, n_init=10, max_iter=300,
                 random_state=42).fit_predict(X)
    cl = [[] for _ in range(k)]
    for i, l in enumerate(lab):
        cl[l].append(i)
    return [c for c in cl if c]


# ============================================================================
# MERGING — output: importance-weighted average; input: SUM
# ============================================================================
def _get(model, name):
    m = model
    for p in name.split("."):
        m = getattr(m, p) if not p.isdigit() else m[int(p)]
    return m


def _set(model, name, mod):
    parts = name.split(".")
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p) if not p.isdigit() else parent[int(p)]
    setattr(parent, parts[-1], mod)


def merge_out(conv, bn, clusters, imp):
    dev = conv.weight.device
    n = len(clusters)
    W = conv.weight.data
    _, C_in, kH, kW = W.shape
    nW = torch.zeros(n, C_in, kH, kW, device=dev)
    g = torch.zeros(n, device=dev); b = torch.zeros(n, device=dev)
    rm = torch.zeros(n, device=dev); rv = torch.zeros(n, device=dev)
    for ci, cl in enumerate(clusters):
        idx = torch.tensor(cl, device=dev, dtype=torch.long)
        w = imp[idx]; w = w / w.sum().clamp(min=1e-8)
        nW[ci] = (W[idx] * w.view(-1, 1, 1, 1)).sum(0)
        g[ci]  = (bn.weight.data[idx] * w).sum()
        b[ci]  = (bn.bias.data[idx] * w).sum()
        rm[ci] = (bn.running_mean[idx] * w).sum()
        # Eq. (20) (mixture formula). Overestimates the variance of the
        # merged filter; corrected afterwards by recalibrate_bn().
        sm = ((bn.running_var[idx] + bn.running_mean[idx] ** 2) * w).sum()
        rv[ci] = (sm - rm[ci] ** 2).clamp(min=1e-8)
    nc = nn.Conv2d(C_in, n, (kH, kW), stride=conv.stride,
                   padding=conv.padding, bias=False).to(dev)
    nc.weight.data.copy_(nW)
    nb = nn.BatchNorm2d(n).to(dev)
    nb.weight.data.copy_(g); nb.bias.data.copy_(b)
    nb.running_mean.copy_(rm); nb.running_var.copy_(rv)
    nb.num_batches_tracked.zero_()
    return nc, nb


def merge_in_sum(conv, clusters):
    """Function-preserving SUM of the downstream input-channel slices."""
    dev = conv.weight.device
    W = conv.weight.data
    C_out, _, kH, kW = W.shape
    n = len(clusters)
    nW = torch.zeros(C_out, n, kH, kW, device=dev)
    for ci, cl in enumerate(clusters):
        idx = torch.tensor(cl, device=dev, dtype=torch.long)
        nW[:, ci:ci + 1, :, :] = W[:, idx, :, :].sum(1, keepdim=True)
    nc = nn.Conv2d(n, C_out, (kH, kW), stride=conv.stride,
                   padding=conv.padding, bias=False).to(dev)
    nc.weight.data.copy_(nW)
    return nc


@torch.no_grad()
def recalibrate_bn(model, bn_modules: List[nn.BatchNorm2d], batches):
    """Fix 4: re-estimate running stats of the merged BN layers only
    (cumulative average), everything else stays in eval mode."""
    if not bn_modules:
        return
    model.eval()
    saved = []
    for bn in bn_modules:
        saved.append(bn.momentum)
        bn.reset_running_stats()
        bn.momentum = None
        bn.train()
    for x, _ in batches:
        model(x.to(DEVICE))
    for bn, mom in zip(bn_modules, saved):
        bn.momentum = mom if mom is not None else 0.1
    model.eval()


# ============================================================================
# COMPRESSION DRIVERS (ResNet blocks / VGG pairs)
# ============================================================================
def resnet_units(model):
    for s in model.stage_names:
        layer = getattr(model, s)
        for bi, blk in enumerate(layer):
            if isinstance(blk, BasicBlock):
                pf = f"{s}.{bi}"
                yield pf, f"{pf}.conv1", f"{pf}.conv2", f"{pf}.bn1"


def vgg_units(model):
    convs = [(n, m) for n, m in model.named_modules()
             if isinstance(m, nn.Conv2d)]
    mods = dict(model.named_modules())
    names = list(mods.keys())
    for i in range(len(convs) - 1):
        cn, cm = convs[i]
        nn_, nm = convs[i + 1]
        if cm.weight.shape[0] != nm.weight.shape[1]:
            continue
        bn = None
        ci = names.index(cn)
        for j in range(ci + 1, min(ci + 3, len(names))):
            c = mods[names[j]]
            if isinstance(c, nn.BatchNorm2d) and \
                    c.num_features == cm.weight.shape[0]:
                bn = names[j]
                break
        if bn:
            yield cn, cn, nn_, bn


def compress(model, arch, grams, imps, method, retention=None):
    """FICA-DD or K-Means compression with SUM input merge.
    The last VGG conv has no following conv, so it is never compressed
    and the classifier input size never changes.
    Returns (model, unit_logs, new_bn_modules)."""
    units = list(resnet_units(model) if arch.startswith("resnet")
                 else vgg_units(model))
    logs, new_bns = [], []
    for pf, c1, c2, b1 in units:
        if c1 not in grams or c1 not in imps:
            continue
        G, imp = grams[c1], imps[c1]
        C = G.shape[0]
        log = dict(unit=pf, C=C)
        if method == "fica":
            M, imp_t, tau, info = derive_params(G, imp)
            clusters, cinfo = fica_clustering(M, imp_t, tau, C)
            log.update(info)
            log.update(cinfo)
        else:
            clusters = kmeans_clustering(G, retention)
            log.update(rho=spectral_redundancy(G), binding="fixed_ratio",
                       violated=False)
        log["Cp"] = len(clusters)
        log["max_cluster_size"] = max(len(c) for c in clusters)
        logs.append(log)
        if len(clusters) >= C:
            continue
        conv1, bn1, conv2 = _get(model, c1), _get(model, b1), _get(model, c2)
        nc1, nb1 = merge_out(conv1, bn1, clusters, imp.to(DEVICE))
        _set(model, c1, nc1)
        _set(model, b1, nb1)
        _set(model, c2, merge_in_sum(conv2, clusters))
        new_bns.append(nb1)
    return model, logs, new_bns


def verify(model, input_size):
    try:
        model.eval()
        with torch.no_grad():
            model(torch.randn(2, 3, input_size, input_size, device=DEVICE))
        return True
    except Exception as e:
        print(f"      VERIFY FAILED: {e}")
        return False


# ============================================================================
# RESULTS BOOKKEEPING (resume support)
# ============================================================================
FIELDS = ["dataset", "arch", "seed", "method", "n_calib", "calib_seed",
          "feat_agg", "baseline_acc", "pre_ft_acc", "pre_ft_acc_bnrecal",
          "ft_acc", "ft_best_test_info", "params", "reduction",
          "n_units", "n_violated"]

UNIT_FIELDS = ["dataset", "arch", "seed", "method", "n_calib", "calib_seed",
               "unit", "C", "Cp", "rho", "alpha", "beta", "mu", "sd", "skew",
               "tau_unclamped", "tau_init", "tau_final", "relax_iters",
               "minc", "max_cluster_size", "binding", "violated"]


def _key(ds, arch, seed, mname):
    return (ds, arch, str(seed), mname)


def load_done():
    done = set()
    if os.path.exists(RESULTS_CSV):
        with open(RESULTS_CSV, newline="") as f:
            for r in csv.DictReader(f):
                done.add(_key(r["dataset"], r["arch"], r["seed"],
                              r["method"]))
    return done


def _append(path, fields, rows):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            w.writerow(r)


def _r(x, n=4):
    return round(x, n) if isinstance(x, float) else x


# ============================================================================
# SINGLE RUN
# ============================================================================
_DATA_CACHE = {}


def _data(ds):
    if ds not in _DATA_CACHE:
        _DATA_CACHE.clear()
        _DATA_CACHE[ds] = get_dataloaders(ds)
    return _DATA_CACHE[ds]


def get_baseline(ds, arch, seed, train_ld, test_ld):
    p = PROTO[ds]
    path = os.path.join(CKPT_DIR, f"{ds}_{arch}_s{seed}.pth")
    model = build_model(arch, ds)
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        model.to(DEVICE)
        acc = evaluate(model, test_ld)
        print(f"    baseline loaded ({acc:.4f})")
    else:
        torch.manual_seed(seed)
        np.random.seed(seed)
        print(f"    training baseline ({p['base_ep']} ep) ...")
        acc, _ = train_model(model, train_ld, test_ld,
                             p["base_ep"], p["lr"], f"{ds}/{arch}/s{seed}")
        torch.save(model.state_dict(), path)
    return model, acc


def method_name(method, retention, n_calib, calib_seed):
    m = "fica" if method == "fica" else \
        ("ft_only" if method == "ft_only" else f"kmeans{retention}")
    if n_calib != CONST.n_calibration_batches or calib_seed != 0:
        m += f"_nb{n_calib}_cs{calib_seed}"
    if FEATURE_AGG != "all" and method != "ft_only":
        m += f"_agg{FEATURE_AGG}"
    return m


def run_one(ds, arch, seed, method, retention=None,
            n_calib=None, calib_seed=0, finetune=True):
    p = PROTO[ds]
    n_calib = n_calib or CONST.n_calibration_batches
    mname = method_name(method, retention, n_calib, calib_seed)
    train_ld, test_ld = _data(ds)
    baseline, base_acc = get_baseline(ds, arch, seed, train_ld, test_ld)
    base_params = count_params(baseline)
    row = dict(dataset=ds, arch=arch, seed=seed, method=mname,
               n_calib=n_calib, calib_seed=calib_seed, feat_agg=FEATURE_AGG,
               baseline_acc=_r(base_acc))

    torch.manual_seed(1000 + seed)          # fine-tuning RNG, same for all
    np.random.seed(1000 + seed)

    # ---- control: baseline + identical fine-tuning (fix 3) --------------
    if method == "ft_only":
        m = copy.deepcopy(baseline).to(DEVICE)
        ft, best = train_model(m, train_ld, test_ld, p["ft_ep"], p["ft_lr"],
                               "FT:ft_only")
        row.update(pre_ft_acc=_r(base_acc), pre_ft_acc_bnrecal=_r(base_acc),
                   ft_acc=_r(ft), ft_best_test_info=_r(best),
                   params=base_params, reduction=0.0, n_units=0,
                   n_violated=0, feat_agg="")
        _append(RESULTS_CSV, FIELDS, [row])
        print(f"    [ft_only] FT={ft:.4f}  -> saved")
        return

    # ---- calibration on fixed batches (fix 1) ----------------------------
    print(f"    [{mname}] calibrating ({n_calib} batches, "
          f"calib_seed={calib_seed}, agg={FEATURE_AGG}) ...")
    cseed = CALIB_SEED_BASE + 100 * seed + calib_seed
    ext = copy.deepcopy(baseline).to(DEVICE)
    grams, imps = FeatureExtractor(ext).extract(
        fixed_batches(train_ld.dataset, p["batch"], n_calib, cseed))
    del ext

    m = copy.deepcopy(baseline).to(DEVICE)
    m, logs, new_bns = compress(m, arch, grams, imps, method, retention)
    n_units = sum(1 for l in logs if l["Cp"] < l["C"])
    n_viol = sum(1 for l in logs if l.get("violated"))
    _append(UNITS_CSV, UNIT_FIELDS,
            [dict(dataset=ds, arch=arch, seed=seed, method=mname,
                  n_calib=n_calib, calib_seed=calib_seed,
                  **{k: _r(v) for k, v in l.items()}) for l in logs])

    if not verify(m, p["input"]):
        row.update(pre_ft_acc=-1, pre_ft_acc_bnrecal=-1, ft_acc=-1,
                   ft_best_test_info=-1, params=base_params, reduction=0,
                   n_units=0, n_violated=n_viol)
        _append(RESULTS_CSV, FIELDS, [row])
        return
    params = count_params(m)
    red = 100 * (1 - params / base_params)
    pre = evaluate(m, test_ld)

    # ---- BN re-estimation (fix 4) ---------------------------------------
    recal_seed = BNRECAL_SEED_BASE + 100 * seed + calib_seed
    recalibrate_bn(m, new_bns, fixed_batches(
        train_ld.dataset, p["batch"], BN_RECAL_BATCHES, recal_seed))
    pre_bn = evaluate(m, test_ld)
    print(f"    [{mname}] units={n_units} red={red:.2f}% "
          f"preFT={pre:.4f} preFT(BN)={pre_bn:.4f} violated={n_viol}")

    ft, best = "", ""
    if finetune:
        ft, best = train_model(m, train_ld, test_ld, p["ft_ep"], p["ft_lr"],
                               f"FT:{mname}")
    row.update(pre_ft_acc=_r(pre), pre_ft_acc_bnrecal=_r(pre_bn),
               ft_acc=_r(ft), ft_best_test_info=_r(best), params=params,
               reduction=round(red, 2), n_units=n_units, n_violated=n_viol)
    _append(RESULTS_CSV, FIELDS, [row])
    print(f"    [{mname}] FT={ft}  -> saved")


# ============================================================================
# RUN MATRIX — comment entries in/out per Colab session
# ============================================================================
STD = [("ft_only", None), ("fica", None), ("kmeans", 0.75), ("kmeans", 0.50)]

RUN_LIST = [
    # --- core matrix, 3 seeds (reruns of the paper tables) ---------------
    dict(ds="cifar10",  arch="resnet18", seeds=[0, 1, 2], methods=STD),
    dict(ds="cifar10",  arch="vgg16",    seeds=[0, 1, 2], methods=STD),
    dict(ds="cifar100", arch="resnet18", seeds=[0, 1, 2], methods=STD),
    dict(ds="cifar100", arch="vgg16",    seeds=[0, 1, 2], methods=STD),
    dict(ds="stl10",    arch="resnet18", seeds=[0, 1, 2], methods=STD),
    dict(ds="stl10",    arch="vgg16",    seeds=[0, 1, 2], methods=STD),
    # --- new architecture: ResNet-56 (R1.2 / R3.5) ------------------------
    dict(ds="cifar10",  arch="resnet56", seeds=[0, 1, 2], methods=STD),
    dict(ds="cifar100", arch="resnet56", seeds=[0, 1, 2],
         methods=[("ft_only", None), ("fica", None), ("kmeans", 0.75)]),
    # --- larger dataset: Tiny-ImageNet (R1.2 / R3.5) ----------------------
    dict(ds="tinyimagenet", arch="resnet18", seeds=[0],
         methods=[("ft_only", None), ("fica", None), ("kmeans", 0.75)]),
    dict(ds="tinyimagenet", arch="vgg16", seeds=[0],
         methods=[("ft_only", None), ("fica", None), ("kmeans", 0.75)]),
]

# Calibration-size sensitivity (R1.3, R2.4, R3.1, R3.2): no fine-tuning,
# only calibration + compression + evaluation, so it is cheap.
# Needs the baseline checkpoint of the given (ds, arch, seed).
CALIB_SENS = [
    dict(ds="cifar10", arch="resnet18", seed=0,
         n_calib=[1, 2, 4, 8, 16, 32], calib_seeds=[0, 1, 2, 3, 4]),
]
RUN_CALIB_SENS = True


def main():
    print("=" * 70)
    print("  REVISION MAIN MATRIX v2 (sum merge, fixed calibration, "
          "last-epoch)   device:", DEVICE)
    print("=" * 70)
    done = load_done()
    print(f"  completed runs found: {len(done)}")

    jobs = []
    for e in RUN_LIST:
        for seed in e["seeds"]:
            for method, ret in e["methods"]:
                jobs.append(dict(ds=e["ds"], arch=e["arch"], seed=seed,
                                 method=method, retention=ret))
    if RUN_CALIB_SENS:
        for e in CALIB_SENS:
            for nb in e["n_calib"]:
                for cs in e["calib_seeds"]:
                    jobs.append(dict(ds=e["ds"], arch=e["arch"],
                                     seed=e["seed"], method="fica",
                                     retention=None, n_calib=nb,
                                     calib_seed=cs, finetune=False))

    for j in jobs:
        mname = method_name(j["method"], j["retention"],
                            j.get("n_calib") or CONST.n_calibration_batches,
                            j.get("calib_seed", 0))
        key = _key(j["ds"], j["arch"], j["seed"], mname)
        if key in done:
            continue
        print(f"\n>> {j['ds']} / {j['arch']} / seed {j['seed']} / {mname}")
        try:
            run_one(**j)
        except Exception as ex:
            print(f"    RUN FAILED: {ex}")
        done.add(key)

    print("\nALL RUNS COMPLETE (or failed runs logged). "
          f"Results -> {RESULTS_CSV}, per-unit log -> {UNITS_CSV}")


if __name__ == "__main__":
    main()
