"""
rev_extra.py — ASOC-D-26-12202 Major Revision: Additional Experiments
============================================================================

Runs on top of rev_main_v2.py (must be in the same folder) and reuses its
models, data pipeline, calibration, FICA-DD derivations, merge rules and the
baseline checkpoints in ckpt_v2/. The protocol is identical to v2: sum merge
rule, deterministic calibration, BN re-estimation, last-epoch accuracies.

Stages (short ones first; each stage is resumable, just re-run the script):

  deploy     R3.4        FLOPs, latency (GPU b=1, b=128; CPU b=1), peak GPU
                         memory and model size for baseline / FICA-DD /
                         K-Means models.            -> rev_extra_deploy.csv
  featmap    R2.1 R2.3   Feature maps of a cluster before/after merging
             R2.5 R1.4   (figure), downstream functional error of the sum
                         rule vs. averaging, and a worked two-filter example.
                         -> rev_extra_featmap_*.png/.pdf,
                            rev_extra_featmap.csv, rev_extra_example.csv
  calib2     R3.2        Calibration-size sweep on two further settings
                         (no fine-tuning).   -> rev_extra_calib_results.csv
  calibvar   R1.3 R2.4   Calibration composition: random / class-balanced /
                         2 classes / 5 classes / out-of-domain images.
  const      R1.6        One-at-a-time sensitivity of the structural
                         constants. Variants that yield the same
                         architecture as an earlier one are not fine-tuned
                         again (recorded as identical).
  uniform    R2.8 R1.1   K-Means merging and L1 pruning with ONE uniform
                         retention ratio chosen so that the parameter count
                         equals FICA-DD's: tests whether FICA-DD's per-layer
                         allocation matters.
  baselines  R2.8 R1.1   Additional baselines at exactly FICA-DD's per-layer
                         widths: L1-norm pruning, Taylor pruning, FPGM
                         pruning, weight-similarity compensation in the
                         spirit of Neuron Merging, and feature K-Means with
                         FICA-DD's layer allocation.
  lowdata    R1.7        CIFAR-10 with 25 % / 10 % / 5 % of the training set.
  tiny       R1.2 R3.5   Tiny-ImageNet, three seeds.
                         -> rev_extra_tiny_results.csv
  tausweep   R1.6        Sensitivity to the lower threshold bound tau_min
                         (0.40 ... 0.60 in steps of 0.025, three seeds, no
                         fine-tuning; fine-tuned points for seed 0). Run it
                         explicitly: python rev_extra.py tausweep

Results of calibvar / const / baselines / lowdata -> rev_extra_results.csv,
per-unit logs -> rev_extra_units.csv.

Usage:
    python rev_extra.py                 # all stages in the order above
    python rev_extra.py deploy featmap  # selected stages only

Requirements: torch, torchvision, numpy, scikit-learn, matplotlib
"""

import copy
import csv
import math
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import datasets, transforms
from sklearn.cluster import KMeans

import rev_main_v2 as M

DEVICE = M.DEVICE
CONST = M.CONST

RES_CSV = "rev_extra_results.csv"
UNITS_CSV = "rev_extra_units.csv"
DEPLOY_CSV = "rev_extra_deploy_v2.csv"   # v2: corrected memory measurement
FEATMAP_CSV = "rev_extra_featmap.csv"
EXAMPLE_CSV = "rev_extra_example.csv"

ALL_STAGES = ["deploy", "featmap", "calib2", "calibvar", "const",
              "baselines", "uniform", "lowdata", "tiny"]

# ----------------------------------------------------------------------------
# Stage configuration (edit here to shrink or extend a stage)
# ----------------------------------------------------------------------------
DEPLOY_COMBOS = [("cifar10", "resnet18"), ("cifar10", "vgg16"),
                 ("cifar100", "resnet18"), ("cifar100", "vgg16"),
                 ("stl10", "resnet18"), ("stl10", "vgg16"),
                 ("cifar10", "resnet56"), ("cifar100", "resnet56"),
                 ("tinyimagenet", "resnet18"), ("tinyimagenet", "vgg16")]
DEPLOY_SEEDS = [0, 1, 2]

FEATMAP_COMBOS = [("cifar10", "vgg16"), ("cifar10", "resnet18")]
FEATMAP_IMAGES = [0, 1, 2]              # test-set indices shown in the figure

CALIB2 = [dict(ds="cifar100", arch="vgg16", seed=0),
          dict(ds="cifar10", arch="vgg16", seed=0),
          dict(ds="cifar10", arch="resnet18", seed=0),
          dict(ds="cifar100", arch="resnet18", seed=0)]
CALIB2_NB = [1, 2, 4, 8, 16, 32, 64, 128]
CALIB2_SEEDS = [0, 1, 2, 3, 4]

CALIBVAR_COMBOS = [("cifar10", "resnet18"), ("cifar10", "vgg16")]
CALIBVAR_SEEDS = [0, 1, 2]
CALIBVAR_FT_SEEDS = [0]                 # fine-tune only these seeds
CALIBVAR_VARIANTS = ["random", "balanced", "2class", "5class", "ood"]

CONST_COMBOS = [("cifar10", "resnet18"), ("cifar10", "vgg16"),
                ("cifar100", "vgg16")]
CONST_SEED = 0
CONST_VARIANTS = [
    ("default", {}),
    ("min_retention=0.15", dict(min_retention_ratio=0.15)),
    ("min_retention=0.35", dict(min_retention_ratio=0.35)),
    ("min_retention=0.50", dict(min_retention_ratio=0.50)),
    ("max_reduction=0.40", dict(max_reduction_ratio=0.40)),
    ("max_reduction=0.80", dict(max_reduction_ratio=0.80)),
    ("max_cluster=0.125", dict(max_cluster_ratio=0.125)),
    ("max_cluster=0.50", dict(max_cluster_ratio=0.50)),
    ("tau_lower=0.40", dict(tau_lower=0.40)),
    ("tau_lower=0.60", dict(tau_lower=0.60)),
    ("tau_upper=0.80", dict(tau_upper=0.80)),
    ("tau_upper=0.95", dict(tau_upper=0.95)),
    ("relax_step=0.025", dict(tau_relax_step=0.025)),
    ("relax_step=0.10", dict(tau_relax_step=0.10)),
]

BASE_COMBOS = [("cifar10", "resnet18"), ("cifar10", "vgg16"),
               ("cifar100", "resnet18"), ("cifar100", "vgg16")]
BASE_SEEDS = [0, 1, 2]
BASE_METHODS = ["fica", "l1_prune", "taylor_prune", "fpgm_prune",
                "nm_comp", "kmeans_matched",
                "sfp_prune"]
NM_COS_T = 0.10        # minimum weight cosine for a compensation in nm_comp
UNIFORM_METHODS = [("kmeans_matched", "kmeans_uniform"),
                   ("l1_prune", "l1_uniform")]

LOW_FRACTIONS = [0.25, 0.10, 0.05]
LOW_ARCHS = ["resnet18", "vgg16"]
LOW_SEEDS = [0, 1, 2]
LOW_BASE_EP, LOW_FT_EP = 60, 30
LOW_SUBSET_SEED = 777
LOW_METHODS = [("ft_only", None), ("fica", None),
               ("kmeans", 0.75), ("kmeans", 0.50)]

TINY_SEEDS = [1, 2, 0]   # seed 0 is re-run so that all three come from one protocol
# The seeds can be chosen per session, e.g.  TINY_SEEDS=1 python rev_extra.py tiny
if os.environ.get("TINY_SEEDS"):
    TINY_SEEDS = [int(x) for x in os.environ["TINY_SEEDS"].replace(",", " ").split()]
if os.environ.get("TINY_ARCHS"):
    TINY_ARCHS_ENV = os.environ["TINY_ARCHS"].replace(",", " ").split()
else:
    TINY_ARCHS_ENV = None
TINY_ARCHS = TINY_ARCHS_ENV or ["resnet18", "vgg16"]
TINY_METHODS = [("ft_only", None), ("fica", None), ("kmeans", 0.75)]

# tausweep (R1.6): tau_min is varied around the value used throughout the
# paper (0.50). The value 0.50 itself is NOT changed by this stage; the
# stage only reports how the compression and the accuracy react to it.
TAU_COMBOS = [("cifar10", "resnet18"), ("cifar10", "vgg16"),
              ("cifar100", "resnet18"), ("cifar100", "vgg16")]
TAU_SEEDS = [0, 1, 2]
TAU_GRID = [0.40, 0.425, 0.45, 0.475, 0.50, 0.525, 0.55, 0.575, 0.60]
TAU_FT = {0: [0.40, 0.45, 0.55, 0.60]}   # seed -> values that are fine-tuned
                                         # (0.50 fine-tuned = main results)


# ============================================================================
# TINY-IMAGENET ON THE LOCAL COLAB DISK
# ============================================================================
# Extracting 120k small files onto Google Drive is slow and can end up
# incomplete ("Found no valid file for the classes ..."). In Colab the
# archive is therefore extracted to the local disk of the session.
if os.path.isdir("/content"):                 # Google Colab
    LOCAL_TINY_ROOT = "/content/tiny_local"
elif os.path.isdir("/kaggle"):                # Kaggle Notebooks
    LOCAL_TINY_ROOT = "/tmp/tiny_local"
else:
    LOCAL_TINY_ROOT = None


def use_local_tiny():
    if LOCAL_TINY_ROOT is None:
        return
    M.TINY_DIR = os.path.join(LOCAL_TINY_ROOT, "tiny-imagenet-200")
    orig = M._prepare_tinyimagenet

    def prepare():
        import shutil
        import urllib.request
        import zipfile
        train_dir = os.path.join(M.TINY_DIR, "train")
        ok = os.path.isdir(train_dir) and len(os.listdir(train_dir)) == 200 \
            and os.path.exists(os.path.join(LOCAL_TINY_ROOT, ".complete"))
        if not ok:
            shutil.rmtree(M.TINY_DIR, ignore_errors=True)
            os.makedirs(LOCAL_TINY_ROOT, exist_ok=True)
            done = False
            for z in ("./data/tiny-imagenet-200.zip",
                      os.path.join(LOCAL_TINY_ROOT, "tiny-imagenet-200.zip")):
                try:
                    if not os.path.exists(z):
                        if z.startswith("./data"):
                            continue
                        print("  Downloading Tiny-ImageNet (237 MB) ...")
                        urllib.request.urlretrieve(M.TINY_URL, z)
                    print(f"  Extracting {z} to the local disk ...")
                    with zipfile.ZipFile(z) as zf:
                        zf.extractall(LOCAL_TINY_ROOT)
                    done = True
                    break
                except Exception as ex:
                    print(f"  could not use {z}: {ex}")
                    shutil.rmtree(M.TINY_DIR, ignore_errors=True)
            if not done:
                raise RuntimeError("Tiny-ImageNet could not be prepared")
            open(os.path.join(LOCAL_TINY_ROOT, ".complete"), "w").close()
        orig()                      # restructures val/ inside M.TINY_DIR

    M._prepare_tinyimagenet = prepare


# ============================================================================
# BOOKKEEPING
# ============================================================================
FIELDS = ["stage", "dataset", "arch", "seed", "method", "variant",
          "baseline_acc", "pre_ft_acc", "pre_ft_acc_bnrecal", "ft_ep1_acc",
          "ft_acc", "ft_best_test_info", "params", "reduction", "n_units",
          "widths", "note"]
UNIT_FIELDS = ["stage", "dataset", "arch", "seed", "method", "variant"] + \
    [f for f in M.UNIT_FIELDS if f not in
     ("dataset", "arch", "seed", "method", "n_calib", "calib_seed")]


def _rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _key(stage, ds, arch, seed, method, variant):
    return (stage, ds, arch, str(seed), method, variant)


def load_done():
    return {_key(r["stage"], r["dataset"], r["arch"], r["seed"],
                 r["method"], r["variant"]): r for r in _rows(RES_CSV)}


def _append(path, fields, rows):
    M._append(path, fields, rows)


def _r(x, n=4):
    return round(x, n) if isinstance(x, float) else x


def ckpt_path(tag, arch, seed):
    return os.path.join(M.CKPT_DIR, f"{tag}_{arch}_s{seed}.pth")


def labels_of(dataset):
    if isinstance(dataset, torch.utils.data.Subset):
        base = np.asarray(labels_of(dataset.dataset))
        return base[np.asarray(dataset.indices)]
    for attr in ("targets", "labels"):
        if hasattr(dataset, attr):
            return np.asarray(getattr(dataset, attr))
    raise ValueError("dataset has no label array")


# ============================================================================
# BASELINE / CALIBRATION / FINE-TUNING
# ============================================================================
def get_baseline(tag, ds, arch, seed, train_ld, test_ld, epochs=None,
                 lr=None, train_if_missing=True):
    """Same as M.get_baseline, but with a free checkpoint tag (so that
    low-data subsets get their own baselines). tag == ds reuses ckpt_v2."""
    p = M.PROTO[ds]
    path = ckpt_path(tag, arch, seed)
    model = M.build_model(arch, ds)
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        model.to(DEVICE)
        acc = M.evaluate(model, test_ld)
        print(f"    baseline loaded ({acc:.4f})")
        return model, acc
    if not train_if_missing:
        return None, None
    torch.manual_seed(seed)
    np.random.seed(seed)
    ep = epochs or p["base_ep"]
    print(f"    training baseline ({ep} ep) ...")
    acc, _ = M.train_model(model, train_ld, test_ld, ep, lr or p["lr"],
                           f"{tag}/{arch}/s{seed}")
    torch.save(model.state_dict(), path)
    return model, acc


def calibrate(baseline, train_ld, ds, seed, n_calib=None, calib_seed=0,
              batches=None):
    p = M.PROTO[ds]
    n = n_calib or CONST.n_calibration_batches
    cseed = M.CALIB_SEED_BASE + 100 * seed + calib_seed
    ext = copy.deepcopy(baseline).to(DEVICE)
    it = batches if batches is not None else \
        M.fixed_batches(train_ld.dataset, p["batch"], n, cseed)
    grams, imps = M.FeatureExtractor(ext).extract(it)
    del ext
    return grams, imps


def finetune(model, train_ld, test_ld, epochs, lr, tag):
    """Identical to M.train_model, but returns the per-epoch accuracies."""
    model.to(DEVICE)
    opt = optim.SGD(model.parameters(), lr=lr, momentum=0.9,
                    weight_decay=M.WD)
    sched = CosineAnnealingLR(opt, T_max=epochs)
    accs = []
    for ep in range(1, epochs + 1):
        M.train_one_epoch(model, train_ld, opt)
        accs.append(M.evaluate(model, test_ld))
        sched.step()
        if ep % max(1, epochs // 5) == 0 or ep == epochs:
            print(f"      [{tag}] ep {ep:3d}/{epochs}  test {accs[-1]:.4f}")
    return accs


# ============================================================================
# COMPRESSION (FICA-DD, K-Means and the additional baselines)
# ============================================================================
def units_of(model, arch):
    return list(M.resnet_units(model) if arch.startswith("resnet")
                else M.vgg_units(model))


def kmeans_k(G, k):
    """Feature K-Means with an explicit number of clusters."""
    C = G.shape[0]
    if k >= C:
        return [[i] for i in range(C)]
    K = M.cosine_from_gram(G)
    lam, V = torch.linalg.eigh(K)
    X = (V * lam.clamp(min=0).sqrt().unsqueeze(0)).cpu().numpy()
    lab = KMeans(n_clusters=k, n_init=10, max_iter=300,
                 random_state=42).fit_predict(X)
    cl = [[] for _ in range(k)]
    for i, l in enumerate(lab):
        cl[l].append(i)
    return [c for c in cl if c]


def _topk(score, k):
    return sorted(torch.argsort(score, descending=True)[:k].tolist())


def fpgm_score(conv):
    """FPGM (He et al., CVPR 2019): filters closest to the geometric median,
    i.e. with the smallest total distance to all others, are pruned."""
    W = conv.weight.data.flatten(1)
    return torch.cdist(W, W).sum(1)


def nm_compensate(conv1, bn1, conv2, keep):
    """Weight-similarity compensation in the spirit of Neuron Merging
    (Kim et al., NeurIPS 2020). Each pruned filter p is matched to the most
    cosine-similar kept filter k. Under W_p ~ s W_k the post-BN output of p
    is approximately S * a_k (bias term ignored), with
        S = s * gamma_p * sigma_k / (sigma_p * gamma_k),  s = |W_p| / |W_k|,
    so S * (input slice of p) is added to the input slice of k in the next
    convolution. Compensation is applied only if cos >= NM_COS_T and S > 0.
    Returns the number of compensated filters."""
    W = conv1.weight.data.flatten(1)
    C = W.shape[0]
    nrm = W.norm(dim=1).clamp(min=1e-12)
    Wn = W / nrm.unsqueeze(1)
    kept = set(keep)
    pruned = [i for i in range(C) if i not in kept]
    if not pruned:
        return 0
    keep_t = torch.tensor(keep, device=W.device, dtype=torch.long)
    cos = Wn[pruned] @ Wn[keep_t].T
    best_cos, best = cos.max(1)
    sig = (bn1.running_var + bn1.eps).sqrt()
    gam = bn1.weight.data
    W2 = conv2.weight.data
    n = 0
    for pi, p in enumerate(pruned):
        k = keep[int(best[pi])]
        if best_cos[pi].item() < NM_COS_T or gam[k].abs().item() < 1e-6:
            continue
        S = (nrm[p] / nrm[k]) * gam[p] * sig[k] / (sig[p] * gam[k])
        S = S.item()
        if not math.isfinite(S) or S <= 0:
            continue
        W2[:, k] += S * W2[:, p]
        n += 1
    return n


def prune_unit(model, c1, b1, c2, keep):
    """Structured pruning: keep the given filters of c1 (and BN), drop the
    corresponding input channels of c2."""
    conv1, bn1, conv2 = M._get(model, c1), M._get(model, b1), M._get(model, c2)
    dev = conv1.weight.device
    idx = torch.tensor(keep, device=dev, dtype=torch.long)
    k = len(keep)
    nc1 = nn.Conv2d(conv1.in_channels, k, conv1.kernel_size,
                    stride=conv1.stride, padding=conv1.padding,
                    bias=False).to(dev)
    nc1.weight.data.copy_(conv1.weight.data[idx])
    nb = nn.BatchNorm2d(k).to(dev)
    nb.weight.data.copy_(bn1.weight.data[idx])
    nb.bias.data.copy_(bn1.bias.data[idx])
    nb.running_mean.copy_(bn1.running_mean[idx])
    nb.running_var.copy_(bn1.running_var[idx])
    nc2 = nn.Conv2d(k, conv2.out_channels, conv2.kernel_size,
                    stride=conv2.stride, padding=conv2.padding,
                    bias=False).to(dev)
    nc2.weight.data.copy_(conv2.weight.data[:, idx])
    M._set(model, c1, nc1)
    M._set(model, b1, nb)
    M._set(model, c2, nc2)


def merge_in_wavg(conv, clusters, imp):
    """Importance-weighted AVERAGE of the input slices (rule of the
    submitted manuscript; used only for the functional-error analysis)."""
    dev = conv.weight.device
    W = conv.weight.data
    C_out, _, kH, kW = W.shape
    n = len(clusters)
    nW = torch.zeros(C_out, n, kH, kW, device=dev)
    for ci, cl in enumerate(clusters):
        idx = torch.tensor(cl, device=dev, dtype=torch.long)
        w = imp[idx]
        w = w / w.sum().clamp(min=1e-8)
        nW[:, ci] = (W[:, idx] * w.view(1, -1, 1, 1)).sum(1)
    nc = nn.Conv2d(n, C_out, (kH, kW), stride=conv.stride,
                   padding=conv.padding, bias=False).to(dev)
    nc.weight.data.copy_(nW)
    return nc


PRUNE_METHODS = ("l1_prune", "taylor_prune", "fpgm_prune", "nm_comp",
                 "sfp_prune")


def sfp_keep(conv, k):
    """Selection in the style of SFP (Li et al., Information Sciences 2025):
    the filters are clustered by K-Means on their weights (Euclidean
    distance), and within every cluster the filter with the largest L1 norm
    is kept. With k clusters this keeps exactly k filters, so the method can
    be compared at the layer widths of FICA-DD. The distillation fine-tuning
    of the original method is not used; all methods share one fine-tuning."""
    W = conv.weight.data.flatten(1)
    C = W.shape[0]
    if k >= C:
        return list(range(C))
    l1 = W.abs().sum(1).cpu().numpy()
    lab = KMeans(n_clusters=k, n_init=10, max_iter=300,
                 random_state=42).fit_predict(W.cpu().numpy())
    keep = []
    for c in range(k):
        idx = np.where(lab == c)[0]
        if len(idx):
            keep.append(int(idx[np.argmax(l1[idx])]))
    if len(keep) < k:                       # empty clusters: fill by L1 norm
        rest = [i for i in np.argsort(-l1).tolist() if i not in keep]
        keep += rest[:k - len(keep)]
    return sorted(keep)


def compress_x(model, arch, grams, imps, method, retention=None,
               widths=None, only_unit=None, in_rule="sum"):
    """Generalised version of M.compress.
    method: fica | kmeans | kmeans_matched | l1_prune | taylor_prune |
            fpgm_prune | nm_comp.  The matched methods take the target
    width of every unit from `widths` (unit -> C').
    Returns (model, unit_logs, new_bn_modules, plans)."""
    logs, new_bns, plans = [], [], {}
    for pf, c1, c2, b1 in units_of(model, arch):
        if only_unit is not None and pf != only_unit:
            continue
        if c1 not in grams or c1 not in imps:
            continue
        G, imp = grams[c1], imps[c1]
        C = G.shape[0]
        log = dict(unit=pf, C=C)
        conv1, bn1, conv2 = M._get(model, c1), M._get(model, b1), \
            M._get(model, c2)
        plan = {}

        if method == "fica":
            Mm, imp_t, tau, info = M.derive_params(G, imp)
            clusters, cinfo = M.fica_clustering(Mm, imp_t, tau, C)
            log.update(info)
            log.update(cinfo)
            plan.update(M=Mm.detach().cpu(), imp=imp_t.detach().cpu(),
                        info=dict(info, **cinfo))
        elif method == "kmeans":
            clusters = M.kmeans_clustering(G, retention)
            log.update(rho=M.spectral_redundancy(G), binding="fixed_ratio",
                       violated=False)
        else:
            k = int(widths.get(pf, C))
            log.update(binding="matched", violated=False)
            if k >= C:
                clusters = [[i] for i in range(C)]
            elif method == "kmeans_matched":
                clusters = kmeans_k(G, k)
            elif method in PRUNE_METHODS:
                if method == "taylor_prune":
                    score = imp.to(DEVICE).float()
                elif method == "fpgm_prune":
                    score = fpgm_score(conv1)
                else:                       # l1_prune, nm_comp
                    score = conv1.weight.data.abs().sum(dim=(1, 2, 3))
                keep = sfp_keep(conv1, k) if method == "sfp_prune" \
                    else _topk(score, k)
                if method == "nm_comp":
                    log["n_comp"] = nm_compensate(conv1, bn1, conv2, keep)
                prune_unit(model, c1, b1, c2, keep)
                log["Cp"], log["max_cluster_size"] = k, 1
                logs.append(log)
                continue
            else:
                raise ValueError(method)

        log["Cp"] = len(clusters)
        log["max_cluster_size"] = max(len(c) for c in clusters)
        logs.append(log)
        plan["clusters"] = clusters
        plans[pf] = plan
        if len(clusters) >= C:
            continue
        impd = imp.to(DEVICE).float()
        nc1, nb1 = M.merge_out(conv1, bn1, clusters, impd)
        M._set(model, c1, nc1)
        M._set(model, b1, nb1)
        if in_rule == "sum":
            M._set(model, c2, M.merge_in_sum(conv2, clusters))
        else:
            M._set(model, c2, merge_in_wavg(conv2, clusters, impd))
        new_bns.append(nb1)
    return model, logs, new_bns, plans


def widths_sig(logs):
    return "-".join(str(l["Cp"]) for l in logs)


def run_x(stage, ds, arch, seed, method, variant, baseline, base_acc,
          grams, imps, train_ld, test_ld, ds_label=None, retention=None,
          widths=None, do_ft=True, ft_ep=None, calib_seed=0, note="",
          method_label=None):
    """Compress -> evaluate -> BN re-estimation -> fine-tune -> save row.
    method_label is the name written to the CSV (e.g. kmeans0.75)."""
    p = M.PROTO[ds]
    ds_label = ds_label or ds
    mlabel = method_label or method
    ft_ep = ft_ep or p["ft_ep"]
    base_params = M.count_params(baseline)
    row = dict(stage=stage, dataset=ds_label, arch=arch, seed=seed,
               method=mlabel, variant=variant, baseline_acc=_r(base_acc),
               note=note)
    torch.manual_seed(1000 + seed)          # same fine-tuning RNG as v2
    np.random.seed(1000 + seed)
    m = copy.deepcopy(baseline).to(DEVICE)
    tag = f"{mlabel}{'/' + variant if variant else ''}"

    if method == "ft_only":
        accs = finetune(m, train_ld, test_ld, ft_ep, p["ft_lr"], f"FT:{tag}")
        row.update(pre_ft_acc=_r(base_acc), pre_ft_acc_bnrecal=_r(base_acc),
                   ft_ep1_acc=_r(accs[0]), ft_acc=_r(accs[-1]),
                   ft_best_test_info=_r(max(accs)), params=base_params,
                   reduction=0.0, n_units=0, widths="")
        _append(RES_CSV, FIELDS, [row])
        print(f"    [{tag}] FT={accs[-1]:.4f}  -> saved")
        return row

    m, logs, new_bns, _ = compress_x(m, arch, grams, imps, method,
                                     retention=retention, widths=widths)
    _append(UNITS_CSV, UNIT_FIELDS,
            [dict(stage=stage, dataset=ds_label, arch=arch, seed=seed,
                  method=mlabel, variant=variant,
                  **{k: _r(v) for k, v in l.items()}) for l in logs])
    n_units = sum(1 for l in logs if l["Cp"] < l["C"])
    if not M.verify(m, p["input"]):
        row.update(pre_ft_acc=-1, pre_ft_acc_bnrecal=-1, ft_acc=-1,
                   params=base_params, reduction=0, n_units=0, widths="")
        _append(RES_CSV, FIELDS, [row])
        return row
    params = M.count_params(m)
    red = 100 * (1 - params / base_params)
    pre = M.evaluate(m, test_ld)
    recal_seed = M.BNRECAL_SEED_BASE + 100 * seed + calib_seed
    M.recalibrate_bn(m, new_bns, M.fixed_batches(
        train_ld.dataset, p["batch"], M.BN_RECAL_BATCHES, recal_seed))
    pre_bn = M.evaluate(m, test_ld)
    print(f"    [{tag}] units={n_units} red={red:.2f}% preFT={pre:.4f} "
          f"preFT(BN)={pre_bn:.4f}")
    ep1, ft, best = "", "", ""
    if do_ft:
        accs = finetune(m, train_ld, test_ld, ft_ep, p["ft_lr"], f"FT:{tag}")
        ep1, ft, best = accs[0], accs[-1], max(accs)
    row.update(pre_ft_acc=_r(pre), pre_ft_acc_bnrecal=_r(pre_bn),
               ft_ep1_acc=_r(ep1), ft_acc=_r(ft), ft_best_test_info=_r(best),
               params=params, reduction=round(red, 2), n_units=n_units,
               widths=widths_sig(logs))
    _append(RES_CSV, FIELDS, [row])
    print(f"    [{tag}] FT={ft}  -> saved")
    return row


def fica_widths(baseline, arch, grams, imps):
    probe = copy.deepcopy(baseline).to(DEVICE)
    _, logs, _, _ = compress_x(probe, arch, grams, imps, "fica")
    del probe
    return {l["unit"]: l["Cp"] for l in logs}, widths_sig(logs)


# ============================================================================
# STAGE: deploy (R3.4)
# ============================================================================
def count_flops(model, size):
    """Multiply-accumulate operations of conv and linear layers (1 image)."""
    tot = [0.0]
    hooks = []

    def conv_h(m, _, o):
        tot[0] += (o.numel() / o.shape[0]) * (m.in_channels // m.groups) \
            * m.kernel_size[0] * m.kernel_size[1]

    def lin_h(m, _, o):
        tot[0] += m.in_features * m.out_features

    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(conv_h))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(lin_h))
    model.eval()
    with torch.no_grad():
        model(torch.randn(1, 3, size, size,
                          device=next(model.parameters()).device))
    for h in hooks:
        h.remove()
    return tot[0]


@torch.no_grad()
def _latency(model, x, warm, iters, cuda):
    model.eval()
    for _ in range(warm):
        model(x)
    if cuda:
        torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        model(x)
        if cuda:
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(ts))


def measure(model, size):
    out = dict(params=M.count_params(model),
               flops_g=count_flops(model, size) / 1e9)
    out["size_mb"] = out["params"] * 4 / 1e6
    cuda = DEVICE == "cuda"
    model.to(DEVICE)
    out["gpu_ms_b1"] = out["gpu_ms_b128"] = out["gpu_mem_mb_b128"] = ""
    if cuda:
        out["gpu_ms_b1"] = _latency(
            model, torch.randn(1, 3, size, size, device=DEVICE), 30, 100, True)
        xb = torch.randn(128, 3, size, size, device=DEVICE)
        out["gpu_ms_b128"] = _latency(model, xb, 10, 50, True)
        # Peak memory: measured with the cuDNN autotuner switched off and
        # after a warm-up, so that the algorithm search of cuDNN (large,
        # shape-dependent temporary workspaces) is not counted.
        bench = torch.backends.cudnn.benchmark
        torch.backends.cudnn.benchmark = False
        _latency(model, xb, 3, 1, True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        _latency(model, xb, 0, 5, True)
        out["gpu_mem_mb_b128"] = torch.cuda.max_memory_allocated() / 2 ** 20
        torch.backends.cudnn.benchmark = bench
        del xb
    cpu = copy.deepcopy(model).to("cpu")
    out["cpu_ms_b1"] = _latency(cpu, torch.randn(1, 3, size, size),
                                3, 20, False)
    del cpu
    return out


DEPLOY_FIELDS = ["dataset", "arch", "seed", "method", "params", "reduction",
                 "flops_g", "flops_reduction", "size_mb", "gpu_ms_b1",
                 "gpu_ms_b128", "gpu_img_per_s", "gpu_mem_mb_b128",
                 "cpu_ms_b1"]


def stage_deploy():
    done = {(r["dataset"], r["arch"], r["seed"], r["method"])
            for r in _rows(DEPLOY_CSV)}
    methods = [("baseline", None), ("fica", None),
               ("kmeans", 0.75), ("kmeans", 0.50)]
    if DEVICE == "cuda":
        torch.backends.cudnn.benchmark = True
    for ds, arch in DEPLOY_COMBOS:
        for seed in DEPLOY_SEEDS:
            names = [m if r is None else f"{m}{r}" for m, r in methods]
            if all((ds, arch, str(seed), n) in done for n in names):
                continue
            if not os.path.exists(ckpt_path(ds, arch, seed)):
                continue                    # never train a baseline here
            print(f"\n>> deploy {ds} / {arch} / seed {seed}")
            train_ld, test_ld = M._data(ds)
            baseline, _ = get_baseline(ds, ds, arch, seed, train_ld, test_ld)
            grams, imps = calibrate(baseline, train_ld, ds, seed)
            size = M.PROTO[ds]["input"]
            base = None
            for (method, ret), name in zip(methods, names):
                m = copy.deepcopy(baseline).to(DEVICE)
                if method != "baseline":
                    m, _, _, _ = compress_x(m, arch, grams, imps, method,
                                            retention=ret)
                r = measure(m, size)
                if method == "baseline":
                    base = r
                row = dict(dataset=ds, arch=arch, seed=seed, method=name, **r)
                row["reduction"] = 100 * (1 - r["params"] / base["params"])
                row["flops_reduction"] = \
                    100 * (1 - r["flops_g"] / base["flops_g"])
                row["gpu_img_per_s"] = 128000.0 / r["gpu_ms_b128"] \
                    if r["gpu_ms_b128"] != "" else ""
                if (ds, arch, str(seed), name) not in done:
                    _append(DEPLOY_CSV, DEPLOY_FIELDS,
                            [{k: _r(v, 3) for k, v in row.items()}])
                print(f"    {name:11s} params={r['params'] / 1e6:6.2f}M "
                      f"FLOPs={r['flops_g']:.3f}G "
                      f"gpu_b128={r['gpu_ms_b128']} ms "
                      f"cpu_b1={r['cpu_ms_b1']:.1f} ms")
                del m


# ============================================================================
# STAGE: featmap (R2.1, R2.3, R2.5, R1.4)
# ============================================================================
def _bn_relu_maps(model, bn_name, x):
    """Post-BN, post-ReLU feature maps of the given BN layer."""
    store = {}
    h = M._get(model, bn_name).register_forward_hook(
        lambda _, __, o: store.__setitem__("o", F.relu(o.detach())))
    model.eval()
    with torch.no_grad():
        model(x.to(DEVICE))
    h.remove()
    return store["o"].cpu()


def _conv_out(model, conv_name, x):
    store = {}
    h = M._get(model, conv_name).register_forward_hook(
        lambda _, __, o: store.__setitem__("o", o.detach()))
    model.eval()
    with torch.no_grad():
        model(x.to(DEVICE))
    h.remove()
    return store["o"]


def _pick_cluster(clusters, G):
    """Prefer clusters with 2-4 members; among them the most similar one."""
    S = M.feat_similarity(G).cpu()
    best, best_key = None, None
    for ci, cl in enumerate(clusters):
        if len(cl) < 2:
            continue
        idx = torch.tensor(cl)
        sub = S[idx][:, idx]
        n = len(cl)
        mean_sim = ((sub.sum() - n) / (n * (n - 1))).item()
        key = (n <= 4, min(n, 4), mean_sim)
        if best_key is None or key > best_key:
            best, best_key = ci, key
    return best


def stage_featmap():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    done = {(r["dataset"], r["arch"], r["unit"]) for r in _rows(FEATMAP_CSV)}
    seed = 0
    for ds, arch in FEATMAP_COMBOS:
        if any(d[0] == ds and d[1] == arch for d in done):
            continue
        if not os.path.exists(ckpt_path(ds, arch, seed)):
            continue
        print(f"\n>> featmap {ds} / {arch} / seed {seed}")
        p = M.PROTO[ds]
        train_ld, test_ld = M._data(ds)
        baseline, _ = get_baseline(ds, ds, arch, seed, train_ld, test_ld)
        grams, imps = calibrate(baseline, train_ld, ds, seed)
        probe = copy.deepcopy(baseline).to(DEVICE)
        _, logs, _, plans = compress_x(probe, arch, grams, imps, "fica")
        del probe
        merged = [l for l in logs if l["Cp"] < l["C"]]
        if not merged:
            print("    no unit was merged for this model, skipped")
            continue
        most = max(merged, key=lambda l: 1 - l["Cp"] / l["C"])["unit"]
        chosen = [merged[0]["unit"]]
        if most not in chosen:
            chosen.append(most)
        names = {pf: (c1, c2, b1) for pf, c1, c2, b1
                 in units_of(baseline, arch)}
        mean, std = M._STATS[ds]
        xs = torch.stack([test_ld.dataset[i][0] for i in FEATMAP_IMAGES])
        xb, _ = next(iter(M.fixed_batches(train_ld.dataset, p["batch"],
                                          1, 4242)))

        for pf in chosen:
            c1, c2, b1 = names[pf]
            G, plan = grams[c1], plans[pf]
            clusters = plan["clusters"]
            ci = _pick_cluster(clusters, G)
            members = clusters[ci]
            impv = plan["imp"]
            w = impv[members] / impv[members].sum().clamp(min=1e-8)

            def single(in_rule, recal):
                m = copy.deepcopy(baseline).to(DEVICE)
                m, _, bns, _ = compress_x(m, arch, grams, imps, "fica",
                                          only_unit=pf, in_rule=in_rule)
                if recal:
                    M.recalibrate_bn(m, bns, M.fixed_batches(
                        train_ld.dataset, p["batch"], M.BN_RECAL_BATCHES,
                        M.BNRECAL_SEED_BASE + 100 * seed))
                return m

            m_sum = single("sum", True)
            before = _bn_relu_maps(baseline, b1, xs)[:, members]
            after = _bn_relu_maps(m_sum, b1, xs)[:, ci]

            # ---- downstream functional error of the next convolution ----
            y0 = _conv_out(baseline, c2, xb)
            errs = {}
            for tag, mm in (("sum_bnrecal", m_sum),
                            ("sum_eq20", single("sum", False)),
                            ("wavg_bnrecal", single("wavg", True))):
                y = _conv_out(mm, c2, xb)
                errs[tag] = ((y - y0).norm() / y0.norm()).item()
            cos = [F.cosine_similarity(after.flatten(1),
                                       before[:, j].flatten(1), dim=1)
                   .mean().item() for j in range(len(members))]
            _append(FEATMAP_CSV,
                    ["dataset", "arch", "seed", "unit", "C", "Cp",
                     "cluster_members", "weights", "cos_merged_vs_members",
                     "relerr_sum_bnrecal", "relerr_sum_eq20",
                     "relerr_wavg_bnrecal"],
                    [dict(dataset=ds, arch=arch, seed=seed, unit=pf,
                          C=G.shape[0], Cp=len(clusters),
                          cluster_members=" ".join(map(str, members)),
                          weights=" ".join(f"{v:.3f}" for v in w.tolist()),
                          cos_merged_vs_members=" ".join(
                              f"{v:.3f}" for v in cos),
                          relerr_sum_bnrecal=_r(errs["sum_bnrecal"]),
                          relerr_sum_eq20=_r(errs["sum_eq20"]),
                          relerr_wavg_bnrecal=_r(errs["wavg_bnrecal"]))])
            print(f"    {pf}: cluster {members}  rel.err sum="
                  f"{errs['sum_bnrecal']:.4f} wavg={errs['wavg_bnrecal']:.4f}")

            # ---- worked two-filter example (R2.3) -----------------------
            Mm, info = plan["M"], plan["info"]
            S = M.feat_similarity(G).cpu()
            i, j = members[0], members[1]
            tau = info["tau_final"]
            others = [k for k in range(G.shape[0])
                      if k not in members and Mm[i, k].item() < tau]
            rows = [("merged", i, j)]
            if others:
                k = max(others, key=lambda q: Mm[i, q].item())
                rows.append(("not_merged", i, k))
            _append(EXAMPLE_CSV,
                    ["dataset", "arch", "seed", "unit", "C", "pair", "seed_f",
                     "other_f", "S_hat", "I_seed", "I_other",
                     "one_minus_dI", "rho", "alpha", "beta", "M", "tau_init",
                     "tau_final", "decision"],
                    [dict(dataset=ds, arch=arch, seed=seed, unit=pf,
                          C=G.shape[0], pair=kind, seed_f=a, other_f=b,
                          S_hat=_r(S[a, b].item()),
                          I_seed=_r(impv[a].item()),
                          I_other=_r(impv[b].item()),
                          one_minus_dI=_r(1 - abs(impv[a].item()
                                                  - impv[b].item())),
                          rho=_r(info["rho"]), alpha=_r(info["alpha"]),
                          beta=_r(info["beta"]), M=_r(Mm[a, b].item()),
                          tau_init=_r(info["tau_init"]), tau_final=_r(tau),
                          decision="same cluster" if Mm[a, b].item() >= tau
                          else "different clusters")
                     for kind, a, b in rows])

            # ---- figure --------------------------------------------------
            show = list(range(min(len(members), 4)))
            ncol = 1 + len(show) + 1
            nrow = len(FEATMAP_IMAGES)
            fig, axes = plt.subplots(nrow, ncol,
                                     figsize=(1.9 * ncol, 1.9 * nrow),
                                     squeeze=False)
            mu = torch.tensor(mean).view(3, 1, 1)
            sd = torch.tensor(std).view(3, 1, 1)
            for r in range(nrow):
                img = (xs[r] * sd + mu).clamp(0, 1).permute(1, 2, 0).numpy()
                axes[r, 0].imshow(img)
                vmax = max(before[r, show].max().item(),
                           after[r].max().item(), 1e-6)
                for cidx, j in enumerate(show):
                    axes[r, 1 + cidx].imshow(before[r, j].numpy(),
                                             cmap="viridis", vmin=0,
                                             vmax=vmax)
                axes[r, -1].imshow(after[r].numpy(), cmap="viridis",
                                   vmin=0, vmax=vmax)
            axes[0, 0].set_title("Input", fontsize=9)
            for cidx, j in enumerate(show):
                axes[0, 1 + cidx].set_title(
                    f"Filter {members[j]}\n(w = {w[j].item():.2f})",
                    fontsize=9)
            axes[0, -1].set_title("Merged filter", fontsize=9)
            for ax in axes.ravel():
                ax.set_xticks([])
                ax.set_yticks([])
            fig.tight_layout()
            stem = f"rev_extra_featmap_{ds}_{arch}_{pf.replace('.', '_')}"
            fig.savefig(stem + ".png", dpi=300)
            fig.savefig(stem + ".pdf")
            plt.close(fig)
            print(f"    figure -> {stem}.png / .pdf")
            del m_sum


# ============================================================================
# STAGE: calib2 (R3.2) and tiny (R1.2, R3.5) — via rev_main_v2.run_one
# ============================================================================
# ----------------------------------------------------------------------------
# Resumable training for the long Tiny-ImageNet runs: the state is saved to
# ckpt_v2/_resume_*.pt every RESUME_EVERY_SEC seconds, and an interrupted
# baseline training or fine-tuning continues from the last saved epoch when
# the script is started again. (A resumed run is not bit-identical to an
# uninterrupted one, because the data order after the restart differs.)
# ----------------------------------------------------------------------------
RESUME_EVERY_SEC = 300
_RESUME_CTX = [""]


def resumable_train_model(model, train_ld, test_ld, epochs, lr, tag):
    """Drop-in replacement for M.train_model with periodic checkpoints."""
    model.to(DEVICE)
    opt = optim.SGD(model.parameters(), lr=lr, momentum=0.9,
                    weight_decay=M.WD)
    sched = CosineAnnealingLR(opt, T_max=epochs)
    key = re.sub(r"[^A-Za-z0-9_.-]+", "_",
                 f"{_RESUME_CTX[0]}__{tag}__{epochs}")
    path = os.path.join(M.CKPT_DIR, f"_resume_{key}.pt")
    start, best, acc = 0, 0.0, 0.0
    if os.path.exists(path):
        try:
            st = torch.load(path, map_location=DEVICE)
            model.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
            start, best, acc = st["epoch"], st["best"], st["acc"]
            print(f"      [{tag}] resumed after epoch {start}/{epochs}")
        except Exception as ex:
            print(f"      [{tag}] resume file unusable ({ex}), restarting")
            raise
    last = time.time()
    for ep in range(start + 1, epochs + 1):
        M.train_one_epoch(model, train_ld, opt)
        acc = M.evaluate(model, test_ld)
        best = max(best, acc)
        sched.step()
        if ep % max(1, epochs // 5) == 0 or ep == epochs:
            print(f"      [{tag}] ep {ep:3d}/{epochs}  test {acc:.4f}")
        if ep < epochs and time.time() - last >= RESUME_EVERY_SEC:
            tmp = path + ".tmp"
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(),
                            sched=sched.state_dict(), epoch=ep, best=best,
                            acc=acc), tmp)
            os.replace(tmp, path)
            last = time.time()
    if os.path.exists(path):
        os.remove(path)
    return acc, best


def _with_main_csv(res, units, fn):
    old = (M.RESULTS_CSV, M.UNITS_CSV)
    M.RESULTS_CSV, M.UNITS_CSV = res, units
    try:
        fn()
    finally:
        M.RESULTS_CSV, M.UNITS_CSV = old


def stage_calib2():
    def body():
        done = M.load_done()
        for e in CALIB2:
            if not os.path.exists(ckpt_path(e["ds"], e["arch"], e["seed"])):
                continue
            for nb in CALIB2_NB:
                for cs in CALIB2_SEEDS:
                    mname = M.method_name("fica", None, nb, cs)
                    key = M._key(e["ds"], e["arch"], e["seed"], mname)
                    if key in done:
                        continue
                    print(f"\n>> calib2 {e['ds']} / {e['arch']} / n_b={nb} "
                          f"/ calib_seed={cs}")
                    M.run_one(e["ds"], e["arch"], e["seed"], "fica",
                              n_calib=nb, calib_seed=cs, finetune=False)
                    done.add(key)
    _with_main_csv("rev_extra_calib_results.csv",
                   "rev_extra_calib_units.csv", body)


def stage_tiny():
    def body():
        done = M.load_done()
        for seed in TINY_SEEDS:
            for arch in TINY_ARCHS:
                for method, ret in TINY_METHODS:
                    mname = M.method_name(method, ret,
                                          CONST.n_calibration_batches, 0)
                    key = M._key("tinyimagenet", arch, seed, mname)
                    if key in done:
                        continue
                    print(f"\n>> tiny / {arch} / seed {seed} / {mname}")
                    _RESUME_CTX[0] = f"tinyimagenet_{arch}_s{seed}_{mname}"
                    M.run_one("tinyimagenet", arch, seed, method,
                              retention=ret)
                    done.add(key)
    orig_train = M.train_model
    M.train_model = resumable_train_model
    try:
        _with_main_csv("rev_extra_tiny_results.csv",
                       "rev_extra_tiny_units.csv", body)
    finally:
        M.train_model = orig_train
        _RESUME_CTX[0] = ""


# ============================================================================
# STAGE: calibvar (R1.3, R2.4)
# ============================================================================
def class_batches(dataset, batch, n_batches, rng_seed, classes=None,
                  balanced=False):
    """Calibration batches restricted to given classes and/or stratified."""
    y = labels_of(dataset)
    rs = np.random.RandomState(rng_seed)
    cls = sorted(set(y.tolist())) if classes is None else list(classes)
    lists = []
    for _ in range(n_batches):
        if balanced:
            per = batch // len(cls)
            idx = np.concatenate([rs.choice(np.where(y == c)[0], per,
                                            replace=False) for c in cls])
            rest = batch - len(idx)
            if rest > 0:
                pool = np.setdiff1d(np.where(np.isin(y, cls))[0], idx)
                idx = np.concatenate([idx, rs.choice(pool, rest,
                                                     replace=False)])
        else:
            pool = np.where(np.isin(y, cls))[0]
            idx = rs.choice(pool, batch, replace=False)
        lists.append(idx)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(rng_seed)
        for idx in lists:
            items = [dataset[int(i)] for i in idx]
            yield (torch.stack([it[0] for it in items]),
                   torch.tensor([int(it[1]) for it in items]))


def ood_dataset(ds):
    """Images of the OTHER CIFAR dataset, preprocessed like `ds`."""
    mean, std = M._STATS[ds]
    size = M.PROTO[ds]["input"]
    tf = transforms.Compose([
        transforms.RandomCrop(size, padding=size // 8),
        transforms.RandomHorizontalFlip(), transforms.ToTensor(),
        transforms.Normalize(mean, std)])
    cls = datasets.CIFAR100 if ds == "cifar10" else datasets.CIFAR10
    return cls("./data", True, download=True, transform=tf)


def ood_batches(baseline, ds, batch, n_batches, rng_seed):
    """Out-of-domain calibration images with the network's own predictions
    as pseudo-labels (no target-domain labels are used)."""
    dset = ood_dataset(ds)
    baseline.eval()
    for x, _ in M.fixed_batches(dset, batch, n_batches, rng_seed):
        with torch.no_grad():
            y = baseline(x.to(DEVICE)).argmax(1).cpu()
        yield x, y


def stage_calibvar():
    done = load_done()
    nb = CONST.n_calibration_batches
    for ds, arch in CALIBVAR_COMBOS:
        p = M.PROTO[ds]
        for seed in CALIBVAR_SEEDS:
            todo = [v for v in CALIBVAR_VARIANTS if _key(
                "calibvar", ds, arch, seed, "fica", v) not in done]
            if not todo or not os.path.exists(ckpt_path(ds, arch, seed)):
                continue
            print(f"\n>> calibvar {ds} / {arch} / seed {seed}")
            train_ld, test_ld = M._data(ds)
            baseline, base_acc = get_baseline(ds, ds, arch, seed, train_ld,
                                              test_ld)
            cseed = M.CALIB_SEED_BASE + 100 * seed
            for v in todo:
                tr = train_ld.dataset
                if v == "random":
                    b = None
                elif v == "balanced":
                    b = class_batches(tr, p["batch"], nb, cseed,
                                      balanced=True)
                elif v == "2class":
                    b = class_batches(tr, p["batch"], nb, cseed,
                                      classes=[0, 1])
                elif v == "5class":
                    b = class_batches(tr, p["batch"], nb, cseed,
                                      classes=[0, 1, 2, 3, 4])
                elif v == "ood":
                    b = ood_batches(baseline, ds, p["batch"], nb, cseed)
                else:
                    raise ValueError(v)
                grams, imps = calibrate(baseline, train_ld, ds, seed,
                                        batches=b)
                run_x("calibvar", ds, arch, seed, "fica", v, baseline,
                      base_acc, grams, imps, train_ld, test_ld,
                      do_ft=seed in CALIBVAR_FT_SEEDS)


# ============================================================================
# STAGE: const (R1.6)
# ============================================================================
def stage_const():
    seed = CONST_SEED
    defaults = {k: getattr(CONST, k) for k in vars(CONST)}
    for ds, arch in CONST_COMBOS:
        done = load_done()
        todo = [(n, o) for n, o in CONST_VARIANTS
                if _key("const", ds, arch, seed, "fica", n) not in done]
        if not todo or not os.path.exists(ckpt_path(ds, arch, seed)):
            continue
        print(f"\n>> const {ds} / {arch} / seed {seed}")
        train_ld, test_ld = M._data(ds)
        baseline, base_acc = get_baseline(ds, ds, arch, seed, train_ld, test_ld)
        grams, imps = calibrate(baseline, train_ld, ds, seed)
        seen = {}                           # widths signature -> finished row
        for k, r in done.items():
            if k[0] == "const" and k[1] == ds and k[2] == arch \
                    and not r["note"]:
                seen[r["widths"]] = r
        for name, over in todo:
            try:
                for k, v in over.items():
                    setattr(CONST, k, v)
                _, sig = fica_widths(baseline, arch, grams, imps)
                if sig in seen:
                    src = seen[sig]
                    row = dict(src, variant=name,
                               note=f"same architecture as {src['variant']}")
                    _append(RES_CSV, FIELDS, [row])
                    # unit log still written: binding constraints may differ
                    probe = copy.deepcopy(baseline).to(DEVICE)
                    _, logs, _, _ = compress_x(probe, arch, grams, imps,
                                               "fica")
                    del probe
                    _append(UNITS_CSV, UNIT_FIELDS,
                            [dict(stage="const", dataset=ds, arch=arch,
                                  seed=seed, method="fica", variant=name,
                                  **{k: _r(v) for k, v in l.items()})
                             for l in logs])
                    print(f"    [{name}] same architecture as "
                          f"{src['variant']}, not fine-tuned again")
                else:
                    row = run_x("const", ds, arch, seed, "fica", name,
                                baseline, base_acc, grams, imps, train_ld,
                                test_ld)
                    seen[sig] = {k: str(v) for k, v in row.items()}
            finally:
                for k, v in defaults.items():
                    setattr(CONST, k, v)


# ============================================================================
# STAGE: baselines (R2.8, R1.1)
# ============================================================================
def stage_baselines():
    done = load_done()
    for seed in BASE_SEEDS:
        for ds, arch in BASE_COMBOS:
            todo = [m for m in BASE_METHODS if _key(
                "baselines", ds, arch, seed, m, "matched") not in done]
            if not todo:
                continue
            print(f"\n>> baselines {ds} / {arch} / seed {seed}")
            train_ld, test_ld = M._data(ds)
            baseline, base_acc = get_baseline(ds, ds, arch, seed, train_ld,
                                              test_ld)
            grams, imps = calibrate(baseline, train_ld, ds, seed)
            widths, sig = fica_widths(baseline, arch, grams, imps)
            print(f"    FICA-DD widths: {sig}")
            prev = done.get(_key("baselines", ds, arch, seed, "fica",
                                 "matched"), {}).get("widths", "")
            if prev and prev != sig:
                print("    WARNING: these widths differ from the widths of the"
                      " stored FICA-DD row:", prev)
            for method in todo:
                run_x("baselines", ds, arch, seed, method, "matched",
                      baseline, base_acc, grams, imps, train_ld, test_ld,
                      widths=widths)
                done[_key("baselines", ds, arch, seed, method,
                          "matched")] = {}


# ============================================================================
# STAGE: uniform (R2.8, R1.1) — is FICA-DD's layer allocation worth anything?
# ============================================================================
def uniform_widths(baseline, arch, grams, imps, target_params):
    """Uniform retention ratio r (same for every unit) whose model has the
    parameter count closest to target_params. Returns (widths, r)."""
    units = [(pf, grams[c1].shape[0]) for pf, c1, _, _
             in units_of(baseline, arch) if c1 in grams and c1 in imps]

    def build(r):
        w = {pf: min(C, max(CONST.min_filters_abs, int(round(r * C))))
             for pf, C in units}
        probe = copy.deepcopy(baseline).to(DEVICE)
        compress_x(probe, arch, grams, imps, "l1_prune", widths=w)
        n = M.count_params(probe)
        del probe
        return w, n

    lo, hi = 0.05, 1.0
    best = None
    for _ in range(18):
        mid = (lo + hi) / 2
        w, n = build(mid)
        if best is None or abs(n - target_params) < abs(best[2] - target_params):
            best = (w, mid, n)
        if n > target_params:
            hi = mid
        else:
            lo = mid
    return best[0], best[1]


def stage_uniform():
    done = load_done()
    for seed in BASE_SEEDS:
        for ds, arch in BASE_COMBOS:
            todo = [(m, lab) for m, lab in UNIFORM_METHODS if _key(
                "uniform", ds, arch, seed, lab, "uniform") not in done]
            if not todo:
                continue
            print(f"\n>> uniform {ds} / {arch} / seed {seed}")
            train_ld, test_ld = M._data(ds)
            baseline, base_acc = get_baseline(ds, ds, arch, seed, train_ld,
                                              test_ld)
            grams, imps = calibrate(baseline, train_ld, ds, seed)
            probe = copy.deepcopy(baseline).to(DEVICE)
            compress_x(probe, arch, grams, imps, "fica")
            target = M.count_params(probe)
            del probe
            widths, r = uniform_widths(baseline, arch, grams, imps, target)
            print(f"    FICA-DD params: {target}  ->  uniform retention "
                  f"r = {r:.4f}")
            for method, lab in todo:
                run_x("uniform", ds, arch, seed, method, "uniform", baseline,
                      base_acc, grams, imps, train_ld, test_ld,
                      widths=widths, method_label=lab,
                      note=f"uniform retention r={r:.4f}")
                done[_key("uniform", ds, arch, seed, lab, "uniform")] = {}


# ============================================================================
# STAGE: lowdata (R1.7)
# ============================================================================
def lowdata_loaders(fraction):
    ds = "cifar10"
    p = M.PROTO[ds]
    tr, te = M.get_datasets(ds)
    y = labels_of(tr)
    rs = np.random.RandomState(LOW_SUBSET_SEED)
    idx = []
    for c in sorted(set(y.tolist())):
        pool = np.where(y == c)[0]
        idx.extend(rs.permutation(pool)[:int(round(len(pool) * fraction))]
                   .tolist())
    sub = torch.utils.data.Subset(tr, sorted(idx))
    train_ld = torch.utils.data.DataLoader(sub, p["batch"], shuffle=True,
                                           num_workers=2, pin_memory=True)
    test_ld = torch.utils.data.DataLoader(te, p["batch"], shuffle=False,
                                          num_workers=2, pin_memory=True)
    return train_ld, test_ld


def stage_lowdata():
    done = load_done()
    ds = "cifar10"
    for frac in LOW_FRACTIONS:
        label = f"cifar10_{int(round(frac * 100)):02d}pct"
        loaders = None
        for arch in LOW_ARCHS:
            for seed in LOW_SEEDS:
                names = [m if r is None else f"{m}{r}"
                         for m, r in LOW_METHODS]
                todo = [(m, r, n) for (m, r), n in zip(LOW_METHODS, names)
                        if _key("lowdata", label, arch, seed, n, "")
                        not in done]
                if not todo:
                    continue
                print(f"\n>> lowdata {label} / {arch} / seed {seed}")
                if loaders is None:
                    loaders = lowdata_loaders(frac)
                train_ld, test_ld = loaders
                print(f"    training images: {len(train_ld.dataset)}")
                baseline, base_acc = get_baseline(
                    label, ds, arch, seed, train_ld, test_ld,
                    epochs=LOW_BASE_EP)
                grams, imps = calibrate(baseline, train_ld, ds, seed)
                for method, ret, name in todo:
                    run_x("lowdata", ds, arch, seed, method, "", baseline,
                          base_acc, grams, imps, train_ld, test_ld,
                          ds_label=label, retention=ret, ft_ep=LOW_FT_EP,
                          method_label=name)
                    done[_key("lowdata", label, arch, seed, name, "")] = {}


# ============================================================================
# STAGE: tausweep (R1.6)
# ============================================================================
def _tau_label(v):
    return f"tau_lower={v:.3f}"


def stage_tausweep():
    default_tau = CONST.tau_lower
    for ds, arch in TAU_COMBOS:
        for seed in TAU_SEEDS:
            done = load_done()
            todo = [v for v in TAU_GRID if _key("tausweep", ds, arch, seed,
                                                "fica", _tau_label(v))
                    not in done]
            if not todo:
                continue
            if not os.path.exists(ckpt_path(ds, arch, seed)):
                print(f"\n>> tausweep {ds} / {arch} / seed {seed}: baseline "
                      f"checkpoint {ckpt_path(ds, arch, seed)} not found, "
                      f"skipped")
                continue
            print(f"\n>> tausweep {ds} / {arch} / seed {seed}")
            train_ld, test_ld = M._data(ds)
            baseline, base_acc = get_baseline(ds, ds, arch, seed, train_ld,
                                              test_ld, train_if_missing=False)
            grams, imps = calibrate(baseline, train_ld, ds, seed)
            # widths signature -> fine-tuned row (same architecture => the
            # fine-tuning would be identical, so it is not repeated)
            seen = {r["widths"]: r for k, r in done.items()
                    if k[0] == "tausweep" and k[1] == ds and k[2] == arch
                    and k[3] == str(seed) and r.get("ft_acc") not in ("", None)
                    and not r.get("note")}
            for v in todo:
                name = _tau_label(v)
                do_ft = any(abs(v - w) < 1e-9 for w in TAU_FT.get(seed, []))
                try:
                    CONST.tau_lower = v
                    if do_ft:
                        _, sig = fica_widths(baseline, arch, grams, imps)
                        if sig in seen:
                            src = seen[sig]
                            row = dict(src, variant=name, note=(
                                f"same architecture as {src['variant']}"))
                            _append(RES_CSV, FIELDS, [row])
                            print(f"    [{name}] same architecture as "
                                  f"{src['variant']}, not fine-tuned again")
                            continue
                    row = run_x("tausweep", ds, arch, seed, "fica", name,
                                baseline, base_acc, grams, imps, train_ld,
                                test_ld, do_ft=do_ft,
                                note="" if do_ft else "no fine-tuning")
                    if do_ft:
                        seen[row["widths"]] = {k: str(x) for k, x in
                                               row.items()}
                finally:
                    CONST.tau_lower = default_tau
    tausweep_summary()


def tausweep_summary():
    rows = [r for r in _rows(RES_CSV) if r["stage"] == "tausweep"]
    if not rows:
        return
    print("\n" + "=" * 70 + "\n  TAUSWEEP SUMMARY (copy this block)\n" +
          "=" * 70)
    print("dataset,arch,seed,tau_min,baseline,preFT_BN,ft,params,red%,"
          "n_units,note")
    for r in rows:
        print(",".join([r["dataset"], r["arch"], r["seed"],
                        r["variant"].split("=")[1], r["baseline_acc"],
                        r["pre_ft_acc_bnrecal"], r["ft_acc"], r["params"],
                        r["reduction"], r["n_units"], r["note"]]))
    print("\nmean over seeds: reduction % / pre-FT accuracy after BN "
          "re-estimation %")
    for ds, arch in TAU_COMBOS:
        line = []
        for v in TAU_GRID:
            sel = [r for r in rows if r["dataset"] == ds and
                   r["arch"] == arch and r["variant"] == _tau_label(v)]
            if sel:
                red = np.mean([float(r["reduction"]) for r in sel])
                pre = np.mean([100 * float(r["pre_ft_acc_bnrecal"])
                               for r in sel])
                line.append(f"{v:.3f}:{red:.1f}/{pre:.1f}(n={len(sel)})")
        if line:
            print(f"  {ds} {arch}: " + "  ".join(line))


# ============================================================================
# MAIN
# ============================================================================
STAGE_FN = dict(deploy=stage_deploy, featmap=stage_featmap,
                calib2=stage_calib2, calibvar=stage_calibvar,
                const=stage_const, baselines=stage_baselines,
                uniform=stage_uniform, lowdata=stage_lowdata,
                tiny=stage_tiny, tausweep=stage_tausweep)


def main():
    stages = [a for a in sys.argv[1:] if a in STAGE_FN] or ALL_STAGES
    use_local_tiny()
    print("=" * 70)
    print("  REVISION EXTRA EXPERIMENTS   device:", DEVICE)
    print("  stages:", ", ".join(stages))
    print("=" * 70)
    for s in stages:
        print("\n" + "#" * 70 + f"\n#  STAGE: {s}\n" + "#" * 70)
        try:
            STAGE_FN[s]()
        except Exception as ex:             # keep going with the next stage
            import traceback
            traceback.print_exc()
            print(f"  STAGE {s} FAILED: {ex}")
    print("\nALL STAGES COMPLETE (or failures printed above).")


if __name__ == "__main__":
    main()
