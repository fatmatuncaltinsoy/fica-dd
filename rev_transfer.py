"""
rev_transfer.py — ASOC-D-26-12202 Major Revision: transfer learning (R1.7)
============================================================================

Question (R1.7): does the behaviour of FICA-DD in low-data settings carry
over to transfer learning?

Setting: ImageNet-pretrained ResNet-18 and VGG-16-BN (torchvision weights)
are fine-tuned on a 10 % class-stratified subset of CIFAR-10 (5,000 images,
the SAME subset as in the low-data stage of rev_extra.py, subset seed 777)
and, as a second target, on a 10 % subset of CIFAR-100. Images are resized
to 96 x 96 and normalised with the ImageNet statistics.

The fine-tuned network is the "baseline". Compression then follows the v2
protocol exactly (rev_extra.run_x): 8 calibration batches of 128 images,
sum rule, BN re-estimation on 32 batches, fine-tuning for half the baseline
epochs at 1/10 of the learning rate, last-epoch accuracy, three seeds, and
the uncompressed control "ft_only" with the same fine-tuning.

Methods: ft_only, fica, kmeans0.75, kmeans0.5 (as in the low-data stage).

Model details
  ResNet-18: the CIFAR ResNet of rev_main_v2 with the ImageNet stem
             (7x7 conv, stride 2, max pooling); all weights except the
             classifier are copied from torchvision.
  VGG-16:    the VGG-16 of rev_main_v2 (convolutions without bias). The
             torchvision VGG-16-BN convolution weights are copied and each
             convolution bias b is folded into the following BN layer
             (running_mean -= b), which leaves the function unchanged. The
             classifier is new (512*3*3 -> 512 -> classes).

Usage (Colab, files rev_main_v2.py, rev_extra.py, rev_transfer.py in the
same folder):
    python -u rev_transfer.py            # CIFAR-10 target, then CIFAR-100
    python -u rev_transfer.py cifar10    # one target only
Resumable: finished runs are skipped, baselines are cached in ckpt_v2/.
At the end a summary table is printed (copy it from the log if the CSV
is lost).

Outputs: rev_transfer_results.csv, rev_transfer_units.csv
"""

import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms, models

import rev_main_v2 as M
import rev_extra as X

DEVICE = M.DEVICE
SMOKE = os.environ.get("TL_SMOKE") == "1"     # local test: fake data, no download

X.RES_CSV = "rev_transfer_results.csv"
X.UNITS_CSV = "rev_transfer_units.csv"

TL_FRACTION = 0.10
TL_SUBSET_SEED = X.LOW_SUBSET_SEED            # 777, same subset as low-data
TL_SEEDS = [0, 1, 2]
TL_ARCHS = ["resnet18", "vgg16"]
TL_METHODS = [("ft_only", None), ("fica", None),
              ("kmeans", 0.75), ("kmeans", 0.50)]
TL_TARGETS = ["cifar10", "cifar100"]

IMAGENET_STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
SIZE = 96

for _t, _c in (("cifar10", 10), ("cifar100", 100)):
    M.PROTO[f"{_t}_tl"] = dict(input=SIZE, batch=128, base_ep=30, ft_ep=15,
                              lr=0.01, ft_lr=0.001, classes=_c)
if SMOKE:
    for _t in TL_TARGETS:
        M.PROTO[f"{_t}_tl"].update(base_ep=1, ft_ep=1, batch=16)


# ============================================================================
# MODELS
# ============================================================================
class ResNet18IN(M.ResNetCIFAR):
    """rev_main_v2 ResNet-18 with the ImageNet stem."""

    def __init__(self, num_classes):
        super().__init__("resnet18", num_classes)
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.maxpool = nn.MaxPool2d(3, 2, 1)

    def forward(self, x):
        x = self.maxpool(F.relu(self.bn1(self.conv1(x)), inplace=True))
        for s in self.stage_names:
            x = getattr(self, s)(x)
        return self.fc(torch.flatten(self.avgpool(x), 1))


def _tv(builder, weights):
    if SMOKE:
        return builder(weights=None)
    return builder(weights=weights)


def pretrained_resnet18(num_classes):
    m = ResNet18IN(num_classes)
    src = _tv(models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1)
    sd = {k: v for k, v in src.state_dict().items() if not k.startswith("fc.")}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected, unexpected
    assert all(k.startswith("fc.") for k in missing), missing
    return m


@torch.no_grad()
def pretrained_vgg16(num_classes):
    m = M.VGG16(num_classes, SIZE)
    src = _tv(models.vgg16_bn, models.VGG16_BN_Weights.IMAGENET1K_V1)
    dst_layers, src_layers = list(m.features), list(src.features)
    assert len(dst_layers) == len(src_layers)
    pending_bias = None
    for d, s in zip(dst_layers, src_layers):
        assert type(d) is type(s), (type(d), type(s))
        if isinstance(d, nn.Conv2d):
            assert d.weight.shape == s.weight.shape
            d.weight.copy_(s.weight)
            pending_bias = s.bias.detach().clone()
        elif isinstance(d, nn.BatchNorm2d):
            d.weight.copy_(s.weight)
            d.bias.copy_(s.bias)
            d.running_var.copy_(s.running_var)
            # BN(conv(x) + b) == BN'(conv(x)) with running_mean' = mean - b
            d.running_mean.copy_(s.running_mean - pending_bias)
            d.num_batches_tracked.copy_(s.num_batches_tracked)
            pending_bias = None
    return m


_orig_build = M.build_model


def build_model(arch, ds):
    if not ds.endswith("_tl"):
        return _orig_build(arch, ds)
    c = M.PROTO[ds]["classes"]
    if arch == "resnet18":
        return pretrained_resnet18(c)
    if arch == "vgg16":
        return pretrained_vgg16(c)
    raise ValueError(arch)


M.build_model = build_model


# ============================================================================
# DATA (10 % stratified subset, resized to 96 x 96, ImageNet statistics)
# ============================================================================
def tl_loaders(target):
    p = M.PROTO[f"{target}_tl"]
    mean, std = IMAGENET_STATS
    tr_tf = transforms.Compose([
        transforms.Resize(SIZE),
        transforms.RandomCrop(SIZE, padding=SIZE // 8),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), transforms.Normalize(mean, std)])
    te_tf = transforms.Compose([
        transforms.Resize(SIZE),
        transforms.ToTensor(), transforms.Normalize(mean, std)])
    if SMOKE:
        n_cls = p["classes"]
        tr = datasets.FakeData(400, (3, 32, 32), n_cls, tr_tf, random_offset=0)
        te = datasets.FakeData(64, (3, 32, 32), n_cls, te_tf, random_offset=1)
        tr.targets = [int(tr[i][1]) for i in range(len(tr))]
    else:
        cls = datasets.CIFAR10 if target == "cifar10" else datasets.CIFAR100
        tr = cls("./data", True, download=True, transform=tr_tf)
        te = cls("./data", False, download=True, transform=te_tf)
    y = X.labels_of(tr)
    rs = np.random.RandomState(TL_SUBSET_SEED)
    idx = []
    for c in sorted(set(y.tolist())):
        pool = np.where(y == c)[0]
        idx.extend(rs.permutation(pool)[:max(1, int(round(len(pool) *
                                                          TL_FRACTION)))]
                   .tolist())
    sub = torch.utils.data.Subset(tr, sorted(idx))
    nw = 0 if SMOKE else 2
    train_ld = torch.utils.data.DataLoader(sub, p["batch"], shuffle=True,
                                           num_workers=nw, pin_memory=True)
    test_ld = torch.utils.data.DataLoader(te, p["batch"], shuffle=False,
                                          num_workers=nw, pin_memory=True)
    return train_ld, test_ld


# ============================================================================
# STAGE
# ============================================================================
def label_of(target):
    return f"{target}_{int(round(TL_FRACTION * 100)):02d}pct_tl"


def stage_transfer(targets):
    done = X.load_done()
    for target in targets:
        ds, label = f"{target}_tl", label_of(target)
        loaders = None
        for arch in TL_ARCHS:
            for seed in TL_SEEDS:
                names = [m if r is None else f"{m}{r}" for m, r in TL_METHODS]
                todo = [(m, r, n) for (m, r), n in zip(TL_METHODS, names)
                        if X._key("transfer", label, arch, seed, n, "")
                        not in done]
                if not todo:
                    continue
                print(f"\n>> transfer {label} / {arch} / seed {seed}")
                if loaders is None:
                    loaders = tl_loaders(target)
                train_ld, test_ld = loaders
                print(f"    training images: {len(train_ld.dataset)}")
                baseline, base_acc = X.get_baseline(
                    label, ds, arch, seed, train_ld, test_ld)
                grams, imps = X.calibrate(baseline, train_ld, ds, seed)
                for method, ret, name in todo:
                    X.run_x("transfer", ds, arch, seed, method, "", baseline,
                            base_acc, grams, imps, train_ld, test_ld,
                            ds_label=label, retention=ret, method_label=name)
                    done[X._key("transfer", label, arch, seed, name, "")] = {}


def summary():
    rows = [r for r in X._rows(X.RES_CSV) if r["stage"] == "transfer"]
    units = [u for u in X._rows(X.UNITS_CSV) if u["stage"] == "transfer"]
    if not rows:
        return
    print("\n" + "=" * 70 + "\n  SUMMARY (copy this block)\n" + "=" * 70)
    print("dataset,arch,seed,method,baseline,preFT_BN,ft_ep1,ft,params,red%")
    for r in rows:
        print(",".join(r[k] for k in ("dataset", "arch", "seed", "method",
                                      "baseline_acc", "pre_ft_acc_bnrecal",
                                      "ft_ep1_acc", "ft_acc", "params",
                                      "reduction")))
    print("\nmean over seeds (ft acc %, delta vs ft_only in pp, reduction %)")
    keys = sorted({(r["dataset"], r["arch"]) for r in rows})
    for ds, arch in keys:
        ctrl = {r["seed"]: float(r["ft_acc"]) for r in rows
                if (r["dataset"], r["arch"], r["method"]) ==
                (ds, arch, "ft_only") and r["ft_acc"]}
        for meth in [n if r is None else f"{n}{r}" for n, r in TL_METHODS]:
            sel = [r for r in rows if (r["dataset"], r["arch"],
                                       r["method"]) == (ds, arch, meth)
                   and r["ft_acc"] not in ("", "-1")]
            if not sel:
                continue
            acc = [100 * float(r["ft_acc"]) for r in sel]
            red = [float(r["reduction"]) for r in sel]
            dl = [100 * (float(r["ft_acc"]) - ctrl[r["seed"]])
                  for r in sel if r["seed"] in ctrl]
            print(f"  {ds:22s} {arch:9s} {meth:11s} n={len(sel)} "
                  f"acc={np.mean(acc):6.2f}+-{np.std(acc, ddof=1) if len(acc) > 1 else 0:4.2f} "
                  f"delta={np.mean(dl) if dl else float('nan'):+6.2f} "
                  f"red={np.mean(red):5.1f}")
    print("\nrho per unit (FICA-DD, mean over seeds), merged units / all")
    for ds, arch in keys:
        fu = [u for u in units if (u["dataset"], u["arch"], u["method"]) ==
              (ds, arch, "fica")]
        if not fu:
            continue
        by = {}
        for u in fu:
            by.setdefault(u["unit"], []).append(float(u["rho"]))
        merged = sum(1 for u in fu if int(u["Cp"]) < int(u["C"]))
        print(f"  {ds} {arch}: merged {merged}/{len(fu)}  " +
              " ".join(f"{k}:{np.mean(v):.3f}" for k, v in by.items()))


def main():
    targets = [a for a in sys.argv[1:] if a in TL_TARGETS] or TL_TARGETS
    print("=" * 70)
    print("  REVISION TRANSFER-LEARNING STAGE   device:", DEVICE,
          "  smoke" if SMOKE else "")
    print("  targets:", ", ".join(targets))
    print("=" * 70)
    stage_transfer(targets)
    summary()
    print("\nTRANSFER STAGE COMPLETE. Results -> "
          f"{X.RES_CSV}, per-unit log -> {X.UNITS_CSV}")


if __name__ == "__main__":
    main()
