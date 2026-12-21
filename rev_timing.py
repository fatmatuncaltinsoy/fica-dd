"""
rev_timing.py — ASOC-D-26-12202 Major Revision: cost of the FICA-DD derivation
============================================================================

Updates the numbers of Section 5.4, Implication 2 (the submitted paper gave
12.4 s on a CPU and 3.2 h of baseline training, measured with the old code).

For CIFAR-10 / ResNet-18 and CIFAR-10 / VGG-16 (seed-0 baselines from
ckpt_v2/) it measures, on the current device:
  calib    8 calibration batches of 128 images (forward + backward, Gram
           matrices and Taylor importance)
  derive   derivation of alpha, beta, tau, clustering and merging of all
           units (rev_main_v2.compress)
  bnrecal  BN re-estimation on 32 batches
  total    calib + derive + bnrecal  (= cost of selecting the widths)
  base_ep  one epoch of training from scratch  -> x base epochs
  ft_ep    one fine-tuning epoch of the compressed model -> x FT epochs
Each compression step is repeated REPEATS times; the median is reported.

Run it ALONE on the GPU (not while another script is training), e.g.
    !python -u rev_timing.py
Takes about 5-10 minutes on a T4. Prints a summary block at the end and
writes rev_timing.csv.
"""

import copy
import csv
import os
import statistics
import time

import torch
import torch.optim as optim

import rev_main_v2 as M

SMOKE = os.environ.get("TL_SMOKE") == "1"
COMBOS = [("cifar10", "resnet18"), ("cifar10", "vgg16")]
SEED = 0
REPEATS = 3
OUT_CSV = "rev_timing.csv"
DEVICE = M.DEVICE


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def tic():
    sync()
    return time.perf_counter()


def toc(t0):
    sync()
    return time.perf_counter() - t0


def loaders(ds):
    if not SMOKE:
        return M.get_dataloaders(ds)
    from torchvision import datasets, transforms
    tf = transforms.ToTensor()
    tr = datasets.FakeData(512, (3, 32, 32), 10, tf)
    te = datasets.FakeData(64, (3, 32, 32), 10, tf, random_offset=1)
    mk = lambda d, s: torch.utils.data.DataLoader(d, 128, shuffle=s)
    return mk(tr, True), mk(te, False)


def baseline(ds, arch):
    m = M.build_model(arch, ds)
    path = os.path.join(M.CKPT_DIR, f"{ds}_{arch}_s{SEED}.pth")
    if os.path.exists(path):
        m.load_state_dict(torch.load(path, map_location=DEVICE))
        note = "trained baseline"
    else:
        note = "NO CHECKPOINT FOUND: random weights; calib and bnrecal and epoch " \
               "times are valid; derive may differ"
        print("   WARNING:", note)
    return m.to(DEVICE), note


def one_compression(base, arch, train_ds, bs):
    cseed = M.CALIB_SEED_BASE + 100 * SEED
    t0 = tic()
    ext = copy.deepcopy(base)
    grams, imps = M.FeatureExtractor(ext).extract(
        M.fixed_batches(train_ds, bs, M.CONST.n_calibration_batches, cseed))
    t_cal = toc(t0)
    del ext
    m = copy.deepcopy(base)
    t0 = tic()
    m, logs, new_bns = M.compress(m, arch, grams, imps, "fica")
    t_der = toc(t0)
    t0 = tic()
    M.recalibrate_bn(m, new_bns, M.fixed_batches(
        train_ds, bs, M.BN_RECAL_BATCHES, M.BNRECAL_SEED_BASE + 100 * SEED))
    t_bn = toc(t0)
    red = 100 * (1 - M.count_params(m) / M.count_params(base))
    return t_cal, t_der, t_bn, red, m


def epoch_time(model, train_ld, lr):
    opt = optim.SGD(model.parameters(), lr=lr, momentum=0.9,
                    weight_decay=M.WD)
    t0 = tic()
    M.train_one_epoch(model, train_ld, opt)
    return toc(t0)


def main():
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    print("=" * 70)
    print("  FICA-DD COST MEASUREMENT   device:", gpu)
    print("=" * 70)
    rows = []
    for ds, arch in COMBOS:
        p = M.PROTO[ds]
        print(f"\n>> {ds} / {arch}")
        train_ld, test_ld = loaders(ds)
        base, note = baseline(ds, arch)
        # warm-up (CUDA context, cuDNN autotuning, data workers)
        one_compression(base, arch, train_ld.dataset, p["batch"])
        res = [one_compression(base, arch, train_ld.dataset, p["batch"])
               for _ in range(REPEATS)]
        t_cal = statistics.median(r[0] for r in res)
        t_der = statistics.median(r[1] for r in res)
        t_bn = statistics.median(r[2] for r in res)
        red, comp = res[-1][3], res[-1][4]
        print(f"   calib {t_cal:.2f} s  derive {t_der:.2f} s  "
              f"bnrecal {t_bn:.2f} s  (reduction {red:.1f} %)")
        fresh = M.build_model(arch, ds).to(DEVICE)
        epoch_time(fresh, train_ld, p["lr"])            # warm-up epoch
        t_base = epoch_time(fresh, train_ld, p["lr"])
        t_ft = epoch_time(comp, train_ld, p["ft_lr"])
        print(f"   one training epoch {t_base:.1f} s  "
              f"one FT epoch {t_ft:.1f} s")
        total = t_cal + t_der + t_bn
        base_total = t_base * p["base_ep"]
        ft_total = t_ft * p["ft_ep"]
        rows.append(dict(
            dataset=ds, arch=arch, device=gpu, note=note,
            calib_s=round(t_cal, 2), derive_s=round(t_der, 2),
            bnrecal_s=round(t_bn, 2), total_s=round(total, 2),
            reduction=round(red, 2),
            base_epoch_s=round(t_base, 1), base_epochs=p["base_ep"],
            base_total_min=round(base_total / 60, 1),
            ft_epoch_s=round(t_ft, 1), ft_epochs=p["ft_ep"],
            ft_total_min=round(ft_total / 60, 1),
            total_pct_of_base=round(100 * total / base_total, 3),
            total_pct_of_ft=round(100 * total / ft_total, 3)))
        del base, comp, fresh
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\n" + "=" * 70 + "\n  SUMMARY (copy this block)\n" + "=" * 70)
    print(",".join(rows[0].keys()))
    for r in rows:
        print(",".join(str(v) for v in r.values()))
    print(f"\nwritten to {OUT_CSV}")


if __name__ == "__main__":
    main()
