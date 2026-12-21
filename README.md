# FICA-DD

Code and result files for the paper

**Data-Driven Adaptive Filter Clustering and Merging for Convolutional Neural Network Compression**

F. Altınsoy and M. M. Öztürk

FICA-DD clusters the filters of a convolutional layer by the similarity of
their feature maps and merges each cluster into one filter. The weight of the
similarity term is derived from the spectral redundancy of each layer, so the
layer widths follow from one calibration pass without a retention ratio and
without a search. A layer is merged only when its redundancy is high enough;
otherwise it is left unchanged.

## Contents

| File | Purpose |
|---|---|
| `rev_main_v2.py` | Method, K-Means baseline, fine-tuned control and the main experiments (CIFAR-10, CIFAR-100, STL-10; ResNet-18, VGG-16, ResNet-56) |
| `rev_extra.py` | Additional experiments: matched layer widths, matched parameter count, calibration size and composition, structural constants, sweep of the lower threshold bound, limited training data, Tiny-ImageNet, feature maps, inference cost |
| `rev_transfer.py` | Transfer learning: ImageNet-pretrained ResNet-18 and VGG-16 fine-tuned on 10 % of CIFAR-10 |
| `rev_timing.py` | Cost of the method on the current device |
| `figures/` | Scripts that draw Figures 3, 4 and 6 of the paper from the result files |
| `results/` | Result files of all runs reported in the paper |

## Requirements

Python 3.10 or later and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

All experiments in the paper were run on a single NVIDIA T4 GPU.

## Running

Main experiments (three seeds, all methods):

```
python rev_main_v2.py
```

Additional experiments. Without arguments all default stages run in order.
A stage can be selected by name:

```
python rev_extra.py baselines     # comparison at matched layer widths
python rev_extra.py uniform       # comparison at an equal number of parameters
python rev_extra.py calib2        # calibration size
python rev_extra.py calibvar      # calibration composition
python rev_extra.py const         # structural constants
python rev_extra.py tausweep      # sweep of the lower threshold bound tau_min
python rev_extra.py lowdata       # reduced CIFAR-10 training sets
python rev_extra.py tiny          # Tiny-ImageNet
python rev_extra.py featmap       # feature maps before and after merging (Figure 5)
python rev_extra.py deploy        # FLOPs, latency and memory
```

Transfer learning and cost measurement:

```
python rev_transfer.py cifar10
python rev_timing.py
```

`rev_extra.py`, `rev_timing.py` and the stage `tausweep` expect the baseline
checkpoints written by `rev_main_v2.py` in `ckpt_v2/`. All scripts resume
from their result files, so an interrupted run continues where it stopped.
Datasets and the ImageNet weights are downloaded automatically on first use.

Figures:

```
cd figures
python alpharho.py    # Figure 3
python rho.py         # Figure 4
python tausweep.py    # Figure 6
```

## Protocol

- Every configuration is run with seeds 0, 1 and 2.
- Calibration uses `n_b = 8` mini-batches of 128 training images, drawn with a
  fixed seed. Test images are never used for calibration.
- Reported accuracies are those of the last fine-tuning epoch.
- Every setting includes a control, which is the uncompressed network after
  the identical fine-tuning schedule.
- Training on a GPU is not bitwise deterministic. A repeated run with the
  same seed gives slightly different numbers.

## Result files

| File | Content | Paper |
|---|---|---|
| `rev_main_v2_results.csv` | One row per run of the main experiments | Tables 4, 11 (ResNet-56) |
| `rev_main_v2_units.csv` | Per-layer record: redundancy, derived parameters, retained width | Tables 7, 16, Figure 3 |
| `rev_extra_results.csv` | Matched widths, matched parameters, calibration composition, constants, limited data | Tables 5, 6, 8, 9, 14, 15 |
| `rev_extra_units.csv` | Per-layer records of the additional experiments | Figure 4 |
| `rev_extra_calib_size_summary.csv` | Calibration size, mean over five draws | Table 13 |
| `rev_extra_tausweep_summary.csv` | Sweep of `tau_min` | Figure 6 |
| `rev_extra_tiny_results_from_logs.csv` | Tiny-ImageNet | Table 11 |
| `rev_transfer_results.csv`, `rev_transfer_units.csv` | Transfer learning | Table 10 |
| `rev_extra_deploy_v2.csv` | Inference cost | Table 17 |
| `rev_timing.csv` | Cost of the method | Section 4.12 |
| `rev_extra_featmap.csv`, `rev_extra_example.csv` | Feature-map errors and the worked example | Tables 12, 2 |

The calibration-size and Tiny-ImageNet values were transcribed from the run
logs, because the result files of these runs were lost when the cloud sessions
ended. The files say so in their last column.

## Citation

```
@article{altinsoy_ficadd,
  title   = {Data-Driven Adaptive Filter Clustering and Merging for Convolutional Neural Network Compression},
  author  = {Alt{\i}nsoy, Fatma and {\"O}zt{\"u}rk, Muhammed Maruf},
  note    = {manuscript under review}
}
```

## License

MIT, see `LICENSE`.
