# Batch Normalisation, Effective Depth, and Architecture Design in Convolutional Neural Networks

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24790649.svg)](https://doi.org/10.5281/zenodo.24790649)

**Authors:** Manfred M. Fischer<sup>1,*</sup> and Joshua D. Pitts<sup>2</sup>  
<sup>1</sup>Department of Socioeconomics, Vienna University of Economics and Business (WU Wien), Vienna, Austria  
<sup>2</sup>Boston University, Boston, MA, USA  
<sup>*</sup>Correspondence: `manfred.fischer@wu.ac.at`

Official reproducibility repository for the *Scientific Reports* manuscript:

> **Batch normalisation explains the accuracy gap between plain and branched convolutional networks while architecture design determines efficiency**

---

## Overview

Convolutional neural networks (CNNs) are routinely compared by their number of layers ($D_{\mathrm{nom}}$), yet designs with shortcut connections (ResNet) or parallel branches (GoogLeNet) differ from plain designs (VGG) in two ways at once: they shorten the average signal-path length ($D_{\mathrm{eff}}$) and they usually include batch normalisation (BN). This repository provides:

1. **Closed-form effective-depth calculators** (`models/depth_info.py`, equations 1–4) placing plain stacks (VGG with or without BN), shortcut networks (ResNet), and parallel multi-branch networks (GoogLeNet / Inception-v1) onto one pre-training path-length scale.
2. **Unified 200-epoch PyTorch training harness** (`models/` and `scripts/train.py`) executing all 11 evaluated configurations on CIFAR-10 enlarged to $224 \times 224$ pixels under one shared stochastic gradient descent schedule.
3. **Complete empirical measurements & provenance manifests (`results/` and `environment_manifest.json`)** covering all **55 completed 200-epoch training runs** (**11,000 per-epoch records**):
   - **Normalised cohort (40 runs):** `VGG-11-BN`, `VGG-13-BN`, `VGG-16-BN`, `VGG-19-BN`, `ResNet-18`, `ResNet-34`, `ResNet-50`, and `GoogLeNet` across five identical random seeds (`42, 123, 456, 789, 1024`).
   - **Unnormalised VGG baseline cohort (15 runs):** `VGG-11`, `VGG-16`, and `VGG-19` without `BatchNorm2d` ($n = 5$ completed runs per depth; complete run/seed/failure provenance documented in `results/data/run_inventory.csv`).
4. **Deterministic statistical verification & figure generation** (`scripts/verify_paper_results.py` and `scripts/generate_figures.py`) reproducing all manuscript tables (Tables 1–3, Supplementary Tables S1–S6) and figures (Figs. 1–5, Supplementary Figs. S1–S4) directly from the archived CSV logs.

---

## Summary of Main Empirical Findings (Epoch 200)

| Cohort / Model | Conv + FC | $D_{\mathrm{nom}}$ | $D_{\mathrm{eff}}$ | BN Layers | Params (M) | G-MACs | Top-1 Accuracy (%, [range]) | Test Cross-Entropy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **With batch normalisation ($n = 5$ seeds)** | | | | | | | | |
| `VGG-11-BN` | 8 + 3 | 11 | 11.0 | 8 | 132.869 | 7.639 | 90.66 ± 0.06 [90.56, 90.72] | 0.416 ± 0.008 |
| `VGG-13-BN` | 10 + 3 | 13 | 13.0 | 10 | 133.054 | 11.357 | 90.66 ± 0.22 [90.47, 91.04] | 0.423 ± 0.021 |
| `VGG-16-BN` | 13 + 3 | 16 | 16.0 | 13 | 138.366 | 15.525 | 91.42 ± 0.20 [91.16, 91.62] | 0.421 ± 0.018 |
| `VGG-19-BN` | 16 + 3 | 19 | 19.0 | 16 | 143.678 | 19.692 | 91.61 ± 0.37 [91.18, 91.96] | 0.433 ± 0.012 |
| `ResNet-18` | 17 + 1 | 18 | 11.5 | 20 | 11.690 | 1.824 | 90.66 ± 0.23 [90.36, 90.97] | 0.323 ± 0.011 |
| `ResNet-34` | 33 + 1 | 34 | 19.5 | 36 | 21.798 | 3.679 | 91.18 ± 0.17 [90.98, 91.44] | 0.325 ± 0.005 |
| `ResNet-50` | 49 + 1 | 50 | 28.0 | 53 | 25.557 | 4.134 | 90.49 ± 0.15 [90.23, 90.59] | 0.362 ± 0.016 |
| `GoogLeNet` | 21 + 1 | 22 | 17.5 | 59 | 13.005 | 1.511 | 92.02 ± 0.16 [91.84, 92.20] | 0.294 ± 0.002 |
| **Without batch normalisation ($n = 5$ runs)** | | | | | | | | |
| `VGG-11` | 8 + 3 | 11 | 11.0 | 0 | 132.863 | 7.609 | 87.25 ± 0.32 [86.90, 87.70] | 0.706 ± 0.012 |
| `VGG-16` | 13 + 3 | 16 | 16.0 | 0 | 138.358 | 15.470 | 87.81 ± 0.11 [87.64, 87.93] | 0.773 ± 0.023 |
| `VGG-19` | 16 + 3 | 19 | 19.0 | 0 | 143.667 | 19.632 | 87.83 ± 0.46 [87.19, 88.32] | 0.835 ± 0.053 |

---

## Repository Structure

```text
.
├── models/
│   ├── __init__.py               # Unified registry of all evaluated configurations
│   ├── base.py                   # Recursive dropout configuration helper
│   ├── depth_info.py             # Equations (1)-(4): nominal & effective depth
│   ├── googlenet.py              # GoogLeNet (Inception-v1, 59 BN layers, 2 aux heads)
│   ├── resnet.py                 # ResNet-18, ResNet-34, ResNet-50 builders
│   └── vgg.py                    # VGG-11/13/16/19 with and without BatchNorm2d
├── results/
│   ├── data/
│   │   ├── all_run_epoch_measurements.csv       # All 11,000 run-epoch records (55 runs x 200 epochs)
│   │   ├── per_run_endpoints.csv                # Per-seed endpoints at epochs 100 and 200 (110 rows)
│   │   ├── curves_all_models.csv                # Per-epoch mean +/- s.d. trajectories
│   │   ├── matched_seed_differences.csv         # Paired BN minus non-BN seed differences
│   │   ├── checkpoint_metadata.json             # Verified parameter & BN module counts
│   │   ├── checkpoint_10logit_verification.csv  # 55-checkpoint 1000-way vs 10-way logit verification
│   │   ├── run_inventory.csv                    # Complete run, seed, failure, and code-hash manifest
│   │   └── statistics.json                      # Exact correlation & regression statistics
│   └── tables/
│       ├── all_cohort_summary.csv               # Table 1 & Supplementary Table S2 summary metrics
│       ├── bn_vs_nonbn_accuracy.csv             # Full-cohort BN gains & exact Mann-Whitney tests
│       ├── matched_seed_statistics.csv          # Table 2 Part A & Table S1 Part B paired t / Holm / sign-flip
│       ├── bn_vgg_adjacent_depth_comparisons.csv# Supplementary Table S1 Part A
│       ├── vgg11_seed_sensitivity.csv           # Supplementary Table S1 Part C
│       ├── paired_100_200.csv                   # Supplementary Table S3 (epoch 200 vs epoch 100)
│       ├── correlations.csv                     # Table 2 Part B & Supplementary Table S5
│       ├── route_probability_sensitivity_S6.csv # Supplementary Table S6 (p = 0.1 .. 1.0)
│       ├── table1_architectures.csv             # Architectural specifications
│       ├── table2_epoch100.csv                  # Primary BN cohort at epoch 100
│       └── table2_epoch200.csv                  # Primary BN cohort at epoch 200
├── scripts/
│   ├── verify_paper_results.py   # End-to-end deterministic numerical & statistical verifier
│   ├── generate_figures.py       # Regenerates Figs. 1-5 and Supplementary Figs. S1-S4
│   ├── bn_analysis_utils.py      # Statistical test & correlation utilities
│   ├── compute_mean.py           # Computes native CIFAR-10 training RGB channel means
│   ├── preprocess_cifar.py       # Offline uint8 224x224 CIFAR-10 tensor cache builder
│   ├── train.py                  # Unified 200-epoch SGD + StepLR + AMP training loop
│   ├── run_sweep.py              # Multi-seed campaign runner (seeds: 42, 123, 456, 789, 1024)
│   ├── run_logger.py             # CSV and TensorBoard epoch logger
│   └── metrics_sampler.py        # Hardware telemetry sampler
├── environment_manifest.json     # Exact container, CUDA/cuDNN, PyTorch, and profiler versions
├── CITATION.cff                  # Citation metadata
├── .zenodo.json                  # Zenodo archive metadata for DOI minting
├── Dockerfile                    # Reproducible CUDA / PyTorch container definition
├── requirements.txt              # Python package dependencies
└── LICENSE                       # MIT License
```

---

## Quickstart

```bash
# 1. Verify all 55 runs / 11,000 epoch records & statistical tests
python3 scripts/verify_paper_results.py

# 2. Regenerate Figs. 1-5 and Supplementary Figs. S1-S4
python3 scripts/generate_figures.py
```

---

## License

Released under the [MIT License](LICENSE).
