# SEM Defect Segmentation, Classification and Measurement (Carinthia-S)

One network looks at a 480×480 SEM image of a wafer defect and returns **a defect mask, a defect class, and size measurements** (area, equivalent diameter, bounding box). Images the network judges to show no defect are flagged as possible SEM misalignment instead of being measured.

Built on the public [Carinthia-S](https://zenodo.org/records/16895427) dataset (Infineon / KAI). Everything is plain Python scripts under `src/`.

**Headline result, on a locked test fold of 1,148 images never used for development:**

| | |
|---|---|
| Mask quality, macro Dice over defect classes 1–5 | **0.914** (class 3, 87% of the data: 0.956) |
| Classification, balanced accuracy / plain accuracy | **0.976 / 0.995** (6 errors in 1,148 images) |
| "No defect, possible misalignment" gate (class 6) | **57 of 57 correct, 0 mask false positives** |
| Measurements vs ground truth masks, median absolute area error | **2.5%** (95.9% of images within ±20%) |

The weak spot is class 1 (55 images in the whole dataset): Dice 0.80, with measurement errors inflated by fragmented masks. See [Findings and limitations](#findings-and-limitations).

## Why this problem

In a fab, an inspection tool flags suspect spots on a wafer, and a scanning electron microscope (SEM) then images each one at high magnification (review). Sorting those images into defect types, called Automatic Defect Classification (ADC), tells engineers which process step caused the defect. The size of a defect also matters, because larger defects are more likely to kill a die. This project does the classification, the outlining and the sizing in one pass. A defect-free image usually means the SEM went to the wrong place, so those get a re-image recommendation.

## Data

Carinthia-S: 4,591 grayscale SEM images, 480×480, each with a binary defect mask. Six numbered classes (the data does not name them):

| Class | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Images | 55 | 8 | 4,008 | 289 | 4 | 227 |
| Notes | scratch-like / elongated in the examples I looked at, scattered masks | very few | 87% of the data, mostly small particles | larger defects | very few | no visible defect (SEM misaligned), empty mask |

Licence CC BY 4.0. The data is not committed; see [data/README.md](data/README.md) for the download and layout. The exploratory analysis (`src/eda.py`, outputs in `reports/`) found no exact duplicates, 395 masks with soft edge values (binarised at >127), and a thin dark strip on the right edge of the images (see the findings).

## Approach

```
image ─► ResNet-18 encoder (ImageNet weights) ─┬─► U-Net decoder ─► defect mask ─► components ─► area, diameter, box
                                               └─► pooled linear head ─► class (1-6)
                                                      class 6 ─► "No defect visible in image. Possible SEM misalignment. Re-image recommended."
```

- **Model:** `segmentation_models_pytorch` U-Net, ResNet-18 encoder, 14.3M parameters. The grayscale image is repeated to 3 channels. A pooled linear head on the deepest encoder features gives the class, so mask and class come from one shared network.
- **Loss:** BCE + Dice for the mask (Dice computed over the batch, because class 6 masks are empty), plus 0.5 × cross-entropy for the class.
- **Imbalance:** a class-balanced sampler with weights 1/√(class count), and the same augmentation for every class (flips, 90° rotations, mild brightness and contrast). I avoided class-dependent augmentation so the network cannot learn the class from the augmentation itself.
- **Splits:** stratified 4-fold (K=4 because class 5 has only 4 images). Fold 0 is the locked test set. Folds 1–3 rotate as train and validation. The final model trains on all of folds 1–3 for a fixed 30 epochs and is scored once on fold 0.
- **Metrics:** per-image Dice and IoU averaged per class (so class 3 cannot hide the small classes), balanced accuracy and per-class recall (plain accuracy is 87% for always predicting class 3), and the false-positive rate on class 6.
- **Measurements:** the mask is thresholded at 0.5, split into 8-connected components, components under 25 px are dropped, and the largest component is measured. All sizes are in **pixels**, because the dataset has no scale metadata. The same code measures the ground truth masks, so errors come from the prediction only.
- **Training:** AdamW (lr 3e-4), cosine schedule, batch size 8, mixed precision, 30 epochs, one seed. About 52 s per epoch on an RTX 3060 Laptop GPU (6 GB), so a run takes about 27 minutes.

## Results

### Locked test fold (fold 0, 1,148 images, final model trained on folds 1–3)

| Class | Images | Dice | Classification recall | Median abs. area error | Median abs. diameter error | Box IoU |
|---|---|---|---|---|---|---|
| 1 | 14 | 0.803 | 0.857 | 12.9% | 10.0 px | 0.848 |
| 2 | 2 | 0.875 | 1.000 | 9.4% | 3.6 px | 0.906 |
| 3 | 1,002 | 0.956 | 0.996 | 2.6% | 0.9 px | 0.953 |
| 4 | 72 | 0.986 | 1.000 | 0.7% | 0.5 px | 0.984 |
| 5 | 1 | 0.950 | 1.000 | 10.5% | 7.2 px | 0.930 |
| 6 | 57 | – | 1.000 | – | – | – |

Small class 3 defects (mask under 0.5% of the image, 90 images): Dice 0.87, median area error 10.3%, box IoU 0.80. Classes 2 and 5 have 2 and 1 test images, so treat them as anecdotes. Full tables and the confusion matrix are in [reports/test_results.txt](reports/test_results.txt), with per-image measurements in `reports/measurements_test.csv`.

### Cross-validation spread (multi-task model, validation folds 1–3, mean of the last 5 epochs)

| Metric | Fold 1 | Fold 2 | Fold 3 | Mean ± SD |
|---|---|---|---|---|
| Macro Dice (classes 1–5) | 0.913 | 0.914 | 0.910 | 0.912 ± 0.002 |
| Class 1 Dice | 0.874 | 0.813 | 0.863 | 0.850 ± 0.033 |
| Class 2 Dice | 0.788 | 0.852 | 0.807 | 0.816 ± 0.033 |
| Class 3 Dice | 0.950 | 0.951 | 0.953 | 0.951 ± 0.001 |
| Class 4 Dice | 0.982 | 0.976 | 0.975 | 0.977 ± 0.004 |
| Class 5 Dice | 0.971 | 0.981 | 0.951 | 0.968 ± 0.015 |
| Plain accuracy | 0.996 | 0.994 | 0.995 | 0.995 ± 0.001 |
| Balanced accuracy | 0.985 | 0.957 | 0.817 | 0.920 ± 0.090 |
| Class 1 recall | 0.929 | 0.769 | 0.929 | 0.876 ± 0.092 |
| Class 6 mask false positives | 0 | 0 | 0 | 0 |

Segmentation is stable across folds. The large balanced-accuracy spread comes from a single image: fold 3 has one class 5 image, and the model called it class 3 (its mask was still good, Dice 0.95). Without it, fold 3 balanced accuracy is about 0.98. Per-run numbers are in `reports/experiments_summary.csv` (regenerate with `src/summarize_runs.py`).

### Ablations (validation fold 1, mean of the last 5 epochs, one seed)

**Loss.** I expected Focal-Tversky to help the small scattered class 1 defects. It did not.

| Mask loss | Macro Dice | Class 1 | Class 2 | Class 3 | Class 4 | Class 5 |
|---|---|---|---|---|---|---|
| BCE + Dice | 0.916 | 0.874 | 0.804 | 0.949 | 0.983 | 0.971 |
| BCE + Focal-Tversky | 0.919 | 0.870 | 0.835 | 0.947 | 0.982 | 0.962 |

The +0.003 comes entirely from class 2, which has 2 validation images. I treat it as a tie and kept BCE + Dice, which has fewer hyperparameters.

**One shared network or separate models.**

| Model | Macro Dice | Balanced accuracy | Plain accuracy | Class 1 recall |
|---|---|---|---|---|
| Segmentation only | 0.916 | – | – | – |
| Classifier only | – | 0.990 | 0.995 | 0.957 |
| Multi-task (shared encoder) | 0.913 | 0.985 | 0.996 | 0.929 |

The shared network matches both single-task models within noise, so one 14M-parameter model can do both jobs.

### Examples (test fold)

Columns are image, ground truth, prediction with predicted class and measurements. More galleries are in [results/test_fold0/](results/test_fold0/).

<img src="results/test_fold0/class_3_examples.png" width="560">

Class 1 (the hardest class) and class 6 (the "no defect" gate):

<img src="results/test_fold0/class_1_examples.png" width="560"> <img src="results/test_fold0/class_6_examples.png" width="560">

The misclassified images are in [misclassified_1.png](results/test_fold0/misclassified_1.png) and [misclassified_2.png](results/test_fold0/misclassified_2.png). The two class 3 images called class 4 that I looked at are large defects with good masks (Dice 0.94 and 0.98), so those errors look like size and shape confusions, not segmentation failures.

## Findings and limitations

- **Some labels follow a different convention.** In validation fold 1, four of the five worst class 3 images have ground truth masks that outline a faint square halo around a small particle (about 10× the particle's area). The model segments the particle only, which looks correct but scores Dice 0.10–0.21. I did not count how many labels in the dataset are like this, so the headline Dice is probably a little understated and halo-labelled masks would give misleading area comparisons.
- **Class 1 measurements are distorted by the largest-component rule.** The ground truth outlines a scratch as one region, while the prediction often breaks it into several pieces. The largest piece then has a much smaller box (one example: ground-truth box 333×333, predicted 127×129, Dice 0.79). So the class 1 area error (12.9%) and component-count agreement (36%) overstate how bad the masks are. Merging nearby fragments is the obvious fix and is not implemented.
- **A thin dark strip on the right edge leaks class 6.** The strip is 2 px wide on 213 of the 227 class 6 images and 3 px wide on nearly all others, so a trivial width rule separates class 6 at about 0.97 balanced accuracy. My `fix_border` step (column max ≤ 10) only removes the strip on about 10% of images. I checked that the trained models do not rely on it: overwriting the strip at inference on validation folds 2 and 3 left class 6 recall and precision at 1.0 with no mask false positives. I did not retrain with a stricter fix, and the check used the cross-validation models, not the final model.
- **Tiny classes.** Classes 2 and 5 have 1–2 images per fold, so their numbers are anecdotal.
- **One seed per configuration, and training is not exactly reproducible.** Two identical 1-epoch runs gave different results, probably from random augmentation in the data-loader workers (not confirmed). Some of the fold-to-fold spread is run-to-run noise.
- **Pixels only.** Real use needs the SEM's pixel size to convert to nm or µm.
- **The test fold was scored once for the metrics above.** I later ran the same weights over it again to make the example figures, with no tuning or changes.
- **Literature.** As of December 2026 I found no published segmentation baseline on Carinthia-S. The one classification paper on the original Carinthia dataset, Kofler et al. (2024), was behind a paywall and I did not compare against it, so this repository makes no state-of-the-art claim.

## Reproduce

Needs Python 3 and a CUDA build of PyTorch (installed separately). The venv uses the system PyTorch.

```bash
python -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
# download Carinthia-S into data/ as described in data/README.md
.venv/bin/python src/eda.py                    # exploratory analysis -> reports/
.venv/bin/python src/make_splits.py            # stratified 4-fold split -> data/splits.csv

# development on the validation folds (about 27 min each)
.venv/bin/python src/train_seg.py --loss bce_dice --val-fold 1 --name unet_r18_bcedice
.venv/bin/python src/train_seg.py --loss bce_focal_tversky --val-fold 1 --name unet_r18_bceft
.venv/bin/python src/train_cls.py --val-fold 1 --name cls_r18
.venv/bin/python src/train_multitask.py --val-fold 1 --name mt_r18      # then --val-fold 2 / 3
.venv/bin/python src/summarize_runs.py
.venv/bin/python src/eval_measure.py --ckpt runs/mt_r18/best.pt --val-fold 1

# final model on folds 1-3, then the single test on fold 0
.venv/bin/python src/train_multitask.py --final --name mt_r18_final
.venv/bin/python src/test_pipeline.py --ckpt runs/mt_r18_final/last.pt --confirm
.venv/bin/python src/visualize_test.py --confirm
```

## Repository layout

```
src/dataset.py            dataset, folds, border fix, augmentation, balanced sampler
src/losses.py             BCE+Dice, BCE+Focal-Tversky
src/metrics.py            per-class Dice / IoU / class 6 false-positive rate
src/metrics_cls.py        classification metrics
src/train_seg.py          mask-only baseline (loss ablation)
src/train_cls.py          classifier-only baseline
src/train_multitask.py    mask + class, shared encoder (--final trains on folds 1-3)
src/measure.py            components, area, equivalent diameter, bounding box
src/eval_measure.py       measurement errors vs ground truth on a validation fold
src/test_pipeline.py      one-shot evaluation on the locked test fold
src/visualize_test.py     image | ground truth | prediction galleries
src/summarize_runs.py     last-5-epoch summary of the validation runs
reports/                  EDA outputs, experiment summary, test results
results/test_fold0/       qualitative test-fold galleries
```

Trained weights and per-run logs (`runs/`) are not committed.

## Data and credit

- Kofler, C. and Hasić, V., *Carinthia-S dataset*, Zenodo, 2025, [doi:10.5281/zenodo.16895427](https://doi.org/10.5281/zenodo.16895427), CC BY 4.0. Derived from the Carinthia dataset (KAI GmbH, Infineon Technologies), [zenodo.org/records/10715190](https://zenodo.org/records/10715190). The example images in `results/` are derived from this dataset.
- Model code uses [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch).
