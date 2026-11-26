# Lab-to-field transfer of acoustic age classifiers for fall armyworm moths

Code for the paper *Recording quality, not model choice, limits the transfer of laboratory-trained acoustic age classifiers to field traps: a case study of fall armyworm moths* (Mutanu et al., submitted).

Classifiers are trained to estimate the age (days 1–5 after emergence) of male fall armyworm (*Spodoptera frugiperda*) from laboratory wingbeat recordings and applied to recordings from pheromone traps. The code covers feature extraction, six model families with and without trap-noise augmentation, explanation methods (Grad-CAM, TreeSHAP), lightweight-network variants, two tests of field transfer (a field-matched laboratory test and a signal-to-noise sweep), and a check of the recordings for fixed tones.

## Repository layout

```
notebooks/
  01_data_and_features.ipynb            clip inventory, trap-noise pool, acoustic features
  02_model_comparison.ipynb             RF, XGBoost, CNN, ResNet18, TinyCNN, MobileNetV3; clean and noise-trained
  03_explanations.ipynb                 Grad-CAM, TreeSHAP, ten-class sex check
  04_seed_robustness.ipynb              seeds 43-44, fixed-length training, Grad-CAM across runs
  05_lightweight_variants.ipynb         shift augmentation, PCEN, distillation, attention transfer, AdaBN,
                                        level-free and noise-subtracted features, reliability flag
  06_field_matched_test.ipynb           laboratory clips mixed to field signal quality; noise-only control
  07_snr_sweep.ipynb                    field-matched test at 6, 10, 15 and 20 dB
  08_example_spectrograms_gradcam.ipynb example spectrograms and Grad-CAM overlays
  09_tone_check.ipynb                   high-resolution spectra; check for fixed tones and mains interference
analysis/
  lab_field_shift.py                    Cliff's delta and age information per feature; stable feature set
  lab_only_feature_check.py             feature stability under added noise, laboratory clips only
  model_summary.py                      per-model summary (Table 3)
  feature_maps.py                       t-SNE maps and feature distributions by age
  paper_figures.py                      study design, Algorithm 1 and the data figures
data/README.md                          expected data layout
results/features.csv                    acoustic features of every clip used in the paper
results/README.md                       column descriptions for features.csv
```

## Figures and tables of the paper

| Item | Produced by |
|---|---|
| Figure 1, Algorithm 1 | `analysis/paper_figures.py` |
| Figure 2 (signal quality), Figure 4 (shift vs age information), Figure 7 (controls), Figure 8 (SNR sweep) | `analysis/paper_figures.py` |
| Figure 3 (example spectrograms), Figure 10 (Grad-CAM examples) | notebook 08 |
| Figure 5 (t-SNE), Figure 6 (feature distributions) | `analysis/feature_maps.py` |
| Figure 9 (Grad-CAM by frequency) | notebook 03 |
| Figure S1 (tone check) | notebook 09 |
| Table 3 | `analysis/model_summary.py` |
| Table 4 (reliability flags) | notebook 05 |

## Data

The recordings are not included in this repository; they will be released in a separate data publication and are available from the corresponding author on reasonable request. The acoustic features extracted from every clip are provided in [`results/features.csv`](results/features.csv), and the expected layout of the recordings is described in [`data/README.md`](data/README.md). The notebooks expect them on Google Drive under `DATA_ROOT` and write all outputs to `OUT`; both paths are set in the first code cell of each notebook.

## Requirements

The notebooks were run on Google Colab (Python 3, T4 GPU). Package versions are listed in `requirements.txt`. Notebooks 02–08 need a GPU runtime for the network sections; feature extraction, the classic models and notebook 09 run on CPU.

## Reproducing the results

Run in this order. Each long cell writes checkpoints to `OUT` and resumes where it stopped; set `FORCE = True` to recompute.

1. `notebooks/01_data_and_features.ipynb`
2. `python analysis/lab_field_shift.py --out <OUT>` (writes `stable_features.json`, used from notebook 02 on)
3. Notebooks `02` to `09` in order
4. `python analysis/model_summary.py --out <OUT>`
5. `python analysis/lab_only_feature_check.py --out <OUT>`
6. `python analysis/paper_figures.py --out <OUT> --figs figures`
7. `python analysis/feature_maps.py --out <OUT> --figs figures`

Clip identifiers follow the row order of `inventory.csv`, and the training/validation split is stored in `step2/split.csv`.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).

## Licence

Code: MIT (see `LICENSE`). Extracted features in `results/`: CC BY 4.0.
