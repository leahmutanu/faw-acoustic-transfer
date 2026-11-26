# Data

Recordings and derived files are archived on Zenodo at [Zenodo DOI]. They are not stored in this repository. Notebook 10 builds the archive from the files on Google Drive.

## Layout expected by the notebooks (`DATA_ROOT`)

```
Lab/5SecClips/Training/<Male|Female>/day<1-5>/.../Day<d>_<Male|Female>_<n>.wav
Lab/5SecClips/Test/<Male|Female>/day<1-5>/.../Day<d>_<Male|Female>_<n>.wav
Field/Male-*.wav        5-s clips of trap-caught males (expert-aged as day 3-4)
Field/000050.wav        3-h trap recording with no moth activity (noise source)
```

Day-5 training females are named `Female_<n>.wav`; notebook 01 takes their sex and day from the folder path.

All clips are 16 kHz mono and 5 s long; shorter clips are excluded by notebook 01.

## Derived files included in the archive

- `inventory.csv`: one row per clip; the row order defines `clip_id`
- `step2/split.csv`: training/validation split of the laboratory training males (85:15, stratified by day)
- `features.csv`: classic and band-limited features for every clip
- `noise_train.npy`, `noise_eval.npy`: the two halves of the moth-free recording after event removal

Place `inventory.csv` and `step2/split.csv` in `OUT` before running notebook 01 to reuse the published clip identifiers and split.
- `results_tables.zip`: per-clip predictions and summary tables written by notebooks 02–09
- `trained_models.zip`: trained model weights
