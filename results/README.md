# Extracted features

`features.csv` has one row per 5-s clip (8,956 clips: laboratory females and males, days 1–5, and field males). The recordings themselves are not included; see the main README.

| Column | Description |
|---|---|
| `clip_id` | clip identifier used throughout the notebooks |
| `path` | relative path of the clip in the recording archive |
| `domain` | `lab` or `field` |
| `split` | `train` or `test` (laboratory recording sessions); empty for field clips |
| `sex`, `day` | sex and age in days after emergence (field males were expert-aged as day 3–4) |
| `n_samples`, `sr`, `short` | clip length in samples, sample rate (16 kHz), and whether the clip was shorter than 5 s (excluded) |
| `bandfrac_*` | share of energy below 20 Hz, 20–200 Hz, 200 Hz–1 kHz and 1–8 kHz |
| `f0_hz`, `f0_width_hz`, `n_f0_peaks`, `f0_acf_hz`, `periodicity` | wingbeat fundamental frequency, peak width, number of candidate peaks, autocorrelation estimate and periodicity |
| `h2_h1_db`, `h3_h1_db`, `harmonic_frac` | second and third harmonic relative to the fundamental, and share of energy in harmonics |
| `flatness_20_1k`, `centroid_20_1k` | spectral flatness and centroid in the 20–1000 Hz band |
| `snr_db`, `level_db` | signal-to-noise proxy (P90 − P10 of 100-ms frame levels, 20–1000 Hz) and recording level |
| `mfcc_1` … `mfcc_20`, `centroid`, `bandwidth`, `rolloff`, `zcr`, `rms` | classic features (clip means) used by the random forest and XGBoost models |
