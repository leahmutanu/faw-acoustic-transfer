# Data

The recordings are not stored in this repository. They will be released in a separate data publication and are available from the corresponding author on reasonable request. The acoustic features of every clip are in [`../results/features.csv`](../results/features.csv).

## Layout expected by the notebooks (`DATA_ROOT`)

```
Lab/5SecClips/Training/<Male|Female>/day<1-5>/.../Day<d>_<Male|Female>_<n>.wav
Lab/5SecClips/Test/<Male|Female>/day<1-5>/.../Day<d>_<Male|Female>_<n>.wav
Field/Male-*.wav        5-s clips of trap-caught males (expert-aged as day 3-4)
Field/000050.wav        3-h trap recording with no moth activity (noise source)
```

Day-5 training females are named `Female_<n>.wav`; notebook 01 takes their sex and day from the folder path.

All clips are 16 kHz mono and 5 s long; shorter clips are excluded by notebook 01.
