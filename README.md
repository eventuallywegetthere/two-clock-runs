# Recalculating BIPM's 2025 clock values

These scripts redo BIPM's 2025 calculation from its own data and print the calculated numbers in [the technical note](https://eventuallywegetthere.com/two-clock-runs/note/) to [the post](https://eventuallywegetthere.com/two-clock-runs/).

Download `StdFreq2026.zip` from [BIPM](https://doi.org/10.59161/StdFreq2026), install numpy, and run:

```
python reproduce.py path/to/StdFreq2026.zip
python other_explanation.py path/to/StdFreq2026.zip
```

`reproduce.py` prints the main results, and `other_explanation.py` tests whether BIPM's list could be less reliable throughout. Their results are saved in `output.txt` and `output_other_explanation.txt`.

The 22 ratios published after BIPM's cut-off, with their sources, are in `clocks.py`. `paris_daily.csv` and `paris_partners.csv` are read off Fig. S1 of [the 2022 campaign paper](https://arxiv.org/abs/2505.06763).
