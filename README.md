# Code for "Leaving out nine strontium measurements removes 94% of the excess disagreement in BIPM's 2025 clock values"

These scripts redo BIPM's 2025 calculation from its own data and print the numbers in the technical note that come from the fits and the simulation.

The result is explained in [the post](https://eventuallywegetthere.com/two-clock-runs/), and the details are in [the technical note](https://eventuallywegetthere.com/two-clock-runs/note/).

## Run it

1. Download `StdFreq2026.zip` from BIPM: https://doi.org/10.59161/StdFreq2026. It isn't copied here because it is BIPM's.
2. Install numpy: `pip install numpy`
3. Run:

```
python reproduce.py path/to/StdFreq2026.zip
python other_explanation.py path/to/StdFreq2026.zip
```

The first takes a few seconds and the second less than a minute. What they should print is in `output.txt` and `output_other_explanation.txt`. The second uses random numbers with a fixed seed, so a last digit may differ on another computer.

## What is here

| File | What it does |
|:--|:--|
| `clocks.py` | Reads BIPM's file, holds the 22 newer ratios with their sources, and does the fit |
| `reproduce.py` | The main results, in the order of the note |
| `other_explanation.py` | Tests whether BIPM's list could be less reliable throughout, by simulating measurements in which every clock run is off (section 6 of the note) |
| `paris_daily.csv` | How slow two strontium clocks looked against the German ytterbium ion clock, 28 February to 1 April 2022. Read off Fig. S1 of arXiv:2505.06763, so good to a few parts in 10¹⁸. The figure plots differences from 2021 reference values; 17 is subtracted here to put zero where the newer ratios put a good strontium clock |
| `paris_partners.csv` | The Paris clock against each of its four partner clocks, as plotted in that figure |

## Choices to know about

- **Which clock made which measurement** isn't in BIPM's file. For the March 2022 campaign it is typed in from Table 2 of arXiv:2505.06763.
- **Links between newer papers** that used the same clock aren't published, so `SHARED_ERRORS` in `clocks.py` holds our own estimates. Links between BIPM's data and the newer papers are taken as zero, except in one check in section 4 of the output.
- **The version of BIPM's file** we used has the SHA-256 `de144b7e49391fff9370fd9730edd16cd16150d8395a5bf78ac070ea5858b089`.

## Licence

MIT, in `LICENSE.txt`.
