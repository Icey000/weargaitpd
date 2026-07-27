## Parkinson's Classification using WearGaitPD Dataset

This project is setup with [uv](https://docs.astral.sh/uv/). Please visit the website and install it onto your system. Once installed, you can get all the dependencies by running `uv sync`.

To add dependencies, use `uv add`. For any other issues, please check the documentation, or ask your favourite LLM.

### Access token for Synapse

Go to the settings page on Synapse and create a personal access token (PAT) for yourself. This is used to download the data from their servers. Then, create a file called `.env` in the project root, and add the environment variable `PAT`.

```text
PAT="yourPersonalAccessCode"
```

### Plantar-pressure features and PCA

`plantar_pressure_pca.py` extracts interpretable time-domain features from
the insole signals in WearGaitPD and performs standardized PCA followed by
LDA. For each task it builds 228 features:

- 192 from 32 plantar-pressure channels (peak, mean, active duty, loading
  rate, unloading rate, and coefficient of variation)
- 20 from per-axis and 2D center-of-pressure trajectories
- 12 from left/right total-force signals
- 4 left/right asymmetry features

By default, the script processes TUG, SelfPace, HurriedPace,
SelfPace-matTURN, and TandemGait from `download_data/Control` and
`download_data/PD`.

```bash
uv run python plantar_pressure_pca.py
```

Choose tasks or feature groups, and override input/output locations as
needed:

```bash
uv run python plantar_pressure_pca.py \
  --tasks tug selfpace tandemgait \
  --groups pressure cop \
  --data-dir ./download_data \
  --output-dir ./results
```

The generated tables and plots include PCA scores/loadings, explained
variance summaries, loading-family summaries, LDA coefficients, and
diagnostic visualizations. Generated results contain subject identifiers and
are intentionally excluded from version control; review them locally before
sharing.
