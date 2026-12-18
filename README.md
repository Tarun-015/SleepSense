# SleepSense: EEG Sleep-Stage Classification

[![CI](https://github.com/Tarun-015/SleepSense/actions/workflows/ci.yml/badge.svg)](https://github.com/Tarun-015/SleepSense/actions/workflows/ci.yml)

Classifies 30-second EEG epochs into the five AASM sleep stages (**W, N1, N2, N3, REM**) from raw polysomnography recordings, and serves the model through a Streamlit app for exploring signals, predictions and feature importance.

**Result on a fully held-out person (both nights unseen in training):** macro-F1 **0.73**, Cohen's κ **0.79**, balanced accuracy **0.76** (Baseline SVM).

---

## Data

- **Sleep-EDF Expanded, Sleep Cassette** (PhysioNet): six overnight recordings from three people (`SC4001/4002`, `SC4011/4012`, `SC4021/4022`; the last digit is the night).
- Channels: **EEG Fpz-Cz** and **EEG Pz-Oz**, band-pass filtered at 0.3–35 Hz (FIR, MNE).
- 16,688 labelled 30-s epochs. Class balance: W 68%, N2 17%, REM 6%, N3 6%, N1 4%.

## Pipeline

```
EDF + hypnogram ──► channel selection + 0.3–35 Hz FIR ──► 30-s epochs
      ──► features per channel (32 total)
            • time domain: mean, std, RMS, Hjorth activity / mobility / complexity
            • frequency domain (Welch PSD): absolute and relative power in
              delta 0.5–4, theta 4–8, alpha 8–13, sigma 11–16, beta 13–30 Hz
      ──► StandardScaler ──► SVM (RBF, class-balanced) / Random Forest
      ──► GroupKFold by recording for tuning ──► final test on held-out person
```

Code: `utils/preprocessing.py` (EDF loading, filtering, epoching), `utils/feature_extraction.py`, `utils/prediction.py`. The notebooks in `notebook/` go from a single-recording baseline (01) to multi-recording analysis (02), model comparison (03) and tuning with a held-out test (05). They were run on Google Colab, so their file paths point to `/content/...`; adjust these to run them locally.

Recordings at a sampling rate other than 100 Hz are resampled to 100 Hz after filtering. The model was trained on 100 Hz Sleep-EDF data, and Hjorth features are computed per sample, so skipping this step would silently change the features.

## Results: held-out person `SC4021` + `SC4022`

| Model | Accuracy | Balanced acc. | Macro-F1 | Cohen's κ |
|---|---|---|---|---|
| **Baseline SVM** | 0.889 | **0.761** | **0.727** | 0.787 |
| Tuned SVM | 0.903 | 0.719 | 0.715 | **0.808** |
| Random Forest | 0.901 | 0.685 | 0.690 | 0.800 |

Per-stage F1 (Baseline SVM): W 0.97 · N2 0.87 · N3 0.77 · REM 0.75 · **N1 0.28**

Most informative features (permutation importance): Pz-Oz Hjorth mobility, Fpz-Cz Hjorth complexity, Pz-Oz delta power, Pz-Oz relative beta power.

## Limitations (read before citing the numbers)

- **Accuracy is inflated by Wake.** 68% of epochs are W because full cassette recordings include long periods of wakefulness before and after sleep. Macro-F1 and κ are the honest metrics. The usual fix, trimming Wake to 30 minutes either side of sleep, is not applied yet.
- **N1 is weak (F1 0.28).** This is expected for N1 without temporal context; it is the main thing to fix.
- **Three people.** The test set is one person, so the figures have wide uncertainty and do not support claims about generalisation.
- **Tuning CV groups by recording, not by person.** Two nights of the same person can sit on both sides of a tuning fold. The final test is not affected, because both nights of person 02 are held out.

## Next steps

1. Trim Wake and group all CV by person; rerun on the full 153-recording cassette set.
2. Add context features from neighbouring epochs, or an HMM/CRF smoother over the stage sequence, to target N1 and REM transitions.
3. Compare against a 1-D CNN on raw epochs (DeepSleepNet-style) as a learned-feature baseline.

## Run

Python 3.11–3.13.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

App pages: **EEG Explorer** · **Sleep Prediction** · **Model Performance** · **Feature Analysis**. Upload a Sleep-EDF PSG file (for example `SC4001E0-PSG.edf` from [PhysioNet](https://physionet.org/content/sleep-edfx/1.0.0/)) on the first two pages. The Model Performance and Feature Analysis pages read their numbers from `final output/`.

**scikit-learn is pinned to 1.6.1** because the models in `models/` were saved with it. Other versions warn that predictions may be invalid, and `random_forest_model.pkl` does not load at all. To upgrade scikit-learn, retrain and re-save the models with the new version.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests check that the model loads with no version warnings, run the full pipeline (EDF → filter → resample → epochs → 32 features → prediction) on synthetic recordings, check error messages for missing channels and too-short files, render every app page, and recompute the held-out macro-F1 and κ from `final output/final_test_predictions.csv` to confirm they match the reported table. GitHub Actions runs them on Python 3.11, 3.12 and 3.13 for every push and pull request.

## Stack

Python · MNE · SciPy (Welch PSD) · scikit-learn · pandas · Streamlit · Matplotlib / Seaborn · pytest + pyEDFlib (tests) · GitHub Actions

## Reference

Kemp B. et al., *Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG*, IEEE TBME 47(9), 2000. Data: PhysioNet Sleep-EDF Expanded.
