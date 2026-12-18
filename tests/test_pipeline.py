import warnings

import numpy as np
import pandas as pd
import pytest

from tests.conftest import ROOT, write_edf
from utils.feature_extraction import extract_epoch_features, extract_time_features
from utils.prediction import load_model, predict_sleep_stages
from utils.preprocessing import TARGET_SFREQ, create_epochs, load_edf, prepare_eeg

STAGES = {"W", "N1", "N2", "N3", "REM"}


def test_model_loads_without_version_warnings():
    # The model was pickled with scikit-learn 1.6.1; any other version warns
    # that predictions may be invalid. requirements.txt pins it.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        package = load_model()
    assert package["model_name"] == "Baseline SVM"
    assert len(package["feature_columns"]) == 32
    assert set(package["classes"]) == STAGES


def test_model_loads_from_any_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert load_model()["model_name"] == "Baseline SVM"


def test_feature_names_match_the_model():
    epoch = np.random.default_rng(0).standard_normal((2, 3000)) * 1e-5
    features = extract_epoch_features(epoch, 100.0, ["EEG Fpz-Cz", "EEG Pz-Oz"])
    assert list(features) == load_model()["feature_columns"]


def test_hjorth_of_constant_signal_is_zero_not_nan():
    feats = extract_time_features(np.ones(3000))
    assert feats["hjorth_mobility"] == 0 and feats["hjorth_complexity"] == 0


def test_end_to_end_prediction(edf_file):
    raw = load_edf(edf_file)
    eeg = prepare_eeg(raw)
    epochs, sfreq, channels = create_epochs(eeg)
    assert epochs.shape == (10, 2, 3000)  # 5 min -> 10 x 30 s at 100 Hz
    results, features = predict_sleep_stages(epochs, sfreq, channels)
    assert len(results) == 10
    assert set(results["Predicted Sleep Stage"]) <= STAGES
    assert not features.isna().any().any()


def test_other_sampling_rates_are_resampled_to_training_rate(tmp_path):
    path = write_edf(tmp_path / "200hz.edf", sfreq=200, minutes=2)
    eeg = prepare_eeg(load_edf(path))
    assert eeg.info["sfreq"] == TARGET_SFREQ
    epochs, sfreq, _ = create_epochs(eeg)
    assert sfreq == TARGET_SFREQ and epochs.shape == (4, 2, 3000)


def test_missing_channel_is_a_clear_error(tmp_path):
    path = write_edf(tmp_path / "one-channel.edf", channels=("EEG Fpz-Cz",))
    with pytest.raises(ValueError, match="EEG Pz-Oz"):
        prepare_eeg(load_edf(path))


def test_recording_shorter_than_an_epoch_is_a_clear_error(tmp_path):
    path = write_edf(tmp_path / "short.edf", minutes=0.25)
    with pytest.raises(ValueError, match="too short"):
        create_epochs(prepare_eeg(load_edf(path)))


def test_reported_results_match_saved_predictions():
    """The held-out numbers in the README and app come from these files."""
    from sklearn.metrics import cohen_kappa_score, f1_score

    preds = pd.read_csv(ROOT / "final output" / "final_test_predictions.csv")
    table = pd.read_csv(ROOT / "final output" / "model_comparison.csv").set_index("Model")
    assert set(preds["subject_id"]) == {"SC4021", "SC4022"}  # one person, both nights
    macro_f1 = f1_score(preds["actual_stage"], preds["predicted_stage"], average="macro")
    kappa = cohen_kappa_score(preds["actual_stage"], preds["predicted_stage"])
    assert macro_f1 == pytest.approx(table.loc["Baseline SVM", "Macro F1"], abs=1e-9)
    assert kappa == pytest.approx(table.loc["Baseline SVM", "Cohen Kappa"], abs=1e-9)
