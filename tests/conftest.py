import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def write_edf(path, sfreq=100, minutes=5, channels=("EEG Fpz-Cz", "EEG Pz-Oz"), seed=0):
    """Write a synthetic EEG recording as EDF: alpha + delta + noise, in volts."""
    import pyedflib

    rng = np.random.default_rng(seed)
    n = int(sfreq * 60 * minutes)
    t = np.arange(n) / sfreq
    signals = []
    for i, _ in enumerate(channels):
        sig = (20e-6 * np.sin(2 * np.pi * 10 * t + i)
               + 40e-6 * np.sin(2 * np.pi * 1.5 * t)
               + 10e-6 * rng.standard_normal(n))
        signals.append(sig * 1e6)  # pyedflib takes physical units (uV)
    writer = pyedflib.EdfWriter(str(path), len(channels), file_type=pyedflib.FILETYPE_EDFPLUS)
    writer.setSignalHeaders([
        {"label": ch, "dimension": "uV", "sample_frequency": sfreq,
         "physical_max": 500, "physical_min": -500, "digital_max": 32767, "digital_min": -32768}
        for ch in channels
    ])
    writer.writeSamples(signals)
    writer.close()
    return path


@pytest.fixture
def edf_file(tmp_path):
    return write_edf(tmp_path / "synthetic-PSG.edf")
