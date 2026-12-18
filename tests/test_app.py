"""Every page of the Streamlit app renders without errors (run headlessly)."""

import pytest
from streamlit.testing.v1 import AppTest

from tests.conftest import ROOT

PAGES = ["app.py", "pages/1_EEG_Explorer.py", "pages/2_Sleep_Prediction.py",
         "pages/3_Model_Performance.py", "pages/4_Feature_Analysis.py"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = AppTest.from_file(str(ROOT / page), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]


def test_performance_page_shows_held_out_results_from_files():
    at = AppTest.from_file(str(ROOT / "pages/3_Model_Performance.py"), default_timeout=60).run()
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Macro F1"] == "72.72%"
    assert metrics["Held-out test"] == "2 recordings · 1 person"
    assert metrics["Held-out Epochs"] == "5,559"


def test_feature_page_reads_importance_file():
    at = AppTest.from_file(str(ROOT / "pages/4_Feature_Analysis.py"), default_timeout=60).run()
    assert not at.exception
    assert any("hjorth_mobility" in str(df.value.to_csv()) for df in at.dataframe)
