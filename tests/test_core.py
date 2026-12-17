"""Run with `pytest -q`."""
import json
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402


@pytest.fixture(scope="module")
def fitted():
    d = core.load_data()
    return d, core.SolarModel.fit(d)


def test_day_curve_is_physical(fitted):
    _, m = fitted
    c = m.day("2024-06-21")
    assert len(c) == 96 and (c["radiation"] >= 0).all()
    assert (c["low"] <= c["radiation"]).all() and (c["radiation"] <= c["high"]).all()
    night = c[c["time"].dt.hour.isin([0, 1, 2, 3, 22, 23])]["radiation"]
    s = core.day_summary(c)
    assert night.max() < 50 and s["peak"] > 500 and 9 <= s["peak_time"].hour <= 14


def test_summer_beats_winter(fitted):
    _, m = fitted
    summer = core.day_summary(m.day("2024-06-21"))
    winter = core.day_summary(m.day("2024-12-21"))
    assert summer["daily_total"] > winter["daily_total"]
    assert summer["daylight_hours"] > winter["daylight_hours"]


def test_best_window(fitted):
    _, m = fitted
    s, e = core.best_window(m.day("2024-03-15"), 3)
    assert e - s == pd.Timedelta(hours=3) and 7 <= s.hour <= 13


def test_saved_metrics_are_current(fitted):
    d, _ = fitted
    with open(os.path.join(core.HERE, "docs", "metrics.json")) as f:
        saved = json.load(f)
    now = core.evaluate(d)  # small drift between scikit-learn versions is expected
    for split in ["weeks", "days"]:
        for k in ["baseline", "time_season", "solarcast"]:
            assert abs(now[split][k]["mae"] - saved[split][k]["mae"]) <= 0.05 * saved[split][k]["mae"] + 1
            assert abs(now[split][k]["r2"] - saved[split][k]["r2"]) <= 0.03
    assert saved["weeks"]["solarcast"]["mae"] < saved["weeks"]["baseline"]["mae"] / 3


def test_curve_is_smooth(fitted):
    _, m = fitted
    import numpy as np
    assert np.abs(np.diff(m.day("2024-03-15")["radiation"], 2)).mean() < 10


def test_app_runs():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(os.path.join(core.HERE, "app.py"), default_timeout=180).run()
    assert not at.exception, at.exception
    assert any("Best 3-hour window" in m.value for m in at.markdown)
